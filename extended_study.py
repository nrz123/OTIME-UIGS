"""Uninterrupted future streams and frozen, permanently withheld relation labels."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr,rankdata
from otime import OTIME,Config,load_csv
from study_utils import peak_rss_mib
from otime.encoder import UIGSEncoder
from prepare_data import read_source
from prepare_temporal import SOURCES
from q2_study import NAMES,PARAMS,metrics,baseline,GRID
from advanced import GRID_ADV,MODELS
ROOT=Path(__file__).resolve().parent
WARM=1000;TRAIN={'ML100K':5000,'ML1M':5000,'AmazonBeauty':7000};HOLD=1500

def advanced_run(data,kind,param,seed,warm,stop):
    m=MODELS[kind](data,param,seed);rows=[]
    for j,e in enumerate(data.events[:stop]):
        st=time.process_time();p,mode,x,ctx=m.predict(e);m.observe(e,p,x,ctx)
        if j>=warm:rows.append(dict(event=j,prediction=p,mode=mode,rating=e.rating,step_cpu_ms=1000*(time.process_time()-st)))
    return pd.DataFrame(rows)

def relation(m,ds,end,out):
    events=ds.events[end:];past={(e.user,e.item) for e in ds.events[:end]};eligible=[j for j,e in enumerate(events) if e.user in m.seen_users and e.item in m.seen_items and (e.user,e.item) not in past];es=[events[j] for j in eligible];n=len(es)
    if n<2:return dict(eligible=n,pairs=0,zero_pairs=0)
    u=torch.tensor([e.user for e in es]);i=torch.tensor([e.item for e in es]);torch.manual_seed(7);rand=UIGSEncoder(ds.num_users,ds.num_items,m.cfg.embedding_dim,m.cfg.space_dim,1.,1.,5.)
    with torch.no_grad():z=m.model(u,i).numpy();rz=rand(u,i).numpy();aux=m.model.cold_rating(torch.from_numpy(z)).numpy()
    bias=np.array([m.bias.baseline(e.user,e.item) for e in es]);pr=m.rprofiles;rng=np.random.default_rng(1027);pairs=set();k=min(20000,n*(n-1)//2)
    if n*(n-1)//2<=20000:pairs={(a,b) for a in range(n) for b in range(a+1,n)}
    else:
        while len(pairs)<k:
            a,b=map(int,rng.integers(0,n,2));
            if a!=b:pairs.add(tuple(sorted((a,b))))
    rows=[]
    for a,b in sorted(pairs):
        ea,eb=es[a],es[b]
        if ea.user==eb.user or ea.item==eb.item:continue
        du,cu=pr.chord(pr.users,pr.un,ea.user,eb.user);di,ci=pr.chord(pr.items,pr.inorm,ea.item,eb.item)
        rows.append(dict(a=eligible[a],b=eligible[b],confidence=min(1.,cu+ci),uigs=float(np.linalg.norm(z[a]-z[b])),random=float(np.linalg.norm(rz[a]-rz[b])),direct=float(np.sqrt(.4*du+.4*di)),bias_diff=abs(bias[a]-bias[b]),aux_diff=abs(float(aux[a]-aux[b]))))
    f=pd.DataFrame(rows,columns=['a','b','confidence','uigs','random','direct','bias_diff','aux_diff']);f.to_csv(out/'relation_scores_unlabeled.csv',index=False)
    # All scores serialized before reading held-out ratings.
    bb=dict(zip(eligible,bias));y=np.array([e.rating for e in events]);f['residual_gap']=abs(np.array([y[j]-bb[j] for j in f.a])-np.array([y[j]-bb[j] for j in f.b]));f.to_csv(out/'relation_labeled.csv',index=False)
    result=dict(eligible=n,pairs=len(f),zero_pairs=int((f.confidence==0).sum()))
    for group,sub in [('all',f),('zero',f[f.confidence==0])]:
        if not len(sub):continue
        sel=sub[(sub.residual_gap<=.5)|(sub.residual_gap>=1.5)];y=(sel.residual_gap<=.5).to_numpy();pos=int(y.sum());neg=len(y)-pos;result.update({group+'_pos':pos,group+'_neg':neg})
        for col in ('uigs','random','direct','bias_diff','aux_diff'):
            v=sel[col].to_numpy();auc=(rankdata(-v)[y].sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else np.nan;rho=spearmanr(sub[col],sub.residual_gap).statistic if sub[col].nunique()>1 else np.nan;result[group+'_'+col+'_auc']=float(auc);result[group+'_'+col+'_rho']=float(rho)
    return result

def run(task):
    name, raw = task
    torch.set_num_threads(1)
    out = ROOT/'results'/'extended'/name
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT/'data'/f'{name}_temporal.json').read_text())
    prev = json.loads((ROOT/'data'/f'{name}_future.json').read_text())
    end = TRAIN[name]
    path = ROOT/'data'/f'{name}_extended.csv'
    if raw is not None:
        fn, kind = SOURCES[name]
        src = read_source(Path(raw)/fn, kind)
        frame = src[src.timestamp > prev['end_timestamp']].iloc[:end+HOLD].copy()
        assert len(frame) == end+HOLD, (name, len(frame))
        frame.to_csv(path, index=False)
        del src
        info = dict(source=fn, source_sha256=meta['source_sha256'], prior_end=prev['end_timestamp'],
                    warmup=WARM, train_end=end, holdout=HOLD, start=float(frame.timestamp.iloc[0]),
                    end_train=float(frame.timestamp.iloc[end-1]), end=float(frame.timestamp.iloc[-1]),
                    test_start=float(frame.timestamp.iloc[WARM]))
        path.with_suffix('.json').write_text(json.dumps(info, indent=2))
    else:
        info = json.loads(path.with_suffix('.json').read_text())
    ds = load_csv(path)
    assert len(ds.events) == end + HOLD
    seed = 7
    # Stronger baselines tuned on prior validation, before touching extended ratings.
    old=load_csv(ROOT/'data'/f'{name}_temporal.csv');warm=meta['warmup'];split=next(j for j,e in enumerate(old.events) if e.time>=meta['split_day']+30);trials=[];results=[]
    for kind,grid in GRID_ADV.items():
        for j,param in enumerate(grid):trials.append(dict(method=kind,trial=j,params=json.dumps(param),**metrics(advanced_run(old,kind,param,seed,warm,split))))
        best=min((r for r in trials if r['method']==kind),key=lambda r:(r['rmse'],r['trial']));g=advanced_run(ds,kind,json.loads(best['params']),seed,WARM,end);g.to_csv(out/f'{kind}.csv',index=False);results.append(dict(dataset=name,method=kind,seed=seed,params=best['params'],**metrics(g)));print(name,kind,results[-1]['rmse'],flush=True)
    pd.DataFrame(trials).to_csv(out/'advanced_validation.csv',index=False)
    previous=pd.read_csv(ROOT/'results'/name/'baseline_validation.csv')
    for kind in GRID:
        p=previous[previous.method==kind].sort_values(['rmse','trial']).iloc[0].params;g=baseline(ds,kind,json.loads(p),seed,WARM,WARM,end);g.to_csv(out/f'{kind}.csv',index=False);results.append(dict(dataset=name,method=kind,seed=seed,params=p,**metrics(g)))
    pd.DataFrame(results).to_csv(out/'summary.csv',index=False)
    floor,tau,coef=PARAMS[name];cfg=Config(seed=seed,warmup=WARM,max_updates=end,metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef);m=OTIME(ds,cfg,policy='off');m.warmup();rows=[];count=0;maxerr=0.;removed=0;start=time.perf_counter()
    for j in range(WARM,end):
        audit=(j-WARM)%100==0;e=ds.events[j];before=len(m.memory);row=m.step(e,audit=audit);after=len(m.memory);removed+=max(0,before+1-after);count+=audit;maxerr=max(maxerr,row['weight_error']);rows.append(row|dict(event=j,time=e.time,active_after=after,peak_rss_mib=peak_rss_mib()))
        if (j-WARM+1)%1000==0:
            pd.DataFrame(rows).to_csv(out/'OTIME_partial.csv',index=False);print(name,'OTIME',j+1,round(time.perf_counter()-start,1),flush=True)
    assert m.index.validate(m.memory);f=pd.DataFrame(rows);f.to_csv(out/'OTIME.csv',index=False);(out/'OTIME_partial.csv').unlink(missing_ok=True);(out/'config.json').write_text(json.dumps(asdict(cfg),indent=2));results.append(dict(dataset=name,method='OTIME',seed=seed,**metrics(f),audit=count,max_error=maxerr,updates=int(f.updated.sum()),rebuilds=m.reclusters,removed_or_replaced=removed,active_end=len(m.memory),span_days=(info['end_train']-info['test_start'])/86400,peak_rss_mib=float(f.peak_rss_mib.max())));pd.DataFrame(results).to_csv(out/'summary.csv',index=False)
    rel=relation(m,ds,end,out);(out/'relation.json').write_text(json.dumps(rel,indent=2));print(name,'complete',rel,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',help='regenerate slice from original archives (optional)');p.add_argument('--jobs',type=int,default=3);p.add_argument('--name',choices=NAMES);a=p.parse_args();tasks=[(name,a.raw) for name in ([a.name] if a.name else NAMES)]
    if a.jobs==1:
        for t in tasks:run(t)
    else:
        with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(run,tasks))
