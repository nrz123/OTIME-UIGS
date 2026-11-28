"""Three-seed chronological evaluation, with fixed pilot-selected parameters."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
import argparse, json, time
import numpy as np
import pandas as pd
import torch
from otime import OTIME, Config, load_csv
from temporal_study import diagnose
from baselines import OnlineBaseline, GRID
from study_utils import ROOT, NAMES, PARAMS
SEEDS=(7,13,23)
METHODS=('coupled','matched_log','full','uniform')

def metrics(df):
    err=df.prediction-df.rating
    return dict(n=len(df),rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),accuracy=float(np.mean(df['mode']==df.rating)),step_ms=float(df.step_cpu_ms.mean()),p95_ms=float(df.step_cpu_ms.quantile(.95)))

def run_model(data,cfg,split,method,out):
    model=OTIME(data,cfg,policy='off',maintenance='full' if method=='full' else 'selective')
    model.warmup(); rows=[]; age=[]; cross=[]
    for j,e in enumerate(data.events[cfg.warmup:]):
        absolute=j+cfg.warmup
        def diag(m,event,sr):
            a,b=diagnose(m,event,absolute);age.extend(a);cross.extend(b)
        row=model.step(e,audit=True,diagnostic=diag if absolute>=split and (absolute-split)%10==0 else None)
        rows.append(row|dict(event=absolute,phase='test' if absolute>=split else 'validation'))
    assert model.index.validate(model.memory)
    df=pd.DataFrame(rows);df.to_csv(out/'predictions.csv',index=False)
    a=pd.DataFrame(age);c=pd.DataFrame(cross);a.to_csv(out/'age.csv',index=False);c.to_csv(out/'cross.csv',index=False)
    t=df[df.phase=='test'];v=df[df.phase=='validation'];r=metrics(t)
    sub=a[(a.representation=='cache')&(a.age_bin=='15-30')] if len(a) else a
    cr=c[c.representation=='cache'] if len(c) else c
    r.update(validation_rmse=metrics(v)['rmse'],updates=int(t.updated.sum()),post_ms=float(t.post_ms.sum()/max(1,t.updated.sum())),scan_fraction=float(t.scanned.sum()/max(1,t.active.sum())),max_weight_error=float(df.weight_error.max()),exact_checks=len(df),stress_old=float(np.sqrt(sub.sum_sq.sum()/sub.target_sq.sum())) if len(sub) and sub.target_sq.sum()>0 else np.nan,old_target_n=int(cr.n_old_target.sum()) if len(cr) else 0,old_hits=int(cr.old_hit.sum()) if len(cr) else 0)
    (out/'config.json').write_text(json.dumps(asdict(cfg),indent=2));(out/'metrics.json').write_text(json.dumps(r,indent=2));return r

def baseline(data,kind,param,seed,warm,split,stop=None):
    b=OnlineBaseline(data,kind,param,seed);rows=[]
    for j,e in enumerate(data.events[:stop]):
        st=time.process_time();b.expire(e.time);pred,mode,x,base=b.predict(e);b.observe(e,pred,x,base)
        if j>=warm:rows.append(dict(event=j,prediction=pred,rating=e.rating,mode=mode,step_cpu_ms=(time.process_time()-st)*1000,phase='test' if j>=split else 'validation'))
    return pd.DataFrame(rows)

def run(name):
    torch.set_num_threads(1);data=load_csv(ROOT/'data'/f'{name}_temporal.csv');meta=json.loads((ROOT/'data'/f'{name}_temporal.json').read_text());warm=meta['warmup'];split=next(j for j,e in enumerate(data.events) if e.time>=meta['split_day']+30)
    dst=ROOT/'results'/name;dst.mkdir(parents=True,exist_ok=True);res=[];trials=[]
    floor,tau,coef=PARAMS[name]
    for seed in SEEDS:
        for method in METHODS:
            cfg=Config(seed=seed,warmup=warm,max_updates=len(data.events),metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef)
            if method=='matched_log':cfg=replace(cfg,temporal_mode='legacy_log',temporal_coef=.02)
            if method=='uniform':cfg=replace(cfg,geometry_time_mode='uniform')
            out=dst/f'{method}_{seed}';out.mkdir(exist_ok=True)
            r=run_model(data,cfg,split,method,out);res.append(dict(dataset=name,method=method,seed=seed,**r));pd.DataFrame(res).to_csv(dst/'main.csv',index=False);print(name,method,seed,r['rmse'],flush=True)
    bs=[]
    for kind,grid in GRID.items():
        for j,param in enumerate(grid):
            f=baseline(data,kind,param,7,warm,split,split);trials.append(dict(dataset=name,method=kind,trial=j,params=json.dumps(param),**metrics(f)))
        best=min((r for r in trials if r['method']==kind),key=lambda r:(r['rmse'],r['trial']));param=json.loads(best['params']);pd.DataFrame(trials).to_csv(dst/'baseline_validation.csv',index=False)
        for seed in SEEDS:
            f=baseline(data,kind,param,seed,warm,split);f.to_csv(dst/f'{kind}_{seed}.csv',index=False);r=metrics(f[f.phase=='test']);bs.append(dict(dataset=name,method=kind,seed=seed,params=json.dumps(param),**r));pd.DataFrame(bs).to_csv(dst/'baselines.csv',index=False)
        print(name,kind,'done',flush=True)
    return name

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=int,default=1);p.add_argument('--name',choices=NAMES);a=p.parse_args();names=[a.name] if a.name else list(NAMES)
    if a.jobs==1:
        for name in names:run(name)
    else:
        with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(run,names))
