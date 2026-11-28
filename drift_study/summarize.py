"""Aggregate actual completed trials, time-block paired inference, phase diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
TAGS=('query_all','query_reliable','history_all','history_reliable')

def metrics(f,g):
    err=f.prediction-f.rating
    d=dict(n=len(f),rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),cpu_ms=f.step_cpu_ms.mean(),p95_cpu_ms=f.step_cpu_ms.quantile(.95),refit_ms=f.refit_ms.sum(),active_mean=f.active.mean(),active_end_pre=f.active.iloc[-1])
    if len(g):
        for tag in TAGS:
            den=g[tag+'_den'].sum();d[tag+'_pairs']=g[tag+'_num'].sum();d[tag+'_stress']=np.sqrt(g[tag+'_sse'].sum()/den) if den>0 else np.nan;d[tag+'_fresh_stress']=np.sqrt(g[tag+'_fresh_sse'].sum()/den) if den>0 else np.nan
        for col in ('unknown_top5_mae','unknown_random_mae','known_user','known_item'):
            d[col]=g[col].mean() if col in g else np.nan
        d['diagnostic_queries']=len(g);d['unknown_queries']=g.unknown_top5_mae.notna().sum() if 'unknown_top5_mae' in g else 0
        if 'unknown_top5_mae' in g:
            h=g[(g.known_user==1)&(g.known_item==1)&g.unknown_top5_mae.notna()];d['unknown_warm_queries']=len(h);d['unknown_warm_top5_mae']=h.unknown_top5_mae.mean();d['unknown_warm_random_mae']=h.unknown_random_mae.mean()
    return d

def boot(a,b,block=30,reps=10000,alpha=.05/20):
    assert a.event.equals(b.event) and np.allclose(a.rating,b.rating) and np.allclose(a.day,b.day)
    day=np.floor(a.day).astype(int);n=day.max()+1
    ea=np.bincount(day,weights=(a.prediction-a.rating)**2,minlength=n);eb=np.bincount(day,weights=(b.prediction-b.rating)**2,minlength=n);count=np.bincount(day,minlength=n)
    starts=np.random.default_rng(70423).integers(n,size=(reps,int(np.ceil(n/block)),1));ids=((starts+np.arange(block))%n).reshape(reps,-1)[:,:n];counts=count[ids].sum(1);valid=counts>0;ids=ids[valid];counts=counts[valid]
    d=np.sqrt(ea[ids].sum(1)/counts)-np.sqrt(eb[ids].sum(1)/counts);lo,hi=np.quantile(d,[alpha/2,1-alpha/2]);return dict(diff=np.sqrt(ea.sum()/count.sum())-np.sqrt(eb.sum()/count.sum()),lo=lo,hi=hi,calendar_block=block,replicates=len(d),family=20)

def main():
    result=[];phase=[];trials={};boots=[]
    for p in sorted(ROOT.glob('*_info.json')):
        info=json.loads(p.read_text());prefix=str(p).removesuffix('_info.json');f=pd.read_csv(prefix+'_rating.csv');g=pd.read_csv(prefix+'_geometry.csv');key=(info['dataset'],info['method'],info['seed']);trials[key]=f
        result.append({**info,**metrics(f,g)})
        for k in sorted(np.floor(f.day/90).astype(int).unique()):
            ff=f[(f.day>=k*90)&(f.day<(k+1)*90)];gg=g[(g.day>=k*90)&(g.day<(k+1)*90)];phase.append(dict(dataset=key[0],method=key[1],seed=key[2],phase=k+1,start_day=k*90,end_day=min((k+1)*90,f.day.max()),**metrics(ff,gg)))
    for (name,kind,seed),a in trials.items():
        if kind!='UIGS' or seed!=7:continue
        for (n,m,s),b in trials.items():
            if n==name and s==seed and m!='UIGS':boots.append(dict(dataset=name,seed=seed,control=m,**boot(a,b)))
    pd.DataFrame(result).to_csv(ROOT/'summary.csv',index=False);pd.DataFrame(phase).to_csv(ROOT/'phases.csv',index=False);pd.DataFrame(boots).to_csv(ROOT/'paired.csv',index=False)
    print(pd.DataFrame(result)[['dataset','method','seed','n','rmse','cpu_ms','query_reliable_stress','history_all_stress','unknown_top5_mae']].to_string(index=False))
if __name__=='__main__':main()
