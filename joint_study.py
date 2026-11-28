"""Chronological joint time-kernel selection: validation only, then a frozen held-out stream."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json, argparse
import numpy as np
import pandas as pd
import torch
from otime import OTIME, Config, load_csv
from temporal_study import diagnose, DATASETS, ROOT

# (mode, floor, decay days, penalty coefficient). Fixed before running.
CANDIDATES=[('legacy_log',0.,12.,.02),('legacy_log',.2,12.,.02),
            ('coupled',0.,12.,.02),('coupled',.2,12.,.01),
            ('coupled',.2,12.,.02),('coupled',.5,12.,.02),('coupled',.2,24.,.02)]

def run(name):
    torch.set_num_threads(1)
    data=load_csv(ROOT/'data'/f'{name}_temporal.csv')
    meta=json.loads((ROOT/'data'/f'{name}_temporal.json').read_text())
    warm=meta['warmup']; split=next(j for j,e in enumerate(data.events) if e.time>=meta['split_day']+30)
    out=ROOT/'results'/'pilot'/name; out.mkdir(parents=True,exist_ok=True)
    trials=[]; best=None; models={}
    for idx,(mode,floor,tau,coef) in enumerate(CANDIDATES):
        cfg=Config(seed=7,warmup=warm,max_updates=len(data.events),temporal_mode=mode,metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef)
        m=OTIME(data,cfg,policy='off');m.warmup()
        rows=pd.DataFrame([m.step(e,audit=True) for e in data.events[warm:split]])
        rmse=float(np.sqrt(np.mean((rows.prediction-rows.rating)**2)))
        trial=dict(dataset=name,trial=idx,mode=mode,floor=floor,tau_days=tau,coefficient=coef,validation_n=len(rows),validation_rmse=rmse,exact_checks=len(rows),max_weight_error=rows.weight_error.max())
        trials.append(trial); rows.to_csv(out/f'validation_{idx}.csv',index=False)
        if idx in (0,1): models[idx]=m
        elif best is None or (rmse,idx)<best:
            if best is not None: models.pop(best[1])
            best=(rmse,idx);models[idx]=m
        print(name,'validation',idx,round(rmse,6),flush=True)
    pd.DataFrame(trials).to_csv(out/'validation.csv',index=False)
    final=[]
    for idx,m in models.items():
        age_rows=[]; cross=[]; rows=[]
        for j,e in enumerate(data.events[split:]):
            def diagnostic(model,event,sr):
                a,b=diagnose(model,event,j);age_rows.extend(a);cross.extend(b)
            rows.append(m.step(e,audit=True,diagnostic=diagnostic if j%10==0 else None))
        df=pd.DataFrame(rows); a=pd.DataFrame(age_rows); c=pd.DataFrame(cross)
        df.to_csv(out/f'test_{idx}.csv',index=False);a.to_csv(out/f'age_{idx}.csv',index=False);c.to_csv(out/f'cross_{idx}.csv',index=False)
        assert m.index.validate(m.memory)
        subset=a[(a.representation=='cache')&(a.age_bin=='15-30')] if len(a) else a
        cross_cache=c[c.representation=='cache'] if len(c) else c
        stress=float(np.sqrt(subset.sum_sq.sum()/subset.target_sq.sum())) if len(subset) and subset.target_sq.sum()>0 else np.nan
        recall=float(cross_cache.old_hit.sum()/cross_cache.n_old_target.sum()) if len(cross_cache) and cross_cache.n_old_target.sum()>0 else np.nan
        r=trials[idx]|dict(selected=idx==best[1],test_n=len(df),test_rmse=float(np.sqrt(np.mean((df.prediction-df.rating)**2))),test_mae=float(np.mean(abs(df.prediction-df.rating))),accuracy=float(np.mean(df['mode']==df.rating)),step_ms=float(df.step_cpu_ms.mean()),stress_old=stress,old_target_n=int(cross_cache.n_old_target.sum()),old_recall=recall,test_weight_error=float(df.weight_error.max()))
        final.append(r); print(name,'test',idx,round(r['test_rmse'],6),flush=True)
    pd.DataFrame(final).to_csv(out/'test_summary.csv',index=False)
    return final

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=int,default=1);p.add_argument('--name',choices=DATASETS);args=p.parse_args()
    names=[args.name] if args.name else DATASETS
    if args.jobs==1: results=[run(n) for n in names]
    else:
        with ProcessPoolExecutor(args.jobs) as pool: results=list(pool.map(run,names))
    pd.DataFrame([r for group in results for r in group]).to_csv(ROOT/'results'/'pilot'/'summary.csv',index=False)

    pd.concat([pd.read_csv(ROOT/'results'/'pilot'/n/'validation.csv') for n in names],ignore_index=True).to_csv(ROOT/'results'/'pilot'/'validation_all.csv',index=False)
