"""Independent archived SGD-MF and RLS-MF on the matched controlled streams.
Hyperparameters selected on archived ML100K validation, not these test streams.
RLS-MF is the project's own research adaptation, not a recent official reproduction.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys,time
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from otime import load_csv
from baselines import OnlineBaseline
from advanced import RLSMF

def main():
    a=pd.read_csv(ROOT.parent/'results/ML100K/baseline_validation.csv');b=pd.read_csv(ROOT.parent/'results/extended/ML100K/advanced_validation.csv')
    p=json.loads(a[a.method=='MF'].sort_values(['rmse','trial']).iloc[0].params);q=json.loads(b[b.method=='RLSMF'].sort_values(['rmse','trial']).iloc[0].params)
    runs=[];all_rows=[]
    for path in sorted(ROOT.glob('*.json')):
        meta=json.loads(path.read_text());name=path.stem
        if 'base_dataset' not in meta:continue
        seed=meta.get('data_seed',7);warm=meta['warmup'];ds=load_csv(path.with_suffix('.csv'))
        for method,param,model in [('SGD-MF',p,OnlineBaseline(ds,'MF',p,seed)),('RLS-MF',q,RLSMF(ds,q,seed))]:
            rows=[];init=0.
            for j,e in enumerate(ds.events):
                t=time.process_time()
                if method=='SGD-MF':model.expire(e.time)
                pred,mode,x,ctx=model.predict(e);model.observe(e,pred,x,ctx);cost=1000*(time.process_time()-t)
                if j<warm:init+=cost
                else:rows.append(dict(dataset=name,method=method,seed=seed,event=j,rating=e.rating,prediction=pred,step_cpu_ms=cost))
            f=pd.DataFrame(rows);all_rows.extend(rows);runs.append(dict(dataset=name,method=method,seed=seed,params=json.dumps(param),n=len(f),rmse=float(np.sqrt(np.mean((f.rating-f.prediction)**2))),mae=float(np.mean(abs(f.rating-f.prediction))),cpu_ms=float(f.step_cpu_ms.mean()),warm_cpu_ms=init));print(runs[-1],flush=True)
    pd.DataFrame(runs).to_csv(ROOT/'independent_baselines.csv',index=False);pd.DataFrame(all_rows).to_csv(ROOT/'independent_predictions.csv',index=False)
if __name__=='__main__':main()
