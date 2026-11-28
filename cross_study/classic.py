"""Archived validation-selected scoring controls on the new tails."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,time
from pathlib import Path
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from otime import load_csv
from baselines import OnlineBaseline
from advanced import RLSMF
from submission_study import params

def run(name,kind,seed):
    base=name.removesuffix('Tail');ds=load_csv(ROOT/f'{name}.csv');warm=1000
    if kind=='RLSMF':
        f=pd.read_csv(ROOT.parent/f'results/extended/{base}/advanced_validation.csv');p=json.loads(f[f.method==kind].sort_values(['rmse','trial']).iloc[0].params);m=RLSMF(ds,p,seed)
    else:p=params(base,kind);m=OnlineBaseline(ds,kind,p,seed)
    rows=[];t0=time.process_time()
    for j,e in enumerate(ds.events):
        t=time.process_time()
        if kind!='RLSMF':m.expire(e.time)
        pred,mode,x,ctx=m.predict(e);m.observe(e,pred,x,ctx)
        if j==warm-1:warm_s=time.process_time()-t0
        if j>=warm:rows.append(dict(event=j,rating=e.rating,prediction=pred,mode=mode,step_cpu_ms=1000*(time.process_time()-t)))
    prefix=ROOT/f'{name}_{kind}_{seed}';pd.DataFrame(rows).to_csv(str(prefix)+'_rating.csv',index=False);Path(str(prefix)+'_info.json').write_text(json.dumps(dict(method=kind,params=p,test=len(rows),warm_cpu_s=warm_s),indent=2));print(name,kind,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['ML100KTail','AmazonBeautyTail']);p.add_argument('--methods',nargs='+',default=['MF','RLSMF']);p.add_argument('--seed',type=int,default=7);a=p.parse_args();torch.set_num_threads(1)
    for n in a.datasets:
        for m in a.methods:run(n,m,a.seed)
