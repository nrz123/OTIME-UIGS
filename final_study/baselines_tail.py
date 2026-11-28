"""Archived, independently validated streaming rating baselines on the same unthinned tail."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
import json,sys,time
from pathlib import Path
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from otime import load_csv
from baselines import OnlineBaseline
from advanced import RLSMF
from submission_study import params

def main():
    torch.set_num_threads(1)
    ds=load_csv(ROOT/'ML1MTail.csv');warm=json.loads((ROOT/'ML1MTail.json').read_text())['warmup']
    f=pd.read_csv(ROOT.parent/'results/extended/ML1M/advanced_validation.csv')
    print(f.columns.tolist(),flush=True)
    for name in ('MF','RLSMF'):
        if name=='MF': p=params('ML1M','MF');model=OnlineBaseline(ds,name,p,7)
        else:
            p=json.loads(f[f.method==name].sort_values(['rmse','trial']).iloc[0].params);model=RLSMF(ds,p,7)
        rows=[];start=ds.events[warm].time
        for j,e in enumerate(ds.events):
            t=time.process_time()
            if name=='MF': model.expire(e.time)
            pred,mode,x,ctx=model.predict(e);model.observe(e,pred,x,ctx)
            if j>=warm: rows.append(dict(event=j,day=e.time-start,prediction=pred,rating=e.rating,mode=mode,step_cpu_ms=1000*(time.process_time()-t)))
            if j>=warm and (j-warm+1)%500==0:
                pd.DataFrame(rows).to_csv(ROOT/f'ML1MTail_{name}_7_rating.csv',index=False)
        (ROOT/f'ML1MTail_{name}_7_info.json').write_text(json.dumps(dict(method=name,params=p,test=len(rows)),indent=2));print(name,len(rows),flush=True)
if __name__=='__main__':main()
