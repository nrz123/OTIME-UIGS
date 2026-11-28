"""Check read-only representation/ranking diagnostics against a clean online replay."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import torch,numpy as np,pandas as pd
from otime import OTIME,load_csv
from submission_study import config,OUT
from study_utils import ROOT,precompile_index
if __name__=='__main__':
    torch.set_num_threads(1);name='ML100K';seed=7;cfg=config(name,seed,1000,1600);ds=load_csv(ROOT/'data'/f'{name}_extended.csv');precompile_index(cfg);m=OTIME(ds,cfg,policy='off');m.warmup();rows=[]
    for j,e in enumerate(ds.events[1000:1600],1000):rows.append(m.step(e,audit=(j-1000)%100==0))
    a=pd.DataFrame(rows);b=pd.read_csv(OUT/name/'7'/'ratings.csv').query("method=='OTIME'");checks={k:float(np.max(np.abs(a[k].to_numpy()-b[k].to_numpy()))) for k in ('prediction','mode','scanned','updated','active')};print(checks);assert max(checks.values())<1e-12
