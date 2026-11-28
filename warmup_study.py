"""Exploratory fixed-split comparison of sequential and budgeted random-batch warmup."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from otime import Config, OTIME, load_csv
from study_utils import ROOT, PARAMS, precompile_index


def compare(name):
    torch.set_num_threads(1)
    ds=load_csv(ROOT/'data'/f'{name}_extended.csv',limit=1300)
    floor,tau,coef=PARAMS[name]
    cfg=Config(warmup=1000,max_updates=300,metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef)
    precompile_index(cfg)
    rows=[]
    for variant in (cfg,replace(cfg,warmup_mode='random_batch',warmup_sample_size=250,warmup_batch_size=16,warmup_steps=32)):
        m=OTIME(ds,variant,policy='off'); m.warmup(); active=len(m.memory)
        f=pd.DataFrame([m.step(e,audit=True) for e in ds.events[1000:]])
        assert m.index.validate(m.memory)
        rows.append(dict(dataset=name,**m.warmup_info,active_initial=active,rmse=float(np.sqrt(((f.prediction-f.rating)**2).mean())),mae=float(abs(f.prediction-f.rating).mean()),step_ms=float(f.step_cpu_ms.mean()),exact_checks=len(f),max_error=float(f.weight_error.max())))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=int,default=1);a=p.parse_args()
    if a.jobs==1: groups=[compare(n) for n in PARAMS]
    else:
        with ProcessPoolExecutor(a.jobs) as ex: groups=list(ex.map(compare,PARAMS))
    f=pd.DataFrame([r for group in groups for r in group]);out=ROOT/'results'/'warmup_study.csv';out.parent.mkdir(exist_ok=True);f.to_csv(out,index=False);print(f.to_string(index=False))
