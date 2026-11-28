"""Later non-overlapping explicit-rating segment: last 1000 prefix, 1500 later events.
Previously used for frozen relation diagnostics, not a newly acquired blind test set.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from otime import OTIME,load_csv
from baselines import OnlineBaseline
from study_utils import ROOT,NAMES,precompile_index
from submission_study import OUT,config,params
from q2_study import baseline

def run(task):
    name,seed=task;torch.set_num_threads(1);data=load_csv(ROOT/'data'/f'{name}_extended.csv');meta=json.loads((ROOT/'data'/f'{name}_extended.json').read_text());end=meta['train_end'];warm=1000;ds=replace(data,events=data.events[end-warm:end+1500]);cfg=config(name,seed,warm,len(ds.events));out=OUT/'later'/name/str(seed);out.mkdir(parents=True,exist_ok=True)
    precompile_index(cfg);m=OTIME(ds,cfg,policy='off');m.warmup();rows=[]
    for j,e in enumerate(ds.events[warm:],warm):rows.append(m.step(e,audit=(j-warm)%100==0)|dict(event=j))
    assert m.index.validate(m.memory)
    pd.DataFrame(rows).assign(method='OTIME').to_csv(out/'OTIME.csv',index=False)
    for method in ('Bias','MF','UserKNN','ItemKNN'):
        f=baseline(ds,method,params(name,method),seed,warm,warm);f.assign(method=method).to_csv(out/f'{method}.csv',index=False)
    print(name,seed,'later done',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=int,default=1);p.add_argument('--seeds',nargs='+',type=int,default=[7]);p.add_argument('--name',choices=NAMES);a=p.parse_args();tasks=[(n,s) for n in ([a.name] if a.name else NAMES) for s in a.seeds]
    if a.jobs==1:
        for t in tasks:run(t)
    else:
        with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(run,tasks))
