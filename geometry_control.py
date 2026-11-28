"""Train the matched no-metric-loss control on exactly the same uninterrupted prefix."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import torch
from otime import OTIME,Config,load_csv
from extended_study import ROOT,TRAIN,WARM,relation
from q2_study import PARAMS,metrics,NAMES

def run(name):
    torch.set_num_threads(1)
    path=ROOT/'data'/f'{name}_extended.csv'; ds=load_csv(path);end=TRAIN[name]
    floor,tau,coef=PARAMS[name]
    cfg=Config(seed=7,warmup=WARM,max_updates=end,metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef,metric_weight=0.)
    model=OTIME(ds,cfg,policy='off');model.warmup();rows=[];start=time.perf_counter()
    out=ROOT/'results'/'extended'/name/'no_metric';out.mkdir(parents=True,exist_ok=True)
    for j,e in enumerate(ds.events[WARM:end],WARM):
        rows.append(model.step(e,audit=(j-WARM)%100==0)|dict(event=j,time=e.time))
        if (j-WARM+1)%1000==0:
            print(name,'no_metric',j+1,round(time.perf_counter()-start,1),flush=True)
    assert model.index.validate(model.memory)
    f=pd.DataFrame(rows);f.to_csv(out/'predictions.csv',index=False)
    (out/'summary.json').write_text(json.dumps(metrics(f)|dict(audit=(len(f)+99)//100,max_error=float(f.weight_error.max()),updates=int(f.updated.sum())),indent=2))
    r=relation(model,ds,end,out);(out/'relation.json').write_text(json.dumps(r,indent=2));print(name,'no_metric done',r,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=int,default=3);p.add_argument('--name',choices=NAMES);a=p.parse_args();names=[a.name] if a.name else NAMES
    if a.jobs==1:
        for n in names:run(n)
    else:
        with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(run,names))
