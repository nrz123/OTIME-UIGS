"""Calendar-length uninterrupted tail diagnostic, no reset and no update cap binding."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import json,time
from pathlib import Path
import pandas as pd
import torch
from prepare_data import read_source
from otime import OTIME,Config,load_csv
from study_utils import peak_rss_mib
from q2_study import metrics,PARAMS
ROOT=Path(__file__).resolve().parent

def run(raw=None):
    torch.set_num_threads(1)
    p = ROOT/'data/ML1M_calendar_tail.csv'
    if raw is not None:
        src = read_source(Path(raw)/'ml-1m.zip','ml1m')
        src.iloc[-6000:].to_csv(p,index=False)
        del src
    ds=load_csv(p);w=1000;floor,tau,coef=PARAMS['ML1M'];cfg=Config(seed=7,warmup=w,max_updates=len(ds.events),metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef);m=OTIME(ds,cfg,policy='off');m.warmup();out=ROOT/'results'/'extended'/'calendar';out.mkdir(parents=True,exist_ok=True);rows=[];removed=0;expired=0;t=time.perf_counter()
    for j,e in enumerate(ds.events[w:],w):
        before=len(m.memory);oldest=m.memory.expiry_heap[0][0] if m.memory.expiry_heap else e.time
        row=m.step(e,audit=(j-w)%100==0);after=len(m.memory);removed+=max(0,before+1-after);expired+=int(oldest<e.time-cfg.window_days)
        rows.append(row|dict(event=j,time=e.time,active_after=after,peak_rss_mib=peak_rss_mib()))
        if (j-w+1)%1000==0:
            pd.DataFrame(rows).to_csv(out/'partial.csv',index=False);print('calendar',j+1,round(time.perf_counter()-t,1),flush=True)
    assert m.index.validate(m.memory);f=pd.DataFrame(rows);f.to_csv(out/'OTIME.csv',index=False);(out/'partial.csv').unlink(missing_ok=True)
    summary=metrics(f)|dict(warmup=w,train_span_days=ds.events[-1].time-ds.events[0].time,test_span_days=ds.events[-1].time-ds.events[w].time,updates=int(f.updated.sum()),rebuilds=m.reclusters,removed_or_replaced=removed,expiry_heap_due_steps=expired,active_end=len(m.memory),audit=(len(f)+99)//100,max_error=float(f.weight_error.max()),peak_rss_mib=float(f.peak_rss_mib.max()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',help='regenerate slice from original archive (optional)');a=p.parse_args();run(a.raw)
