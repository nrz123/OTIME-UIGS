"""Summarize raw-data experiments, with paired circular time-block bootstrap.
Aggregate squared errors across seeds within each event, not across independent observations.
"""
import glob,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
NAMES=('ML100K','ML1M','AmazonBeauty')
def rating():
    result=[]; intervals=[]
    for name in NAMES:
        files=sorted(ROOT.glob(f'{name}_*_ratings.csv'))
        if not files:continue
        frames=[pd.read_csv(f).assign(seed=int(f.stem.split('_')[-2])) for f in files]
        a=pd.concat(frames);a['sq']=(a.prediction-a.rating)**2;a['abs']=(a.prediction-a.rating).abs();a['correct']=a['mode']==a.rating
        for method,b in a.groupby('method'):
            result.append(dict(dataset=name,method=method,seeds=len(files),events=b.event.nunique(),rmse=np.sqrt(b.sq.mean()),mae=b['abs'].mean(),accuracy=b.correct.mean(),cpu_ms=b.step_cpu_ms.mean()))
        q=a.groupby(['event','method']).sq.mean().unstack();assert len(q)==1800
        e=q[['OTIME','MF']].to_numpy();n=len(e);rng=np.random.default_rng(729);vals=[]
        for _ in range(20):
            starts=rng.integers(n,size=(500,int(np.ceil(n/60))));idx=((starts[:,:,None]+np.arange(60))%n).reshape(500,-1)[:,:n];v=np.sqrt(e[idx].mean(1));vals.extend(v[:,0]-v[:,1])
        d=np.sqrt(e.mean(0));low,high=np.quantile(vals,[.05/(2*3),1-.05/(2*3)])
        intervals.append(dict(dataset=name,seeds=len(files),unique_events=n,delta=d[0]-d[1],lower=low,upper=high,relative_improvement=(d[1]-d[0])/d[1]))
    pd.DataFrame(result).to_csv(ROOT/'summary_rating.csv',index=False);pd.DataFrame(intervals).to_csv(ROOT/'summary_interval.csv',index=False)
def scale():
    rows=[]
    for p in sorted(ROOT.glob('*_real_scale.csv')):
        a=pd.read_csv(p);a['flat_total']=a.active_ms+a.flat_write_ms;a['h_total']=a.hstip_ms+a.hstip_write_ms;a['kd_total']=a.kd_ms+a.kd_write_ms;a['ratio']=a.scanned/a.active
        for (name,n,active),b in a.groupby(['dataset','input_events','active']):
            rows.append(dict(dataset=name,input_events=n,active=active,queries=len(b),flat_total=b.flat_total.mean(),h_total=b.h_total.mean(),kd_total=b.kd_total.mean(),ratio=b.ratio.mean(),max_weight_error=b.weight_error.max()))
    pd.DataFrame(rows).to_csv(ROOT/'summary_scale.csv',index=False)
def lifecycle():
    rows=[]
    for p in [ROOT/f'{name}_lifecycle.csv' for name in NAMES if (ROOT/f'{name}_lifecycle.csv').exists()]:
        a=pd.read_csv(p);a['sq']=(a.prediction-a.rating)**2;init=pd.read_csv(p.with_name(p.name.replace('_lifecycle.csv','_lifecycle_init.csv'))).set_index('method')
        for (name,method),b in a.groupby(['dataset','method']):rows.append(dict(dataset=name,method=method,test=len(b),rmse=np.sqrt(b.sq.mean()),cpu_ms=b.step_cpu_ms.mean(),warmup_ms=init.loc[method,'warmup_ms']))
    pd.DataFrame(rows).to_csv(ROOT/'summary_lifecycle.csv',index=False)
if __name__=='__main__':rating();scale();lifecycle()
