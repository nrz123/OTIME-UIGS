"""Paired geometry Stress on identical diagnostic samples; block sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
METHODS=('UIGS','Frozen-UIGS','Sliding-PCA','Incremental-PCA')
d={m:pd.read_csv(ROOT/f'ML1MTail_{m}_7_geometry.csv') for m in METHODS};ref=d['UIGS'];rows=[];phases=[];paired=[]
for m,g in d.items():
    assert np.array_equal(g.event,ref.event) and np.array_equal(g.query_reliable_num,ref.query_reliable_num) and np.allclose(g.query_reliable_den,ref.query_reliable_den,rtol=0,atol=1e-10)
    def stat(h):
        return dict(queries=len(h),pairs=h.query_reliable_num.sum(),query_stress=np.sqrt(h.query_reliable_sse.sum()/h.query_reliable_den.sum()),fresh_stress=np.sqrt(h.query_reliable_fresh_sse.sum()/h.query_reliable_den.sum()),history_stress=np.sqrt(h.history_all_sse.sum()/h.history_all_den.sum()))
    rows.append(dict(method=m,**stat(g)))
    for j,h in g.groupby((g.day//90).astype(int)):phases.append(dict(method=m,phase=j+1,**stat(h)))
    if m=='UIGS':continue
    a=ref.query_reliable_sse.to_numpy();b=g.query_reliable_sse.to_numpy();den=ref.query_reliable_den.to_numpy();n=len(a)
    for block in (5,10):
        rng=np.random.default_rng(2117);idx=(rng.integers(n,size=(10000,(n+block-1)//block,1))+np.arange(block))%n;idx=idx.reshape(10000,-1)[:,:n];dt=den[idx].sum(1);valid=dt>0
        delta=np.sqrt(a[idx].sum(1)[valid]/dt[valid])-np.sqrt(b[idx].sum(1)[valid]/dt[valid]);lo,hi=np.quantile(delta,[.025/3,1-.025/3]);paired.append(dict(baseline=m,block_queries=block,delta_stress=np.sqrt(a.sum()/den.sum())-np.sqrt(b.sum()/den.sum()),adjusted_lo=lo,adjusted_hi=hi))
pd.DataFrame(rows).to_csv(ROOT/'geometry_summary.csv',index=False);pd.DataFrame(phases).to_csv(ROOT/'geometry_phases.csv',index=False);pd.DataFrame(paired).to_csv(ROOT/'geometry_paired.csv',index=False);print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(paired).to_string(index=False))
