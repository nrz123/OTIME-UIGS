"""Matched common-prefix statistics, with explicit completion status and no extrapolation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
METHODS=('UIGS','Frozen-UIGS','Sliding-PCA','Incremental-PCA','MF','RLSMF')

def interval(a,b,block,seed=2107,draws=10000,comparisons=5):
    n=len(a);rng=np.random.default_rng(seed);out=[]
    # Circular block bootstrap on paired squared errors, in small batches.
    for j in range(0,draws,100):
        idx=(rng.integers(n,size=(min(100,draws-j),(n+block-1)//block,1))+np.arange(block))%n
        idx=idx.reshape(len(idx),-1)[:,:n];out.extend(np.sqrt(a[idx].mean(1))-np.sqrt(b[idx].mean(1)))
    lo,hi=np.quantile(out,[.025/comparisons,1-.025/comparisons]);return float(lo),float(hi)

def main():
    tables={m:pd.read_csv(ROOT/f'ML1MTail_{m}_7_rating.csv') for m in METHODS if (ROOT/f'ML1MTail_{m}_7_rating.csv').exists()}
    sizes={k:len(v) for k,v in tables.items()};n=min(sizes.values());meta=json.loads((ROOT/'ML1MTail.json').read_text());assert n>0
    for name,r in tables.items():
        r=r.iloc[:n].copy();assert r.event.tolist()==list(range(meta['warmup'],meta['warmup']+n));tables[name]=r
    first=next(iter(tables.values()));assert all(np.array_equal(r.rating,first.rating) for r in tables.values())
    rows=[];phases=[];paired=[]
    for name,r in tables.items():
        err=(r.prediction-r.rating).to_numpy();q=ROOT/f'ML1MTail_{name}_7_geometry.csv';g=pd.read_csv(q) if q.exists() else pd.DataFrame();g=g[g.event<r.event.iloc[-1]+1] if len(g) else g
        stress=lambda k:float(np.sqrt(g[k+'_sse'].sum()/g[k+'_den'].sum())) if len(g) and g[k+'_den'].sum()>0 else np.nan
        updates=r.updated.sum() if 'updated' in r else np.nan
        info=json.loads((ROOT/f'ML1MTail_{name}_7_info.json').read_text()) if (ROOT/f'ML1MTail_{name}_7_info.json').exists() else {}
        rows.append(dict(method=name,completed_events=sizes[name],full_run=bool(info and sizes[name]==meta['test']),matched_events=n,days=float(r.day.iloc[-1]),rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),accuracy=np.mean(r['mode']==r.rating),cpu_ms=r.step_cpu_ms.mean(),cpu_p95_ms=r.step_cpu_ms.quantile(.95),cpu_total_s=r.step_cpu_ms.sum()/1000,query_stress=stress('query_reliable'),history_stress=stress('history_all'),reliable_pairs=g.query_reliable_num.sum() if len(g) else np.nan,updates=updates,active_end=r.active.iloc[-1] if 'active' in r else np.nan))
        for j,h in r.groupby((r.day//90).astype(int)):
            phases.append(dict(method=name,phase=int(j)+1,n=len(h),days=h.day.iloc[-1]-h.day.iloc[0],rmse=np.sqrt(np.mean((h.prediction-h.rating)**2)),cpu_ms=h.step_cpu_ms.mean()))
        if name!='UIGS' and 'UIGS' in tables:
            a=(tables['UIGS'].prediction-tables['UIGS'].rating).to_numpy()**2;b=err**2
            for block in (100,500):
                if n<block*2:continue
                lo,hi=interval(a,b,block);paired.append(dict(baseline=name,n=n,block=block,delta_rmse=np.sqrt(a.mean())-np.sqrt(b.mean()),adjusted_lo=lo,adjusted_hi=hi))
    pd.DataFrame(rows).to_csv(ROOT/'summary.csv',index=False);pd.DataFrame(phases).to_csv(ROOT/'phases.csv',index=False);pd.DataFrame(paired).to_csv(ROOT/'paired.csv',index=False)
    print('completed',sizes,'matched',n,'test days',first.day.iloc[-1]);print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(paired).to_string(index=False))
    if 'Frozen-UIGS' in tables and 'UIGS' in tables:assert tables['UIGS'].prediction.iloc[0]==tables['Frozen-UIGS'].prediction.iloc[0], 'warmup first prediction differs'
if __name__=='__main__':main()
