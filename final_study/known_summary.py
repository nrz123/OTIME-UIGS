"""Matched seeds for existing-entity real stream; seed 7 reused from prior study."""
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import interval
ROOT=Path(__file__).resolve().parent; OLD=ROOT.parent/'controlled_study'
rows=[];diffs=[]
for seed in (7,13,23):
    path=OLD if seed==7 else ROOT
    pair={}
    for m in ('UIGS','Frozen-UIGS'):
        base=path/f'RealKnown_{m}_{seed}'
        rating=Path(str(base)+'_rating.csv');geo=Path(str(base)+'_geometry.csv');info=Path(str(base)+'_info.json')
        if not (rating.exists() and geo.exists() and info.exists()):continue
        d=pd.read_csv(rating);g=pd.read_csv(geo);assert len(d)==1006
        g=g[(g.event-d.event.iloc[0])%100==0];err=(d.rating-d.prediction).to_numpy()**2;pair[m]=(err,d)
        rows.append(dict(seed=seed,method=m,n=len(d),rmse=np.sqrt(err.mean()),mae=np.mean(abs(d.rating-d.prediction)),cpu_ms=d.step_cpu_ms.mean(),query_stress=np.sqrt(g.query_reliable_sse.sum()/g.query_reliable_den.sum()),reliable_pairs=g.query_reliable_num.sum()))
    if len(pair)==2:
        a,da=pair['UIGS'];b,db=pair['Frozen-UIGS'];assert np.array_equal(da.rating,db.rating) and da.prediction.iloc[0]==db.prediction.iloc[0]
        lo,hi=interval(a,b,100,comparisons=3)
        diffs.append(dict(seed=seed,n=len(a),rmse_difference=np.sqrt(a.mean())-np.sqrt(b.mean()),adjusted_lo=lo,adjusted_hi=hi))
pd.DataFrame(rows).to_csv(ROOT/'known_replication_summary.csv',index=False);pd.DataFrame(diffs).to_csv(ROOT/'known_replication_paired.csv',index=False);print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(diffs).to_string(index=False))
