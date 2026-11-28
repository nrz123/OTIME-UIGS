"""Matched reliable-support diagnostic for the secondary Amazon pilot."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'targeted';METHODS=('UIGS','Frozen-UIGS','Sliding-PCA','Incremental-PCA');rows=[];data={}
for m in METHODS:
    p=OUT/f'AmazonTargeted_{m}_7_geometry.csv';info=OUT/f'AmazonTargeted_{m}_7_info.json';r=OUT/f'AmazonTargeted_{m}_7_rating.csv'
    if not(info.exists() and p.exists() and r.exists()):continue
    g=pd.read_csv(p);f=pd.read_csv(r);assert len(g)==100 and len(f)==2000;data[m]=g
    den=g.den.sum();cden=g.cross_entity_den.sum();rows.append(dict(method=m,queries=len(g),nonzero_queries=int((g.den>0).sum()),pairs=int(g.pairs.sum()),cross_entity_pairs=int(g.cross_entity_pairs.sum()),stress=np.sqrt(g.sse.sum()/den) if den else np.nan,fresh_stress=np.sqrt(g.fresh_sse.sum()/den) if den else np.nan,cross_entity_stress=np.sqrt(g.cross_entity_sse.sum()/cden) if cden else np.nan,rmse=np.sqrt(np.mean((f.rating-f.prediction)**2))))
if data:
    a=next(iter(data.values()))
    for m,g in data.items():
        for k in ('event','pairs','eligible','cross_entity_pairs'):assert np.array_equal(a[k],g[k]),(m,k)
        assert np.allclose(a.den,g.den,rtol=0,atol=1e-10)
pd.DataFrame(rows).to_csv(ROOT/'targeted_summary.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
