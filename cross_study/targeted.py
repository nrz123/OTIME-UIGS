"""Secondary, reliability-stratified Amazon pilot (not the uniform primary metric).
Queries every 20 events, history candidates chosen using only causal profile support.
Use the first 1000 warmup + 2000 unthinned tail events with slice-local ID allocation.
The base run is reused verbatim except diagnostics; output isolated.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import run as runner
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'targeted';OUT.mkdir(exist_ok=True)

def targeted(m,e,j):
    p=m.rprofiles;mem=m.memory
    # Same entity always reliable; distinct entities must share at least one profile support entry.
    users={e.user};items={e.item}
    for i in p.users.get(e.user,{}):users.update(p.items.get(i,{}))
    for u in p.items.get(e.item,{}):items.update(p.users.get(u,{}))
    ids=set()
    for u in users:ids.update(mem.by_user.get(u,{}))
    for i in items:ids.update(mem.by_item.get(i,{}))
    ids=sorted(rid for rid in ids if (mem.records[rid].user,mem.records[rid].item)!=(e.user,e.item))
    rng=np.random.default_rng(190217+j);n=len(ids)
    if n>96:ids=[ids[k] for k in sorted(rng.choice(n,96,replace=False))]
    rows=[mem.records[rid] for rid in ids];out={'eligible':n,'pairs':len(rows),'den':0.,'sse':0.,'fresh_sse':0.,'cross_entity_pairs':0,'cross_entity_den':0.,'cross_entity_sse':0.}
    if not rows:return out
    # Current label is used only for post-prediction evaluation, never for selection.
    qres=e.rating-m.bias.baseline(e.user,e.item);target,conf=np.array([m.relationship(e,r,qres) for r in rows]).T;assert (conf>0).all()
    if isinstance(m,runner.Adaptive):z=m.coords(rows);q=m.query(e);fresh=z
    else:z=np.stack([r.vector for r in rows]);q=m._encode_numpy(e);fresh=runner.encode(m,rows)
    d=np.linalg.norm(z-q,axis=1);df=np.linalg.norm(fresh-q,axis=1);cross=np.array([(e.user!=r.user and e.item!=r.item) for r in rows])
    out.update(den=float((target**2).sum()),sse=float(((d-target)**2).sum()),fresh_sse=float(((df-target)**2).sum()),cross_entity_pairs=int(cross.sum()),cross_entity_den=float((target[cross]**2).sum()),cross_entity_sse=float(((d[cross]-target[cross])**2).sum()))
    return out

def work(task):
    runner.ROOT=OUT;runner.diag=targeted;runner.DIAGNOSTIC_PERIOD=20
    runner.run(task)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=1);p.add_argument('--test',type=int,default=2000);a=p.parse_args();name='AmazonTargeted';f=pd.read_csv(ROOT/'AmazonBeautyTail.csv').iloc[:1000+a.test];f.to_csv(OUT/f'{name}.csv',index=False);(OUT/f'{name}.json').write_text(json.dumps(dict(base_dataset='AmazonBeauty',warmup=1000,test=a.test,protocol='Secondary targeted support sampling, 20-event cadence, slice-local IDs'),indent=2))
    with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(work,[(name,m,7,128) for m in ('UIGS','Frozen-UIGS','Sliding-PCA','Incremental-PCA')]))
