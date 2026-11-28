"""Controlled fixed-entity drift; uses archived causal lifecycle runner unchanged."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,shutil,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from drift_study import run as lifecycle
from prepare_data import read_source
SCENARIOS=('Stable','Abrupt','Gradual','Cyclic')
METHODS=('UIGS','Frozen-UIGS','Fixed-PCA','Sliding-PCA','Incremental-PCA')
WARM=384; PHASE=384; TEST=1152

def generate(scenario,seed):
    rng=np.random.default_rng(55000+seed);nu,ni=32,48;n=WARM+TEST
    ug=rng.permutation(np.arange(nu)%4);ig=rng.permutation(np.arange(ni)%4)
    u=rng.integers(nu,size=n);i=rng.integers(ni,size=n)
    u[:nu]=rng.permutation(nu);i[:ni]=rng.permutation(ni)
    noise=rng.normal(0,.40,n);mix=rng.random(n);phase=(np.arange(n)-WARM)//PHASE
    alpha=np.zeros(n);j=np.maximum(0,np.arange(n)-WARM-PHASE)
    if scenario=='Abrupt':alpha[phase>=1]=1
    elif scenario=='Gradual':alpha=np.clip(j/PHASE,0,1)
    elif scenario=='Cyclic':alpha[phase==1]=1
    elif scenario=='LocalDrift':alpha[phase>=1]=1
    changed=mix<alpha
    if scenario=='LocalDrift':
        affected=np.zeros(nu,dtype=bool)
        for group in range(4):affected[np.flatnonzero(ug==group)[:4]]=True
        changed &= affected[u]
    gap=(ug[u]+2*changed-ig[i])%4
    rating=np.clip(np.rint(np.array([5.,3.,1.,3.])[gap]+noise),1,5)
    assert set(u[:WARM])==set(u) and set(i[:WARM])==set(i)
    name=f'{scenario}{seed}';pd.DataFrame(dict(user_id=u,item_id=i,rating=rating.astype(int),timestamp=np.arange(n)/6)).to_csv(ROOT/f'{name}.csv',index=False)
    (ROOT/f'{name}.json').write_text(json.dumps(dict(warmup=WARM,base_dataset='ML100K',scenario=scenario,data_seed=seed,phase_events=PHASE,users=nu,items=ni,synthetic=True),indent=2))
    return name

def prepare_real(raw):
    f=read_source(raw/'ml-100k(2).zip','ml100k').reset_index(drop=True);start=f.timestamp.iloc[0];day=((f.timestamp-start)//86400).astype(int);rng=np.random.default_rng(20261126)
    def sample(frame,cap):
        return frame.loc[[j for _,g in frame.groupby(day.loc[frame.index],sort=True) for j in sorted(rng.choice(g.index,min(cap,len(g)),replace=False))]]
    warm=sample(f[day<45],24);future=f[(day>=45)&(day<195)];eligible=future[future.user_id.isin(warm.user_id)&future.item_id.isin(warm.item_id)];test=sample(eligible,12)
    data=pd.concat([warm,test]);data.to_csv(ROOT/'RealKnown.csv',index=False)
    meta=dict(source='ml-100k(2).zip',source_sha256=hashlib.sha256((raw/'ml-100k(2).zip').read_bytes()).hexdigest(),sample_seed=20261126,warmup=len(warm),base_dataset='ML100K',test=len(test),users=int(warm.user_id.nunique()),items=int(warm.item_id.nunique()),eligible=len(eligible),future_events=len(future),test_span_days=float((test.timestamp.iloc[-1]-test.timestamp.iloc[0])/86400),protocol='45-day prefix <=24/day; next 150 days known entities only <=12/day; natural timestamps')
    (ROOT/'RealKnown.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)

def worker(task):
    name,method,seed,interval=task
    lifecycle.ROOT=ROOT if interval==128 else ROOT/f'interval{interval}'
    return lifecycle.run((name,method,seed,interval))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=3);p.add_argument('--seeds',nargs='+',type=int,default=[7,13,23]);p.add_argument('--scenarios',nargs='+',default=list(SCENARIOS));p.add_argument('--methods',nargs='+',default=list(METHODS));p.add_argument('--interval',type=int,default=128);p.add_argument('--raw',type=Path);a=p.parse_args()
    if a.raw:prepare_real(a.raw)
    tasks=[]
    for s in a.scenarios:
        for seed in a.seeds:
            name='RealKnown' if s=='RealKnown' else generate(s,seed)
            if a.interval!=128:
                dest=ROOT/f'interval{a.interval}';dest.mkdir(exist_ok=True)
                for ext in ('csv','json'):shutil.copyfile(ROOT/f'{name}.{ext}',dest/f'{name}.{ext}')
            tasks.extend((name,m,seed,a.interval) for m in a.methods)
    with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(worker,tasks))
