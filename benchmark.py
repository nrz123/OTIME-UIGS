"""Exact compiled full-scan vs H-STIP on real-rating frozen-encoder snapshots.
Same vectors, queries and 16 convex coordinate moves. This is a refresh-only
stress experiment, not full online learning; expiration disabled by design.
"""
from experiment import ROOT, DATASETS
from prepare_data import prepare
from otime import OTIME, Config, load_csv
from otime.memory import LocalMemory
from otime.index import LocalSTIP, point_dist, threshold
from numba import njit
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

@njit(cache=True)
def active_threshold(d,tau):
    """Exact repeated elimination. Worst-case quadratic, not Condat's implementation."""
    work=d.copy(); n=len(work)
    if n==0: return np.inf
    while True:
        beta=(tau+work[:n].sum())/n
        k=0
        for j in range(n):
            if work[j]<beta: work[k]=work[j];k+=1
        if k==n: return beta
        n=k

@njit(cache=True)
def full_scan(q,now,x,t,ids,tau,coef,scale,active,floor=-1.):
    d=np.empty(len(x))
    for j in range(len(x)): d[j]=point_dist(q,x[j],t[j],now,coef,scale,floor)
    beta=active_threshold(d,tau) if active else threshold(d,tau)
    w=(beta-d)/tau; keep=w>1e-12
    return ids[keep],w[keep]

def vectors(model,events):
    with torch.no_grad():
        return torch.cat([model.model(torch.tensor([e.user for e in events[k:k+512]]),torch.tensor([e.item for e in events[k:k+512]])) for k in range(0,len(events),512)]).numpy()

def run(name,raw,sizes=(1000,10000,50000),queries=10):
    source,kind={'ML100K':('ml-100k(1).zip','ml100k'),'ML1M':('ml-1m.zip','ml1m'),'AmazonBeauty':('All_Beauty.jsonl.gz','amazon2023')}[name]
    # Use new file in scratch; retain source hash and offset/count in results.
    scratch=ROOT/'scale_data'/f'{name}.csv'
    prepare(raw/source,kind,scratch,0,max(sizes)+queries)
    data=load_csv(scratch); torch.set_num_threads(1)
    from q2_study import PARAMS
    floor,tau,coef=PARAMS[name]
    cfg=Config(metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef); model=OTIME(data,cfg,policy='off');model.warmup()
    vec=vectors(model,data.events); result=[];rng=np.random.default_rng(123)
    # Exclude JIT compile and warmup from query time.
    full_scan(vec[0].astype(float),0.0,np.zeros((1,cfg.space_dim)),np.zeros(1),np.array([0]),cfg.sparse_tau,cfg.penalty_args[0],cfg.penalty_args[1],False,cfg.penalty_args[2])
    full_scan(vec[0].astype(float),0.0,np.zeros((1,cfg.space_dim)),np.zeros(1),np.array([0]),cfg.sparse_tau,cfg.penalty_args[0],cfg.penalty_args[1],True,cfg.penalty_args[2])
    for n in sizes:
        mem=LocalMemory(1e9)
        for j,e in enumerate(data.events[:n]): mem.upsert(e.user,e.item,e.rating,e.time,vec[j])
        ix=LocalSTIP(cfg.space_dim);start=time.process_time();ix.build(mem);build_ms=(time.process_time()-start)*1000
        records=list(mem.records.values()); ids=np.array([r.rid for r in records],np.int64); x=np.stack([r.vector for r in records]).astype(float);t=np.array([r.time for r in records]);pos={r:j for j,r in enumerate(ids)}
        # Warm exact signatures on the actual snapshot, not timed.
        ix.search(vec[n],data.events[n].time,mem,cfg.sparse_tau,cfg.penalty_args[0],cfg.penalty_args[1],temporal_floor=cfg.penalty_args[2])
        for flag in (False,True):
            full_scan(vec[n].astype(float),data.events[n].time,x,t,ids,cfg.sparse_tau,cfg.penalty_args[0],cfg.penalty_args[1],flag,cfg.penalty_args[2])
        for j in range(queries):
            now=data.events[n+j].time;q=vec[n+j].astype(float)
            times=[]; supports=[]
            for flag in (False,True):
                start=time.process_time();ii,ww=full_scan(q,now,x,t,ids,cfg.sparse_tau,cfg.penalty_args[0],cfg.penalty_args[1],flag,cfg.penalty_args[2]);times.append((time.process_time()-start)*1000);supports.append(dict(zip(ii,ww)))
            start=time.process_time();sr=ix.search(q,now,mem,cfg.sparse_tau,cfg.penalty_args[0],cfg.penalty_args[1],temporal_floor=cfg.penalty_args[2]);hstip_ms=(time.process_time()-start)*1000
            got=dict(zip(sr.ids,sr.weights)); assert all(got.keys()==s.keys() for s in supports)
            err=max((abs(got[k]-s[k]) for s in supports for k in got),default=0.); assert err<1e-8
            choices=rng.choice(len(ids),min(16,len(ids)),replace=False);moves={int(ids[k]):(.99*x[k]+.01*q).astype(np.float32) for k in choices}
            start=time.process_time();ix.refresh_batch(moves,mem);index_write_ms=(time.process_time()-start)*1000
            start=time.process_time()
            for rid,v in moves.items(): x[pos[rid]]=v
            flat_write_ms=(time.process_time()-start)*1000
            result.append(dict(dataset=name,input_events=n,active=len(ids),query=j,scanned=sr.scanned,sort_ms=times[0],active_ms=times[1],hstip_ms=hstip_ms,index_write_ms=index_write_ms,flat_write_ms=flat_write_ms,build_ms=build_ms,max_weight_error=err))
        assert ix.validate(mem)
        print(name,n,len(ids),'done',flush=True)
    pd.DataFrame(result).to_csv(ROOT/'results'/f'scale_{name}.csv',index=False)
    # Retain metadata only; source files already provided by the user.
    scratch.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',choices=DATASETS,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--sizes',type=int,nargs='+',default=[1000,10000,50000]);p.add_argument('--queries',type=int,default=10);a=p.parse_args();run(a.name,a.raw,a.sizes,a.queries)
