"""Exact fixed-cache search stress: real slice and explicitly synthetic expanded caches."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,time
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from otime import OTIME,Config,load_csv
from otime.index import LocalSTIP
from otime.memory import LocalMemory
from otime.association import time_penalty,sparsemax_numpy
from benchmark import full_scan,vectors
from study_utils import ROOT,precompile_index

OUT=ROOT/'results'/'submission'
def kd_search(tree,q,now,x,t,ids,cfg):
    _,j=tree.query(q); radius=np.linalg.norm(q-x[j])+time_penalty(now,t[j:j+1],*cfg.penalty_args)[0]+cfg.sparse_tau+1e-10
    take=np.asarray(tree.query_ball_point(q,radius),dtype=int)
    d=np.linalg.norm(x[take]-q,axis=1)+time_penalty(now,t[take],*cfg.penalty_args)
    w,_=sparsemax_numpy(d,cfg.sparse_tau); good=w>1e-12
    return ids[take[good]],w[good],len(take)

def run(sizes,queries):
    torch.set_num_threads(1); ds=load_csv(ROOT/'data'/'ML100K_extended.csv'); cfg=Config(warmup=1000,metric_min_weight=.2,temporal_coef=.01);precompile_index(cfg)
    m=OTIME(ds,cfg,policy='off');m.warmup();z=vectors(m,ds.events);rng=np.random.default_rng(2701);result=[];now=ds.events[5000].time
    for kind,n in [('real',1000),('real',5000)]+[('synthetic',n) for n in sizes]:
        mem=LocalMemory(1e9)
        if kind=='real':
            for j,e in enumerate(ds.events[:n]):mem.upsert(e.user,e.item,e.rating,e.time,z[j])
        else:
            draw=rng.integers(0,5000,n); ages=np.array([ds.events[j].time for j in draw]);order=np.argsort(ages,kind='stable');draw=draw[order]
            x=z[draw]+rng.normal(0,.025,(n,24));x/=np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))
            for j,(r,v) in enumerate(zip(draw,x)):mem.upsert(j,0,3.,ds.events[r].time,v)
        rec=list(mem.records.values());ids=np.array([r.rid for r in rec]);x=np.stack([r.vector for r in rec]).astype(float);t=np.array([r.time for r in rec]);pos={r:j for j,r in enumerate(ids)}
        ix=LocalSTIP(cfg.space_dim);s=time.process_time();ix.build(mem);ib=1000*(time.process_time()-s);s=time.process_time();tree=cKDTree(x);kb=1000*(time.process_time()-s)
        full_scan(z[5000].astype(float),now,x,t,ids,cfg.sparse_tau,*cfg.penalty_args[:2],True,cfg.penalty_args[2]);ix.search(z[5000],now,mem,cfg.sparse_tau,*cfg.penalty_args[:2],temporal_floor=cfg.penalty_args[2]);kd_search(tree,z[5000],now,x,t,ids,cfg)
        for j in range(queries):
            q=z[5000+j].astype(float); times=[]; supports=[]
            for active in (False,True):
                s=time.process_time();a,b=full_scan(q,now,x,t,ids,cfg.sparse_tau,*cfg.penalty_args[:2],active,cfg.penalty_args[2]);times.append(1000*(time.process_time()-s));supports.append(dict(zip(a,b)))
            s=time.process_time();r=ix.search(q,now,mem,cfg.sparse_tau,*cfg.penalty_args[:2],temporal_floor=cfg.penalty_args[2]);ht=1000*(time.process_time()-s);supports.append(dict(zip(r.ids,r.weights)))
            s=time.process_time();a,b,k=kd_search(tree,q,now,x,t,ids,cfg);kt=1000*(time.process_time()-s);supports.append(dict(zip(a,b)))
            ref=supports[0];assert all(ref.keys()==a.keys() for a in supports);err=max((abs(ref[k]-a[k]) for a in supports for k in ref),default=0.);assert err<1e-8
            choices=rng.choice(len(ids),min(16,len(ids)),replace=False);moves={int(ids[k]):(.99*x[k]+.01*q).astype(np.float32) for k in choices}
            s=time.process_time();ix.refresh_batch(moves,mem);iw=1000*(time.process_time()-s)
            s=time.process_time()
            for rid,v in moves.items():x[pos[rid]]=v
            fw=1000*(time.process_time()-s);s=time.process_time();tree=cKDTree(x);kw=1000*(time.process_time()-s)+fw
            result.append(dict(kind=kind,input_events=n,active=len(ids),query=j,scanned=r.scanned,kd_candidates=k,sort_ms=times[0],active_ms=times[1],hstip_ms=ht,kd_ms=kt,flat_write_ms=fw,hstip_write_ms=iw,kd_write_ms=kw,hstip_build_ms=ib,kd_build_ms=kb,weight_error=err,flat_array_bytes=x.nbytes+t.nbytes+ids.nbytes))
        assert ix.validate(mem);OUT.mkdir(parents=True,exist_ok=True);pd.DataFrame(result).to_csv(OUT/'scale.csv',index=False);print(kind,n,len(ids),'done',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sizes',nargs='+',type=int,default=[10000,50000,100000]);p.add_argument('--queries',type=int,default=10);a=p.parse_args();run(a.sizes,a.queries)
