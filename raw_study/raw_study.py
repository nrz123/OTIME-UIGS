"""Raw-data disjoint chronological rating holdout + real-window fixed-cache scale stress."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[key]='1'
import sys,time,json,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from otime import OTIME,load_csv
from otime.memory import LocalMemory
from otime.index import LocalSTIP
from study_utils import NAMES,precompile_index
from submission_study import config,params
from baselines import OnlineBaseline
from benchmark import full_scan,vectors
from submission_scale import kd_search

def rating(task):
    name,seed=task; torch.set_num_threads(1)
    ds=load_csv(ROOT/f'{name}_new.csv'); warm=1000; cfg=config(name,seed,warm,len(ds.events)); precompile_index(cfg)
    m=OTIME(ds,cfg,policy='off'); m.warmup()
    bs={k:OnlineBaseline(ds,k,params(name,k),seed) for k in ('Bias','MF','UserKNN','ItemKNN')}; rows=[]
    for j,e in enumerate(ds.events):
        if j>=warm:
            rows.append(dict(event=j,method='OTIME',**m.step(e,audit=(j-warm)%100==0)))
        for k,b in bs.items():
            start=time.process_time(); b.expire(e.time); pred,mode,x,base=b.predict(e); b.observe(e,pred,x,base); ms=1000*(time.process_time()-start)
            if j>=warm: rows.append(dict(event=j,method=k,prediction=pred,rating=e.rating,mode=mode,step_cpu_ms=ms))
    assert m.index.validate(m.memory)
    pd.DataFrame(rows).to_csv(ROOT/f'{name}_{seed}_ratings.csv',index=False)
    print(name,seed,'rating done',flush=True)

def scale(name):
    torch.set_num_threads(1); ds=load_csv(ROOT/f'{name}_scale.csv'); cfg=config(name,7,1000,1000); precompile_index(cfg); m=OTIME(ds,cfg,policy='off');m.warmup();z=vectors(m,ds.events); nmax=len(ds.events)-10; rng=np.random.default_rng(2701); results=[]
    for n in sorted(set([1000,10000,min(50000,nmax),nmax])):
        mem=LocalMemory(90); start_index=nmax-n; now=ds.events[nmax].time
        for j in range(start_index,nmax):
            e=ds.events[j];mem.upsert(e.user,e.item,e.rating,e.time,z[j])
        mem.expire(now); rec=list(mem.records.values());ids=np.array([r.rid for r in rec]);x=np.stack([r.vector for r in rec]).astype(float);t=np.array([r.time for r in rec]);pos={r:j for j,r in enumerate(ids)}
        ix=LocalSTIP(cfg.space_dim);s=time.process_time();ix.build(mem);ib=1000*(time.process_time()-s);s=time.process_time();tree=cKDTree(x);kb=1000*(time.process_time()-s)
        def query(q,now):
            times=[]; supports=[]
            for active in (False,True):
                s=time.process_time();a,b=full_scan(q,now,x,t,ids,cfg.sparse_tau,*cfg.penalty_args[:2],active,cfg.penalty_args[2]);times.append(1000*(time.process_time()-s));supports.append(dict(zip(a,b)))
            s=time.process_time();r=ix.search(q,now,mem,cfg.sparse_tau,*cfg.penalty_args[:2],temporal_floor=cfg.penalty_args[2]);ht=1000*(time.process_time()-s);supports.append(dict(zip(r.ids,r.weights)))
            s=time.process_time();a,b,k=kd_search(tree,q,now,x,t,ids,cfg);kt=1000*(time.process_time()-s);supports.append(dict(zip(a,b)))
            ref=supports[0];assert all(ref.keys()==a.keys() for a in supports);err=max((abs(ref[k]-a[k]) for a in supports for k in ref),default=0.);assert err<1e-8
            return times,ht,kt,r,k,err
        query(z[nmax].astype(float),now) # JIT excluded
        for j in range(10):
            q=z[nmax+j].astype(float);times,ht,kt,r,k,err=query(q,ds.events[nmax+j].time)
            choices=rng.choice(len(ids),min(16,len(ids)),replace=False);moves={int(ids[k]):(.99*x[k]+.01*q).astype(np.float32) for k in choices}
            s=time.process_time();ix.refresh_batch(moves,mem);iw=1000*(time.process_time()-s)
            s=time.process_time()
            for rid,v in moves.items():x[pos[rid]]=v
            fw=1000*(time.process_time()-s);s=time.process_time();tree=cKDTree(x);kw=1000*(time.process_time()-s)+fw
            results.append(dict(dataset=name,input_events=n,active=len(ids),query=j,scanned=r.scanned,kd_candidates=k,sort_ms=times[0],active_ms=times[1],hstip_ms=ht,kd_ms=kt,flat_write_ms=fw,hstip_write_ms=iw,kd_write_ms=kw,hstip_build_ms=ib,kd_build_ms=kb,weight_error=err))
        assert ix.validate(mem);pd.DataFrame(results).to_csv(ROOT/f'{name}_real_scale.csv',index=False);print(name,n,len(ids),'scale done',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',choices=['rating','scale']);p.add_argument('--jobs',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[7,13,23]);a=p.parse_args()
    fn=rating if a.study=='rating' else scale; tasks=[(n,s) for n in NAMES for s in a.seeds] if a.study=='rating' else list(NAMES)
    with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(fn,tasks))
