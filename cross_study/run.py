"""Causal calendar-stream comparisons; unchanged OTIME core."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
import argparse,json,sys,time
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import IncrementalPCA
from sklearn.utils.extmath import randomized_svd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from otime import OTIME,load_csv
from raw_study.lifecycle import Projected
from submission_study import config,profiles,encode
from study_utils import NAMES,precompile_index
from otime.association import time_penalty
DIAGNOSTIC_PERIOD=100
METHODS=('UIGS','Frozen-UIGS','Fixed-PCA','Sliding-PCA','Incremental-PCA','UIGS-no-expiry')

def fit_matrix(m,limit,seed):
    rows=sorted(m.memory.records.values(),key=lambda r:r.rid)
    if len(rows)>limit:rows=[rows[k] for k in sorted(np.random.default_rng(seed).choice(len(rows),limit,replace=False))]
    return profiles(m,rows,[m.bias.residuals[r.rid] for r in rows]).toarray()

class Adaptive(Projected):
    def refit(self,R):
        self.R=R
        for a in (self.user_sum,self.item_sum,self.user_vec,self.item_vec):a.fill(0)
        for u,items in self.rprofiles.users.items():
            for i,v in items.items():self._change_projection(u,i,v)
        return self._sync()
    def coords(self,rows):
        ids=np.array([r.rid for r in rows],dtype=int)
        return self.user_vec[self.ru[ids]]+self.item_vec[self.ri[ids]]+self.re[ids,None]*(np.sqrt(.2)/4*self.R[-1])
    def query(self,e):return self.user_vec[e.user]+self.item_vec[e.item]

def diag(m,e,j):
    rows=sorted(m.memory.records.values(),key=lambda r:r.rid)
    if len(rows)<2:return {}
    rng=np.random.default_rng(91817+j);hist=[rows[k] for k in rng.choice(len(rows),min(96,len(rows)),replace=False)]
    qres=e.rating-m.bias.baseline(e.user,e.item)
    target,conf=np.array([m.relationship(e,r,qres) for r in hist]).T
    if isinstance(m,Adaptive):z=m.coords(hist);q=m.query(e);fresh=z
    else:z=np.stack([r.vector for r in hist]);q=m._encode_numpy(e);fresh=encode(m,hist)
    d=np.linalg.norm(z-q,axis=1);df=np.linalg.norm(fresh-q,axis=1)
    distinct=np.array([(r.user,r.item)!=(e.user,e.item) for r in hist]);rel=distinct&(conf>0);unknown=distinct&(conf==0)
    a=rng.integers(len(hist),size=128);b=rng.integers(len(hist),size=128);ok=a!=b;a,b=a[ok],b[ok]
    ht,hc=np.array([m.relationship(hist[x],hist[y],m.bias.residuals[hist[x].rid]) for x,y in zip(a,b)]).T
    hd=np.linalg.norm(z[a]-z[b],axis=1);hf=np.linalg.norm(fresh[a]-fresh[b],axis=1)
    out={}
    for tag,mask,dt,dd,ff in [('query_all',distinct,target,d,df),('query_reliable',rel,target,d,df),('history_all',np.ones(len(ht),bool),ht,hd,hf),('history_reliable',hc>0,ht,hd,hf)]:
        out.update({tag+'_num':int(mask.sum()),tag+'_den':float(np.sum(dt[mask]**2)),tag+'_sse':float(np.sum((dd[mask]-dt[mask])**2)),tag+'_fresh_sse':float(np.sum((ff[mask]-dt[mask])**2))})
    ids=np.flatnonzero(unknown)
    if len(ids)>=5:
        age=np.array([r.time for r in hist]);cost=d+time_penalty(e.time,age,*m.cfg.penalty_args);top=ids[np.argsort(cost[ids],kind='stable')[:5]];res=np.array([m.bias.residuals[r.rid] for r in hist]);delta=np.abs(res-qres)
        out.update(unknown_candidates=len(ids),unknown_top5_mae=float(delta[top].mean()),unknown_random_mae=float(delta[ids].mean()))
    out['known_user']=int(e.user in m.seen_users);out['known_item']=int(e.item in m.seen_items)
    return out

def run(task):
    name,kind,seed,interval=task;torch.set_num_threads(1);meta=json.loads((ROOT/f'{name}.json').read_text());ds=load_csv(ROOT/f'{name}.csv');warm=meta['warmup'];cfg=config(meta.get("base_dataset",name),seed,warm,len(ds.events));rows=[];diagnostics=[];refits=[]
    if kind=='UIGS-no-expiry':cfg=replace(cfg,window_days=100000.)
    isproj=kind.endswith('PCA');t=time.process_time();ipca=None
    if isproj:
        pre=Adaptive(ds,cfg,np.zeros((ds.num_items+ds.num_users+1,24)))
        for e in ds.events[:warm]:pre.projected_step(e)
        X=fit_matrix(pre,512,seed);assert min(X.shape)>=24
        if kind=='Incremental-PCA':ipca=IncrementalPCA(n_components=24);ipca.partial_fit(X);R=ipca.components_.T.copy()
        else:X-=X.mean(0);R=randomized_svd(X,n_components=24,random_state=seed)[2].T.copy()
        del pre
        m=Adaptive(ds,cfg,R)
        for e in ds.events[:warm]:m.projected_step(e)
        m.audit()
    else:
        precompile_index(cfg);t=time.process_time();m=OTIME(ds,cfg,policy='off');m.warmup()
        if kind=='Frozen-UIGS':m.cfg=replace(cfg,max_updates=0)
    warm_ms=1000*(time.process_time()-t);batch=[];basis_updates=0;start=ds.events[warm].time
    for j,e in enumerate(ds.events[warm:],warm):
        sample=(j-warm)%DIAGNOSTIC_PERIOD==0;drow={};refit_ms=0.
        if isproj:
            # Only diagnostic steps need explicit prepare. Repeated prepare is idempotent.
            prep_ms=0.
            if sample:
                a=time.process_time();m._prepare(e);m._sync();prep_ms=1000*(time.process_time()-a);drow=diag(m,e,j)
            r=m.projected_step(e);r['step_cpu_ms']+=prep_ms
            if kind=='Incremental-PCA':batch.append(m.memory.by_pair[e.user,e.item])
            if kind!='Fixed-PCA' and (j-warm+1)%interval==0:
                a=time.process_time();old=m.R
                if kind=='Sliding-PCA':
                    X=fit_matrix(m,512,seed+j);X-=X.mean(0);R=randomized_svd(X,n_components=24,random_state=seed)[2].T.copy()
                else:
                    hist=[m.memory.records[rid] for rid in batch if rid in m.memory.records];batch=[]
                    if len(hist)>=24:
                        X=profiles(m,hist,[m.bias.residuals[r.rid] for r in hist]).toarray();ipca.partial_fit(X);R=ipca.components_.T.copy()
                    else:R=old
                n=m.refit(R);basis_updates+=1;refit_ms=1000*(time.process_time()-a);r['step_cpu_ms']+=refit_ms
                refits.append(dict(event=j,day=e.time-start,refit_ms=refit_ms,entity_refresh=n,subspace_change=float(np.sqrt(max(0,1-np.linalg.norm(old.T@R,'fro')**2/24)))))
        else:
            def callback(model,event,sr):drow.update(diag(model,event,j))
            r=m.step(e,audit=(j-warm)%500==0,diagnostic=callback if sample else None)
        rows.append(dict(event=j,day=e.time-start,refit_ms=refit_ms,**r))
        if drow:diagnostics.append(dict(event=j,day=e.time-start,**drow))
        if (j-warm+1)%500==0:
            prefix=ROOT/f'{name}_{kind}_{seed}'
            for suffix,table in [('rating',rows),('geometry',diagnostics),('refits',refits)]:
                tmp=Path(str(prefix)+'_'+suffix+'.tmp');pd.DataFrame(table).to_csv(tmp,index=False);tmp.replace(Path(str(prefix)+'_'+suffix+'.csv'))
            print(name,kind,seed,j-warm+1,flush=True)
    if isproj:m.audit()
    else:assert m.index.validate(m.memory)
    prefix=ROOT/f'{name}_{kind}_{seed}';pd.DataFrame(rows).to_csv(str(prefix)+'_rating.csv',index=False);pd.DataFrame(diagnostics).to_csv(str(prefix)+'_geometry.csv',index=False);pd.DataFrame(refits,columns=['event','day','refit_ms','entity_refresh','subspace_change']).to_csv(str(prefix)+'_refits.csv',index=False)
    info=dict(dataset=name,method=kind,seed=seed,interval=interval,warmup=warm,warm_cpu_ms=warm_ms,basis_updates=basis_updates,active_end=len(m.memory),encoder_updates=m.updates,refreshed_vectors=m.refreshed_vectors,rmse=float(np.sqrt(np.mean([(r['rating']-r['prediction'])**2 for r in rows]))),cpu_ms=float(np.mean([r['step_cpu_ms'] for r in rows])))
    Path(str(prefix)+'_info.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=3);p.add_argument('--seeds',nargs='+',type=int,default=[7]);p.add_argument('--datasets',nargs='+',default=['ML1MTail']);p.add_argument('--methods',nargs='+',default=['UIGS','Frozen-UIGS','Sliding-PCA','Incremental-PCA']);p.add_argument('--interval',type=int,default=128);a=p.parse_args()
    tasks=[(n,m,s,a.interval) for s in a.seeds for m in a.methods for n in a.datasets]
    with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(run,tasks))
