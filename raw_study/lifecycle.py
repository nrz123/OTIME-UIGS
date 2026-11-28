"""Pilot: complete causal online lifecycle for UIGS vs factorized fixed RP/PCA.
Projection basis is fitted only on prefix; entity profiles update exactly after feedback.
Unknown query residual is zero. No true test rating is read by projection or scoring.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[key]='1'
import sys,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.utils.extmath import randomized_svd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from otime import OTIME,load_csv
from otime.memory import LocalMemory,ResidualProfiles
from otime.heads import Bias
from otime.index import SearchResult
from otime.association import sparsemax_numpy,time_penalty
from study_utils import NAMES,precompile_index
from submission_study import config,profiles

class Projected(OTIME):
    """Reuse the original causal bias, dynamic residuals, calibration heads and history.
    Exact current projection is factorized: no stale per-interaction coordinates.
    Search uses vectorized full scan, not H-STIP. No encoder optimization is needed.
    """
    def __init__(self,ds,cfg,R):
        super().__init__(ds,cfg,policy='off'); self.R=R
        self.user_sum=np.zeros((ds.num_users,24));self.item_sum=np.zeros((ds.num_items,24))
        self.user_vec=self.user_sum.copy();self.item_vec=self.item_sum.copy()
        self.dirty_u=set();self.dirty_i=set();self.ru=np.zeros(len(ds.events),dtype=int);self.ri=self.ru.copy();self.rt=np.zeros(len(ds.events));self.re=self.rt.copy()
    def _encode_numpy(self,e):
        # Original write routine stores a placeholder; actual representation is factorized.
        return np.zeros(24,dtype=np.float32)
    def _change_projection(self,u,i,v):
        self.user_sum[u]+=v*self.R[i];self.item_sum[i]+=v*self.R[self.data.num_items+u];self.dirty_u.add(u);self.dirty_i.add(i)
    def _sync(self):
        n=0
        for keys,sums,vec,norm in ((self.dirty_u,self.user_sum,self.user_vec,self.rprofiles.un),(self.dirty_i,self.item_sum,self.item_vec,self.rprofiles.inorm)):
            for key in keys:
                v=norm.get(key,0.);vec[key]=sums[key]*np.sqrt(.4/v) if v>1e-16 else 0.;n+=1
            keys.clear()
        return n
    def _on_remove(self,r):
        v=self.rprofiles.users.get(r.user,{}).get(r.item,0.);self._change_projection(r.user,r.item,-v);super()._on_remove(r)
    def _observe(self,e,prediction_at_arrival=None):
        super()._observe(e,prediction_at_arrival);rid=self.memory.by_pair[e.user,e.item];res=self.bias.residuals[rid]
        self.ru[rid]=e.user;self.ri[rid]=e.item;self.rt[rid]=e.time;self.re[rid]=res
        self._change_projection(e.user,e.item,res)
    def projected_search(self,e):
        ids=np.asarray(self.memory.active,dtype=int);q=self.user_vec[e.user]+self.item_vec[e.item]
        h=self.user_vec[self.ru[ids]]+self.item_vec[self.ri[ids]]+self.re[ids,None]*(np.sqrt(.2)/4*self.R[-1])
        d=np.linalg.norm(h-q,axis=1)+time_penalty(e.time,self.rt[ids],*self.cfg.penalty_args); w,beta=sparsemax_numpy(d,self.cfg.sparse_tau);sel=w>1e-12
        return SearchResult(ids[sel].tolist(),w[sel],d[sel],beta,len(ids),0,len(ids),True,[])
    def projected_step(self,e):
        t=time.process_time();self._prepare(e);n=self._sync();a=time.process_time();sr=self.projected_search(e);b=time.process_time();pred=self._probability_score(e,sr);mode=int(self.pending_prob[1].argmax()+1);self._observe(e,pred);c=time.process_time();n+=self._sync();d=time.process_time()
        return dict(prediction=pred,rating=e.rating,mode=mode,step_cpu_ms=1000*(d-t),search_ms=1000*(b-a),sync_ms=1000*(d-c),entity_refresh=n,active=sr.total_records)
    def audit(self):
        hist=list(self.memory.records.values());H=profiles(self,hist,[self.bias.residuals[r.rid] for r in hist]);ids=np.array([r.rid for r in hist]);cached=self.user_vec[self.ru[ids]]+self.item_vec[self.ri[ids]]+self.re[ids,None]*(np.sqrt(.2)/4*self.R[-1]);assert np.max(np.abs(H@self.R-cached),initial=0)<1e-8

def pca_basis(ds,cfg,fit):
    p=ResidualProfiles();mem=LocalMemory(90);mem.on_remove=lambda r:p.change(r.user,r.item);bias=Bias(90,1.,5.,cfg.bias_shrink,time_tau_days=cfg.time_bias_tau_days)
    for e in ds.events[:fit]:
        removed=mem.expire(e.time);bias.expire(e.time);bias.remove_expired_rids(removed);rid,rep=mem.upsert(e.user,e.item,e.rating,e.time,np.zeros(24));bias.observe(e.user,e.item,e.rating,e.time,rid,rep);p.change(e.user,e.item,bias.residuals[rid])
    hist=list(mem.records.values());X=profiles(SimpleNamespace(rprofiles=p,data=ds),hist,[bias.residuals[r.rid] for r in hist]).toarray();X-=X.mean(0);return randomized_svd(X,n_components=24,random_state=cfg.seed)[2].T

def run(name):
    torch.set_num_threads(1);ds=load_csv(ROOT/f'{name}_new.csv',limit=800);cfg=config(name,7,500,800);precompile_index(cfg);rows=[];init=[]
    for kind in ('UIGS','RP','PCA'):
        t=time.process_time()
        if kind=='UIGS':m=OTIME(ds,cfg,policy='off');m.warmup()
        else:
            R=np.random.default_rng(cfg.seed).normal(0,1/np.sqrt(24),(ds.num_items+ds.num_users+1,24)) if kind=='RP' else pca_basis(ds,cfg,250)
            m=Projected(ds,cfg,R)
            for e in ds.events[:500]:m.projected_step(e)
            m.audit()
        init.append(dict(dataset=name,method=kind,warmup_ms=1000*(time.process_time()-t)))
        for j,e in enumerate(ds.events[500:],500):
            row=m.step(e,audit=j%100==0) if kind=='UIGS' else m.projected_step(e)
            rows.append(dict(dataset=name,event=j,method=kind,**row))
            if kind!='UIGS' and j%100==0:m.audit()
        if kind=='UIGS':assert m.index.validate(m.memory)
        else:m.audit()
        print(name,kind,'done',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/f'{name}_lifecycle.csv',index=False);pd.DataFrame(init).to_csv(ROOT/f'{name}_lifecycle_init.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(run,NAMES))
