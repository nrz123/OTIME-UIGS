"""Frozen representation and online recommendation pilot; no core changes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from otime import OTIME,Config,load_csv
from otime.data import Event
from otime.association import sparsemax_numpy,time_penalty
from baselines import OnlineBaseline
from study_utils import ROOT,NAMES,PARAMS,precompile_index
from geometry import compare_geometry
OUT=ROOT/'results'/'submission'

def config(name,seed,warm,stop,metric=.4):
    floor,tau,coef=PARAMS[name]
    return Config(seed=seed,warmup=warm,max_updates=stop,metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef,metric_weight=metric)

def params(name,kind):
    f=pd.read_csv(ROOT/'results'/name/'baseline_validation.csv')
    return json.loads(f[f.method==kind].sort_values(['rmse','trial']).iloc[0].params)

def profiles(m,events,residuals):
    p=m.rprofiles; ds=m.data; ri=[];ci=[];val=[]
    for j,(e,res) in enumerate(zip(events,residuals)):
        for table,norm,key,offset in ((p.users,p.un,e.user,0),(p.items,p.inorm,e.item,ds.num_items)):
            n=norm.get(key,0.)
            if n>1e-16:
                for k,v in table.get(key,{}).items():
                    ri.append(j);ci.append(offset+k);val.append(np.sqrt(.4/n)*v)
        ri.append(j);ci.append(ds.num_items+ds.num_users);val.append(np.sqrt(.2)*res/4)
    return sparse.csr_matrix((val,(ri,ci)),shape=(len(events),ds.num_items+ds.num_users+1))

def encode(m,events):
    with torch.no_grad(): return m.model(torch.tensor([e.user for e in events]),torch.tensor([e.item for e in events])).numpy().astype(float)

def representation(m,nm,queries,seed):
    history=list(m.memory.records.values()); n=len(history); rng=np.random.default_rng(seed)
    H=profiles(m,history,[m.bias.residuals[r.rid] for r in history]); Q=profiles(m,queries,np.zeros(len(queries)))
    Hnorm=np.asarray(H.multiply(H).sum(1)).ravel()
    R=rng.normal(0,1/np.sqrt(24),(H.shape[1],24)); start=time.process_time(); hr=H@R; qr=Q@R; rp_ms=1000*(time.process_time()-start)
    start=time.process_time(); A=H.toarray(); mu=A.mean(0); A-=mu
    Y=A@rng.normal(size=(A.shape[1],32)); U,_=np.linalg.qr(Y)
    for _ in range(2): U,_=np.linalg.qr(A@(A.T@U))
    _,_,V=np.linalg.svd(U.T@A,full_matrices=False); V=V[:24].T
    hp=A@V; qp=Q@V-mu@V; pca_ms=1000*(time.process_time()-start)
    cached=np.stack([r.vector for r in history]).astype(float); fresh=encode(m,history); qz=encode(m,queries)
    hn=encode(nm,history); qn=encode(nm,queries)
    ts=np.array([r.time for r in history]); residual=np.array([m._residual(r.rid) for r in history]); result=[]
    for j,e in enumerate(queries):
        neutral=Event(e.user,e.item,0.,m.bias.clock); base,x=m.recent_features(neutral,type('Empty',(),{'ids':[],'weights':[]})())
        groups=np.array([0 if r.user==e.user else 1 if r.item==e.item else 2 for r in history]); penalty=time_penalty(neutral.time,ts,*m.cfg.penalty_args)
        start=time.process_time(); raw=np.sqrt(np.maximum(Hnorm+Q[j].multiply(Q[j]).sum()-2*(H@Q[j].T).toarray().ravel(),0)); raw_ms=1000*(time.process_time()-start)
        target,conf=np.array([m.relationship(neutral,r,e.rating-base) for r in history]).T
        distinct=np.array([(r.user,r.item)!=(e.user,e.item) for r in history]); reliable=distinct&(conf>0)
        assert np.allclose(raw,[m.relationship(neutral,r,0.)[0] for r in history],atol=1e-7)
        for name,h,q in [('Direct',None,None),('RandomProjection',hr,qr[j]),('PCA',hp,qp[j]),('NoMetricEncoder',hn,qn[j]),('UIGSCache',cached,qz[j]),('UIGSFresh',fresh,qz[j])]:
            start=time.process_time(); d=raw if h is None else np.linalg.norm(h-q,axis=1); ms=raw_ms if h is None else 1000*(time.process_time()-start)
            w,_=sparsemax_numpy(d+penalty,m.cfg.sparse_tau)
            x[:3]=np.bincount(groups,weights=w*residual,minlength=3)/(np.bincount(groups,weights=w,minlength=3)+m.mass_prior)
            pred=float(np.clip(base+m.theta@x,1,5)); row=dict(query=j,method=name,rating=e.rating,prediction=pred,history=n,distance_ms=ms,known_user=e.user in m.seen_users,known_item=e.item in m.seen_items,reliable=int(reliable.sum()),projection_fit_ms=rp_ms if name=='RandomProjection' else pca_ms if name=='PCA' else 0,storage_bytes=H.data.nbytes+H.indices.nbytes+H.indptr.nbytes if h is None else h.nbytes)
            for label,mask in [('all',distinct),('reliable',reliable)]:
                for k,v in compare_geometry(target[mask],d[mask]).items(): row[label+'_'+k]=v
            result.append(row)
    return result

def run(task):
    name,seed,warm,test,rank_n,geo_n=task; torch.set_num_threads(1)
    ds=load_csv(ROOT/'data'/f'{name}_extended.csv'); stop=min(warm+test,len(ds.events)); cfg=config(name,seed,warm,stop)
    out=OUT/name/str(seed);out.mkdir(parents=True,exist_ok=True)
    precompile_index(cfg);m=OTIME(ds,cfg,policy='off');m.warmup(); print(name,seed,'warmup',flush=True)
    rng=np.random.default_rng(seed+505); geo_idx=np.sort(rng.choice(np.arange(warm,stop),min(geo_n,stop-warm),replace=False))
    if geo_n:
        nm=OTIME(ds,config(name,seed,warm,stop,0.),policy='off');nm.warmup()
        pd.DataFrame(representation(m,nm,[ds.events[j] for j in geo_idx],seed)).assign(event=np.repeat(geo_idx,6)).to_csv(out/'representation.csv',index=False);del nm
    bs={k:OnlineBaseline(ds,k,params(name,k),seed) for k in ('Bias','MF')}
    seen={}; items=set(); rows=[]; ranks=[]; counts={'eligible':0,'evaluated':0}; rank_rng=np.random.default_rng(7001)
    for j,e in enumerate(ds.events[:stop]):
        for b in bs.values():b.expire(e.time)
        available=sorted(items-seen.get(e.user,set())-{e.item}) if j>=warm and e.item in items and e.item not in seen.get(e.user,set()) and e.rating>=4 else []
        if len(available)>=99:
            counts['eligible']+=1
            if counts['evaluated']<rank_n:
                counts['evaluated']+=1; candidates=sorted([e.item,*rank_rng.choice(available,99,replace=False).tolist()]); m._prepare(e)
                for kind,b in [('OTIME',None),*bs.items()]:
                    start=time.process_time()
                    if b is None: ordered=[i for i,_ in m.recommend(e.user,candidates,k=len(candidates))]
                    else: ordered=sorted(candidates,key=lambda i:(-b.predict(Event(e.user,i,0.,e.time))[0],i))
                    ms=1000*(time.process_time()-start); assert len(ordered)==100; rank=ordered.index(e.item)+1
                    ranks.append(dict(event=j,method=kind,rank=rank,candidates=100,cpu_ms=ms,known_user=e.user in m.seen_users))
        if j>=warm:
            r=m.step(e,audit=(j-warm)%100==0); rows.append(dict(event=j,method='OTIME',**r))
        for kind,b in bs.items():
            start=time.process_time();p,mode,x,base=b.predict(e);b.observe(e,p,x,base);ms=1000*(time.process_time()-start)
            if j>=warm:rows.append(dict(event=j,method=kind,prediction=p,rating=e.rating,mode=mode,step_cpu_ms=ms))
        seen.setdefault(e.user,set()).add(e.item);items.add(e.item)
    assert m.index.validate(m.memory)
    pd.DataFrame(rows).to_csv(out/'ratings.csv',index=False);pd.DataFrame(ranks).to_csv(out/'ranking.csv',index=False);(out/'protocol.json').write_text(json.dumps(dict(warm=warm,test=stop-warm,**counts),indent=2));print(name,seed,'done',counts,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=int,default=3);p.add_argument('--name',choices=NAMES);p.add_argument('--seeds',nargs='+',type=int,default=[7,13,23]);p.add_argument('--warm',type=int,default=1000);p.add_argument('--test',type=int,default=600);p.add_argument('--rank-n',type=int,default=20);p.add_argument('--geo-n',type=int,default=24);a=p.parse_args()
    tasks=[(n,s,a.warm,a.test,a.rank_n,a.geo_n) for n in ([a.name] if a.name else NAMES) for s in a.seeds]
    if a.jobs==1:
        for t in tasks:run(t)
    else:
        with ProcessPoolExecutor(a.jobs) as ex:list(ex.map(run,tasks))
if __name__=='__main__':main()
