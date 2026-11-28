"""Independent causal adaptations, NOT author implementations or original-protocol replications.
MEGG-NFM: Shi et al. DMKD 2026, DOI 10.1007/s10618-025-01163-x.
TDTL-Trust: Hartatik et al. IEEE Access 2025, DOI 10.1109/ACCESS.2025.3583186.
TDTL-Trust implements the bias/confidence/trust/temporal part, not the BiGRU drift detector.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from otime import load_csv

class NFM:
    """One-hidden-layer neural FM with explicit user/item bias, masked unseen factors."""
    def __init__(self,nu,ni,seed,lr,dim=64,hidden=32):
        rng=np.random.default_rng(seed);self.lr=lr
        self.p=[rng.normal(0,.1,(nu,dim)),rng.normal(0,.1,(ni,dim)),np.zeros((nu,1)),np.zeros((ni,1)),rng.normal(0,np.sqrt(2/dim),(dim,hidden)),np.zeros(hidden),rng.normal(0,.05,hidden),np.zeros(1)]
        self.m=[np.zeros_like(x) for x in self.p];self.v=[np.zeros_like(x) for x in self.p];self.step=0;self.mu=3.;self.su=np.zeros(nu,bool);self.si=np.zeros(ni,bool)
    @staticmethod
    def forward(p,u,i,mu):
        a,b,bu,bi,W,h,w,c=p;x=a[u]*b[i];h0=x@W+h;h1=np.maximum(h0,0);return mu+bu[u,0]+bi[i,0]+h1@w+c[0],x,h0,h1
    @staticmethod
    def gradients(p,u,i,r,mu):
        y,x,h,h1=NFM.forward(p,u,i,mu);e=2*(y-r);d=e[:,None]*p[6]*(h>0);dx=d@p[4].T
        return [dx*p[1][i],dx*p[0][u],e[:,None],e[:,None],x.T@d,d.sum(0),h1.T@e,np.array([e.sum()])],h1,e
    def train(self,X,seed,epochs=5,batch=128):
        self.mu=float(X[:,2].mean());u,i=X[:,:2].astype(int).T;self.su[u]=True;self.si[i]=True;rng=np.random.default_rng(seed)
        for ep in range(epochs):
            if ep==epochs-1:prev=[x.copy() for x in self.p]
            order=rng.permutation(len(X))
            for ids in np.array_split(order,int(np.ceil(len(order)/batch))):
                u,i=X[ids,:2].astype(int).T;r=X[ids,2];g,_,_=self.gradients(self.p,u,i,r,self.mu);self.step+=1;t=self.step
                for j,(p,m,v,d) in enumerate(zip(self.p,self.m,self.v,g)):
                    if j<4:
                        ix,inv=np.unique(u if j%2==0 else i,return_inverse=True);a=np.zeros_like(p[ix]);np.add.at(a,inv,d/len(ids));mm=.9*m[ix]+.1*a;vv=.999*v[ix]+.001*a*a;p[ix]-=self.lr*(mm/(1-.9**t))/(np.sqrt(vv/(1-.999**t))+1e-8);m[ix]=mm;v[ix]=vv
                    else:
                        a=d/len(ids);m*=.9;m+=.1*a;v*=.999;v+=.001*a*a;p-=self.lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        return prev
    def scores(self,X,prev):
        u,i=X[:,:2].astype(int).T;r=X[:,2];g,_,_=self.gradients(self.p,u,i,r,self.mu);ref=[np.zeros_like(p) for p in self.p[:4]]
        for j in range(4):np.add.at(ref[j],u if j%2==0 else i,g[j]/len(X))
        g0,h,e=self.gradients(prev,u,i,r,self.mu);s=sum(np.einsum('ij,ij->i',g0[j],ref[j][u if j%2==0 else i]) for j in range(4))
        # paper selects the associated embedding rows and final FC layer; include entity biases as embedding rows
        return s+e*(h@(g[6]/len(X))+g[7][0]/len(X))
    def predict(self,u,i):
        a,b,bu,bi,W,h,w,c=self.p
        x=a[u]*b[i] if self.su[u] and self.si[i] else np.zeros(a.shape[1]);return float(np.clip(self.mu+bu[u,0]+bi[i,0]+np.maximum(x@W+h,0)@w+c[0],1,5))

class Replay:
    def __init__(self,nu,ni,seed,lr,kind,capacity,block):
        self.nu,self.ni,self.seed,self.lr,self.kind,self.cap,self.block=nu,ni,seed,lr,kind,capacity,block;self.rng=np.random.default_rng(seed+99);self.round=0;self.pending=[]
    def fit(self,X):
        self.X=X;self.model=NFM(self.nu,self.ni,self.seed,self.lr);self.prev=self.model.train(X,self.seed+self.round)
    def predict(self,u,i):return self.model.predict(u,i)
    def observe(self,u,i,r):
        self.pending.append((u,i,r))
        if len(self.pending)<self.block:return
        k=max(0,self.cap-len(self.pending));k=min(k,len(self.X));self.round+=1
        if self.kind=='MEGG-NFM':
            s=self.model.scores(self.X,self.prev);order=np.argsort(s,kind='stable');a=k//2;b=k-a;ix=np.concatenate((order[:a],order[-b:] if b else order[:0]))
        else:ix=self.rng.choice(len(self.X),k,replace=False)
        self.fit(np.concatenate((self.X[ix],np.asarray(self.pending))));self.pending=[]

class Trust:
    """Causal trust-decay MF component (no BiGRU); descent-consistent sign in Eq.19."""
    def __init__(self,nu,ni,seed,lr,dim=20):
        rng=np.random.default_rng(seed);self.P=rng.normal(0,.1,(nu,dim));self.Q=rng.normal(0,.1,(ni,dim));self.prev=self.P.copy();self.bu=np.zeros(nu);self.bi=np.zeros(ni);self.fu=np.zeros(nu);self.fi=np.zeros(ni);self.lr=lr;self.rad=.1;self.sum=0.;self.n=0
    def raw(self,u,i):return (self.sum/self.n if self.n else 3.)+self.bu[u]+self.bi[i]+(self.P[u]@self.Q[i] if self.fu[u] and self.fi[i] else 0.)
    def predict(self,u,i):return float(np.clip(self.raw(u,i),1,5))
    def observe(self,u,i,r):
        e=r-self.raw(u,i);self.fu[u]+=1;self.fi[i]+=1;f,g=self.fu[u],self.fi[i];c=np.log1p(f)*np.log1p(g);lu=.1/(1+f);li=.1/(1+g);p=self.P[u].copy();q=self.Q[i].copy();lr=self.lr*.995**(self.n//128)
        grad=c*e*q;h=c*q*q+lu;d=np.clip(grad/h,-self.rad,self.rad);w=np.exp(-np.abs(d));dp=lr*w*d+.085*(self.prev[u]-p);dq=lr*w*(-li*q+c*e*p);dp=np.clip(dp,-.2,.2);dq=np.clip(dq,-.2,.2)
        actual=.5*c*(e*e-(e-(p+dp)@(q+dq)+p@q)**2);pred=float(np.sum(grad*dp-.5*h*dp*dp));self.rad=np.clip(self.rad*(1.1 if actual>=.5*pred else .5),.001,2.)
        self.P[u]+=dp;self.Q[i]+=dq;self.bu[u]+=lr*(e-lu*self.bu[u]);self.bi[i]+=lr*(e-li*self.bi[i]);self.sum+=r;self.n+=1
        if self.n%128==0:self.prev=self.P.copy()

def rows(ds):return np.asarray([(e.user,e.item,e.rating) for e in ds.events],float)
def evaluate(ds,kind,seed,lr,X,warm,block=128):
    t=time.process_time()
    if kind=='TDTL-Trust':
        m=Trust(ds.num_users,ds.num_items,seed,lr)
        for u,i,r in X[:warm]:m.observe(int(u),int(i),r)
    else:m=Replay(ds.num_users,ds.num_items,seed,lr,kind,warm,block);m.fit(X[:warm])
    warm_s=time.process_time()-t;out=[]
    for j,(u,i,r) in enumerate(X[warm:],warm):
        u,i=int(u),int(i);t=time.process_time();pred=m.predict(u,i);m.observe(u,i,r);out.append((j,r,pred,1000*(time.process_time()-t)))
    return pd.DataFrame(out,columns=['event','rating','prediction','step_cpu_ms']),warm_s

def run(name,kind,seed):
    path=ROOT/f'{name}.csv' if name!='ML1MTail' else ROOT.parent/'final_study/ML1MTail.csv';ds=load_csv(path);X=rows(ds);warm=1000;valid=[]
    # All hyperparameter selection uses only the 1000-event prefix (600/400), with a fresh final model.
    for lr in ((.003,.01,.03) if kind!='TDTL-Trust' else (.002,.01,.03)):
        f,_=evaluate(ds,kind,seed,lr,X[:warm],600);valid.append((float(np.sqrt(np.mean((f.rating-f.prediction)**2))),lr))
    val,lr=min(valid);f,warm_s=evaluate(ds,kind,seed,lr,X,warm);prefix=ROOT/f'{name}_{kind}_{seed}';f.to_csv(str(prefix)+'_rating.csv',index=False);info=dict(dataset=name,method=kind,seed=seed,test=len(f),lr=lr,validation=valid,warm_cpu_s=warm_s,rmse=float(np.sqrt(np.mean((f.rating-f.prediction)**2))),cpu_ms=float(f.step_cpu_ms.mean()),status='adaptation');Path(str(prefix)+'_info.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['ML100KTail','ML1MTail','AmazonBeautyTail']);p.add_argument('--methods',nargs='+',default=['MEGG-NFM','RandomReplay-NFM','TDTL-Trust']);p.add_argument('--seed',type=int,default=7);a=p.parse_args()
    for n in a.datasets:
        for m in a.methods:run(n,m,a.seed)
