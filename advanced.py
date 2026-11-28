"""Research adaptations for explicit online ratings, not official implementations."""
import numpy as np
import torch
from torch import nn
from otime.heads import OrdinalHead

class RLSMF:
    """Discounted two-sided recursive least squares, frozen counterpart factors."""
    def __init__(self,data,params,seed):
        self.d=params['dim']; self.f=params['forget']; self.P=np.eye(self.d+1)/params['reg']
        self.rng=np.random.default_rng(seed);self.u={};self.i={};self.cu={};self.ci={};self.head=OrdinalHead();self.total=0.;self.count=0
    def get(self,table,key):
        if key not in table:table[key]=np.r_[0.,self.rng.normal(0,.05,self.d)]
        return table[key]
    def predict(self,e):
        p,q=self.get(self.u,e.user),self.get(self.i,e.item);mu=self.total/self.count if self.count else 3.
        raw=mu+p[0]+q[0]+p[1:]@q[1:];pred=float(np.clip(raw,1,5));x=self.head.features(e.user,e.item,pred,mu,np.zeros(5))
        return pred,int(self.head.predict(x).argmax()+1),x,(p.copy(),q.copy(),raw)
    def update(self,table,cov,key,x,err):
        P=cov.get(key,self.P);v=P@x;den=self.f+x@v;table[key]+=v*err/den;cov[key]=(P-np.outer(v,v)/den)/self.f
    def observe(self,e,pred,x,ctx):
        p,q,raw=ctx;err=e.rating-raw;self.update(self.u,self.cu,e.user,np.r_[1.,q[1:]],err);self.update(self.i,self.ci,e.item,np.r_[1.,p[1:]],err)
        self.total+=e.rating;self.count+=1;self.head.observe(e.user,e.item,e.rating,x)

class DualGRU(nn.Module):
    """RRN-inspired one-step recurrent rating adaptation; detached entity states."""
    def __init__(self,data,params,seed):
        super().__init__();torch.manual_seed(seed);self.d=d=params['dim'];self.u=nn.Embedding(data.num_users,d,sparse=True);self.i=nn.Embedding(data.num_items,d,sparse=True)
        nn.init.normal_(self.u.weight,std=.05);nn.init.normal_(self.i.weight,std=.05);self.gu=nn.GRUCell(d+2,d);self.gi=nn.GRUCell(d+2,d);self.read=nn.Sequential(nn.Linear(4*d,32),nn.ReLU(),nn.Linear(32,1));self.aux=nn.Linear(2*d,1)
        self.su={};self.si={};self.tu={};self.ti={};self.sparse=torch.optim.SparseAdam([self.u.weight,self.i.weight],lr=params['lr']);self.dense=torch.optim.Adam([p for n,p in self.named_parameters() if n not in ('u.weight','i.weight')],lr=params['lr'],weight_decay=.001);self.head=OrdinalHead();self.total=0.;self.count=0
    def forward(self,e):
        u=self.u(torch.tensor(e.user));i=self.i(torch.tensor(e.item));a=self.su.get(e.user,torch.zeros(self.d));b=self.si.get(e.item,torch.zeros(self.d));mu=self.total/self.count if self.count else 3.
        return mu+2*torch.tanh(self.read(torch.cat([u,i,a,b])).squeeze()),(u,i,a,b),mu
    def predict(self,e):
        with torch.no_grad():raw,_,mu=self(e)
        pred=float(raw.clamp(1,5));x=self.head.features(e.user,e.item,pred,mu,np.zeros(5));return pred,int(self.head.predict(x).argmax()+1),x,None
    def observe(self,e,pred,x,ctx):
        raw,(u,i,a,b),mu=self(e);y=raw.new_tensor(e.rating);r=(y-3)/2;age=lambda t,k:np.log1p(max(0,e.time-t.get(k,e.time)))/5
        au=self.gu(torch.cat([i,r.reshape(1),raw.new_tensor([age(self.tu,e.user)])]),a);bi=self.gi(torch.cat([u,r.reshape(1),raw.new_tensor([age(self.ti,e.item)])]),b)
        loss=(raw-y).square()+.1*(mu+2*torch.tanh(self.aux(torch.cat([au,bi])).squeeze())-y).square();self.sparse.zero_grad();self.dense.zero_grad();loss.backward();self.sparse.step();self.dense.step()
        self.su[e.user]=au.detach();self.si[e.item]=bi.detach();self.tu[e.user]=self.ti[e.item]=e.time;self.total+=e.rating;self.count+=1;self.head.observe(e.user,e.item,e.rating,x)

GRID_ADV={'RLSMF':[dict(dim=12,reg=r,forget=f) for r,f in [(2.,1.),(8.,1.),(8.,.995)]],'DualGRU':[dict(dim=12,lr=l) for l in (.001,.003,.01)]}
MODELS={'RLSMF':RLSMF,'DualGRU':DualGRU}
