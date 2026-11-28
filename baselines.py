"""Independent causal explicit-rating baselines; study protocol in q2_study.py."""
from otime.heads import OrdinalHead
from collections import defaultdict, deque
from itertools import product
import numpy as np

class OnlineBaseline:
    """Windowed regularized bias, overlap cosine KNN, or online biased MF."""
    def __init__(self,data,kind,params,seed):
        self.kind,self.params=kind,params
        self.rows={}; self.by_u=defaultdict(dict); self.by_i=defaultdict(dict)
        self.queue=deque(); self.total=0.; self.head=OrdinalHead()
        self.ub=np.zeros(data.num_users); self.ib=np.zeros(data.num_items)
        if kind=='MF':
            rng=np.random.default_rng(seed); d=params['dim']
            self.p=rng.normal(0,.05,(data.num_users,d)); self.q=rng.normal(0,.05,(data.num_items,d))

    def expire(self,t):
        while self.queue and self.queue[0][0]<t-90:
            old,u,i=self.queue.popleft()
            if (u,i) in self.rows and self.rows[u,i][1]==old:
                r,_=self.rows.pop((u,i)); self.total-=r
                del self.by_u[u][i]; del self.by_i[i][u]

    def bias(self,u,i):
        mu=self.total/len(self.rows) if self.rows else 3.
        a,b=self.by_u.get(u,{}),self.by_i.get(i,{})
        shrink=self.params.get('shrink',8.)
        return mu+(sum(a.values())-len(a)*mu)/(len(a)+shrink)+(sum(b.values())-len(b)*mu)/(len(b)+shrink)

    def predict(self,e):
        u,i=e.user,e.item; base=float(np.clip(self.bias(u,i),1,5)); hist=np.zeros(5)
        if self.kind=='MF':
            pred=base+self.ub[u]+self.ib[i]+self.p[u]@self.q[i]
        elif self.kind in ('UserKNN','ItemKNN'):
            user=self.kind=='UserKNN'
            profiles,candidates,key,other=(self.by_u,self.by_i,u,i) if user else (self.by_i,self.by_u,i,u)
            query=profiles.get(key,{}); scored=[]
            for j,r in candidates.get(other,{}).items():
                if j==key: continue
                p=profiles[j]; common=query.keys()&p.keys()
                if not common: continue
                a=np.fromiter((query[c]-3 for c in common),float); b=np.fromiter((p[c]-3 for c in common),float)
                sim=float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))*len(common)/(len(common)+self.params['overlap'])
                if sim>0: scored.append((sim,j,r))
            neighbors=sorted(scored,reverse=True)[:self.params['k']]
            mass=sum(w for w,_,_ in neighbors)
            delta=0.
            for w,j,r in neighbors:
                residual=r-float(np.clip(self.bias(j,i) if user else self.bias(u,j),1,5))
                delta+=w*residual; hist[int(r)-1]+=w/max(mass,1e-12)
            pred=base+delta/(.15+mass)
        else: pred=base
        pred=float(np.clip(pred,1,5)); x=self.head.features(u,i,pred,base,hist)
        mode=int(self.head.predict(x).argmax()+1)
        return pred,mode,x,base

    def observe(self,e,pred,x,base):
        u,i,r,t=e.user,e.item,e.rating,e.time
        if self.kind=='MF':
            # Simultaneous SGD on un-clipped score, ridge regularization.
            err=r-(base+self.ub[u]+self.ib[i]+self.p[u]@self.q[i]); lr,reg=self.params['lr'],self.params['reg']
            p,q=self.p[u].copy(),self.q[i].copy()
            self.p[u]+=lr*(err*q-reg*p); self.q[i]+=lr*(err*p-reg*q)
            self.ub[u]+=lr*(err-reg*self.ub[u]); self.ib[i]+=lr*(err-reg*self.ib[i])
        if (u,i) in self.rows: self.total-=self.rows[u,i][0]
        self.total+=r; self.rows[u,i]=(r,t); self.by_u[u][i]=r; self.by_i[i][u]=r; self.queue.append((t,u,i))
        self.head.observe(u,i,r,x)

GRID={'Bias':[{'shrink':s} for s in (2.,8.,32.)],
      'UserKNN':[{'shrink':8.,'k':k,'overlap':h} for k,h in product((10,30),(2.,8.))],
      'ItemKNN':[{'shrink':8.,'k':k,'overlap':h} for k,h in product((10,30),(2.,8.))],
      'MF':[{'shrink':8.,'dim':d,'lr':lr,'reg':reg} for d,lr,reg in product((12,24),(.01,.04),(.02,.1))]}
