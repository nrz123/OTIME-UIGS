"""TDTL-inspired causal trust + BiGRU trajectory forecasting adaptation.
Original TDTL (IEEE Access 2025, doi:10.1109/ACCESS.2025.3583186) uses
window-wise MF and a bidirectional recurrent autoencoder. Here use the
prequential Trust component and past-only 128-event trajectory snapshots.
No test rating is used for early stopping or for forecasting a new block.
"""
from recent import ROOT,Trust,rows,load_csv,np,pd,json,time,argparse
from pathlib import Path
from collections import deque
import torch
from torch import nn
from copy import deepcopy

class Forecaster(nn.Module):
    def __init__(self,d=20,h=32):
        super().__init__();self.enc=nn.GRU(d,h,batch_first=True,bidirectional=True);self.dec=nn.GRU(2*h,h,batch_first=True,bidirectional=True);self.out=nn.Linear(2*h,d)
    def forward(self,x):
        _,state=self.enc(x);z=state.transpose(0,1).reshape(len(x),-1);y,_=self.dec(z[:,None].expand(-1,x.shape[1],-1).contiguous());return self.out(y)

class TrustGRU(Trust):
    def __init__(self,nu,ni,seed,lr):
        super().__init__(nu,ni,seed,lr);self.seed=seed;self.hist=deque(maxlen=6);self.predP=self.P.copy();self.forecast=np.zeros(nu,bool);self.gru_updates=0
    def predict(self,u,i):
        p=self.predP[u] if self.forecast[u] else self.P[u];value=(self.sum/self.n if self.n else 3.)+self.bu[u]+self.bi[i]+(p@self.Q[i] if self.fu[u] and self.fi[i] else 0.);return float(np.clip(value,1,5))
    def observe(self,u,i,r):
        super().observe(u,i,r)
        if self.n%128:return
        self.hist.append((self.P.copy(),self.fu.copy()));self.forecast.fill(False)
        if len(self.hist)<6:return
        P=np.stack([p for p,_ in self.hist],axis=1);f=np.stack([f for _,f in self.hist],axis=1)
        # Only train on entities with a real trajectory; no unobserved future entities.
        idx=np.flatnonzero((f[:,0]>0)&(f[:,-1]-f[:,0]>=2));rng=np.random.default_rng(self.seed+self.n)
        if len(idx)<8:return
        idx=rng.permutation(idx)[:1024];cut=max(1,int(.8*len(idx)));train=idx[:cut];valid=idx[cut:];x=torch.from_numpy(P[:,:-1].astype('float32'));y=torch.from_numpy(P[:,1:].astype('float32'));torch.manual_seed(self.seed+self.n);net=Forecaster();opt=torch.optim.Adam(net.parameters(),lr=.0005);best=float('inf');state=None;patience=0
        for ep in range(8):
            net.train()
            for batch in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/64)))):
                opt.zero_grad();loss=(net(x[batch])-y[batch]).square().mean();loss.backward();opt.step()
            with torch.no_grad():val=float((net(x[valid])-y[valid]).square().mean())
            if val<best:best=val;state=deepcopy(net.state_dict());patience=0
            else:
                patience+=1
                if patience>=3:break
        net.load_state_dict(state);net.eval();eligible=np.flatnonzero((f[:,1]>0)&(f[:,-1]-f[:,1]>=2))
        with torch.no_grad():
            for b in np.array_split(eligible,max(1,int(np.ceil(len(eligible)/256)))):
                if len(b):self.predP[b]=net(y[b])[:,-1].numpy();self.forecast[b]=True
        self.gru_updates+=1

def run(name,seed):
    path=ROOT/f'{name}.csv' if name!='ML1MTail' else ROOT.parent/'final_study/ML1MTail.csv';ds=load_csv(path);X=rows(ds);warm=1000
    # Select trust learning rate using same causal prefix, independently of test.
    def evaluate(X,warm,lr):
        t=time.process_time();m=TrustGRU(ds.num_users,ds.num_items,seed,lr)
        for u,i,r in X[:warm]:m.observe(int(u),int(i),r)
        warm_s=time.process_time()-t;out=[]
        for j,(u,i,r) in enumerate(X[warm:],warm):
            u,i=int(u),int(i);t=time.process_time();pred=m.predict(u,i);m.observe(u,i,r);out.append((j,r,pred,1000*(time.process_time()-t)))
        return pd.DataFrame(out,columns=['event','rating','prediction','step_cpu_ms']),warm_s,m.gru_updates
    valid=[]
    for lr in (.002,.01,.03):
        f,_,_=evaluate(X[:warm],600,lr);valid.append((float(np.sqrt(np.mean((f.rating-f.prediction)**2))),lr))
    _,lr=min(valid);f,warm_s,n=evaluate(X,warm,lr);prefix=ROOT/f'{name}_TDTL-BiGRU_{seed}';f.to_csv(str(prefix)+'_rating.csv',index=False);info=dict(dataset=name,method='TDTL-BiGRU',seed=seed,test=len(f),lr=lr,validation=valid,warm_cpu_s=warm_s,gru_updates=n,rmse=float(np.sqrt(np.mean((f.rating-f.prediction)**2))),cpu_ms=float(f.step_cpu_ms.mean()),status='causal adaptation');Path(str(prefix)+'_info.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['ML100KTail','ML1MTail','AmazonBeautyTail']);p.add_argument('--seed',type=int,default=7);a=p.parse_args();torch.set_num_threads(1)
    for n in a.datasets:run(n,a.seed)
