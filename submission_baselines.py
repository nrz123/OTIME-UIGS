"""Additional independent explicit-rating control, inspired by dynamic cache models.
Not FELRec or JODIE reproduction. Shared network frozen after prefix, state updated by feedback.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from study_utils import ROOT,NAMES
from otime import load_csv
from otime.heads import OrdinalHead
from otime.data import Event
from q2_study import metrics
from extended_study import advanced_run
from advanced import MODELS
from submission_study import OUT,params

class CacheAdapter(nn.Module):
    """Rating-supervised dynamic state, feedback-driven no-gradient updates after warmup."""
    def __init__(self,ds,seed,lr,dim=24):
        super().__init__();torch.manual_seed(seed);self.d=dim
        self.read=nn.Sequential(nn.Linear(2*dim+2,48),nn.ReLU(),nn.Linear(48,1));self.user_update=nn.GRUCell(dim+2,dim);self.item_update=nn.GRUCell(dim+2,dim)
        self.u={};self.i={};self.ut={};self.it={};self.un={};self.inum={};self.us={};self.isum={};self.total=0.;self.count=0;self.opt=torch.optim.Adam(self.parameters(),lr=lr);self.head=OrdinalHead();self.zero=torch.zeros(dim)
    def baseline(self,e):
        mu=self.total/self.count if self.count else 3.;nu=self.un.get(e.user,0);ni=self.inum.get(e.item,0)
        return mu+(self.us.get(e.user,0)-mu*nu)/(nu+8)+(self.isum.get(e.item,0)-mu*ni)/(ni+8)
    def state(self,e):
        a,b=self.u.get(e.user,self.zero),self.i.get(e.item,self.zero)
        ages=torch.tensor([np.log1p(max(0.,e.time-self.ut.get(e.user,e.time)))/5,np.log1p(max(0.,e.time-self.it.get(e.item,e.time)))/5],dtype=torch.float32)
        return a,b,ages
    def predict_raw(self,a,b,ages,base):return base+2*torch.tanh(self.read(torch.cat((a,b,ages))).squeeze())
    def observe(self,e,train):
        with torch.set_grad_enabled(train):
            a,b,ages=self.state(e);base=self.baseline(e);raw=self.predict_raw(a,b,ages,base);pred=float(raw.detach().clamp(1,5));r=torch.tensor([(e.rating-3)/2],dtype=torch.float32)
            aa=self.user_update(torch.cat((b,r,ages[:1])),a);bb=self.item_update(torch.cat((a,r,ages[1:])),b)
            if train:
                # Auxiliary next-state reconstruction supervises cache updater only on revealed labels.
                loss=(raw-e.rating).square()+.2*(self.predict_raw(aa,bb,ages*0,base)-e.rating).square();self.opt.zero_grad();loss.backward();self.opt.step()
            self.u[e.user]=aa.detach();self.i[e.item]=bb.detach()
        x=self.head.features(e.user,e.item,pred,base,np.zeros(5));mode=int(self.head.predict(x).argmax()+1);self.head.observe(e.user,e.item,e.rating,x)
        self.ut[e.user]=self.it[e.item]=e.time;self.total+=e.rating;self.count+=1
        self.un[e.user]=self.un.get(e.user,0)+1;self.inum[e.item]=self.inum.get(e.item,0)+1;self.us[e.user]=self.us.get(e.user,0)+e.rating;self.isum[e.item]=self.isum.get(e.item,0)+e.rating
        return pred,mode

def run(ds,seed,lr,warm,stop,online):
    m=CacheAdapter(ds,seed,lr);rows=[]
    for j,e in enumerate(ds.events[:stop]):
        st=time.process_time();p,mode=m.observe(e,train=j<warm or online);ms=1000*(time.process_time()-st)
        if j>=warm:rows.append(dict(event=j,prediction=p,rating=e.rating,mode=mode,step_cpu_ms=ms))
    return pd.DataFrame(rows)

def main():
    torch.set_num_threads(1);p=argparse.ArgumentParser(description=__doc__);p.add_argument('--test',type=int,default=600);p.add_argument('--seeds',nargs='+',type=int,default=[7,13,23]);a=p.parse_args();out=OUT/'additional';out.mkdir(parents=True,exist_ok=True)
    results=[];trials=[]
    for name in NAMES:
        prior=load_csv(ROOT/'data'/f'{name}_temporal.csv');meta=json.loads((ROOT/'data'/f'{name}_temporal.json').read_text());warm=meta['warmup'];split=next(j for j,e in enumerate(prior.events) if e.time>=meta['split_day']+30)
        ds=load_csv(ROOT/'data'/f'{name}_extended.csv')
        for online in (False,True):
            method='DynamicCacheOnline' if online else 'DynamicCacheFrozen'
            grid=[]
            for lr in (.001,.003,.01):
                r=metrics(run(prior,7,lr,warm,split,online));grid.append((r['rmse'],lr));trials.append(dict(dataset=name,method=method,lr=lr,**r))
            lr=min(grid)[1]
            for seed in a.seeds:
                f=run(ds,seed,lr,1000,1000+a.test,online);f.to_csv(out/f'{name}_{method}_{seed}.csv',index=False);results.append(dict(dataset=name,method=method,seed=seed,lr=lr,**metrics(f)))
        # Two previously tuned independent dynamic baselines on exactly the same slice.
        val=pd.read_csv(ROOT/'results'/'extended'/name/'advanced_validation.csv')
        for method in MODELS:
            pp=json.loads(val[val.method==method].sort_values(['rmse','trial']).iloc[0].params)
            for seed in a.seeds:
                f=advanced_run(ds,method,pp,seed,1000,1000+a.test);f.to_csv(out/f'{name}_{method}_{seed}.csv',index=False);results.append(dict(dataset=name,method=method,seed=seed,**metrics(f)))
        pd.DataFrame(results).to_csv(out/'summary.csv',index=False);pd.DataFrame(trials).to_csv(out/'validation.csv',index=False);print(name,'additional done',flush=True)
if __name__=='__main__':main()
