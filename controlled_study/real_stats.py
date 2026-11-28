"""Exploratory paired calendar-block bootstrap on the single known-entity real stream."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def main():
    f=pd.read_csv(ROOT/'RealKnown_UIGS_7_rating.csv');a=(f.rating-f.prediction)**2;day=np.floor(f.day).astype(int).to_numpy();days=day.max()+1
    counts=np.bincount(day,minlength=days);base=np.bincount(day,weights=a,minlength=days);rng=np.random.default_rng(20261126);B=10000;block=15
    starts=rng.integers(days,size=(B,int(np.ceil(days/block))));idx=((starts[:,:,None]+np.arange(block))%days).reshape(B,-1)[:,:days];den=counts[idx].sum(1);ok=den>0
    x=np.sqrt(base[idx].sum(1)[ok]/den[ok]);rows=[]
    for kind in ('Frozen-UIGS','Fixed-PCA','Sliding-PCA','Incremental-PCA','SGD-MF','RLS-MF'):
        if kind in ('SGD-MF','RLS-MF'):
            b=pd.read_csv(ROOT/'independent_predictions.csv');b=b[(b.dataset=='RealKnown')&(b.method==kind)].reset_index(drop=True)
        else:b=pd.read_csv(ROOT/f'RealKnown_{kind}_7_rating.csv')
        assert np.array_equal(f.event,b.event) and np.array_equal(f.rating,b.rating)
        e=(b.rating-b.prediction)**2;s=np.bincount(day,weights=e,minlength=days);y=np.sqrt(s[idx].sum(1)[ok]/den[ok]);lo,hi=np.quantile(x-y,[.025/6,1-.025/6]);rows.append(dict(baseline=kind,n=len(f),delta_rmse=np.sqrt(a.mean())-np.sqrt(e.mean()),adjusted_lo=lo,adjusted_hi=hi,calendar_block_days=block,bootstrap_samples=B))
    pd.DataFrame(rows).to_csv(ROOT/'real_paired.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
