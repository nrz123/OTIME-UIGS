"""Check ideal (noiseless, unobserved) profile-distance change in the generator."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
ROOT=Path(__file__).resolve().parent

def main():
    rows=[]
    for seed in (7,13,23):
        rng=np.random.default_rng(55000+seed);ug=rng.permutation(np.arange(32)%4);ig=rng.permutation(np.arange(48)%4)
        old=np.array([2.,0.,-2.,0.])[(ug[:,None]-ig)%4]
        norm=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
        for method in ('GlobalFlip','LocalDrift'):
            affected=np.ones(32,dtype=bool) if method=='GlobalFlip' else np.zeros(32,dtype=bool)
            if method=='LocalDrift':
                for group in range(4):affected[np.flatnonzero(ug==group)[:4]]=True
            new=np.array([2.,0.,-2.,0.])[(ug[:,None]+2*affected[:,None]-ig)%4]
            rows.append(dict(seed=seed,scenario=method,user_distance_change_rms=np.sqrt(np.mean((pdist(norm(old))-pdist(norm(new)))**2)),item_distance_change_rms=np.sqrt(np.mean((pdist(norm(old.T))-pdist(norm(new.T)))**2)),rating_change_rms=np.sqrt(np.mean((old-new)**2))))
    pd.DataFrame(rows).to_csv(ROOT/'oracle_drift.csv',index=False)
if __name__=='__main__':main()
