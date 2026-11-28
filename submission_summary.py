"""Aggregate completed pilot runs, preserving seed and event dependence."""
import numpy as np
import pandas as pd
from pathlib import Path
from study_utils import ROOT,NAMES
OUT=ROOT/'results'/'submission'

def concat(pattern):
    parts=[]
    for p in sorted(OUT.glob(pattern)):
        f=pd.read_csv(p);f['dataset']=p.parts[-3];f['seed']=int(p.parts[-2]);parts.append(f)
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()

def rating_summary(f):
    f=f.copy();f['sq']=(f.prediction-f.rating)**2;f['abs']=abs(f.prediction-f.rating);f['correct']=f['mode']==f.rating
    g=f.groupby(['dataset','method','seed']).agg(n=('sq','size'),rmse=('sq',lambda x:np.sqrt(x.mean())),mae=('abs','mean'),accuracy=('correct','mean'),cpu_ms=('step_cpu_ms','mean')).reset_index()
    return g,g.groupby(['dataset','method']).agg(seeds=('seed','size'),n_per_seed=('n','first'),rmse=('rmse','mean'),rmse_sd=('rmse','std'),mae=('mae','mean'),accuracy=('accuracy','mean'),cpu_ms=('cpu_ms','mean')).reset_index()

def paired(f,block=60,draws=10000):
    """Resample chronological event blocks jointly for all seeds, then average per-seed RMSE differences."""
    f=f.copy();f['sq']=(f.prediction-f.rating)**2;rows=[];rng=np.random.default_rng(20261126)
    for name,g in f.groupby('dataset'):
        p=g.pivot(index='event',columns=['method','seed'],values='sq')
        if not {'OTIME','MF'}<=set(p.columns.get_level_values(0)):continue
        seeds=sorted(set(p.OTIME.columns)&set(p.MF.columns));a=p.OTIME[seeds].to_numpy();b=p.MF[seeds].to_numpy();n=len(a);assert np.isfinite(a).all() and np.isfinite(b).all()
        idx=(rng.integers(n,size=(draws,(n+block-1)//block,1))+np.arange(block))%n;idx=idx.reshape(draws,-1)[:,:n]
        # Process in batches to keep memory bounded.
        dif=np.concatenate([(np.sqrt(a[i].mean(1))-np.sqrt(b[i].mean(1))).mean(1) for i in np.array_split(idx,20)])
        low,high=np.quantile(dif,[.025/3,1-.025/3]);rows.append(dict(dataset=name,seeds=len(seeds),events=n,block=block,draws=draws,delta=float((np.sqrt(a.mean(0))-np.sqrt(b.mean(0))).mean()),bonferroni_lo=low,bonferroni_hi=high))
    return pd.DataFrame(rows)

def main():
    f=concat('*/*/ratings.csv')
    if len(f):
        add=[]
        for p in sorted((OUT/'additional').glob('*_*_*.csv')):
            name,method,seed=p.stem.split('_');add.append(pd.read_csv(p).assign(dataset=name,method=method,seed=int(seed)))
        if add:f=pd.concat([f,*add],ignore_index=True)
        seeds,summary=rating_summary(f);seeds.to_csv(OUT/'rating_by_seed.csv',index=False);summary.to_csv(OUT/'rating_summary.csv',index=False);paired(f[f.method.isin(['OTIME','MF'])]).to_csv(OUT/'paired_rmse.csv',index=False)
    f=concat('*/*/representation.csv')
    if len(f):
        f['sq']=(f.prediction-f.rating)**2
        f.groupby(['dataset','method']).agg(queries=('sq','size'),reliable_queries=('reliable_stress','count'),rmse=('sq',lambda x:np.sqrt(x.mean())),stress=('reliable_stress','mean'),top5=('reliable_top5_agreement','mean'),spearman=('reliable_spearman','mean'),distance_ms=('distance_ms','median'),representation_bytes=('storage_bytes','mean'),projection_fit_ms=('projection_fit_ms','mean')).reset_index().to_csv(OUT/'representation_summary.csv',index=False)
    f=concat('*/*/ranking.csv')
    if len(f):
        f['hr5']=f['rank']<=5;f['hr10']=f['rank']<=10;f['ndcg5']=f.hr5/np.log2(f['rank']+1);f['ndcg10']=f.hr10/np.log2(f['rank']+1);f['mrr']=1/f['rank']
        f.groupby(['dataset','method']).agg(seed_query_rows=('rank','size'),seeds=('seed','nunique'),hr5=('hr5','mean'),hr10=('hr10','mean'),ndcg5=('ndcg5','mean'),ndcg10=('ndcg10','mean'),mrr=('mrr','mean'),cpu_ms=('cpu_ms','mean')).reset_index().to_csv(OUT/'ranking_summary.csv',index=False)
    p=OUT/'scale.csv'
    if p.exists():
        f=pd.read_csv(p);f['active_total_ms']=f.active_ms+f.flat_write_ms;f['hstip_total_ms']=f.hstip_ms+f.hstip_write_ms;f['kd_total_ms']=f.kd_ms+f.kd_write_ms;f['sort_total_ms']=f.sort_ms+f.flat_write_ms;f['scan_fraction']=f.scanned/f.active
        f.groupby(['kind','active']).mean(numeric_only=True).reset_index().to_csv(OUT/'scale_summary.csv',index=False)
    later=[]
    for p in OUT.glob('later/*/*/*.csv'):
        later.append(pd.read_csv(p).assign(dataset=p.parts[-3],seed=int(p.parts[-2])))
    if later:rating_summary(pd.concat(later,ignore_index=True))[1].to_csv(OUT/'later_summary.csv',index=False)
if __name__=='__main__':main()
