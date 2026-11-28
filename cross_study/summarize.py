"""Verify matched feedback and diagnostic queries; conditional paired block CIs.
Archived ML1M uses original final_study files. Incomplete trials never enter the
full-run summary; progress.csv records them separately.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
DATASETS=('ML100KTail','ML1MTail','AmazonBeautyTail')
GEOMETRY=('UIGS','Frozen-UIGS','Sliding-PCA','Incremental-PCA')
METHODS=GEOMETRY+('MF','RLSMF','MEGG-NFM','RandomReplay-NFM','TDTL-Trust','TDTL-BiGRU')
SEED=7

def source(name,method):return ROOT.parent/'final_study' if name=='ML1MTail' and method in GEOMETRY+('MF','RLSMF') else ROOT

def interval(a,b,den,block,k,draws=10000):
    # Exactly equivalent to sampling contiguous circular indices, but sum each
    # block in advance; avoids materializing a 10000 x 10000 event index matrix.
    n=len(a);rng=np.random.default_rng(2107);out=[];m,rem=divmod(n,block)
    def sums(x,l):
        c=np.r_[0.,np.cumsum(np.r_[x,x])];j=np.arange(n);return c[j+l]-c[j]
    full=[sums(x,block) for x in (a,b,den)];tail=[sums(x,rem) for x in (a,b,den)] if rem else None
    for j in range(0,draws,100):
        idx=rng.integers(n,size=(min(100,draws-j),m+bool(rem)));z=[x[idx[:,:m]].sum(1) for x in full]
        if rem:z=[x+y[idx[:,-1]] for x,y in zip(z,tail)]
        d=z[2];valid=d>1e-12
        out.extend(np.sqrt(np.maximum(0,z[0][valid])/d[valid])-np.sqrt(np.maximum(0,z[1][valid])/d[valid]))
    lo,hi=np.quantile(out,[.025/k,1-.025/k]) if out else (np.nan,np.nan)
    return float(lo),float(hi),len(out)

def main():
    progress=[];rating=[];geometry=[];phases=[];paired=[];pairsgeo=[];subgroup=[]
    for name in DATASETS:
        droot=ROOT.parent/'final_study' if name=='ML1MTail' else ROOT;meta=json.loads((droot/f'{name}.json').read_text());warm=meta['warmup'];n=meta['test'];raw=pd.read_csv(droot/f'{name}.csv');truth=raw.rating.to_numpy()[warm:warm+n];t=(raw.timestamp.to_numpy()[warm:warm+n]-raw.timestamp.iloc[warm])/86400
        # True pre-feedback known flags, calculated independently of any model.
        us=set(raw.user_id.iloc[:warm]);it=set(raw.item_id.iloc[:warm]);cold=[]
        for u,i in zip(raw.user_id.iloc[warm:],raw.item_id.iloc[warm:]):
            cold.append('known-both' if u in us and i in it else 'cold-either');us.add(u);it.add(i)
        cold=np.asarray(cold);rt={};gt={}
        for m in METHODS:
            base=source(name,m)/f'{name}_{m}_{SEED}';q=Path(str(base)+'_rating.csv');qg=Path(str(base)+'_geometry.csv');info=Path(str(base)+'_info.json');f=pd.read_csv(q) if q.exists() else pd.DataFrame();size=len(f);full=bool(info.exists() and size==n);progress.append(dict(dataset=name,method=m,completed=size,expected=n,full=full,archived=source(name,m)!=ROOT))
            if not full:continue
            assert np.array_equal(f.event,np.arange(warm,warm+n)) and np.array_equal(f.rating,truth),(name,m)
            assert np.isfinite(f.prediction).all() and f.prediction.between(1,5).all();assert np.isfinite(f.step_cpu_ms).all() and (f.step_cpu_ms>=0).all();rt[m]=f;err=f.prediction.to_numpy()-truth
            rating.append(dict(dataset=name,method=m,n=n,days=t[-1],rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),cpu_ms=f.step_cpu_ms.mean(),p95_ms=f.step_cpu_ms.quantile(.95),cpu_total_s=f.step_cpu_ms.sum()/1000,source='archived' if source(name,m)!=ROOT else 'new'))
            for tag in ('known-both','cold-either'):
                ix=cold==tag
                if ix.any():subgroup.append(dict(dataset=name,method=m,group=tag,n=ix.sum(),rmse=np.sqrt(np.mean(err[ix]**2)),mae=np.mean(abs(err[ix]))))
            if qg.exists() and m in GEOMETRY:
                g=pd.read_csv(qg);assert len(g)==n//100 and np.array_equal(g.event,np.arange(warm,warm+n,100));gt[m]=g
                def stat(h):
                    den=h.query_reliable_den.sum();return dict(queries=len(h),nonzero_queries=int((h.query_reliable_den>0).sum()),pairs=int(h.query_reliable_num.sum()),den=den,query_stress=np.sqrt(h.query_reliable_sse.sum()/den) if den>0 else np.nan,fresh_stress=np.sqrt(h.query_reliable_fresh_sse.sum()/den) if den>0 else np.nan,history_stress=np.sqrt(h.history_all_sse.sum()/h.history_all_den.sum()))
                geometry.append(dict(dataset=name,method=m,**stat(g)))
                for phase,h in g.groupby((g.day//90).astype(int)):phases.append(dict(dataset=name,method=m,phase=phase+1,**stat(h)))
        if 'UIGS' in rt:
            a=(rt['UIGS'].prediction.to_numpy()-truth)**2
            for m,f in rt.items():
                if m=='UIGS':continue
                b=(f.prediction.to_numpy()-truth)**2
                for block in (100,500):
                    lo,hi,draws=interval(a,b,np.ones(n),block,27);paired.append(dict(dataset=name,baseline=m,n=n,block=block,delta_rmse=np.sqrt(a.mean())-np.sqrt(b.mean()),adjusted_lo=lo,adjusted_hi=hi,valid_draws=draws))
        if 'UIGS' in gt:
            g=gt['UIGS'];den=g.query_reliable_den.to_numpy();a=g.query_reliable_sse.to_numpy()
            for m,h in gt.items():
                if m=='UIGS':continue
                assert np.array_equal(h.event,g.event) and np.array_equal(h.query_reliable_num,g.query_reliable_num) and np.allclose(h.query_reliable_den,g.query_reliable_den,atol=1e-10,rtol=0),(name,m)
                if den.sum()==0:continue
                for mode in ('cache','fresh'):
                    x=a if mode=='cache' else g.query_reliable_fresh_sse.to_numpy();b=h.query_reliable_sse.to_numpy() if mode=='cache' else h.query_reliable_fresh_sse.to_numpy()
                    for block in (5,10):
                        lo,hi,draws=interval(x,b,den,block,18);pairsgeo.append(dict(dataset=name,baseline=m,mode=mode,queries=len(g),pairs=int(g.query_reliable_num.sum()),block_queries=block,delta_stress=np.sqrt(x.sum()/den.sum())-np.sqrt(b.sum()/den.sum()),adjusted_lo=lo,adjusted_hi=hi,valid_draws=draws))
    for file,table in [('progress',progress),('rating_summary',rating),('geometry_summary',geometry),('geometry_phases',phases),('rating_paired',paired),('geometry_paired',pairsgeo),('cold_subgroups',subgroup)]:pd.DataFrame(table).to_csv(ROOT/f'{file}.csv',index=False)
    print(pd.DataFrame(progress).to_string(index=False));print(pd.DataFrame(geometry).to_string(index=False));print(pd.DataFrame(rating).to_string(index=False))
if __name__=='__main__':main()
