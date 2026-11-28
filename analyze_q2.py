"""Recompute metrics and paired, seed-averaged circular-block bootstrap intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
from q2_study import NAMES, SEEDS, METHODS, metrics
ROOT=Path(__file__).resolve().parent
REPS=20000
BASELINES=('Bias','UserKNN','ItemKNN','MF')

def bootstrap(a,b,block,alpha,family,seed=20261126):
    """a,b: event x seed squared errors (or indicators). Resample events, not seeds."""
    n=len(a);rng=np.random.default_rng(seed)
    A=a.mean(1);B=b.mean(1);values=[];acc=[]
    # Chunk memory, preserve deterministic draws across all contrasts.
    for start in range(0,REPS,500):
        k=min(500,REPS-start)
        ix=(rng.integers(0,n,(k,(n+block-1)//block,1))+np.arange(block))%n
        ix=ix.reshape(k,-1)[:,:n]
        values.extend(np.sqrt(A[ix].mean(1))-np.sqrt(B[ix].mean(1)))
    v=np.asarray(values);delta=float(np.sqrt(A.mean())-np.sqrt(B.mean()))
    lo,hi=np.quantile(v,[alpha/(2*family),1-alpha/(2*family)])
    upper=float(np.quantile(v,1-alpha/family))
    return delta,float(lo),float(hi),upper

def acc_boot(a,b,block,family):
    n=len(a);rng=np.random.default_rng(20261126);d=(b-a).mean(1);values=[]
    for start in range(0,REPS,500):
        k=min(500,REPS-start);ix=(rng.integers(0,n,(k,(n+block-1)//block,1))+np.arange(block))%n
        values.extend(d[ix.reshape(k,-1)[:,:n]].mean(1))
    return float(d.mean()),float(np.quantile(values,1-.05/family))

def analyze():
    rows=[];base=[];trials=[];paired=[];ni=[]
    for name in NAMES:
        d=ROOT/'results'/name
        m=pd.read_csv(d/'main.csv');b=pd.read_csv(d/'baselines.csv');v=pd.read_csv(d/'baseline_validation.csv')
        assert len(m)==len(SEEDS)*len(METHODS) and len(b)==len(SEEDS)*len(BASELINES)
        rows.append(m);base.append(b);trials.append(v)
        E={};A={};events=None;ratings=None
        for method in (*METHODS,*BASELINES):
            err=[];acc=[]
            for seed in SEEDS:
                f=pd.read_csv(d/(f'{method}_{seed}/predictions.csv' if method in METHODS else f'{method}_{seed}.csv'))
                t=f[f.phase=='test']; ref=(m if method in METHODS else b).query('method==@method and seed==@seed').iloc[0]
                for k,val in metrics(t).items():assert np.isclose(val,ref[k],atol=1e-10), (name,method,k)
                if events is None:events=t.event.to_numpy();ratings=t.rating.to_numpy()
                assert np.array_equal(events,t.event) and np.array_equal(ratings,t.rating)
                err.append((t.prediction.to_numpy()-ratings)**2);acc.append((t['mode'].to_numpy()==ratings).astype(float))
            E[method]=np.stack(err,1);A[method]=np.stack(acc,1)
        for block in (30,60,100):
            for ref in ('matched_log','uniform',*BASELINES):
                # Two families: 6 time ablations and 12 independent baseline comparisons.
                family=6 if ref in ('matched_log','uniform') else 12
                delta,lo,hi,upper=bootstrap(E['coupled'],E[ref],block,.05,family)
                paired.append(dict(dataset=name,reference=ref,block=block,n=len(events),delta_rmse=delta,lower=lo,upper=hi,family=family))
            delta,_,_,upper=bootstrap(E['coupled'],E['full'],block,.05,6)
            da,ua=acc_boot(A['coupled'],A['full'],block,6)
            ni.extend([dict(dataset=name,block=block,metric='rmse',delta=delta,upper=upper,margin=.02,noninferior=upper<.02),dict(dataset=name,block=block,metric='accuracy_loss',delta=da,upper=ua,margin=.01,noninferior=ua<.01)])
    main=pd.concat(rows,ignore_index=True);base=pd.concat(base,ignore_index=True);validation=pd.concat(trials,ignore_index=True)
    for f,n in ((main,'main_all'),(base,'baselines_all'),(validation,'baseline_validation_all'),(pd.DataFrame(paired),'paired'),(pd.DataFrame(ni),'noninferiority')):f.to_csv(ROOT/'results'/f'{n}.csv',index=False)
    cols=['rmse','mae','accuracy','step_ms','p95_ms','post_ms','scan_fraction','stress_old','updates']
    summary=main.groupby(['dataset','method']).agg(**{c:(c,'mean') for c in cols},rmse_sd=('rmse','std'),exact_checks=('exact_checks','sum'),max_weight_error=('max_weight_error','max'),old_targets=('old_target_n','sum'),old_hits=('old_hits','sum')).reset_index()
    summary['old_recall']=summary.old_hits/summary.old_targets
    summary.to_csv(ROOT/'results'/'main_summary.csv',index=False)
    base.groupby(['dataset','method']).agg(rmse=('rmse','mean'),rmse_sd=('rmse','std'),mae=('mae','mean'),accuracy=('accuracy','mean'),step_ms=('step_ms','mean'),p95_ms=('p95_ms','mean')).reset_index().to_csv(ROOT/'results'/'baseline_summary.csv',index=False)
    print('recomputed',len(main),len(base),'runs; exact',main.exact_checks.sum(),'max',main.max_weight_error.max())
if __name__=='__main__':analyze()
