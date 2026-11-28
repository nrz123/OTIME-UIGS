"""Summarize only completed runs; paired seed + temporal block bootstrap.
CPU metrics descriptive; no selection using test ratings."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
SCENARIOS=('Stable','Abrupt','Gradual','Cyclic','LocalDrift')
METHODS=('UIGS','Frozen-UIGS','Fixed-PCA','Sliding-PCA','Incremental-PCA')

def stress(g,tag):
    den=g[tag+'_den'].sum();return np.sqrt(g[tag+'_sse'].sum()/den) if den>0 else np.nan

def main():
    records=[];phases=[];raw={};novel=[];recovery=[]
    for path in sorted(ROOT.rglob('*_info.json')):
        m=json.loads(path.read_text());tag=path.name.removesuffix('_info.json');f=pd.read_csv(path.with_name(tag+'_rating.csv'));g=pd.read_csv(path.with_name(tag+'_geometry.csv'))
        name=m['dataset'];s=next((x for x in SCENARIOS if name.startswith(x)),'RealKnown');seed=m['seed'];method=m['method'];interval=m['interval'];warm=m['warmup'];f['se']=(f.rating-f.prediction)**2;f['ae']=abs(f.rating-f.prediction);g['phase']=np.minimum(2,(g.day/(64 if s!='RealKnown' else 50)).astype(int));f['phase']=np.minimum(2,(f.day/(64 if s!='RealKnown' else 50)).astype(int));
        # Synthetic times are exact 1/6-day steps; use event rather than floating point boundaries.
        if s!='RealKnown':f['phase']=(f.event-warm)//384;g['phase']=(g.event-warm)//384
        base=dict(scenario=s,method=method,seed=seed,interval=interval);r={**base,'n':len(f),'rmse':np.sqrt(f.se.mean()),'mae':f.ae.mean(),'cpu_ms':f.step_cpu_ms.mean(),'p95_ms':f.step_cpu_ms.quantile(.95),'warm_cpu_ms':m['warm_cpu_ms'],'total_cpu_s':(m['warm_cpu_ms']+f.step_cpu_ms.sum())/1000,'history_stress':stress(g,'history_all'),'query_stress':stress(g,'query_reliable'),'query_pairs':g.query_reliable_num.sum(),'active_end':m['active_end'],'updates':m['encoder_updates'],'basis_updates':m['basis_updates']};records.append(r)
        raw[s,method,seed,interval]=f
        for phase,h in f.groupby('phase'):
            gg=g[g.phase==phase];phases.append({**base,'phase':int(phase)+1,'n':len(h),'rmse':np.sqrt(h.se.mean()),'mae':h.ae.mean(),'cpu_ms':h.step_cpu_ms.mean(),'history_stress':stress(gg,'history_all'),'query_stress':stress(gg,'query_reliable'),'query_pairs':gg.query_reliable_num.sum()})
            recovery.append({**base,'phase':int(phase)+1,'first96_rmse':np.sqrt(h.head(96).se.mean()),'last96_rmse':np.sqrt(h.tail(96).se.mean())})
        events=pd.read_csv(ROOT/f'{name}.csv');seen=set();flags=[]
        for u,i in zip(events.user_id,events.item_id):flags.append((u,i) not in seen);seen.add((u,i))
        f['novel']=flags[warm:];assert len(f)==len(flags)-warm
        for k,h in f.groupby('novel'):novel.append({**base,'first_ever_pair':bool(k),'n':len(h),'rmse':np.sqrt(h.se.mean()),'mae':h.ae.mean()})
    for name,rows in [('runs',records),('phases',phases),('novel',novel),('recovery',recovery)]:pd.DataFrame(rows).to_csv(ROOT/f'{name}.csv',index=False)
    df=pd.DataFrame(records);assert len(df)
    print(df.groupby(['scenario','method','interval'])[['rmse','cpu_ms','history_stress','query_stress']].mean().round(5).to_string())
    pd.DataFrame(records).groupby(['scenario','method','interval']).agg(seeds=('seed','nunique'),predictions=('n','sum'),rmse=('rmse','mean'),rmse_std=('rmse','std'),mae=('mae','mean'),cpu_ms=('cpu_ms','mean'),p95_ms=('p95_ms','mean'),total_cpu_s=('total_cpu_s','mean'),history_stress=('history_stress','mean'),query_stress=('query_stress','mean')).reset_index().to_csv(ROOT/'summary.csv',index=False)
    # Primary contrasts: post-change test events for three drift scenarios vs each matched baseline.
    # Circular blocks of 48 within each seed; resample independent seeds. Exploratory only (3 seeds).
    rng=np.random.default_rng(20261126);B=10000;out=[];excess=[]
    for s in SCENARIOS[1:]:
        for method in METHODS[1:]:
            seeds=[seed for seed in (7,13,23) if (s,'UIGS',seed,128) in raw and (s,method,seed,128) in raw]
            if not seeds:continue
            a=np.stack([raw[s,'UIGS',seed,128].se.to_numpy()[384:] for seed in seeds]);b=np.stack([raw[s,method,seed,128].se.to_numpy()[384:] for seed in seeds]);n=a.shape[1]
            if len(seeds)==3:
                boot=[]
                for _ in range(B//500):
                    chosen=rng.integers(len(seeds),size=(500,len(seeds)));starts=rng.integers(n,size=(500,len(seeds),int(np.ceil(n/48))));idx=(starts[...,None]+np.arange(48))%n;idx=idx.reshape(500,len(seeds),-1)[...,:n];aa=a[chosen[...,None],idx].mean((1,2));bb=b[chosen[...,None],idx].mean((1,2));boot.extend(np.sqrt(aa)-np.sqrt(bb))
                lo,hi=np.quantile(boot,[.025/16,1-.025/16])
            else:lo=hi=np.nan
            out.append(dict(scenario=s,baseline=method,seeds=len(seeds),delta_rmse=np.sqrt(a.mean())-np.sqrt(b.mean()),adjusted_lo=lo,adjusted_hi=hi))
        for method in METHODS:
            for seed in (7,13,23):
                if (s,method,seed,128) not in raw or ('Stable',method,seed,128) not in raw:continue
                a=raw[s,method,seed,128];b=raw['Stable',method,seed,128]
                for phase in (1,2):
                    x=a.se.to_numpy()[phase*384:(phase+1)*384];y=b.se.to_numpy()[phase*384:(phase+1)*384];excess.append(dict(scenario=s,method=method,seed=seed,phase=phase+1,excess_mse=float((x-y).mean())))
    pd.DataFrame(out).to_csv(ROOT/'paired.csv',index=False);pd.DataFrame(excess).to_csv(ROOT/'drift_excess.csv',index=False)
if __name__=='__main__':main()
