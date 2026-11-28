"""Recompute aligned event metrics, circular-block RMSE intervals, and dyadic relation diagnostics."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from q2_study import NAMES,metrics
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'/'extended'
METHODS=('Bias','UserKNN','ItemKNN','MF','RLSMF','DualGRU')

def block_sums(x,b):
    n=len(x);a=np.r_[0.,np.cumsum(np.r_[x,x[:b]])];return a[np.arange(n)+b]-a[np.arange(n)]

def bootstrap(a,b,length=100,reps=20000):
    n=len(a);blocks,rem=divmod(n,length);rng=np.random.default_rng(2718);idx=rng.integers(n,size=(reps,blocks+(rem>0)))
    def aggregate(x):
        sums=block_sums(x,length)[idx[:,:blocks]].sum(1)
        if rem:sums+=block_sums(x,rem)[idx[:,-1]]
        return np.sqrt(sums/n)
    diff=aggregate(a)-aggregate(b);q=.05/(2*len(NAMES)*len(METHODS));lo,hi=np.quantile(diff,[q,1-q]);return float(lo),float(hi)

def auc_prepare(v,y):
    _,bins=np.unique(v,return_inverse=True);size=int(bins.max())+1
    def get(w):
        p=np.bincount(bins,weights=w*y,minlength=size);n=np.bincount(bins,weights=w*(~y),minlength=size);den=p.sum()*n.sum()
        # Smaller distance => more likely positive; negative at larger distances is concordant.
        return float(p@(np.cumsum(n[::-1])[::-1]-.5*n)/den) if den else np.nan
    return get

def relation_interval(a,b,reps=1500):
    # Paired vertex-weight bootstrap on the zero-confidence graph. Each held-out event is a vertex.
    # Conditional on sampled dyads; shared entity and temporal dependencies may persist.
    sel=a[(a.confidence==0)&((a.residual_gap<=.5)|(a.residual_gap>=1.5))].copy()
    if not len(sel):return []
    b=b.set_index(['a','b']).loc[pd.MultiIndex.from_frame(sel[['a','b']])].reset_index()
    assert np.allclose(sel.residual_gap,b.residual_gap) and np.allclose(sel.confidence,b.confidence)
    y=(sel.residual_gap<=.5).to_numpy();nodes=np.unique(np.r_[sel.a,sel.b]);i=np.searchsorted(nodes,sel.a);j=np.searchsorted(nodes,sel.b)
    funcs={k:auc_prepare(v,y) for k,v in [('uigs',sel.uigs),('no_metric',b.uigs),('random',sel.random),('direct',sel.direct),('bias',sel.bias_diff),('aux',sel.aux_diff)]}
    w=np.ones(len(sel));point={k:f(w) for k,f in funcs.items()};rng=np.random.default_rng(7712);diff={k:[] for k in funcs if k!='uigs'}
    for _ in range(reps):
        count=rng.multinomial(len(nodes),np.full(len(nodes),1/len(nodes)));w=count[i]*count[j];u=funcs['uigs'](w)
        for k in diff:diff[k].append(u-funcs[k](w))
    rows=[]
    for k,v in diff.items():
        arr=np.array(v);arr=arr[np.isfinite(arr)];lo,hi=np.quantile(arr,[.025,.975]) if len(arr) else (np.nan,np.nan)
        rows.append(dict(reference=k,vertices=len(nodes),pairs=len(sel),uigs_auc=point['uigs'],reference_auc=point[k],delta=point['uigs']-point[k],lower=lo,upper=hi,valid=len(arr)))
    return rows

def run():
    summaries=[];paired=[];blocks=[];rels=[];relci=[];coverage=[]
    for name in NAMES:
        d=OUT/name;s=pd.read_csv(d/'summary.csv');f=pd.read_csv(d/'OTIME.csv');data=pd.read_csv(ROOT/'data'/f'{name}_extended.csv');meta=json.loads((ROOT/'data'/f'{name}_extended.json').read_text());assert len(f)==meta['train_end']-meta['warmup']
        assert np.array_equal(f.rating.to_numpy(),data.rating.iloc[meta['warmup']:meta['train_end']].to_numpy());assert data.timestamp.is_monotonic_increasing and data.timestamp.iloc[0]>meta['prior_end'];
        r=metrics(f);a=(f.prediction-f.rating).to_numpy()**2
        for method in ('OTIME',)+METHODS:
            g=pd.read_csv(d/f'{method}.csv');assert np.array_equal(f.event,g.event) and np.array_equal(f.rating,g.rating)
            got=metrics(g);saved=s[s.method==method].iloc[0];assert all(abs(got[k]-saved[k])<1e-9 for k in ('rmse','mae','accuracy','step_ms','p95_ms'))
            if method!='OTIME':
                b=(g.prediction-g.rating).to_numpy()**2
                for length in (50,100,200):
                    lo,hi=bootstrap(a,b,length);paired.append(dict(dataset=name,reference=method,block=length,delta=r['rmse']-got['rmse'],lower=lo,upper=hi))
            for i in range(0,len(g),1000):
                t=g.iloc[i:i+1000];blocks.append(dict(dataset=name,method=method,block=i//1000+1,**metrics(t)))
        summaries.extend(s.to_dict('records'))
        for mode,folder in [('uigs',d),('no_metric',d/'no_metric')]:
            rel=json.loads((folder/'relation.json').read_text());rels.append(dict(dataset=name,method=mode,**rel))
            scores=pd.read_csv(folder/'relation_scores_unlabeled.csv') if (folder/'relation_scores_unlabeled.csv').exists() else None
            if scores is not None:
                lab=pd.read_csv(folder/'relation_labeled.csv');pd.testing.assert_frame_equal(scores,lab[scores.columns]);assert (lab.a<lab.b).all()
        a_path=d/'relation_labeled.csv';b_path=d/'no_metric'/'relation_labeled.csv'
        if a_path.exists() and b_path.exists():
            a=pd.read_csv(a_path);b=pd.read_csv(b_path);assert np.array_equal(a[['a','b']].to_numpy(),b[['a','b']].to_numpy());assert np.allclose(a.residual_gap,b.residual_gap)
            relci.extend(dict(dataset=name,**r) for r in relation_interval(a,b))
    cal=OUT/'calendar';c=json.loads((cal/'summary.json').read_text());f=pd.read_csv(cal/'OTIME.csv');raw=pd.read_csv(ROOT/'data'/'ML1M_calendar_tail.csv');assert len(f)==5000 and raw.timestamp.is_monotonic_increasing
    c['unique_pairs']=int(raw[['user_id','item_id']].drop_duplicates().shape[0]);assert c['unique_pairs']==len(raw);c['actual_expirations']=int(len(raw)-c['active_end']);assert c['actual_expirations']==c['removed_or_replaced'];
    for i in range(0,len(f),1000):blocks.append(dict(dataset='ML1M-calendar',method='OTIME',block=i//1000+1,**metrics(f.iloc[i:i+1000])))
    (cal/'verified.json').write_text(json.dumps(c,indent=2))
    for name,rows in [('summary_all',summaries),('paired',paired),('blocks',blocks),('relation_summary',rels),('relation_intervals',relci)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    print('Recomputed all aligned predictions and verified calendar expirations.')
if __name__=='__main__':run()
