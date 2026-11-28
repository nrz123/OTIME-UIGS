"""Read-only causal control: novel feature support and trivial unknown-pair rankings."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from otime import load_csv
from otime.memory import LocalMemory,ResidualProfiles
from otime.heads import Bias
from otime.association import time_penalty
from submission_study import config

def run(name):
    ds=load_csv(ROOT/f'{name}.csv');meta=json.loads((ROOT/f'{name}.json').read_text());warm=meta['warmup'];cfg=config(meta.get('base_dataset',name),7,warm,len(ds.events))
    mem=LocalMemory(cfg.window_days);p=ResidualProfiles();mem.on_remove=lambda r:p.change(r.user,r.item);bias=Bias(cfg.window_days,1.,5.,cfg.bias_shrink,time_tau_days=cfg.time_bias_tau_days)
    old_u=set();old_i=set();seen_u=set();seen_i=set();rows=[]
    for j,e in enumerate(ds.events):
        removed=mem.expire(e.time);bias.expire(e.time);bias.remove_expired_rids(removed)
        if j==warm:
            old_u=set(p.users);old_i=set(p.items)
        if j>=warm and (j-warm)%20==0 and len(mem)>=2:
            hist=sorted(mem.records.values(),key=lambda r:r.rid);rng=np.random.default_rng(91817+j);hist=[hist[k] for k in rng.choice(len(hist),min(96,len(hist)),replace=False)]
            res=np.array([bias.residuals[r.rid] for r in hist]);qres=e.rating-bias.baseline(e.user,e.item);age=np.array([r.time for r in hist]);tp=time_penalty(e.time,age,*cfg.penalty_args)
            ids=[];novel=total=0.
            for k,r in enumerate(hist):
                _,cu=p.chord(p.users,p.un,e.user,r.user);_,ci=p.chord(p.items,p.inorm,e.item,r.item)
                if (r.user,r.item)!=(e.user,e.item) and cu+ci==0:ids.append(k)
                for d,n,key,old in ((p.users,p.un,r.user,old_i),(p.items,p.inorm,r.item,old_u)):
                    norm=n.get(key,0.)
                    if norm>1e-16:
                        total+=.4;novel+=.4*sum(v*v for x,v in d[key].items() if x not in old)/norm
                total+=.2*(res[k]/4)**2
            row=dict(event=j,day=e.time-ds.events[warm].time,novel_energy=novel,total_energy=total,known_user=int(e.user in seen_u),known_item=int(e.item in seen_i),prefix_user=int(e.user in old_u),prefix_item=int(e.item in old_i),unknown_candidates=len(ids))
            if len(ids)>=5:
                ids=np.array(ids);delta=abs(res-qres)
                row.update(unknown_random_mae=delta[ids].mean(),residual_only_mae=delta[ids[np.argsort((np.sqrt(.2)*abs(res)/4+tp)[ids],kind='stable')[:5]]].mean(),time_only_mae=delta[ids[np.argsort(tp[ids],kind='stable')[:5]]].mean())
            rows.append(row)
        rid,rep=mem.upsert(e.user,e.item,e.rating,e.time,np.zeros(24));bias.observe(e.user,e.item,e.rating,e.time,rid,rep);p.change(e.user,e.item,bias.residuals[rid]);seen_u.add(e.user);seen_i.add(e.item)
    f=pd.DataFrame(rows);f.to_csv(ROOT/f'{name}_control.csv',index=False)
    # Check against stored model's independent diagnostic results (same causal reference).
    g=pd.read_csv(ROOT/f'{name}_UIGS_7_geometry.csv');assert f.event.equals(g.event);assert np.allclose(f.unknown_random_mae,g.unknown_random_mae,equal_nan=True)
    print(name,'reference agreement',len(f),flush=True)
    return f
if __name__=='__main__':
    out=[]
    for name in ('ML100K','ML1M','AmazonBeauty','ML1MContinuous'):
        if not (ROOT/f'{name}_UIGS_7_geometry.csv').exists():continue
        f=run(name)
        for k,g in f.groupby((f.day//90).astype(int)):
            out.append(dict(dataset=name,phase=k+1,n=len(g),novel_energy_fraction=g.novel_energy.sum()/g.total_energy.sum(),residual_only_mae=g.residual_only_mae.mean(),time_only_mae=g.time_only_mae.mean(),random_mae=g.unknown_random_mae.mean(),prefix_both=int(((g.prefix_user==1)&(g.prefix_item==1)).sum())))
    pd.DataFrame(out).to_csv(ROOT/'controls_summary.csv',index=False);print(pd.DataFrame(out).to_string(index=False))
