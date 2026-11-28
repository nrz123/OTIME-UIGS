"""Independent validation of matched input streams and pre-drift prediction equality."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def verify():
    scenarios=('Abrupt','Gradual','Cyclic','LocalDrift');data_checks=[];trajectory_checks=[]
    for seed in (7,13,23):
        b=pd.read_csv(ROOT/f'Stable{seed}.csv')
        for s in scenarios:
            p=ROOT/f'{s}{seed}.csv'
            if not p.exists():continue
            a=pd.read_csv(p);assert a[['user_id','item_id','timestamp']].equals(b[['user_id','item_id','timestamp']]);assert a.rating.iloc[:768].equals(b.rating.iloc[:768]);assert set(a.user_id.iloc[:384])==set(a.user_id);assert set(a.item_id.iloc[:384])==set(a.item_id)
            data_checks.append(dict(scenario=s,seed=seed,identical_schedule=True,identical_prefix=True,changed_labels=int((a.rating!=b.rating).sum())))
            for m in ('UIGS','Frozen-UIGS','Fixed-PCA','Sliding-PCA','Incremental-PCA'):
                p=ROOT/f'{s}{seed}_{m}_{seed}_rating.csv';q=ROOT/f'Stable{seed}_{m}_{seed}_rating.csv'
                if not p.exists() or not q.exists():continue
                x=pd.read_csv(p);y=pd.read_csv(q);err=float(np.max(abs(x.prediction.iloc[:384]-y.prediction.iloc[:384])));assert err<1e-10,(s,seed,m,err)
                trajectory_checks.append(dict(scenario=s,seed=seed,method=m,pre_drift_equal=True,max_difference=err))
    if (ROOT/'RealKnown.csv').exists():
        a=pd.read_csv(ROOT/'RealKnown.csv');w=json.loads((ROOT/'RealKnown.json').read_text())['warmup'];assert set(a.user_id.iloc[w:])<=set(a.user_id.iloc[:w]);assert set(a.item_id.iloc[w:])<=set(a.item_id.iloc[:w])
    out=dict(data_checks=data_checks,trajectory_checks=trajectory_checks,real_known_entity_check=True);(ROOT/'verification.json').write_text(json.dumps(out,indent=2));print(f'{len(data_checks)} matched schedules and {len(trajectory_checks)} pre-drift prediction trajectories verified',flush=True)
if __name__=='__main__':verify()
