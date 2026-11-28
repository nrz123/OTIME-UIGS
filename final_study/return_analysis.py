"""Secondary analysis of previous controlled cyclic stream, not new training."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'controlled_study'
rows=[]
for s in (7,13,23):
    for m in ('UIGS','Frozen-UIGS','Fixed-PCA','Sliding-PCA','Incremental-PCA'):
        d=pd.read_csv(OLD/f'Cyclic{s}_{m}_{s}_rating.csv');stable=pd.read_csv(OLD/f'Stable{s}_{m}_{s}_rating.csv')
        assert len(d)==len(stable)==1152
        for k in range(8):
            # Recurrent old regime (return phase), compare with same events in stable counterfactual.
            a=768+k*48;b=a+48;f=d.iloc[a:b];g=stable.iloc[a:b];assert np.array_equal(f.rating,g.rating)
            err=(f.prediction-f.rating)**2;ref=(g.prediction-g.rating)**2
            rows.append(dict(seed=s,method=m,block=k+1,rmse=np.sqrt(err.mean()),stable_rmse=np.sqrt(ref.mean()),excess_mse=(err-ref).mean()))
pd.DataFrame(rows).to_csv(ROOT/'cyclic_return_secondary.csv',index=False)
a=pd.DataFrame(rows).groupby(['method','block'])[['rmse','stable_rmse','excess_mse']].mean().reset_index();a.to_csv(ROOT/'cyclic_return_secondary_summary.csv',index=False);print(a.to_string(index=False))
