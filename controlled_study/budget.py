"""CPU budget sensitivity. Choose the refit interval using calibration CPU cost only.
The post-calibration RMSE is not used for the interval selection.
"""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def main():
    rows=[]
    for name in ('Abrupt7','RealKnown'):
        variants=[(ROOT/f'{name}_UIGS_7_rating.csv','UIGS',0)]
        for interval in (16,128,512):
            path=(ROOT if interval==128 else ROOT/f'interval{interval}')/f'{name}_Sliding-PCA_7_rating.csv';variants.append((path,'Sliding-PCA',interval))
        for path,method,interval in variants:
            if not path.exists():continue
            f=pd.read_csv(path);cal=(f.event-f.event.iloc[0]<384) if name=='Abrupt7' else (f.day<50);a=f[cal];b=f[~cal]
            rows.append(dict(dataset=name,method=method,interval=interval,cal_n=len(a),eval_n=len(b),cal_cpu_ms=a.step_cpu_ms.mean(),eval_cpu_ms=b.step_cpu_ms.mean(),eval_rmse=np.sqrt(np.mean((b.rating-b.prediction)**2)),full_cpu_ms=f.step_cpu_ms.mean(),full_rmse=np.sqrt(np.mean((f.rating-f.prediction)**2))))
    df=pd.DataFrame(rows);df['selected_under_calibration_budget']=False
    for name,g in df.groupby('dataset'):
        t=g[g.method=='UIGS'].cal_cpu_ms.iloc[0];h=g[(g.method=='Sliding-PCA')&(g.cal_cpu_ms<=t)]
        if len(h):df.loc[h.cal_cpu_ms.idxmax(),'selected_under_calibration_budget']=True
    df.to_csv(ROOT/'budget.csv',index=False);print(df.to_string(index=False))
if __name__=='__main__':main()
