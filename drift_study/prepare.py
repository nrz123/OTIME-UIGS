"""Calendar-stratified real streams; retain original timestamps."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_data import read_source
ROOT=Path(__file__).resolve().parent
SOURCES={'ML100K':('ml-100k(2).zip','ml100k',0,214),'ML1M':('ml-1m(1).zip','ml1m',437867,360),'AmazonBeauty':('All_Beauty.jsonl(1).gz','amazon2023',61249,360)}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);a=p.parse_args()
 for name,(file,kind,offset,days) in SOURCES.items():
    path=a.raw/file; f=read_source(path,kind).reset_index(drop=True);start=f.timestamp.iloc[offset];end=start+days*86400
    f=f[(f.timestamp>=start)&(f.timestamp<end)];rng=np.random.default_rng(20261126);ids=[]
    for _,g in f.groupby(((f.timestamp-start)//86400).astype(int),sort=True):ids.extend(sorted(rng.choice(g.index,min(8,len(g)),replace=False)))
    s=f.loc[ids];warm=int((s.timestamp<start+45*86400).sum());s.to_csv(ROOT/f'{name}.csv',index=False)
    meta=dict(dataset=name,source=file,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),start=float(start),end=float(end),full_events=len(f),events=len(s),warmup=warm,test=len(s)-warm,span_days=float((s.timestamp.iloc[-1]-s.timestamp.iloc[warm])/86400),calendar_sample_cap=8,sample_seed=20261126)
    (ROOT/f'{name}.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
