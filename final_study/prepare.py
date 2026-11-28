"""Deterministic unthinned tail slice; overlaps previous tail study."""
import argparse,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from prepare_data import read_source
p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--test',type=int,default=10000);a=p.parse_args()
f=read_source(a.raw,'ml1m');w=1000;f=f.tail(w+a.test);f.to_csv(ROOT/'ML1MTail.csv',index=False)
meta=dict(base_dataset='ML1M',warmup=w,test=a.test,source=a.raw.name,source_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),offset=1000209-len(f),start=int(f.timestamp.iloc[0]),end=int(f.timestamp.iloc[-1]),test_days=(f.timestamp.iloc[-1]-f.timestamp.iloc[w])/86400,protocol='Unthinned chronological tail; overlaps prior 6000-event tail, not blind test')
(ROOT/'ML1MTail.json').write_text(json.dumps(meta,indent=2));print(meta)
