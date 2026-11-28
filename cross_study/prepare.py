"""Unthinned tails: identical prequential protocol as final_study; no new tuning."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from prepare_data import read_source
p=argparse.ArgumentParser();p.add_argument('--ml100k',type=Path,required=True);p.add_argument('--amazon',type=Path,required=True);p.add_argument('--test',type=int,default=10000);a=p.parse_args()
for name,kind,path in [('ML100KTail','ml100k',a.ml100k),('AmazonBeautyTail','amazon2023',a.amazon)]:
    f=read_source(path,kind);w=1000;total=len(f);f=f.tail(w+a.test);f.to_csv(ROOT/f'{name}.csv',index=False)
    meta=dict(base_dataset=name.removesuffix('Tail'),warmup=w,test=a.test,source=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),offset=total-len(f),start=float(f.timestamp.iloc[0]),end=float(f.timestamp.iloc[-1]),test_days=float((f.timestamp.iloc[-1]-f.timestamp.iloc[w])/86400),users=int(f.user_id.nunique()),items=int(f.item_id.nunique()),protocol='Unthinned chronological tail; prior experimental overlap possible; replication, not blind test')
    (ROOT/f'{name}.json').write_text(json.dumps(meta,indent=2));print(name,meta,flush=True)
