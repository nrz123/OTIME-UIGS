import sys, hashlib, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent; ROOT=OUT.parent; sys.path.insert(0,str(ROOT))
from prepare_data import read_source
parser=argparse.ArgumentParser(); parser.add_argument('--raw',type=Path,required=True); args=parser.parse_args(); sources={'ML100K':('ml-100k(2).zip','ml100k'),'ML1M':('ml-1m(1).zip','ml1m'),'AmazonBeauty':('All_Beauty.jsonl(1).gz','amazon2023')}
for name,(file,kind) in sources.items():
    p=args.raw/file; h=hashlib.sha256(p.read_bytes()).hexdigest(); frame=read_source(p,kind).reset_index(drop=True); t=frame.timestamp.to_numpy(); old=json.loads((ROOT/'scale_data'/f'{name}.json').read_text()); intervals=[(float(t[0]),float(t[old['offset']+old['count']-1]))]
    for f in (ROOT/'data').glob(f'{name}_*.csv'):
        a=pd.read_csv(f).timestamp; intervals.append((float(a.min()),float(a.max())))
    forbidden=np.zeros(len(frame),dtype=bool)
    for lo,hi in intervals: forbidden|=(t>=lo)&(t<=hi)
    idx=np.flatnonzero(~forbidden); runs=np.split(idx,np.where(np.diff(idx)>1)[0]+1); valid=[r for r in runs if len(r)>=2800]
    if not valid: raise ValueError(name+' no new interval')
    chosen=valid[-1]; start=int(chosen[0]); stop=start+2800
    frame.iloc[start:stop].to_csv(OUT/f'{name}_new.csv',index=False)
    end=np.arange(len(t)-10)+1; left=np.searchsorted(t,t[end]-90*86400,side='left'); k=np.argmax(end-left); right=int(end[k]); begin=max(int(left[k]),right-100000); frame.iloc[begin:right+10].to_csv(OUT/f'{name}_scale.csv',index=False)
    info=dict(source=file,sha256=h,hash_matches=h==old['source_sha256'],rows=len(frame),users=int(frame.user_id.nunique()),items=int(frame.item_id.nunique()),first=str(pd.to_datetime(t[0],unit='s',utc=True)),last=str(pd.to_datetime(t[-1],unit='s',utc=True)),old_intervals=intervals,available_new_run=len(chosen),new_offset=start,new_count=2800,new_start=float(t[start]),new_end=float(t[stop-1]),new_no_overlap=bool(not forbidden[start:stop].any()),scale_offset=begin,scale_count=right-begin,scale_days=float((t[right]-t[begin])/86400),scale_max_90day_events=int(right-left[k]))
    (OUT/f'{name}.json').write_text(json.dumps(info,indent=2));print(name,info,flush=True)
