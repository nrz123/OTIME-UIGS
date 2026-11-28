"""Additional dense, strictly later 1500-event streams; fixed pilot settings, seed 7."""
from q2_study import ROOT,NAMES,PARAMS,metrics,baseline,GRID
from prepare_temporal import SOURCES
from prepare_data import read_source
from otime import OTIME,Config,load_csv
from dataclasses import asdict,replace
from pathlib import Path
import argparse,json
import pandas as pd
import torch

def run(name,raw):
    torch.set_num_threads(1);meta=json.loads((ROOT/'data'/f'{name}_temporal.json').read_text());filename,kind=SOURCES[name]
    p=ROOT/'data'/f'{name}_future.csv'
    if raw is not None:
        src=read_source(Path(raw)/filename,kind)
        after=(meta['start_day']+120)*86400
        data=src[src.timestamp>=after].iloc[:1500].copy()
        if len(data)!=1500:raise ValueError(f'{name}: fewer than 1500 later events')
        data.to_csv(p,index=False)
        p.with_suffix('.json').write_text(json.dumps(dict(source=filename,source_sha256=meta['source_sha256'],after_day=meta['start_day']+120,count=len(data),start_timestamp=float(data.timestamp.iloc[0]),end_timestamp=float(data.timestamp.iloc[-1]),warmup=900,test=600),indent=2))
    ds=load_csv(p);old=load_csv(ROOT/'data'/f'{name}_temporal.csv');warm=meta['warmup'];split=next(j for j,e in enumerate(old.events) if e.time>=meta['split_day']+30)
    floor,tau,coef=PARAMS[name];cfg=Config(seed=7,warmup=900,max_updates=len(ds.events),metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef)
    out=ROOT/'results'/'future'/name;out.mkdir(parents=True,exist_ok=True);rows=[]
    for method in ('coupled','matched_log'):
        c=cfg if method=='coupled' else replace(cfg,temporal_mode='legacy_log',temporal_coef=.02)
        m=OTIME(ds,c,policy='off');m.warmup();f=pd.DataFrame([m.step(e,audit=True)|dict(event=j) for j,e in enumerate(ds.events[900:],900)])
        assert m.index.validate(m.memory);f.to_csv(out/f'{method}.csv',index=False);(out/f'{method}_config.json').write_text(json.dumps(asdict(c),indent=2));r=metrics(f)|dict(exact_checks=len(f),max_weight_error=float(f.weight_error.max()));rows.append(dict(dataset=name,method=method,seed=7,**r));pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);print(name,method,r['rmse'],flush=True)
    for kind,grid in GRID.items():
        # Tune only on the prior 30-day validation period, never the later stream.
        param=min(enumerate(grid),key=lambda x:(metrics(baseline(old,kind,x[1],7,warm,split,split))['rmse'],x[0]))[1]
        f=baseline(ds,kind,param,7,900,900);f.to_csv(out/f'{kind}.csv',index=False);rows.append(dict(dataset=name,method=kind,seed=7,params=json.dumps(param),**metrics(f)))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);print(name,'future done',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,help='regenerate slice from original archives (optional)');p.add_argument('--name',choices=NAMES);a=p.parse_args()
    for name in ([a.name] if a.name else NAMES):run(name,a.raw)
