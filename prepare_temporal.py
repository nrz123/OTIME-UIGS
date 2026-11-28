"""Calendar-stratified real-event slices; deterministic selection independent of rating."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from prepare_data import read_source

SOURCES = {'ML100K': ('ml-100k(1).zip', 'ml100k'),
           'ML1M': ('ml-1m.zip', 'ml1m'),
           'AmazonBeauty': ('All_Beauty.jsonl.gz', 'amazon2023')}
ROOT = Path(__file__).resolve().parent


def prepare(raw, name):
    filename, kind = SOURCES[name]
    path = Path(raw) / filename
    frame = read_source(path, kind)
    start = int(frame.iloc[40000].timestamp // 86400)
    day = (frame.timestamp // 86400).astype(int)
    window = frame[(day >= start) & (day < start + 120)].copy()
    rng = np.random.default_rng(20261126)
    chosen = []
    for _, group in window.groupby((window.timestamp // 86400).astype(int), sort=True):
        chosen.extend(rng.choice(group.index.to_numpy(), min(12, len(group)), replace=False))
    selected = frame.loc[chosen].sort_values(['timestamp', 'user_id', 'item_id'], kind='stable')
    warmup = int((selected.timestamp < (start + 60)*86400).sum())
    out = ROOT/'data'/f'{name}_temporal.csv'
    selected.to_csv(out, index=False)
    meta = dict(source=filename, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                start_day=start, calendar_days=120, split_day=start+60, max_per_day=12,
                selection_seed=20261126, available=len(window), count=len(selected), warmup=warmup,
                tested=len(selected)-warmup, span_days=(selected.timestamp.max()-selected.timestamp.min())/86400,
                test_span_days=(selected.timestamp.iloc[-1]-selected.timestamp.iloc[warmup])/86400,
                user_count=int(selected.user_id.nunique()), item_count=int(selected.item_id.nunique()))
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(name, meta, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', required=True)
    p.add_argument('--name', choices=SOURCES)
    a = p.parse_args()
    for name in ([a.name] if a.name else SOURCES):
        prepare(a.raw, name)
