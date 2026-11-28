"""Extract reproducible chronological 1–5 rating slices from the three raw datasets."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

COLUMNS = ['user_id', 'item_id', 'rating', 'timestamp']


def read_source(path, kind):
    path = Path(path)
    if kind == 'ml100k':
        with ZipFile(path) as z, z.open('ml-100k/u.data') as f:
            frame = pd.read_csv(f, sep='\t', header=None, names=COLUMNS)
    elif kind == 'ml1m':
        with ZipFile(path) as z, z.open('ml-1m/ratings.dat') as f:
            frame = pd.read_csv(f, sep='::', engine='python', header=None, names=COLUMNS)
    elif kind == 'amazon2023':
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf-8') as f:
            frame = pd.DataFrame.from_records(
                ({'user_id': r['user_id'], 'item_id': r['parent_asin'],
                  'rating': r['rating'], 'timestamp': int(r['timestamp']) / 1000}
                 for r in map(json.loads, f)), columns=COLUMNS)
    else:
        frame = pd.read_csv(path, dtype={'user_id': str, 'item_id': str})[COLUMNS]
    if frame.isna().any().any() or not frame.rating.isin([1, 2, 3, 4, 5]).all():
        raise ValueError('Missing data or noninteger 1–5 scores')
    if not np.isfinite(frame.timestamp).all() or not frame.timestamp.between(1e8, 5e9).all():
        raise ValueError('Expected Unix seconds after format conversion')
    frame = frame.sort_values(['timestamp', 'user_id', 'item_id'], kind='stable')
    return frame


def prepare(path, kind, output, offset=40000, count=1500):
    path, output = Path(path), Path(output)
    frame = read_source(path, kind)
    if offset < 0 or count <= 0 or offset + count > len(frame):
        raise ValueError('Slice outside dataset')
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.iloc[offset:offset+count].to_csv(output, index=False)
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    meta = dict(source=path.name, source_sha256=digest.hexdigest(), rows=len(frame),
                users=int(frame.user_id.nunique()), items=int(frame.item_id.nunique()),
                offset=offset, count=count)
    output.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--format', choices=['ml100k', 'ml1m', 'amazon2023', 'csv'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--offset', type=int, default=40000)
    parser.add_argument('--count', type=int, default=1500)
    args = parser.parse_args()
    print(prepare(args.data, args.format, args.out, args.offset, args.count))
