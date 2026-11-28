"""Rebuild archived input slices locally, without distributing rating records.
This packaging utility does not modify the model or the historical protocols.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_data import read_source

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'protocol'
MANIFEST = json.loads((PROTOCOL / 'data_manifest.json').read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def meta(stem):
    return json.loads((PROTOCOL / 'metadata' / (stem + '.json')).read_text(encoding='utf-8'))


def save(stem, frame):
    dest = ROOT / (stem + '.csv')
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = MANIFEST['inputs'][stem + '.csv']
    temp = dest.with_suffix('.csv.tmp')
    frame.to_csv(temp, index=False, lineterminator="\n")
    if len(frame) != expected['rows'] or sha256(temp) != expected['sha256']:
        temp.unlink(missing_ok=True)
        raise ValueError(f'{stem}: reconstructed CSV does not match archived bytes; check environment and source version')
    if dest.exists() and sha256(dest) != expected['sha256']:
        temp.unlink(missing_ok=True)
        raise FileExistsError(f'{dest} differs from the archived input; use a clean checkout')
    temp.replace(dest)
    m = PROTOCOL / 'metadata' / (stem + '.json')
    if m.exists():
        shutil.copyfile(m, dest.with_suffix('.json'))
    print(f'Verified {stem}: {len(frame)} rows', flush=True)


def restore(relative, src_root):
    src = src_root / relative
    dest = ROOT / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256(dest) != sha256(src):
        raise FileExistsError(f'{dest} differs from archive; use a clean checkout')
    shutil.copyfile(src, dest)


def prepare(name, raw):
    spec = MANIFEST['sources'][name]
    candidates = [raw / spec['filename'], raw / spec['archive_filename']]
    # Older launcher aliases are accepted as input without making extra copies.
    if name == 'ML100K':
        candidates.append(raw / 'ml-100k(1).zip')
    path = next((f for f in candidates if f.is_file() and sha256(f) == spec['sha256']), None)
    if path is None:
        raise ValueError(f'{name}: no matching source archive in {raw}. Expected SHA-256 {spec["sha256"]}')
    frame = read_source(path, spec['format'])
    assert len(frame) == spec['rows']
    # Match prepare_temporal.py: original row labels, deterministic day sampling.
    stem = f'data/{name}_temporal'; m = meta(stem)
    start = m['start_day']; day = (frame.timestamp // 86400).astype(int)
    window = frame[(day >= start) & (day < start + m['calendar_days'])]
    rng = np.random.default_rng(m['selection_seed']); chosen = []
    for _, group in window.groupby((window.timestamp // 86400).astype(int), sort=True):
        chosen.extend(rng.choice(group.index.to_numpy(), min(m['max_per_day'], len(group)), replace=False))
    save(stem, frame.loc[chosen].sort_values(['timestamp', 'user_id', 'item_id'], kind='stable'))
    stem = f'data/{name}_future'; m = meta(stem)
    save(stem, frame[frame.timestamp >= m['after_day'] * 86400].iloc[:m['count']])
    stem = f'data/{name}_extended'; m = meta(stem)
    save(stem, frame[frame.timestamp > m['prior_end']].iloc[:m['train_end'] + m['holdout']])
    stem = ('final_study/' if name == 'ML1M' else 'cross_study/') + name + 'Tail'; m = meta(stem)
    save(stem, frame.tail(m['warmup'] + m['test']))
    if name == 'ML1M':
        save('data/ML1M_calendar_tail', frame.tail(6000))
    frame = frame.reset_index(drop=True)
    stem = f'drift_study/{name}'; m = meta(stem)
    subset = frame[(frame.timestamp >= m['start']) & (frame.timestamp < m['end'])]
    rng = np.random.default_rng(m['sample_seed']); ids = []
    for _, group in subset.groupby(((subset.timestamp - m['start']) // 86400).astype(int), sort=True):
        ids.extend(sorted(rng.choice(group.index, min(m['calendar_sample_cap'], len(group)), replace=False)))
    save(stem, subset.loc[ids])
    # Reuse archived raw-study offsets (originally selected by prepare_new.py).
    m = meta(f'raw_study/{name}')
    begin = m['new_offset']; save(f'raw_study/{name}_new', frame.iloc[begin:begin + m['new_count']])
    begin = m['scale_offset']; save(f'raw_study/{name}_scale', frame.iloc[begin:begin + m['scale_count'] + 10])
    restore(Path(f'raw_study/{name}.json'), PROTOCOL / 'metadata')
    restore(Path(f'scale_data/{name}.json'), PROTOCOL / 'metadata')
    if name == 'ML100K':
        # Match controlled_study/run.py::prepare_real, including RNG call order.
        start = frame.timestamp.iloc[0]; day = ((frame.timestamp - start) // 86400).astype(int)
        rng = np.random.default_rng(20261126)
        def sample(subset, cap):
            return subset.loc[[j for _, group in subset.groupby(day.loc[subset.index], sort=True)
                               for j in sorted(rng.choice(group.index, min(cap, len(group)), replace=False))]]
        warm = sample(frame[day < 45], 24)
        future = frame[(day >= 45) & (day < 195)]
        test = sample(future[future.user_id.isin(warm.user_id) & future.item_id.isin(warm.item_id)], 12)
        known = pd.concat([warm, test]); save('controlled_study/RealKnown', known); save('final_study/RealKnown', known)
    for rel in [Path(f'results/{name}/baseline_validation.csv'), Path(f'results/extended/{name}/advanced_validation.csv')]:
        restore(rel, PROTOCOL / 'validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Directory containing authorized original archives')
    parser.add_argument('--name', choices=MANIFEST['sources'], help='Prepare one dataset; default: all three')
    args = parser.parse_args()
    for name in ([args.name] if args.name else MANIFEST['sources']):
        prepare(name, args.raw.resolve())


if __name__ == '__main__':
    main()
