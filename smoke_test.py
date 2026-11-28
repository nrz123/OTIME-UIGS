"""Data-free synthetic smoke test, or a locally reconstructed ML100K slice."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', action='store_true', help='Use the first 300 prepared ML100K temporal events')
    args = parser.parse_args()
    out = ROOT / 'local_test' / ('real' if args.real else 'synthetic')
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'input.csv'
    if args.real:
        frame = pd.read_csv(ROOT / 'data/ML100K_temporal.csv').head(300)
    else:
        rng = np.random.default_rng(7)
        user = rng.integers(0, 24, 300)
        item = rng.integers(0, 36, 300)
        rating = np.clip(np.rint(3 + (user % 4 == item % 4) * 1.5 + rng.normal(0, .8, 300)), 1, 5).astype(int)
        frame = pd.DataFrame(dict(user_id=user, item_id=item, rating=rating, timestamp=1700000000 + np.arange(300)*3600))
    assert len(frame) == 300
    frame.to_csv(source, index=False)
    subprocess.run([sys.executable, str(ROOT/'experiment.py'), '--data', str(source), '--name', 'ML100K_smoke' if args.real else 'synthetic_smoke', '--warmup', '200', '--seed', '7', '--metric-weight', '.4', '--metric-min-weight', '.2', '--metric-tau-days', '12', '--temporal-coef', '.01', '--policy', 'off', '--maintenance', 'selective', '--max-updates', '300', '--out', str(out)], cwd=ROOT, check=True)
    m = json.loads((out/'metrics.json').read_text())
    assert m['n'] == 100 and m['exact_checks'] == 100
    assert m['max_weight_error'] < 1e-9 and m['drift_violation'] < 2e-6
    print('Smoke test passed:', {k:m[k] for k in ('n','rmse','mae','exact_checks','max_weight_error','drift_violation')})


if __name__ == '__main__':
    main()
