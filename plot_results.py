"""Replot numeric manuscript figures from archived or recomputed aggregate CSVs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ['UIGS', 'Frozen-UIGS', 'Sliding-PCA', 'Incremental-PCA']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables', type=Path, default=ROOT/'paper_results/cross_study')
    p.add_argument('--out', type=Path, default=ROOT/'local_test/figures')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.tables/'geometry_phases.csv').query("dataset == 'ML1MTail'")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for method in METHODS:
        s = d[d.method == method].sort_values('phase')
        ax.plot(s.phase, s.query_stress, marker='o', label=method)
    ax.set(xlabel='Calendar phase (90-day intervals)', ylabel='Reliable-query Stress', xticks=[1,2,3]); ax.legend(); fig.tight_layout()
    fig.savefig(a.out/'geometry_phases.pdf'); fig.savefig(a.out/'geometry_phases.png', dpi=600); plt.close(fig)
    d = pd.read_csv(a.tables/'geometry_paired.csv').query("mode == 'cache' and block_queries == 5 and dataset in ['ML100KTail', 'ML1MTail']").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7,4)); y = list(range(len(d)))
    ax.errorbar(d.delta_stress, y, xerr=[d.delta_stress-d.adjusted_lo, d.adjusted_hi-d.delta_stress], fmt='o', capsize=3)
    ax.axvline(0, linestyle='--'); ax.set_yticks(y, [f'{r.dataset}: {r.baseline}' for r in d.itertuples()]); ax.invert_yaxis(); ax.set_xlabel('OTIME − baseline Stress (adjusted interval)'); fig.tight_layout()
    fig.savefig(a.out/'geometry_intervals.pdf'); fig.savefig(a.out/'geometry_intervals.png', dpi=600); plt.close(fig)


if __name__ == '__main__':
    main()
