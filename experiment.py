"""Run current UIGS-based OTIME on supplied chronological slices; no historical models required."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from otime import OTIME, Config, load_csv
from study_utils import ROOT, NAMES as DATASETS, precompile_index
from geometry import audit_geometry


def evaluate(path, output, name, seed=7, warmup=900, policy='guard', maintenance='selective', max_updates=500, metric_weight=0.4, space_dim=24, geometry_audit=True, geometry_time_mode="weighted",
             geometry_time_scale=1.0, temporal_coef=0.02, metric_tau_days=12.0, metric_min_weight=0.0, temporal_mode="coupled", warmup_mode="chronological", warmup_sample_size=2000, warmup_batch_size=32, warmup_steps=64):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = load_csv(path)
    cfg = Config(seed=seed, warmup=warmup, warmup_mode=warmup_mode, warmup_sample_size=warmup_sample_size, warmup_batch_size=warmup_batch_size, warmup_steps=warmup_steps, max_updates=max_updates, metric_weight=metric_weight, space_dim=space_dim,
                 geometry_time_mode=geometry_time_mode, geometry_time_scale=geometry_time_scale,
                 temporal_coef=temporal_coef, metric_tau_days=metric_tau_days, metric_min_weight=metric_min_weight, temporal_mode=temporal_mode)
    torch.set_num_threads(1)
    # Warm Numba independently of the measured online sequence.
    precompile_index(cfg)
    model = OTIME(data, cfg, policy=policy, maintenance=maintenance)
    model.warmup()
    geometry_rows = []
    def diagnostic(m, e, sr):
        geometry_rows.append(audit_geometry(m, e, sr))
    rows = pd.DataFrame([model.step(e, audit=True, diagnostic=diagnostic if geometry_audit and j % 20 == 0 else None)
                         for j, e in enumerate(data.events[warmup:])])
    if geometry_rows:
        pd.DataFrame(geometry_rows).to_csv(output/'geometry.csv', index=False)
    assert model.index.validate(model.memory)
    history = list(model.memory.records.values())
    drift, upper = [], []
    with torch.no_grad():
        for k in range(0, len(history), 512):
            batch = history[k:k+512]
            vectors = model.model(torch.tensor([r.user for r in batch]), torch.tensor([r.item for r in batch])).numpy()
            drift.extend(np.linalg.norm(vectors - np.stack([r.vector for r in batch]), axis=1))
            upper.extend(model.drift_bound(r.rid) for r in batch)
    drift, upper = np.asarray(drift), np.asarray(upper)
    assert np.all(drift <= upper + 2e-6)
    error = rows.prediction - rows.rating
    result = dict(dataset=name, policy=policy, maintenance=maintenance, seed=seed, n=len(rows), metric_weight=metric_weight, space_dim=space_dim, geometry_queries=len(geometry_rows),
                  accuracy=float((rows['mode'] == rows.rating).mean()), rmse=float(np.sqrt((error**2).mean())),
                  mae=float(abs(error).mean()), step_ms=float(rows.step_cpu_ms.mean()),
                  post_per_update_ms=float(rows.post_ms.sum()/max(1, rows.updated.sum())),
                  updates=int(rows.updated.sum()), refreshed=model.refreshed_vectors,
                  scan_fraction=float(rows.scanned.sum()/max(1, rows.active.sum())), exact_checks=len(rows),
                  max_weight_error=float(rows.weight_error.max()), rebuilds=model.reclusters,
                  pagl_decisions=int((rows.pagl_decision >= 0).sum()), pagl_enabled=int(rows.pagl.sum()),
                  pagl_effective=int(rows.pagl_effective.sum()), pagl_gradient=int(rows.pagl_gradient.sum()),
                  pagl_probe_ms=float(rows.pagl_forward_probe_ms.sum()), compactions=model.index.compactions,
                  drift_n=len(drift), drift_mean=float(drift.mean()) if len(drift) else 0.,
                  drift_upper=float(upper.mean()) if len(upper) else 0.,
                  drift_violation=float(np.maximum(drift-upper, 0).max()) if len(drift) else 0.)
    rows.to_csv(output/'predictions.csv', index=False)
    (output/'metrics.json').write_text(json.dumps(result | {'config': asdict(cfg), 'warmup_info': model.warmup_info}, indent=2))
    print(name, policy, maintenance, result['rmse'], result['step_ms'], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--name', default='custom')
    p.add_argument('--out', type=Path, default=ROOT/'results')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--warmup', type=int, default=900, help='chronological training-prefix length')
    p.add_argument('--warmup-mode', choices=['chronological','random_batch'], default='chronological')
    p.add_argument('--warmup-sample-size', type=int, default=2000)
    p.add_argument('--warmup-batch-size', type=int, default=32)
    p.add_argument('--warmup-steps', type=int, default=64)
    p.add_argument('--max-updates', type=int, default=500)
    p.add_argument('--metric-weight', type=float, default=.4)
    p.add_argument('--space-dim', type=int, default=24, help='UIGS coordinate dimension')
    p.add_argument('--policy', choices=['guard', 'off', 'on'], default='guard')
    p.add_argument('--maintenance', choices=['selective', 'full'], default='selective')
    p.add_argument('--geometry-time-mode', choices=['weighted', 'uniform', 'explicit'], default='weighted')
    p.add_argument('--geometry-time-scale', type=float, default=1.0)
    p.add_argument('--temporal-coef', type=float, default=.02)
    p.add_argument('--metric-tau-days', type=float, default=12.)
    p.add_argument('--metric-min-weight', type=float, default=0.)
    p.add_argument('--temporal-mode', choices=['coupled','legacy_log'], default='coupled')
    a = p.parse_args()
    evaluate(a.data, a.out, a.name, a.seed, a.warmup, a.policy, a.maintenance,
             a.max_updates, a.metric_weight, a.space_dim, geometry_time_mode=a.geometry_time_mode,
             geometry_time_scale=a.geometry_time_scale, temporal_coef=a.temporal_coef, metric_tau_days=a.metric_tau_days, metric_min_weight=a.metric_min_weight, temporal_mode=a.temporal_mode, warmup_mode=a.warmup_mode, warmup_sample_size=a.warmup_sample_size, warmup_batch_size=a.warmup_batch_size, warmup_steps=a.warmup_steps)

if __name__ == '__main__':
    main()
