"""Paired TGD study: only metric supervision or the external retrieval penalty changes."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
import torch
from otime import OTIME, Config, load_csv
from study_utils import ROOT, NAMES as DATASETS, precompile_index

MODES = {'TGD': ('weighted', .02), 'Uniform': ('uniform', .02),
         'Explicit': ('explicit', .02), 'TGD_no_penalty': ('weighted', 0.)}
SEEDS = (7, 13, 23)


def diagnose(model, event, query):
    """Retrospective target only; no modification to memory, model, RNG or index."""
    rows = [r for r in model.memory.records.values() if (r.user, r.item) != (event.user, event.item)]
    if not rows:
        return [], []
    target, conf = np.asarray([model._evidence(event, r) for r in rows]).T
    mask = conf > 0
    if not mask.any():
        return [], []
    rows = [r for r, keep in zip(rows, mask) if keep]
    target = target[mask]
    age = event.time - np.asarray([r.time for r in rows])
    q = model._encode_numpy(event).astype(float)
    with torch.no_grad():
        fresh = model.model(torch.tensor([r.user for r in rows]), torch.tensor([r.item for r in rows])).numpy()
    distances = {'cache': np.linalg.norm(np.stack([r.vector for r in rows]).astype(float)-q, axis=1),
                 'fresh': np.linalg.norm(fresh.astype(float)-q, axis=1)}
    ids = np.asarray([r.rid for r in rows])
    true = np.lexsort((ids, target))[:5]
    old_true = true[age[true] >= 15]
    near, far = (age < 7), (age >= 15) & (age <= 30)
    # Match target-distance bins within the same query, not across unrelated queries.
    bins = np.floor(target / .1).astype(int)
    records, comparisons = [], []
    for representation, d in distances.items():
        top = np.lexsort((ids,d))[:5]
        common = dict(query=query, representation=representation, n_reliable=len(rows),
                      n_old_target=len(old_true), old_hit=len(set(old_true)&set(top)),
                      top5_n=len(true), top5_hit=len(set(true)&set(top)))
        for label, a in [('0-7',near),('7-15',(age>=7)&(age<15)),('15-30',far),('30-90',age>30)]:
            if a.any():
                records.append(dict(query=query, representation=representation, age_bin=label,
                                    n=int(a.sum()), sum_sq=float(np.sum((d[a]-target[a])**2)),
                                    target_sq=float(np.sum(target[a]**2)), distance_sum=float(d[a].sum()),
                                    target_sum=float(target[a].sum())))
        contrasts = []
        for b in np.intersect1d(bins[near],bins[far]):
            a,c = near & (bins==b),far & (bins==b)
            error = d-target
            contrasts.append(float(error[c].mean()-error[a].mean()))
        comparisons.append(common | dict(matched_bins=len(contrasts), matched_gap=float(np.mean(contrasts)) if contrasts else np.nan))
    return records, comparisons


def run(task):
    name, mode, seed, *floor_spec = task
    floor = floor_spec[0] if floor_spec else 0.0
    torch.set_num_threads(1)
    meta = json.loads((ROOT/'data'/f'{name}_temporal.json').read_text())
    data = load_csv(ROOT/'data'/f'{name}_temporal.csv')
    supervision, coef = MODES[mode]
    cfg = Config(seed=seed, warmup=meta['warmup'], max_updates=len(data.events),
                 geometry_time_mode=supervision, temporal_coef=coef, metric_min_weight=floor, temporal_mode="legacy_log")
    label = f'floor_{floor:.2f}' if floor_spec else mode
    out = ROOT/'results'/('floor' if floor_spec else 'temporal')/name/label/str(seed)
    out.mkdir(parents=True, exist_ok=True)
    # Precompile the normal search and bounded counterfactual query.
    precompile_index(cfg)
    model = OTIME(data, cfg, policy='off')
    model.warmup()
    age_rows, cross_rows, prediction_rows = [], [], []
    for j,e in enumerate(data.events[cfg.warmup:]):
        def diagnostic(m, ev, sr):
            age, cross = diagnose(m, ev, j)
            age_rows.extend(age); cross_rows.extend(cross)
        prediction_rows.append(model.step(e,audit=True,diagnostic=diagnostic if j%10==0 else None) | dict(query=j,time=e.time))
    pred = pd.DataFrame(prediction_rows)
    assert model.index.validate(model.memory)
    assert pred.weight_error.max() < 1e-8
    pred.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(age_rows).to_csv(out/'age.csv',index=False)
    pd.DataFrame(cross_rows).to_csv(out/'cross.csv',index=False)
    result = dict(dataset=name, mode=label, seed=seed, n=len(pred),
                  rmse=float(np.sqrt(np.mean((pred.prediction-pred.rating)**2))),
                  mae=float(np.mean(abs(pred.prediction-pred.rating))),
                  accuracy=float(np.mean(pred['mode']==pred.rating)), step_ms=float(pred.step_cpu_ms.mean()),
                  post_ms=float(pred.post_ms.sum()/max(1,pred.updated.sum())), updates=int(pred.updated.sum()),
                  refreshed=model.refreshed_vectors, rebuilds=model.reclusters,
                  max_weight_error=float(pred.weight_error.max()), exact_checks=len(pred),
                  scan_fraction=float(pred.scanned.sum()/max(1,pred.active.sum())))
    (out/'metrics.json').write_text(json.dumps(result | {'config':asdict(cfg)},indent=2))
    print(name,label,seed,round(result['rmse'],5),flush=True)
    return result


def suite(jobs=1):
    tasks = [(name,mode,seed) for name in DATASETS for mode in MODES for seed in SEEDS]
    tasks = [t for t in tasks if not (ROOT/'results'/'temporal'/t[0]/t[1]/str(t[2])/'metrics.json').exists()]
    if jobs==1:
        for task in tasks: run(task)
    else:
        with ProcessPoolExecutor(jobs) as pool:
            list(pool.map(run,tasks))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--name',choices=DATASETS)
    p.add_argument('--mode',choices=MODES,default='TGD')
    p.add_argument('--seed',type=int,default=7)
    a=p.parse_args()
    if a.name: run((a.name,a.mode,a.seed))
    else: suite(a.jobs)
