"""Read-only UIGS geometry diagnostics; labels never enter retrieval or training state."""
import time
import numpy as np
from scipy.stats import rankdata
import torch
from otime.association import sparsemax_numpy, time_penalty


def compare_geometry(target, estimate, k=5):
    """Distance fidelity, and tie-aware recall of target nearest historical pairs."""
    a, b = np.asarray(target), np.asarray(estimate)
    k = min(k, len(a))
    if not k:
        return {}
    top = np.argsort(b, kind='stable')[:k]
    threshold = np.partition(a, k-1)[k-1]
    # More than k pairs can be equally relevant. Accept all at the kth distance.
    x, y = rankdata(a), rankdata(b)
    rho = float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else np.nan
    return {'stress': float(np.linalg.norm(a-b)/max(np.linalg.norm(a), 1e-12)),
            'distance_mae': float(np.mean(abs(a-b))), 'spearman': rho,
            'top5_agreement': float(np.mean(a[top] <= threshold + 1e-12)),
            'target_ties': int(np.sum(a <= threshold + 1e-12))}


def audit_geometry(model, event, support):
    """Compare causal direct-product vs cache and fresh Euclidean representations.

    Current rating is used ONLY for the retrospective target and squared error.
    Timing excludes the label-based target, scoring head and offline re-encoding.
    """
    cfg = model.cfg
    rows = list(model.memory.records.values())
    if not rows:
        return {}
    ids = [r.rid for r in rows]
    times = np.asarray([r.time for r in rows])
    # Same candidate set and recency penalty, same frozen scoring head.
    t = time.process_time()
    raw = np.asarray([model.relationship(event, r, 0.)[0] for r in rows])
    penalty = time_penalty(event.time, times, *cfg.penalty_args)
    raw_weights, _ = sparsemax_numpy(raw + penalty, cfg.sparse_tau)
    raw_ms = 1000 * (time.process_time()-t)
    t = time.process_time()
    q = model._encode_numpy(event).astype(float)
    cached = np.linalg.norm(np.stack([r.vector for r in rows]).astype(float)-q, axis=1)
    cached_weights, _ = sparsemax_numpy(cached + time_penalty(event.time, times, *cfg.penalty_args), cfg.sparse_tau)
    flat_ms = 1000 * (time.process_time()-t)
    t = time.process_time()
    sr = model.search(event)
    hstip_ms = 1000 * (time.process_time()-t)
    assert sr.ids == support.ids and np.allclose(sr.weights, support.weights, atol=1e-8)
    # Score direct-product weights without fitting or changing the head.
    _, groups, residual, _, gate, offset = model._snapshot(event, ids)
    def score(w):
        return float(np.clip(offset + gate @ (groups.T @ (w*residual)/(groups.T @ w + model.mass_prior)), 1, 5))
    # Retrospective three-source target, computed only after causal prediction.
    target_conf = np.array([model._evidence(event, r) for r in rows])
    target, confidence = target_conf.T
    with torch.no_grad():
        fresh_vectors = model.model(torch.tensor([r.user for r in rows]), torch.tensor([r.item for r in rows])).numpy()
    fresh = np.linalg.norm(fresh_vectors.astype(float)-q, axis=1)
    # Do not count the identical pair. Reliable relationships require observed overlap or identity.
    distinct = np.array([(r.user,r.item)!=(event.user,event.item) for r in rows])
    reliable = distinct & (confidence > 0)
    unknown = distinct & (confidence == 0)
    result = dict(n=len(rows), n_reliable=int(reliable.sum()), n_unobserved=int(unknown.sum()),
                  direct_ms=raw_ms, flat_uigs_ms=flat_ms, hstip_ms=hstip_ms,
                  direct_error_sq=(score(raw_weights)-event.rating)**2,
                  uigs_error_sq=(score(cached_weights)-event.rating)**2,
                  direct_uigs_weight_l1=float(np.abs(raw_weights-cached_weights).sum()))
    for label, mask in [('all',distinct), ('reliable',reliable), ('unobserved',unknown)]:
        for method, distances in [('cache',cached),('fresh',fresh),('direct',raw)]:
            for metric, value in compare_geometry(target[mask], distances[mask]).items():
                result[f'{label}_{method}_{metric}'] = value
    return result


def direct_distances(model, event, history):
    """Exact neutral-residual product distances with per-query entity reuse."""
    p = model.rprofiles
    users = {u:p.chord(p.users,p.un,event.user,u)[0] for u in {r.user for r in history}}
    items = {i:p.chord(p.items,p.inorm,event.item,i)[0] for i in {r.item for r in history}}
    return np.sqrt(np.fromiter((.4*users[r.user]+.4*items[r.item]+.2*(model.bias.residuals[r.rid]/4)**2
                                for r in history), dtype=float, count=len(history)))


def topk_suite(root, out):
    """Fixed post-warmup cache benchmark; no online feedback or training timed."""
    from pathlib import Path
    import pandas as pd
    from otime import OTIME, Config, load_csv
    from otime.data import Event
    torch.set_num_threads(1)
    rows = []
    for name in ('ML100K', 'ML1M', 'AmazonBeauty'):
        from q2_study import PARAMS
        import json
        meta = json.loads((Path(root)/'data'/f'{name}_temporal.json').read_text())
        floor,tau,coef=PARAMS[name]
        model = OTIME(load_csv(Path(root)/'data'/f'{name}_temporal.csv'), Config(warmup=meta['warmup'],metric_min_weight=floor,metric_tau_days=tau,temporal_coef=coef), policy='off')
        model.warmup()
        cfg = model.cfg
        # Precompile Top-K before measurements.
        model.nearest_history(0,0,5)
        for j,e in enumerate(model.data.events[cfg.warmup::20]):
            model._prepare(e)  # expire only; intentionally do not observe or train
            history = list(model.memory.records.values())
            ids = np.asarray([r.rid for r in history])
            start = time.process_time()
            q = model._encode_numpy(e).astype(float)
            x = np.asarray([r.vector for r in history],dtype=float).reshape(-1,cfg.space_dim)
            d = np.linalg.norm(x-q,axis=1)+time_penalty(e.time,np.asarray([r.time for r in history]),*cfg.penalty_args)
            order = np.lexsort((ids,d))[:5]
            flat_ms = (time.process_time()-start)*1000
            start = time.process_time()
            got,dist,scanned = model.nearest_history(e.user,e.item,5)
            idx_ms = (time.process_time()-start)*1000
            assert got == ids[order].tolist() and np.allclose(dist,d[order],atol=1e-10)
            start = time.process_time()
            raw = direct_distances(model,e,history)
            raw_d = raw+time_penalty(e.time,np.asarray([r.time for r in history]),*cfg.penalty_args)
            raw_order = np.lexsort((ids,raw_d))[:5]
            raw_ms = (time.process_time()-start)*1000
            assert np.allclose(raw,[model.relationship(e,r,0.)[0] for r in history],atol=1e-12)
            rows.append(dict(dataset=name,query=j,history=len(history),scanned=scanned,flat_ms=flat_ms,index_ms=idx_ms,
                             direct_topk_ms=raw_ms,exact=True,direct_uigs_topk_overlap=len(set(got)&set(ids[raw_order]))/max(1,len(got))))
        print('Top-K:',name,'done',flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out,index=False)
    return frame


if __name__ == '__main__':
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parent
    topk_suite(root,root/'results'/'topk.csv')
