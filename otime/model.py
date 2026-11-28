"""OTIME: Unified Interaction Geometric Space (UIGS), causal scoring and selective cache maintenance."""
from dataclasses import dataclass, asdict
from itertools import islice
import math
import time
import random
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from .association import sparsemax, sparsemax_numpy, time_penalty, temporal_multiplier
from .data import Event
from .encoder import UIGSEncoder
from .heads import Bias, OrdinalHead, leave_one_out_bias
from .index import LocalSTIP
from .memory import LocalMemory, ResidualProfiles

@dataclass(frozen=True)
class Config:
    seed: int = 7
    embedding_dim: int = 24
    space_dim: int = 24  # UIGS coordinate dimension
    warmup: int = 900  # train/test boundary
    warmup_mode: str = "chronological"
    warmup_sample_size: int = 2000
    warmup_batch_size: int = 32
    warmup_steps: int = 64
    window_days: float = 90.0
    metric_gap_days: float = 30.0
    metric_tau_days: float = 12.0
    metric_min_weight: float = 0.0  # lower bound of temporal multiplier, not confidence
    sparse_tau: float = 0.3
    temporal_coef: float = 0.02
    temporal_scale: float = 30.0  # log-age comparison only
    temporal_mode: str = "coupled"  # coupled or legacy_log
    learning_rate: float = 0.001
    metric_weight: float = 0.4
    geometry_global_fraction: float = 0.5
    geometry_fresh_fraction: float = 0.5
    anchor_weight: float = 0.02
    pagl_weight: float = 0.001
    auxiliary_weight: float = 0.1
    soft_weight: float = 0.1
    contribution_weight: float = 0.25
    update_error: float = 0.4
    max_updates: int = 500
    local_pairs: int = 24
    time_bias_tau_days: float = 30.0
    bias_shrink: float = 8.0
    refresh_per_update: int = 32
    refresh_limit: int = 16
    refresh_momentum: float = 0.25
    min_refresh_move: float = 0.002
    rebuild_interval: int = 200
    rebuild_scan_threshold: float = 0.4
    capacity_shrink_ratio: int = 4
    max_prune_regions: int = 3
    geometry_time_mode: str = "weighted"  # weighted, uniform, explicit
    geometry_time_scale: float = 1.0  # explicit target time-axis amplitude

    @property
    def penalty_args(self):
        if self.temporal_mode == "coupled":
            return self.temporal_coef, self.metric_tau_days, self.metric_min_weight
        return self.temporal_coef, self.temporal_scale, -1.0

    def __post_init__(self):
        if self.temporal_mode not in ("coupled", "legacy_log"):
            raise ValueError("invalid temporal_mode")
        if not all(map(math.isfinite, (self.metric_tau_days, self.temporal_coef, self.temporal_scale,
                                       self.metric_gap_days, self.window_days, self.time_bias_tau_days))):
            raise ValueError("nonfinite temporal parameter")
        if self.geometry_time_mode not in ('weighted', 'uniform', 'explicit') or not math.isfinite(self.geometry_time_scale) or self.geometry_time_scale < 0 or self.metric_gap_days <= 0:
            raise ValueError('invalid temporal geometry settings')
        if min(self.embedding_dim, self.space_dim, self.local_pairs, self.rebuild_interval, self.capacity_shrink_ratio, self.max_prune_regions) <= 0 or self.capacity_shrink_ratio < 2:
            raise ValueError('invalid integer budget')
        if not 0 <= self.metric_min_weight <= 1:
            raise ValueError('metric_min_weight must be in [0, 1]')
        if not (0 <= self.geometry_global_fraction <= 1 and 0 <= self.geometry_fresh_fraction <= 1 and self.metric_weight >= 0):
            raise ValueError('invalid geometry loss settings')
        if self.warmup_mode not in ("chronological", "random_batch") or min(self.warmup_sample_size, self.warmup_batch_size, self.warmup_steps) <= 0:
            raise ValueError("invalid warmup settings")
        if self.warmup < 0 or self.max_updates < 0 or self.refresh_per_update < 0 or (self.refresh_limit < 0):
            raise ValueError('negative budget')
        if min(self.window_days, self.metric_tau_days, self.sparse_tau, self.temporal_scale, self.learning_rate, self.bias_shrink, self.time_bias_tau_days) <= 0 or self.temporal_coef < 0:
            raise ValueError('invalid scale')
        if not 0 <= self.refresh_momentum <= 1 or not 0 <= self.rebuild_scan_threshold <= 1 or self.min_refresh_move < 0:
            raise ValueError('invalid refresh settings')

class OTIME:
    """Causal conditional training in UIGS with dynamic residuals and a cost guard."""

    def __init__(self, data, cfg, policy='guard', maintenance='selective'):
        if not isinstance(cfg, Config):
            raise TypeError('OTIME requires Config')
        if policy not in ('guard', 'off', 'on') or maintenance not in ('selective', 'full'):
            raise ValueError('invalid policy')
        if (data.rating_min, data.rating_max) != (1.0, 5.0):
            raise ValueError('Expected integer ratings in [1, 5]')
        self.data, self.cfg = (data, cfg)
        self.policy, self.maintenance = (policy, maintenance)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.model = UIGSEncoder(data.num_users, data.num_items, cfg.embedding_dim, cfg.space_dim, 1.0, 1.0, 5.0)
        self._init_history()
        self.rng = random.Random(cfg.seed + 19001)
        self.residual_tau, self.mass_prior = (30.0, 0.15)
        self.reg = np.diag([12.0] * 3 + [24.0, 24.0, 50.0, 16.0, 16.0, 24.0, 16.0, 24.0])
        self.prior = np.array([0.25] * 3 + [0.0] * 8)
        self.xx, self.xy = (np.zeros((11, 11)), np.zeros(11))
        self.theta = self.prior.copy()
        self.pending = self.pending_prob = None
        self.support, self.results = ([], [])
        self.seen_users, self.seen_items = (set(), set())
        self.updates = self.refreshed_vectors = self.reclusters = 0
        self.refresh_time_s = self.recluster_time_s = 0.0
        with torch.no_grad():
            for p in (self.model.user.weight, self.model.item.weight):
                p.div_(p.norm(dim=1, keepdim=True).clamp_min(1.0))
        self.entity_params = [self.model.user.weight, self.model.item.weight]
        self.sparse_opt = torch.optim.SparseAdam(self.entity_params, lr=cfg.learning_rate)
        self.optimizer = torch.optim.Adam(list(self.model.backbone.parameters()) + list(self.model.head.parameters()), lr=cfg.learning_rate)
        self.bound_clock = 0.0
        self.anchors = {}
        self.access = {}
        self.snapshot = None
        self.sr = None
        self.cost_stats = {0: [], 1: []}
        self.pag_used = 0
        self.pag_attempts = 0
        self.scan_ema = 0.0
        self.last_rebuild = 0
        self.pg_this = False
        self._warmed = False
        self.warmup_info = {}
        self._ran = False
        self.rows = []
        self.pag_effective = 0
        self.pag_gradient = 0
        self.pg_decision = -1
        self.pg_regions = 0
        self.pg_gradient = False
        self.pg_ms = 0.0
        self.pg_loss = 0.0

    def _tensor_ids(self, e: Event):
        return (torch.tensor([e.user], dtype=torch.long), torch.tensor([e.item], dtype=torch.long))

    def _encode_numpy(self, e: Event) -> np.ndarray:
        with torch.no_grad():
            return self.model(*self._tensor_ids(e))[0].cpu().numpy()

    def _continuous_score(self, e, sr):
        base, z = self.recent_features(e, sr)
        self.support = list(sr.ids)
        self.pending = (base, z)
        g = np.clip(self.theta, np.r_[np.zeros(3), -np.ones(8)], 1.0)
        return float(np.clip(base + g @ z, self.data.rating_min, self.data.rating_max))

    def _probability_score(self, e, sr):
        pred = self._continuous_score(e, sr)
        hist = np.zeros(5)
        for rid, w in zip(sr.ids, sr.weights):
            hist[int(self.memory.records[rid].rating) - 1] += w
        x = self.ordinal.features(e.user, e.item, pred, self.pending[0], hist)
        p = self.ordinal.predict(x)
        self.pending_prob = (x, p, pred)
        return pred

    def _on_remove(self, r):
        self.rprofiles.change(r.user, r.item)
        self.anchors.pop(r.rid, None)
        self.access.pop(r.rid, None)

    def _prepare(self, e):
        """Expire only due records and their dependent state."""
        removed = self.memory.expire(e.time)
        self.bias.expire(e.time)
        self.bias.remove_expired_rids(removed)
        if self.index.built:
            for rid in removed:
                self.index.remove(rid)
            if removed and self.index.needs_compaction(self.memory):
                self.index.build(self.memory)
                self.reclusters += 1
                self.last_rebuild = self.updates
        return (e.user not in self.seen_users, e.item not in self.seen_items)

    def _residual(self, rid):
        r = self.memory.records[rid]
        old = self.bias.residuals[rid]
        rho = -math.expm1(-max(0.0, self.bias.clock - r.time) / self.residual_tau)
        return old + rho * (r.rating - leave_one_out_bias(self.bias, r) - old)

    def recent_features(self, e, sr):
        base = self.bias.baseline(e.user, e.item)
        mass = np.zeros(3)
        total = np.zeros(3)
        for rid, w in zip(sr.ids, sr.weights):
            row = self.memory.records[rid]
            group = 0 if row.user == e.user else 1 if row.item == e.item else 2
            mass[group] += w
            total[group] += w * self._residual(rid)
        x = total / (mass + self.mass_prior)
        total, n, su, nu, si, ni = self.bias._bias_sums(e.user, e.item)
        mu = total / n if n > 1e-12 else 3.0
        bu = (su - nu * mu) / (nu + 8.0)
        bi = (si - ni * mu) / (ni + 8.0)
        ur = self.memory.recent(self.memory.by_user, e.user)
        ir = self.memory.recent(self.memory.by_item, e.item)
        local = sum((self.bias.residuals[r.rid] for r in ur)) / (len(ur) + 2.0)
        w = np.exp(-np.array([max(e.time - r.time, 0.0) for r in ir]) / 30.0)
        il = float(w @ np.array([self.bias.residuals[r.rid] for r in ir]) / (w.sum() + 2.0))
        drift = sum((r.rating - mu - bu for r in ur)) / (len(ur) + 2.0)
        du = (su - nu * mu) / (nu + 2.0) - bu
        di = (si - ni * mu) / (ni + 2.0) - bi
        return base, np.r_[x, bu, bi, 1.0, local, il, drift, du, di]

    def _score(self, e, sr):
        p = self._probability_score(e, sr)
        self.sr = sr
        self.snapshot = self._snapshot(e, sr.ids)
        return p

    def _snapshot(self, e, ids):
        """Freeze residuals, groups, time penalty and non-neighbor score before training."""
        base, x = self.pending
        g = np.clip(self.theta, np.r_[np.zeros(3), -np.ones(8)], 1.0)
        rows = [self.memory.records[r] for r in ids]
        vec = np.asarray([r.vector for r in rows], dtype=np.float32).reshape(-1, self.cfg.space_dim)
        groups = np.asarray([[r.user == e.user, r.user != e.user and r.item == e.item, r.user != e.user and r.item != e.item] for r in rows], dtype=float).reshape(-1, 3)
        residual = np.array([self._residual(r.rid) for r in rows])
        tp = time_penalty(e.time, np.array([r.time for r in rows]), *self.cfg.penalty_args)
        return (vec, groups, residual, tp, g[:3], float(base + g[3:] @ x[3:]))

    def differentiable(self, z, snap, soft=False):
        v, g, r, tp, gate, offset = snap
        if not len(v):
            return (z.sum() * 0 + offset).clamp(1, 5)
        d = torch.linalg.vector_norm(z.new_tensor(v) - z, dim=1) + z.new_tensor(tp)
        w = torch.softmax(-d / self.cfg.sparse_tau, dim=0) if soft else sparsemax(-d / self.cfg.sparse_tau)
        groups = z.new_tensor(g)
        values = z.new_tensor(r)
        return (offset + z.new_tensor(gate) @ (groups.T @ (w * values) / (groups.T @ w + self.mass_prior))).clamp(1, 5)

    def relationship(self, e, r, query_residual):
        """Three-source product-space distance at the current profile snapshot.

        The residual is explicit: true feedback only in supervision/diagnostics;
        zero is a causal neutral prior for direct-space retrieval.
        """
        p = self.rprofiles
        du, cu = p.chord(p.users, p.un, e.user, r.user)
        di, ci = p.chord(p.items, p.inorm, e.item, r.item)
        de = (query_residual - self.bias.residuals[r.rid]) / 4.0
        return math.sqrt(0.4 * du + 0.4 * di + 0.2 * de * de), min(1.0, cu + ci)

    def _evidence(self, e, r):
        return self.relationship(e, r, e.rating - self.pending[0])

    def geometry_supervision(self, distance, confidence, gap):
        """Default TGD: time weights supervision, never the geometric target."""
        cfg = self.cfg
        gap = abs(gap)
        if cfg.geometry_time_mode == "weighted":
            return distance, confidence * float(temporal_multiplier(gap, cfg.metric_tau_days, cfg.metric_min_weight))
        if cfg.geometry_time_mode == "explicit":
            time_axis = cfg.geometry_time_scale * gap / cfg.metric_gap_days
            return min(2.0, math.hypot(distance, time_axis)), confidence
        return distance, confidence

    def _prune_loss(self, e, z, traces):
        """Query-side surrogate on actual frozen ball/AABB bounds."""
        eligible = [t for t in traces if np.isfinite(t.beta_before) and t.lower_bound < t.beta_before and (t.min_distance > t.beta_before + 0.005)]
        eligible = sorted(eligible, key=lambda t: t.size, reverse=True)[:self.cfg.max_prune_regions]
        out = z.sum() * 0
        count = 0
        for t in eligible:
            n = self.index.nodes[t.region]
            center = z.new_tensor(n.center)
            lo = z.new_tensor(n.lo)
            hi = z.new_tensor(n.hi)
            ball = (torch.linalg.vector_norm(z - center) - n.radius).clamp_min(0)
            box = torch.linalg.vector_norm(torch.maximum(lo - z, z - hi).clamp_min(0))
            tb = float(time_penalty(e.time, n.latest, *self.cfg.penalty_args))
            bound = torch.maximum(ball, box) + tb
            out += t.size * F.softplus((t.beta_before + 0.005 - bound) / 0.05)
            count += t.size
        return (out / max(count, 1), len(eligible))

    def _pag_enabled(self):
        """Probe both actions and compare recent total CPU and pre-feedback risk."""
        self.pag_attempts += 1
        if self.policy == 'off':
            return False
        if self.policy == 'on':
            return True
        k = self.pag_attempts % 8
        if k == 1:
            return True
        if k == 2:
            return False
        a, b = (self.cost_stats[1], self.cost_stats[0])
        if len(a) < 8 or len(b) < 8:
            return False
        return np.mean([x[0] for x in a]) < 0.95 * np.mean([x[0] for x in b]) and np.mean([x[1] for x in a]) <= np.mean([x[1] for x in b]) + 0.01

    def _train_one(self, e, ids, traces, warmup=False, allow_pag=True):
        """Train once on frozen pre-feedback features; clip sparse and dense gradients jointly."""
        cfg = self.cfg
        self.pg_this = False
        example = self._warmup_example(e, ids)
        z = self.model(*self._tensor_ids(e))[0]
        loss = self._warmup_loss(z, example)
        if not warmup and len(self.support) >= 2 and (len(self.support) <= 64):
            pool = self.index.boundary_pool(z.detach().numpy().astype(float), e.time, self.memory, self.sr.beta, cfg)
            if pool is not None and set(self.support) <= set(pool):
                v, g, r, tp, gate, offset = self._snapshot(e, pool)
                d0 = np.linalg.norm(v.astype(float) - z.detach().numpy().astype(float), axis=1) + tp

                def pred(w):
                    return float(np.clip(offset + gate @ (g.T @ (w * r) / (g.T @ w + self.mass_prior)), 1, 5))
                full = (e.rating - pred(sparsemax_numpy(d0, cfg.sparse_tau)[0])) ** 2
                gains = []
                pos = [pool.index(j) for j in self.support[:24]]
                for j in pos:
                    mask = np.arange(len(pool)) != j
                    w = np.zeros(len(pool))
                    w[mask] = sparsemax_numpy(d0[mask], cfg.sparse_tau)[0]
                    gains.append((e.rating - pred(w)) ** 2 - full)
                gap = np.asarray(gains)[:, None] - np.asarray(gains)[None, :]
                a, b = np.where(gap > 0.005)
                if len(a):
                    d = torch.linalg.vector_norm(z.new_tensor(v[pos]) - z, dim=1) + z.new_tensor(tp[pos])
                    w = z.new_tensor(np.minimum(gap[a, b], 1.0))
                    loss += cfg.contribution_weight * (w * F.relu(d[a] - d[b])).sum() / (w.sum() + 1e-08)
        if not warmup and allow_pag and traces:
            self.pg_decision = int(self._pag_enabled())
            if self.pg_decision:
                tpg = time.process_time()
                pg, k = self._prune_loss(e, z, traces)
                self.pg_this = True
                self.pag_used += 1
                self.pg_regions = k
                self.pg_loss = float(pg.detach())
                if k:
                    self.pag_effective += 1
                    gradient = torch.autograd.grad(cfg.pagl_weight * pg, z, retain_graph=True)[0]
                    self.pg_gradient = bool(torch.count_nonzero(gradient).item())
                    self.pag_gradient += int(self.pg_gradient)
                    loss += cfg.pagl_weight * pg
                self.pg_ms = (time.process_time() - tpg) * 1000
        return self._optimize(loss)

    def _optimize(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        self.sparse_opt.zero_grad(set_to_none=True)
        loss.backward()
        params = [*self.entity_params, *self.model.backbone.parameters(), *self.model.head.parameters()]
        sq = 0.0
        old = []
        for p in params:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                p.grad = p.grad.coalesce()
                ix = p.grad.indices()[0]
                old.append((p, ix, p.detach()[ix].clone()))
                sq += float(p.grad.values().square().sum())
            else:
                sq += float(p.grad.square().sum())
        if not math.isfinite(sq):
            raise FloatingPointError('nonfinite gradient')
        scale = min(1.0, 5.0 / max(math.sqrt(sq), 1e-12))
        for p in params:
            if p.grad is not None:
                if p.grad.is_sparse:
                    p.grad._values().mul_(scale)
                else:
                    p.grad.mul_(scale)
        oldnet = [p.detach().clone() for p in self.model.backbone.parameters()]
        self.sparse_opt.step()
        self.optimizer.step()
        with torch.no_grad():
            shifts = []
            for p, ix, before in old:
                cur = p[ix]
                cur = cur / cur.norm(dim=1, keepdim=True).clamp_min(1.0)
                p[ix] = cur
                shifts.append(float((cur - before).norm(dim=1).max()) if len(ix) else 0.0)
            W1, b1, W2, b2 = oldnet
            A1, c1, A2, c2 = list(self.model.backbone.parameters())
            hidden = float(W1.norm()) * math.sqrt(2) + float(b1.norm())
            dx = math.sqrt(sum((a * a for a in shifts)))
            raw = float(A2.norm()) * (float(A1.norm()) * dx + float((A1 - W1).norm()) * math.sqrt(2) + float((c1 - b1).norm())) + float((A2 - W2).norm()) * hidden + float((c2 - b2).norm())
            self.bound_clock += min(2.0, 10.0 * raw + 1e-05)
        return True

    def drift_bound(self, rid):
        """Bound cache staleness using cumulative encoder parameter changes."""
        stamp, b = self.anchors[rid]
        return min(2.0, b + max(0.0, self.bound_clock - stamp))

    def _refresh_history(self, ids, limit, refresh_all=False):
        """Batch encode the candidate pool and refresh the highest-value records."""
        t = time.process_time()
        if refresh_all:
            chosen = list(self.memory.records)
        else:
            chosen = list(dict.fromkeys(ids[:limit // 2] + list(islice(reversed(self.memory.records), limit // 4))))[:limit]
            chosen += self.memory.sample(limit - len(chosen), self.rng, chosen)
        rows = [self.memory.records[j] for j in chosen if j in self.memory.records]
        if not rows:
            return 0
        with torch.no_grad():
            new = torch.cat([self.model(torch.tensor([r.user for r in rows[k:k + 512]]), torch.tensor([r.item for r in rows[k:k + 512]])) for k in range(0, len(rows), 512)]).numpy()
        old = np.stack([r.vector for r in rows])
        drift = np.linalg.norm(new - old, axis=1)
        if refresh_all:
            keep = np.arange(len(rows))
            moves = new
        else:
            moves = old + self.cfg.refresh_momentum * (new - old)
            value = []
            for k, r in enumerate(rows):
                node = self.index.nodes[self.index.assignment[r.rid]]
                edge = min(1.0, float(np.linalg.norm(r.vector - node.center)) / max(node.radius, 1e-08))
                access = self.access.get(r.rid, 0.0)
                value.append(drift[k] * (1 + math.log1p(access)) * (1 + 0.5 * edge))
            keep = np.argsort(-np.asarray(value), kind='stable')[:self.cfg.refresh_limit]
            keep = keep[self.cfg.refresh_momentum * drift[keep] >= self.cfg.min_refresh_move]
        change = {rows[k].rid: moves[k] for k in keep}
        for k in keep:
            self.anchors[rows[k].rid] = (self.bound_clock, float(np.linalg.norm(moves[k] - new[k])) + 1e-06)
        if refresh_all:
            for rid, v in change.items():
                self.memory.records[rid].vector = v.copy()
            self.index.build(self.memory)
            self.reclusters += 1
        else:
            self.index.refresh_batch(change, self.memory)
        self.refreshed_vectors += len(keep)
        self.refresh_time_s += time.process_time() - t
        return len(keep)

    def _post_embedding_update(self, ids):
        self._refresh_history(ids, self.cfg.refresh_per_update, self.maintenance == 'full')
        if self.maintenance != 'full' and self.updates - self.last_rebuild >= self.cfg.rebuild_interval and (self.scan_ema > self.cfg.rebuild_scan_threshold):
            t = time.process_time()
            self.index.build(self.memory)
            self.recluster_time_s += time.process_time() - t
            self.reclusters += 1
            self.last_rebuild = self.updates

    def _observe(self, e, prediction_at_arrival=None):
        """Fit both heads from pre-feedback features, then write the current interaction."""
        x, p, pred = self.pending_prob
        self.ordinal.observe(e.user, e.item, e.rating, x)
        self.pending_prob = None
        base, x = self.pending
        self.xx = 0.999 * self.xx + np.outer(x, x)
        self.xy = 0.999 * self.xy + x * (e.rating - base)
        A = self.xx + self.reg
        b = self.xy + self.reg @ self.prior

        def f(g):
            return (0.5 * g @ A @ g - b @ g, A @ g - b)
        res = minimize(f, self.theta, jac=True, method='L-BFGS-B', bounds=[(0.0, 1.0)] * 3 + [(-1.0, 1.0)] * 8, options={'maxiter': 30, 'ftol': 1e-12, 'gtol': 1e-07})
        self.theta = res.x
        self.pending = None
        v = self._encode_numpy(e)
        rid, replaced = self.memory.upsert(e.user, e.item, e.rating, e.time, v)
        if self.index.built:
            if replaced is not None:
                self.index.remove(replaced)
            self.index.insert(rid, self.memory)
        self.bias.observe(e.user, e.item, e.rating, e.time, rid, replaced, prediction_at_arrival)
        self.rprofiles.change(e.user, e.item, self.bias.residuals[rid])
        self.anchors[rid] = (self.bound_clock, 1e-06)
        self.seen_users.add(e.user)
        self.seen_items.add(e.item)

    def search(self, e, full=False):
        q = self._encode_numpy(e)
        cfg = self.cfg
        coef, scale, floor = cfg.penalty_args
        return self.index.search(q, e.time, self.memory, tau=cfg.sparse_tau,
                                 temporal_coef=coef, temporal_scale=scale,
                                 temporal_floor=floor, brute_force=full)

    def _warmup_example(self, e, ids):
        """Freeze the common training example for both online and batch learning."""
        cfg = self.cfg
        valid = lambda r: (r.user, r.item) != (e.user, e.item) and abs(e.time - r.time) <= cfg.metric_gap_days
        ids = [j for j in ids if j in self.memory.records]
        local_budget = cfg.local_pairs - round(cfg.local_pairs * cfg.geometry_global_fraction)
        supervised = [j for j in ids if valid(self.memory.records[j])][:local_budget]
        supervised += self.memory.sample(cfg.local_pairs - len(supervised), self.rng, supervised, valid)
        extra = self.memory.sample(12, self.rng, self.support, lambda r: (r.user, r.item) != (e.user, e.item))
        soft_ids = list(dict.fromkeys(self.support + extra))
        soft_snap = self._snapshot(e, soft_ids)
        rows = [self.memory.records[j] for j in supervised]
        pairs = [self.geometry_supervision(*self._evidence(e, r), e.time - r.time) for r in rows]
        return (e, self.snapshot, soft_snap, np.asarray([r.vector for r in rows], dtype=np.float32).reshape(-1, cfg.space_dim),
                [r.user for r in rows], [r.item for r in rows], pairs)

    def _warmup_loss(self, z, example):
        """Five shared loss terms; online learning adds Gain and optional PAGL."""
        e, snap, soft, vectors, users, items, pairs = example
        cfg = self.cfg
        y = z.new_tensor(e.rating)
        actual = self.differentiable(z, snap)
        aux = (self.model.cold_rating(z) - y).square()
        loss = (actual - y).square() + cfg.auxiliary_weight * aux
        if len(soft[0]):
            loss += cfg.soft_weight * (self.differentiable(z, soft, True) - y).square()
        if pairs:
            stored = z.new_tensor(vectors)
            target = z.new_tensor([a for a, _ in pairs])
            weights = z.new_tensor([b for _, b in pairs])
            rebuilt = self.model(torch.tensor(users), torch.tensor(items))
            cached_error = (torch.linalg.vector_norm(stored - z, dim=1) - target).square()
            fresh_error = (torch.linalg.vector_norm(rebuilt - z, dim=1) - target).square()
            mix = cfg.geometry_fresh_fraction
            loss += cfg.metric_weight * (weights * ((1 - mix) * cached_error + mix * fresh_error)).mean()
            loss += cfg.anchor_weight * (rebuilt - stored).square().sum(-1).mean()
        return loss

    def _init_history(self):
        """Create empty causal history and its associated statistics and index."""
        cfg = self.cfg
        self.bias = Bias(cfg.window_days, 1.0, 5.0, cfg.bias_shrink, time_tau_days=cfg.time_bias_tau_days)
        self.ordinal = OrdinalHead()
        self.memory = LocalMemory(cfg.window_days)
        self.rprofiles = ResidualProfiles()
        self.memory.on_remove = self._on_remove
        self.index = LocalSTIP(cfg.space_dim, 32, cfg.capacity_shrink_ratio)

    def _reset_warmup_state(self):
        self._init_history()
        self.xx, self.xy = np.zeros((11, 11)), np.zeros(11)
        self.theta = self.prior.copy()
        self.pending = self.pending_prob = self.snapshot = self.sr = None
        self.support = []
        self.seen_users.clear()
        self.seen_items.clear()
        self.anchors.clear()
        self.access.clear()
        self.reclusters = self.last_rebuild = 0

    def _random_batch_warmup(self):
        cfg = self.cfg
        rng = random.Random(cfg.seed + 29001)
        n = min(cfg.warmup, len(self.data.events))
        positions = sorted(rng.sample(range(n), min(n, cfg.warmup_sample_size)))
        selected = [self.data.events[j] for j in positions]
        examples = []
        self.index.build(self.memory)
        for e in selected:
            self._prepare(e)
            sr = self.search(e)
            self._score(e, sr)
            ids = [sr.ids[k] for k in np.argsort(sr.distances)]
            examples.append(self._warmup_example(e, ids))
            self._observe(e)
        batch = min(len(examples), cfg.warmup_batch_size)
        for _ in range(cfg.warmup_steps if batch else 0):
            group = rng.sample(examples, batch)
            z = self.model(torch.tensor([x[0].user for x in group]), torch.tensor([x[0].item for x in group]))
            self._optimize(torch.stack([self._warmup_loss(v, x) for v, x in zip(z, group)]).mean())
        del examples
        self._reset_warmup_state()
        self.index.build(self.memory)
        for e in selected:
            self._prepare(e)
            self._score(e, self.search(e))
            self._observe(e)
        if n:
            self._prepare(self.data.events[n - 1])
        self.warmup_info = dict(mode=cfg.warmup_mode, prefix=n, selected=len(selected),
                                optimizer_steps=cfg.warmup_steps if batch else 0, batch_size=batch)

    def warmup(self):
        if self._warmed:
            raise RuntimeError('warmup already completed')
        start = time.process_time()
        if self.cfg.warmup_mode == 'random_batch':
            self._random_batch_warmup()
        else:
            self.index.build(self.memory)
            for e in self.data.events[:self.cfg.warmup]:
                self._prepare(e)
                sr = self.search(e)
                self._score(e, sr)
                ids = [sr.ids[k] for k in np.argsort(sr.distances)]
                self._train_one(e, ids, [], True, False)
                self._observe(e)
            n = min(self.cfg.warmup, len(self.data.events))
            self.warmup_info = dict(mode='chronological', prefix=n, selected=n, optimizer_steps=n, batch_size=1)
        self.index.build(self.memory)
        assert self.index.validate(self.memory)
        self.warmup_info['cpu_ms'] = 1000 * (time.process_time() - start)
        self._warmed = True

    def step(self, e, audit=False, diagnostic=None):
        """Predict, reveal feedback, conditionally train and maintain, then observe."""
        t = time.process_time()
        new_u, new_i = self._prepare(e)
        sr = self.search(e)
        audit_s = 0.0
        err = 0.0
        if audit:
            a = time.process_time()
            q = self._encode_numpy(e).astype(float)
            rows = list(self.memory.records.values())
            d = np.linalg.norm(np.asarray([r.vector for r in rows], dtype=float).reshape(-1, self.cfg.space_dim) - q, axis=1) + time_penalty(e.time, np.array([r.time for r in rows]), *self.cfg.penalty_args)
            w, _ = sparsemax_numpy(d, self.cfg.sparse_tau)
            ref = {r.rid: w[k] for k, r in enumerate(rows) if w[k] > 1e-12}
            got = dict(zip(sr.ids, sr.weights))
            assert ref.keys() == got.keys()
            err = max((abs(v - got[k]) for k, v in ref.items()), default=0.0)
            assert err < 1e-08
            audit_s = time.process_time() - a
        pred = self._score(e, sr)
        if diagnostic is not None:
            start = time.process_time()
            diagnostic(self, e, sr)  # read-only, offline label-based evaluation
            audit_s += time.process_time() - start
        mode = int(self.pending_prob[1].argmax() + 1)
        error = abs(pred - e.rating)
        self.pg_this = False
        self.pg_decision = -1
        self.pg_regions = 0
        self.pg_gradient = False
        self.pg_ms = 0.0
        self.pg_loss = 0.0
        for j, w in zip(sr.ids, sr.weights):
            self.access[j] = self.access.get(j, 0.0) + float(w)
        self.scan_ema = 0.95 * self.scan_ema + 0.05 * sr.scanned / max(sr.total_records, 1)
        updated = False
        before = self.refresh_time_s + self.recluster_time_s
        if (error > self.cfg.update_error or new_u or new_i) and self.updates < self.cfg.max_updates:
            ids = [sr.ids[k] for k in np.argsort(sr.distances)]
            updated = self._train_one(e, ids, sr.trace, False, True)
            if updated:
                self.updates += 1
                self._post_embedding_update(ids)
        self._observe(e, pred)
        cost = (time.process_time() - t - audit_s) * 1000
        if updated and self.pg_decision >= 0:
            a = self.cost_stats[self.pg_decision]
            a.append((cost, error ** 2))
            del a[:-32]
        return dict(prediction=pred, rating=e.rating, mode=mode, step_cpu_ms=cost, post_ms=1000 * (self.refresh_time_s + self.recluster_time_s - before), updated=int(updated), scanned=sr.scanned, active=sr.total_records, weight_error=err, pagl=int(self.pg_this), pagl_decision=self.pg_decision, pagl_effective=int(self.pg_regions > 0), pagl_regions=self.pg_regions, pagl_gradient=int(self.pg_gradient), pagl_forward_probe_ms=self.pg_ms, pagl_loss=self.pg_loss)

    def nearest_history(self, user, item, k=5):
        """Exact historical interaction nearest neighbors at the current clock.

        Unlike recommend(), this retrieves cached interactions, not candidate items.
        """
        e = Event(user,item,0.0,self.bias.clock)
        return self.index.topk(self._encode_numpy(e),e.time,self.memory,k,
                               *self.cfg.penalty_args)

    def recommend(self, user, items, k=5):
        """Score at current clock; no feedback or training. Items must be allocated IDs."""
        pending = (self.pending, self.pending_prob, self.support, self.snapshot, self.sr)
        out = []
        try:
            for i in items:
                if (user, i) in self.memory.by_pair:
                    continue
                e = Event(user, i, 0.0, self.bias.clock)
                p = self._score(e, self.search(e))
                out.append((i, p))
            return sorted(out, key=lambda x: (-x[1], x[0]))[:k]
        finally:
            self.pending, self.pending_prob, self.support, self.snapshot, self.sr = pending

    def run_rows(self, audit=False):
        if self._warmed or self._ran:
            raise RuntimeError('run requires a fresh experiment')
        if self.cfg.warmup >= len(self.data.events):
            raise ValueError('warmup must be shorter than dataset')
        self.warmup()
        self.rows = [self.step(e, audit=audit) for e in self.data.events[self.cfg.warmup:]]
        self._ran = True
        self.results = [(r['prediction'], r['rating']) for r in self.rows]
        return self.rows

    def run(self, verbose=True, audit=False):
        rows = self.run_rows(audit)
        p, y = np.asarray(self.results).T
        out = dict(version='UIGS', tested_interactions=len(rows), rmse=float(np.sqrt(np.mean((p - y) ** 2))), mae=float(np.mean(abs(p - y))), accuracy=float(np.mean([r['mode'] == r['rating'] for r in rows])), step_ms=float(np.mean([r['step_cpu_ms'] for r in rows])), post_per_update_ms=float(sum((r['post_ms'] for r in rows)) / max(1, self.updates)), updates=self.updates, scan_fraction=sum((r['scanned'] for r in rows)) / max(1, sum((r['active'] for r in rows))), index_valid=self.index.validate(self.memory), exact_checks=len(rows) if audit else 0, config=asdict(self.cfg))
        if verbose:
            print(out)
        return out
