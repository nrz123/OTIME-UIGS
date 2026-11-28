"""Causal time-weighted rating statistics and ordinal calibration."""
from collections import defaultdict, deque
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
LEVELS = np.arange(1.0, 6.0)

class Bias:

    def __init__(self, window_days: float, rating_min: float, rating_max: float, shrink: float=8.0, time_tau_days: float=30.0):
        self.window_days = float(window_days)
        self.low, self.high = (float(rating_min), float(rating_max))
        self.shrink = float(shrink)
        self.time_tau_days = float(time_tau_days)
        self.clock = 0.0
        self.time_global = [0.0, 0.0, 0.0]
        self.time_users = defaultdict(lambda: [0.0, 0.0, self.clock])
        self.time_items = defaultdict(lambda: [0.0, 0.0, self.clock])
        self.rows: dict[tuple[int, int], tuple[float, float, int]] = {}
        self.queue = deque()
        self.serial = 0
        self.total = 0.0
        self.n = 0
        self.users = defaultdict(lambda: [0.0, 0])
        self.items = defaultdict(lambda: [0.0, 0])
        self.residuals: dict[int, float] = {}
        self.expert_shrinks = np.asarray([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        self.loss_decay = 0.04
        self.temperature = 0.05
        self.user_count_prior = 12.0
        self.expert_ema = np.zeros((4, 6))
        self.expert_counts = np.zeros(4, dtype=np.int64)

    def _decay_state(self, state: list[float]) -> None:
        if self.time_tau_days <= 0:
            return
        elapsed = max(0.0, self.clock - state[2])
        if elapsed:
            factor = math.exp(-elapsed / self.time_tau_days)
            state[0] *= factor
            state[1] *= factor
            state[2] = self.clock

    def _change(self, user: int, item: int, rating: float, sign: int, event_time: float | None=None) -> None:
        self.total += sign * rating
        self.n += sign
        for mapping, key in ((self.users, user), (self.items, item)):
            value = mapping[key]
            value[0] += sign * rating
            value[1] += sign
        if self.time_tau_days > 0:
            if event_time is None:
                event_time = self.clock
            event_weight = math.exp(-max(0.0, self.clock - event_time) / self.time_tau_days)
            for state in (self.time_global, self.time_users[user], self.time_items[item]):
                self._decay_state(state)
                state[0] += sign * rating * event_weight
                state[1] += sign * event_weight
                if abs(state[1]) < 1e-12:
                    state[0], state[1] = (0.0, 0.0)

    def expire(self, now: float) -> None:
        if now < self.clock:
            raise ValueError('Non-causal time advance in bias statistics')
        self.clock = float(now)
        while self.queue and self.queue[0][0] < now - self.window_days:
            _, serial, pair = self.queue.popleft()
            old = self.rows.get(pair)
            if old is not None and old[2] == serial:
                self._change(pair[0], pair[1], old[0], -1, old[1])
                del self.rows[pair]

    def _bias_sums(self, user, item):
        """Read decayed sufficient statistics without mutating stored state."""
        if self.time_tau_days <= 0:
            us, nu = self.users.get(user, (0.0, 0))
            it, ni = self.items.get(item, (0.0, 0))
            return (self.total, float(self.n), us, float(nu), it, float(ni))
        states = [list(self.time_global), list(self.time_users.get(user, (0.0, 0.0, self.clock))), list(self.time_items.get(item, (0.0, 0.0, self.clock)))]
        for state in states:
            self._decay_state(state)
        g, u, i = states
        return (g[0], max(0.0, g[1]), u[0], max(0.0, u[1]), i[0], max(0.0, i[1]))

    def _group(self, user, item):
        return 2 * int(self.users.get(user, (0.0, 0))[1] > 0) + int(self.items.get(item, (0.0, 0))[1] > 0)

    def baseline(self, user, item):
        base = self._fixed_baseline(user, item)
        adaptive = self._ensemble_baseline(user, item)
        n = self.users.get(user, (0.0, 0))[1]
        g = n / (n + self.user_count_prior)
        return float(base + g * (adaptive - base))

    def _fixed_baseline(self, user: int, item: int) -> float:
        total, n, us, nu, it, ni = self._bias_sums(user, item)
        mu = total / n if n > 1e-12 else (self.low + self.high) / 2
        bu = (us + self.shrink * mu) / (nu + self.shrink)
        bi = (it + self.shrink * mu) / (ni + self.shrink)
        return float(np.clip(bu + bi - mu, self.low, self.high))

    def _candidate_baselines(self, user, item):
        total, n, su, nu, si, ni = self._bias_sums(user, item)
        mu = total / n if n > 1e-12 else (self.low + self.high) / 2
        k = self.expert_shrinks
        b = (su + k * mu) / (nu + k) + (si + k * mu) / (ni + k) - mu
        return np.clip(b, self.low, self.high)

    def _ensemble_baseline(self, user, item):
        g = self._group(user, item)
        z = -self.expert_ema[g] / self.temperature
        z -= np.max(z)
        p = np.exp(z)
        p /= p.sum()
        return float(p @ self._candidate_baselines(user, item))

    def _record(self, user: int, item: int, rating: float, now: float, rid: int, replaced_rid: int | None, prediction_at_arrival: float | None=None) -> None:
        if now < self.clock:
            raise ValueError('Non-causal observation in bias statistics')
        self.clock = float(now)
        pre_feedback_bias = self.baseline(user, item)
        residual = float(rating) - pre_feedback_bias
        pair = (user, item)
        if pair in self.rows:
            old_rating, old_time, _ = self.rows[pair]
            self._change(user, item, old_rating, -1, old_time)
        self.serial += 1
        self.rows[pair] = (float(rating), float(now), self.serial)
        self._change(user, item, float(rating), +1, now)
        self.queue.append((float(now), self.serial, pair))
        if replaced_rid is not None:
            self.residuals.pop(replaced_rid, None)
        self.residuals[rid] = residual

    def observe(self, user, item, rating, now, rid, replaced_rid, prediction_at_arrival=None):
        if now < self.clock:
            raise ValueError('Non-causal observation in bias statistics')
        self.clock = float(now)
        g = self._group(user, item)
        preds = self._candidate_baselines(user, item)
        self._record(user, item, rating, now, rid, replaced_rid, prediction_at_arrival)
        error = (preds - float(rating)) ** 2
        if self.expert_counts[g] == 0:
            self.expert_ema[g] = error
        else:
            a = self.loss_decay
            self.expert_ema[g] = (1 - a) * self.expert_ema[g] + a * error
        self.expert_counts[g] += 1

    def remove_expired_rids(self, ids: list[int]) -> None:
        for rid in ids:
            self.residuals.pop(rid, None)

def leave_one_out_bias(bias, row):
    u, i, r, t = (row.user, row.item, row.rating, row.time)
    total, n, su, nu, si, ni = bias._bias_sums(u, i)
    w = math.exp(-max(0.0, bias.clock - t) / bias.time_tau_days) if bias.time_tau_days > 0 else 1.0
    total, su, si = (total - w * r, su - w * r, si - w * r)
    n, nu, ni = (max(0.0, n - w), max(0.0, nu - w), max(0.0, ni - w))
    mu = total / n if n > 1e-10 else (bias.low + bias.high) / 2

    def pred(k):
        return np.clip((su + k * mu) / (nu + k) + (si + k * mu) / (ni + k) - mu, bias.low, bias.high)
    base = float(pred(bias.shrink))
    cu = max(0, bias.users[u][1] - 1)
    ci = max(0, bias.items[i][1] - 1)
    group = 2 * int(cu > 0) + int(ci > 0)
    logits = -bias.expert_ema[group] / bias.temperature
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return base + cu / (cu + bias.user_count_prior) * (float(p @ pred(bias.expert_shrinks)) - base)

class OrdinalHead:

    def __init__(self, interval=30, ridge=18.0, window=2500):
        self.interval = interval
        self.ridge = ridge
        self.window = window
        self.user = defaultdict(lambda: np.zeros(5))
        self.item = defaultdict(lambda: np.zeros(5))
        self.global_hist = np.zeros(5)
        self.recent = defaultdict(lambda: deque(maxlen=8))
        self.train = deque(maxlen=window)
        self.count = 0
        self.theta = np.zeros(12 + 4 * 5)
        self.theta[0] = 1.0
        self.theta[1] = 0.5
        self.theta[2] = 0.5
        self.prior = self.theta.copy()

    def predict(self, x):
        return softmax(x @ self.theta)

    def observe(self, u, i, r, x):
        k = int(r) - 1
        self.train.append((x.copy(), k))
        self.count += 1
        self.global_hist[k] += 1
        self.user[u][k] += 1
        self.item[i][k] += 1
        self.recent[u].append(k)
        if self.count % self.interval:
            return
        xx = np.stack([z for z, _ in self.train])
        yy = np.array([y for _, y in self.train])
        idx = np.arange(len(yy))

        def objective(theta):
            logits = xx @ theta
            p = softmax(logits, axis=1)
            delta = theta - self.prior
            loss = -np.log(np.maximum(p[idx, yy], 1e-15)).sum() + 0.5 * self.ridge * (delta @ delta)
            p[idx, yy] -= 1
            grad = np.einsum('nkd,nk->d', xx, p) + self.ridge * delta
            return (loss, grad)
        self.theta = minimize(objective, self.theta, jac=True, method='L-BFGS-B', options={'maxiter': 35}).x

    def features(self, u, i, pred, base, neighbor):
        uhist = self.user.get(u, np.zeros(5))
        ihist = self.item.get(i, np.zeros(5))
        gh = (self.global_hist + 3) / (self.global_hist.sum() + 15)
        uh = (uhist + 5 * gh) / (uhist.sum() + 5)
        ih = (ihist + 8 * gh) / (ihist.sum() + 8)
        rh = np.bincount(list(self.recent.get(u, ())), minlength=5).astype(float)
        rh = (rh + 5 * uh) / (rh.sum() + 5)
        nh = (neighbor + 3 * gh) / (neighbor.sum() + 3)
        d = LEVELS - pred
        n = uhist.sum()
        m = ihist.sum()
        shared = np.stack([-d * d / (2 * 0.9 ** 2), np.log(uh / gh), np.log(ih / gh), np.log(rh / uh), np.log(nh / gh), np.log(gh), -d * d / (2 * 0.9 ** 2) * n / (n + 8), -d * d / (2 * 0.9 ** 2) * m / (m + 8), (LEVELS - base) * (pred - base), (LEVELS - pred) * np.log1p(n) / 5, (LEVELS - pred) * np.log1p(m) / 5, -abs(d)])
        context = np.array([1.0, pred - 3.5, n / (n + 8), m / (m + 8)])
        specific = (context[:, None, None] * np.eye(5)[None, :, :]).reshape(20, 5)
        return np.concatenate([shared, specific], axis=0).T
