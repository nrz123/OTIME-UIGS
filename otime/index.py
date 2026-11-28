"""Dynamic exact H-STIP: conservative ball/AABB bounds and packed leaf buffers."""
from dataclasses import dataclass, field
import heapq
import math
import numpy as np
from numba import njit
from .association import time_penalty, penalty_scalar

@dataclass
class Trace:
    region: int
    lower_bound: float
    beta_before: float
    min_distance: float
    size: int
    center: np.ndarray = field(repr=False)
    radius: float = 0.0
    ids: tuple[int, ...] = ()

@dataclass
class SearchResult:
    ids: list[int]
    weights: np.ndarray
    distances: np.ndarray
    beta: float
    scanned: int
    visited_regions: int
    total_records: int
    exact: bool
    trace: list[Trace]

@dataclass
class Node:
    center: np.ndarray
    radius: float
    latest: float
    lo: np.ndarray
    hi: np.ndarray
    parent: int
    children: tuple = ()
    ids: set = field(default_factory=set)
    count: int = 0
    cache: tuple | None = None

@njit(cache=True)
def threshold(d, tau):
    s = np.sort(d)
    total = 0.0
    beta = np.inf
    for j in range(len(s)):
        total += s[j]
        candidate = (tau + total) / (j + 1)
        if s[j] < candidate:
            beta = candidate
        else:
            break
    return beta

@njit(cache=True)
def lower(q, c, lo, hi, r, latest, now, coef, scale, floor=-1.0):
    b = 0.0
    a = 0.0
    for j in range(len(q)):
        b += (q[j] - c[j]) ** 2
        v = max(lo[j] - q[j], q[j] - hi[j], 0.0)
        a += v * v
    return max(0.0, np.sqrt(b) - r, np.sqrt(a)) + penalty_scalar(now - latest, coef, scale, floor)

@njit(cache=True)
def point_dist(q, x, t, now, coef, scale, floor=-1.0):
    b = 0.0
    for j in range(len(q)):
        b += (q[j] - x[j]) ** 2
    return np.sqrt(b) + penalty_scalar(now - t, coef, scale, floor)

@njit(cache=True)
def dynamic_search(q, now, tau, coef, scale, c, lo, hi, radius, latest, children, counts, ids, x, t, total, budget, brute, floor=-1.0):
    ai = np.empty(total, np.int64)
    ad = np.empty(total)
    n = 0
    scanned = 0
    beta = np.inf
    tj = np.empty(len(counts), np.int64)
    tl = np.empty(len(counts))
    tb = np.empty(len(counts))
    tm = np.empty(len(counts))
    nt = 0
    exact = True
    heap = [(0.0, 0)]
    heap.pop()
    if total:
        heapq.heappush(heap, (lower(q, c[0], lo[0], hi[0], radius[0], latest[0], now, coef, scale, floor), 0))
    while heap:
        lb, j = heapq.heappop(heap)
        if not brute and lb > beta + 1e-12:
            break
        if children[j, 0] >= 0:
            for k in children[j]:
                if counts[k]:
                    heapq.heappush(heap, (lower(q, c[k], lo[k], hi[k], radius[k], latest[k], now, coef, scale, floor), k))
            continue
        if budget >= 0 and scanned + counts[j] > budget:
            exact = False
            break
        md = np.inf
        for k in range(counts[j]):
            d = point_dist(q, x[j, k], t[j, k], now, coef, scale, floor)
            md = min(md, d)
            scanned += 1
            if d < beta:
                ai[n] = ids[j, k]
                ad[n] = d
                n += 1
        tj[nt] = j
        tl[nt] = lb
        tb[nt] = beta
        tm[nt] = md
        nt += 1
        beta = threshold(ad[:n], tau)
        m = 0
        for k in range(n):
            if ad[k] < beta:
                ai[m] = ai[k]
                ad[m] = ad[k]
                m += 1
        n = m
    w = (beta - ad[:n]) / tau
    keep = w > 1e-12
    return (ai[:n][keep], w[keep], ad[:n][keep], beta, scanned, exact, tj[:nt], tl[:nt], tb[:nt], tm[:nt])

@njit(cache=True)
def dynamic_topk(q, now, k, coef, scale, c, lo, hi, radius, latest, children, counts, ids, x, t, floor=-1.0):
    """Exact branch-and-bound k nearest cached interactions, ties by record ID."""
    regions = [(0.0, 0)]
    regions.pop()
    best = [(0.0, np.int64(0))]
    best.pop()
    scanned = 0
    if counts[0] and k > 0:
        heapq.heappush(regions, (lower(q,c[0],lo[0],hi[0],radius[0],latest[0],now,coef,scale,floor),0))
    while regions:
        lb, j = heapq.heappop(regions)
        if len(best) == k and lb > -best[0][0] + 1e-12:
            break
        if children[j,0] >= 0:
            for child in children[j]:
                if counts[child]:
                    v = lower(q,c[child],lo[child],hi[child],radius[child],latest[child],now,coef,scale,floor)
                    heapq.heappush(regions,(v,child))
        else:
            for l in range(counts[j]):
                d = point_dist(q,x[j,l],t[j,l],now,coef,scale,floor)
                candidate = (-d, -ids[j,l])
                scanned += 1
                if len(best) < k:
                    heapq.heappush(best,candidate)
                elif candidate > best[0]:
                    heapq.heapreplace(best,candidate)
    out_ids = np.empty(len(best),np.int64)
    out_d = np.empty(len(best))
    for l in range(len(best)-1,-1,-1):
        d,rid = heapq.heappop(best)
        out_ids[l],out_d[l] = -rid,-d
    return out_ids,out_d,scanned

class _Tree:

    def __init__(self, dim, leaf_size=32):
        self.dim = dim
        self.leaf_size = leaf_size
        self.built = False
        self.nodes = []
        self.assignment = {}

    def build(self, memory, iterations=8):
        self.nodes = []
        self.assignment = {}
        rows = list(memory.records.values())
        ids = np.array([r.rid for r in rows], dtype=int)
        x = np.asarray([r.vector for r in rows], dtype=np.float64).reshape(-1, self.dim)
        t = np.array([r.time for r in rows])
        self.built = True

        def split(ix, parent):
            v = x[ix]
            c = v.mean(0) if len(v) else np.zeros(self.dim)
            rad = float(np.linalg.norm(v - c, axis=1).max()) + 1e-10 if len(v) else 0.0
            lo = v.min(0) if len(v) else c.copy()
            hi = v.max(0) if len(v) else c.copy()
            idx = len(self.nodes)
            node = Node(c, rad, float(t[ix].max()) if len(v) else -np.inf, lo, hi, parent, count=len(ix))
            self.nodes.append(node)
            if len(ix) > self.leaf_size:
                axis = int(v.var(0).argmax())
                ix = ix[np.argsort(v[:, axis], kind='stable')]
                half = len(ix) // 2
                node.children = (split(ix[:half], idx), split(ix[half:], idx))
            else:
                node.ids = set(map(int, ids[ix]))
                node.cache = (ids[ix].copy(), x[ix].copy(), t[ix].copy())
                self.assignment.update(((r, idx) for r in node.ids))
            return idx
        split(np.arange(len(rows)), -1)

    def _path(self, j):
        while j >= 0:
            yield self.nodes[j]
            j = self.nodes[j].parent

    def insert(self, rid, memory):
        rec = memory.records[rid]
        v = rec.vector.astype(np.float64)
        j = 0
        while self.nodes[j].children:
            j = min(self.nodes[j].children, key=lambda k: float(np.dot(v - self.nodes[k].center, v - self.nodes[k].center)))
        node = self.nodes[j]
        node.ids.add(rid)
        node.cache = None
        self.assignment[rid] = j
        for n in self._path(j):
            n.count += 1
            n.radius = max(n.radius, float(np.linalg.norm(v - n.center)) + 1e-10)
            n.latest = max(n.latest, rec.time)
            n.lo = np.minimum(n.lo, v)
            n.hi = np.maximum(n.hi, v)

    def remove(self, rid):
        j = self.assignment.pop(rid, None)
        if j is None:
            return
        n = self.nodes[j]
        n.ids.remove(rid)
        n.cache = None
        for node in self._path(j):
            node.count -= 1

    def _cache(self, n, memory):
        if n.cache is None:
            ids = np.array(sorted(n.ids), dtype=int)
            rows = [memory.records[int(r)] for r in ids]
            n.cache = (ids, np.asarray([r.vector for r in rows], dtype=np.float64).reshape(-1, self.dim), np.array([r.time for r in rows]))
        return n.cache

    def tighten_regions(self, regions, memory):
        for j in regions:
            n = self.nodes[j]
            _, x, t = self._cache(n, memory)
            if len(x):
                n.radius = float(np.linalg.norm(x - n.center, axis=1).max()) + 1e-10
                n.latest = float(t.max())
                n.lo = x.min(0)
                n.hi = x.max(0)
            else:
                n.radius = 0.0
                n.latest = -np.inf
                n.lo = n.center.copy()
                n.hi = n.center.copy()

    def validate(self, memory):
        """Check topology, members, packed buffers, retired slots and coverage."""
        if set(self.assignment) != set(memory.records):
            return False
        for rid, j in self.assignment.items():
            if rid not in self.nodes[j].ids:
                return False
            r = memory.records[rid]
            v = r.vector.astype(float)
            for n in self._path(j):
                if np.linalg.norm(v - n.center) > n.radius + 1e-09 or r.time > n.latest or np.any(v < n.lo) or np.any(v > n.hi):
                    return False
        return self.nodes[0].count == len(memory)

class _PackedTree(_Tree):

    def __init__(self, dim, leaf_size=32):
        super().__init__(dim, leaf_size)
        self.block_size = 2 * leaf_size
        self.capacity = 0
        self.dirty = set()
        self.free = []
        self.splits = 0
        self.merges = 0
        self.synced_nodes = 0
        self.reallocations = 0

    def _allocate(self, need):
        if need <= self.capacity:
            return
        cap = max(16, self.capacity * 2, need)
        old = self.capacity
        specs = {'c': ((cap, self.dim), float), 'lo': ((cap, self.dim), float), 'hi': ((cap, self.dim), float), 'radius': ((cap,), float), 'latest': ((cap,), float), 'children': ((cap, 2), np.int64), 'counts': ((cap,), np.int64), 'ids': ((cap, self.block_size), np.int64), 'x': ((cap, self.block_size, self.dim), float), 't': ((cap, self.block_size), float)}
        for name, (shape, dtype) in specs.items():
            a = np.zeros(shape, dtype=dtype)
            if old:
                a[:old] = getattr(self, name)
            setattr(self, name, a)
        self.capacity = cap
        self.reallocations += 1

    def _mark_path(self, j):
        while j >= 0:
            self.dirty.add(j)
            j = self.nodes[j].parent

    def _new_leaf(self, ids, parent, memory):
        a = np.array(sorted(ids), dtype=np.int64)
        rows = [memory.records[int(i)] for i in a]
        x = np.stack([r.vector for r in rows]).astype(float)
        t = np.array([r.time for r in rows])
        c = x.mean(0)
        return Node(c, float(np.linalg.norm(x - c, axis=1).max()) + 1e-10, float(t.max()), x.min(0), x.max(0), parent, ids=set(ids), count=len(ids), cache=(a, x, t))

    def insert(self, rid, memory):
        super().insert(rid, memory)
        j = self.assignment[rid]
        self._mark_path(j)
        n = self.nodes[j]
        if n.count <= self.block_size:
            return
        ids, x, _ = self._cache(n, memory)
        ix = np.argsort(x[:, x.var(0).argmax()], kind='stable')
        mid = len(ix) // 2
        left = self._new_node(self._new_leaf(set(map(int, ids[ix[:mid]])), j, memory))
        right = self._new_node(self._new_leaf(set(map(int, ids[ix[mid:]])), j, memory))
        n.children = (left, right)
        n.ids = set()
        n.cache = None
        for k in n.children:
            self.assignment.update(((rid, k) for rid in self.nodes[k].ids))
        self.splits += 1

    def remove(self, rid):
        j = self.assignment.get(rid)
        if j is None:
            return
        super().remove(rid)
        self._mark_path(j)
        p = self.nodes[j].parent
        if p < 0:
            return
        n = self.nodes[p]
        a, b = n.children
        na, nb = (self.nodes[a], self.nodes[b])
        if na.children or nb.children or n.count > self.leaf_size // 2:
            return
        n.children = ()
        n.ids = na.ids | nb.ids
        n.cache = None
        self.assignment.update(((rid, p) for rid in n.ids))
        self.free.extend([a, b])
        self.dirty.discard(a)
        self.dirty.discard(b)
        self.dirty.add(p)
        self.merges += 1

    def _sync(self, memory):
        self._allocate(len(self.nodes))
        for j in self.dirty:
            n = self.nodes[j]
            self.c[j] = n.center
            self.lo[j] = n.lo
            self.hi[j] = n.hi
            self.radius[j] = n.radius
            self.latest[j] = n.latest
            self.counts[j] = n.count
            self.children[j] = n.children or (-1, -1)
            if not n.children:
                ids, x, t = self._cache(n, memory)
                k = len(ids)
                self.ids[j, :k] = ids
                self.x[j, :k] = x
                self.t[j, :k] = t
        self.synced_nodes += len(self.dirty)
        self.dirty.clear()

    def search(self, query, now, memory, tau=0.3, temporal_coef=0.0, temporal_scale=30.0, budget=None, brute_force=False, temporal_floor=-1.0):
        if not self.built:
            raise RuntimeError('build first')
        if not all(map(math.isfinite, (tau, temporal_coef, temporal_scale, temporal_floor))) or tau <= 0 or temporal_coef < 0 or temporal_scale <= 0 or not (temporal_floor == -1 or 0 <= temporal_floor <= 1):
            raise ValueError('invalid metric')
        self._sync(memory)
        ids, w, d, beta, scanned, exact, jj, ll, bb, mm = dynamic_search(np.asarray(query, dtype=float), float(now), float(tau), float(temporal_coef), float(temporal_scale), self.c, self.lo, self.hi, self.radius, self.latest, self.children, self.counts, self.ids, self.x, self.t, len(memory), -1 if budget is None else budget, brute_force, float(temporal_floor))
        trace = [Trace(int(j), float(l), float(b), float(m), self.nodes[j].count, self.nodes[j].center.copy(), self.nodes[j].radius, tuple(map(int, self.ids[j, :self.nodes[j].count]))) for j, l, b, m in zip(jj, ll, bb, mm)]
        order = np.argsort(ids)
        return SearchResult(ids[order].tolist(), w[order], d[order], beta, scanned, len(trace), len(memory), exact, trace)

class LocalSTIP(_PackedTree):

    def __init__(self, dim, leaf_size=32, shrink_ratio=4):
        super().__init__(dim, leaf_size)
        self.free_set = set()
        self.shrink_ratio = shrink_ratio
        self.compactions = 0

    def _allocate(self, need):
        old = self.capacity
        super()._allocate(need)
        if self.capacity > old:
            self.children[old:] = -1
            self.latest[old:] = -np.inf

    def _clear_slots(self, slots):
        self.counts[slots] = 0
        self.children[slots] = -1
        self.ids[slots] = 0
        self.x[slots] = 0
        self.t[slots] = 0
        self.c[slots] = 0
        self.lo[slots] = 0
        self.hi[slots] = 0
        self.radius[slots] = 0.0
        self.latest[slots] = -np.inf

    def build(self, memory, iterations=8):
        _Tree.build(self, memory, iterations)
        self.free = []
        self.free_set.clear()
        self.dirty = set(range(len(self.nodes)))
        if self.capacity > max(16, self.shrink_ratio * len(self.nodes)):
            self.capacity = 0
            self.compactions += 1
        self._sync(memory)
        self._clear_slots(slice(len(self.nodes), None))

    def needs_compaction(self, memory):
        return self.capacity > max(16, self.shrink_ratio * max(1, 4 * math.ceil(len(memory) / self.leaf_size) - 1))

    def _new_node(self, n):
        if self.free:
            j = self.free.pop()
            self.free_set.remove(j)
            self.nodes[j] = n
        else:
            j = len(self.nodes)
            self.nodes.append(n)
        self.dirty.add(j)
        return j

    def remove(self, rid):
        before = len(self.free)
        super().remove(rid)
        for j in self.free[before:]:
            self.free_set.add(j)
            v = np.zeros(self.dim)
            self.nodes[j] = Node(v, 0.0, -np.inf, v.copy(), v.copy(), -1)
            self.dirty.discard(j)
            if j < self.capacity:
                self._clear_slots(j)

    def tighten_regions(self, regions, memory):
        live = [j for j in regions if j not in self.free_set and (not self.nodes[j].children)]
        _Tree.tighten_regions(self, live, memory)
        self.dirty.update(live)

    def refresh_batch(self, moves, memory):
        """Update touched leaves and conservative ancestors without moving members."""
        touched = set()
        for rid, v in moves.items():
            memory.records[rid].vector = np.asarray(v, dtype=np.float32).copy()
            j = self.assignment[rid]
            self.nodes[j].cache = None
            touched.add(j)
        if not touched:
            return
        self.tighten_regions(touched, memory)
        ancestors = set()
        for j in touched:
            p = self.nodes[j].parent
            while p >= 0:
                ancestors.add(p)
                p = self.nodes[p].parent

        def depth(j):
            d = 0
            while self.nodes[j].parent >= 0:
                d += 1
                j = self.nodes[j].parent
            return d
        for j in sorted(ancestors, key=depth, reverse=True):
            n = self.nodes[j]
            children = [self.nodes[k] for k in n.children if self.nodes[k].count]
            if children:
                n.radius = max((float(np.linalg.norm(c.center - n.center)) + c.radius for c in children)) + 1e-10
                n.lo = np.minimum.reduce([c.lo for c in children])
                n.hi = np.maximum.reduce([c.hi for c in children])
                n.latest = max((c.latest for c in children))
            else:
                n.radius = 0.0
                n.lo = n.center.copy()
                n.hi = n.center.copy()
                n.latest = -np.inf
            self.dirty.add(j)
        self._sync(memory)

    def validate(self, memory):
        """Check topology, members, packed buffers, retired slots and coverage."""
        if not self.built or not self.nodes or len(self.free) != len(self.free_set) or (set(self.free) != self.free_set):
            return False
        if any((not 0 <= j < len(self.nodes) for j in self.free_set)):
            return False
        self._sync(memory)
        visited = set()
        members = set()

        def walk(j, parent):
            if j in visited or j in self.free_set or (not 0 <= j < len(self.nodes)):
                return -1
            visited.add(j)
            n = self.nodes[j]
            if n.parent != parent or self.counts[j] != n.count or tuple(self.children[j]) != (n.children or (-1, -1)):
                return -1
            if not (np.array_equal(self.c[j], n.center) and np.array_equal(self.lo[j], n.lo) and np.array_equal(self.hi[j], n.hi) and (self.radius[j] == n.radius) and (self.latest[j] == n.latest)):
                return -1
            if n.children:
                if len(n.children) != 2:
                    return -1
                a, b = [walk(k, j) for k in n.children]
                return n.count if a >= 0 and b >= 0 and (a + b == n.count) and (not n.ids) else -1
            ids, x, t = self._cache(n, memory)
            k = len(ids)
            if set(ids) != n.ids or members.intersection(n.ids) or k != n.count:
                return -1
            members.update(n.ids)
            if not (np.array_equal(ids, self.ids[j, :k]) and np.array_equal(x, self.x[j, :k]) and np.array_equal(t, self.t[j, :k])):
                return -1
            if any((self.assignment.get(r) != j or r not in memory.records or (not np.array_equal(memory.records[r].vector, x[l])) or (memory.records[r].time != t[l]) for l, r in enumerate(ids))):
                return -1
            return k
        if walk(0, -1) != len(memory) or members != set(memory.records):
            return False
        if len(self.free) != len(self.free_set) or set(self.free) != self.free_set or visited & self.free_set or (visited | self.free_set != set(range(len(self.nodes)))):
            return False
        for j in self.free_set:
            n = self.nodes[j]
            if n.count or n.ids or n.children or (n.cache is not None) or (n.parent != -1):
                return False
            if n.radius != 0.0 or n.latest != -np.inf or any((np.any(a) for a in (n.center, n.lo, n.hi))):
                return False

        def slots_clean(slots):
            return not any((np.any(a[slots]) for a in (self.counts, self.ids, self.x, self.t, self.c, self.lo, self.hi, self.radius))) and np.all(self.children[slots] == -1) and np.all(self.latest[slots] == -np.inf)
        if not slots_clean(list(self.free_set)) or not slots_clean(slice(len(self.nodes), None)):
            return False
        return super().validate(memory)

    def topk(self, query, now, memory, k=5, temporal_coef=0.0, temporal_scale=30.0, temporal_floor=-1.0):
        """Return exact (record IDs, distances, scanned count) for fixed-K retrieval."""
        if not self.built or k < 0 or not all(map(math.isfinite, (temporal_coef, temporal_scale, temporal_floor))) or temporal_coef < 0 or temporal_scale <= 0 or not (temporal_floor == -1 or 0 <= temporal_floor <= 1):
            raise ValueError('invalid top-k query')
        self._sync(memory)
        ids,d,scanned = dynamic_topk(np.asarray(query,dtype=float),float(now),min(k,len(memory)),
            float(temporal_coef),float(temporal_scale),self.c,self.lo,self.hi,self.radius,self.latest,
            self.children,self.counts,self.ids,self.x,self.t,float(temporal_floor))
        return ids.tolist(),d,int(scanned)

    def boundary_pool(self, q, now, memory, beta, cfg, cap=64, node_cap=256):
        """Return the complete deletion range or refuse if a budget is exceeded."""
        if not np.isfinite(beta):
            return None
        lim = beta + cfg.sparse_tau + 1e-10
        stack = [0]
        out = []
        visited = 0
        while stack:
            j = stack.pop()
            n = self.nodes[j]
            visited += 1
            if visited > node_cap:
                return None
            if not n.count or lower(np.asarray(q, dtype=float), n.center, n.lo, n.hi, n.radius, n.latest, now, *cfg.penalty_args) > lim:
                continue
            if n.children:
                stack.extend(n.children)
                continue
            ids, x, t = self._cache(n, memory)
            d = np.linalg.norm(x - q, axis=1) + time_penalty(now, t, *cfg.penalty_args)
            out.extend((int(r) for r in ids[d <= lim]))
            if len(out) > cap:
                return None
        return out
