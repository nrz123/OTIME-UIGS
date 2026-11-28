"""Chronological sliding-window memory: exactly one latest record per user-item."""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import numpy as np

@dataclass
class Record:
    rid: int
    user: int
    item: int
    rating: float
    time: float
    vector: np.ndarray

class SlidingMemory:

    def __init__(self, window_days: float):
        self.window_days = float(window_days)
        self.records: dict[int, Record] = {}
        self.by_pair: dict[tuple[int, int], int] = {}
        self.expiry_heap: list[tuple[float, int]] = []
        self.next_id = 0
        self.last_time = -float('inf')

    def expire(self, now: float) -> list[int]:
        if now < self.last_time:
            raise ValueError('Interactions must be processed chronologically')
        self.last_time = float(now)
        removed: list[int] = []
        while self.expiry_heap and self.expiry_heap[0][0] < now - self.window_days:
            when, rid = heapq.heappop(self.expiry_heap)
            if rid in self.records and self.records[rid].time == when:
                self.remove(rid)
                removed.append(rid)
        return removed

    def remove(self, rid: int) -> None:
        old = self.records.pop(rid, None)
        if old is not None and self.by_pair.get((old.user, old.item)) == rid:
            del self.by_pair[old.user, old.item]

    def upsert(self, user: int, item: int, rating: float, time: float, vector: np.ndarray) -> tuple[int, int | None]:
        if time < self.last_time:
            raise ValueError('Non-causal upsert')
        replaced = self.by_pair.get((user, item))
        if replaced is not None:
            self.remove(replaced)
        rid = self.next_id
        self.next_id += 1
        self.records[rid] = Record(rid, user, item, float(rating), float(time), np.asarray(vector, dtype=np.float32).copy())
        self.by_pair[user, item] = rid
        heapq.heappush(self.expiry_heap, (float(time), rid))
        self.last_time = float(time)
        return (rid, replaced)

    def __len__(self) -> int:
        return len(self.records)
from collections import defaultdict
from itertools import islice
import math

class LocalMemory(SlidingMemory):

    def __init__(self, days):
        super().__init__(days)
        self.active = []
        self.position = {}
        self.by_user = defaultdict(dict)
        self.by_item = defaultdict(dict)
        self.on_remove = None

    def remove(self, rid):
        r = self.records.get(rid)
        if r is None:
            return
        if self.on_remove:
            self.on_remove(r)
        p = self.position.pop(rid)
        last = self.active.pop()
        if p < len(self.active):
            self.active[p] = last
            self.position[last] = p
        for mapping, key in ((self.by_user, r.user), (self.by_item, r.item)):
            mapping[key].pop(rid)
            if not mapping[key]:
                del mapping[key]
        super().remove(rid)

    def upsert(self, *a, **kw):
        rid, replaced = super().upsert(*a, **kw)
        r = self.records[rid]
        self.position[rid] = len(self.active)
        self.active.append(rid)
        self.by_user[r.user][rid] = None
        self.by_item[r.item][rid] = None
        return (rid, replaced)

    def recent(self, mapping, key, n=5):
        return [self.records[j] for j in islice(reversed(mapping.get(key, {})), n)]

    def sample(self, n, rng, exclude=(), predicate=None):
        """Bounded random sampling with optional exclusions and predicate."""
        excluded = set(exclude)
        out = []
        N = len(self.active)
        for _ in range(8 * n):
            if not N or len(out) >= n:
                break
            rid = self.active[rng.randrange(N)]
            if rid not in excluded and (predicate is None or predicate(self.records[rid])):
                excluded.add(rid)
                out.append(rid)
        return out

class ResidualProfiles:

    def __init__(self):
        self.users = defaultdict(dict)
        self.items = defaultdict(dict)
        self.un = defaultdict(float)
        self.inorm = defaultdict(float)

    def change(self, u, i, value=None):
        for m, n, a, b in ((self.users, self.un, u, i), (self.items, self.inorm, i, u)):
            old = m[a].pop(b, 0.0)
            n[a] = max(0.0, n[a] - old * old)
            if value is not None:
                m[a][b] = value
                n[a] += value * value
            if not m[a]:
                m.pop(a, None)
                n.pop(a, None)

    @staticmethod
    def chord(m, n, a, b):
        if a == b:
            return (0.0, 1.0)
        x, y = (m.get(a, {}), m.get(b, {}))
        if len(x) > len(y):
            x, y = (y, x)
        nx, ny = (n.get(a, 0.0), n.get(b, 0.0))
        dot = 0.0
        overlap = 0
        for k, v in x.items():
            if k in y:
                dot += v * y[k]
                overlap += 1
        d2 = float(nx > 1e-16) + float(ny > 1e-16)
        if nx > 1e-16 and ny > 1e-16:
            d2 -= 2 * np.clip(dot / math.sqrt(nx * ny), -1.0, 1.0)
        return (max(0.0, d2), overlap / (overlap + 3.0))
