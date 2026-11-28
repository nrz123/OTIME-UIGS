"""Chronological explicit-rating events and CSV input."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Event:
    user: int
    item: int
    rating: float
    time: float

@dataclass
class Dataset:
    events: list[Event]
    num_users: int
    num_items: int
    rating_min: float
    rating_max: float
    source: str
    user_labels: list[str] = field(default_factory=list)
    item_labels: list[str] = field(default_factory=list)


def load_csv(path: str | Path, limit: int | None = None) -> Dataset:
    frame = pd.read_csv(path, dtype=str)  # Preserve literal IDs, including leading zeros
    cols = {str(c).lower(): c for c in frame.columns}
    ucol = cols.get('user_id', cols.get('user'))
    icol = cols.get('arxiv_id', cols.get('item_id', cols.get('item')))
    rcol = cols.get('rating')
    tcol = cols.get('time', cols.get('timestamp'))
    if any(c is None for c in (ucol, icol, rcol, tcol)):
        raise ValueError('Expected user_id, arxiv_id/item_id, rating, time columns')
    frame = frame[[ucol, icol, rcol, tcol]].copy()
    if frame.isna().any().any():
        raise ValueError('Missing ratings, IDs or timestamps')
    frame[rcol] = pd.to_numeric(frame[rcol], errors='coerce')
    numeric = pd.to_numeric(frame[tcol], errors='coerce')
    # numeric timestamp: Unix seconds for values above 1e8, otherwise already days
    if numeric.notna().all():
        arr = numeric.to_numpy(dtype=float)
        arr = arr/86400.0 if np.max(np.abs(arr)) > 1e8 else arr
        frame['_day'] = arr
    else:
        date = pd.to_datetime(frame[tcol], errors='coerce', utc=True)
        frame['_day'] = date.astype('int64').astype(float)/86400e9
        frame.loc[date.isna(), '_day'] = np.nan
    if not np.isfinite(frame[rcol]).all() or not np.isfinite(frame['_day']).all():
        raise ValueError('Invalid rating or timestamp')
    if not frame[rcol].isin([1, 2, 3, 4, 5]).all():
        raise ValueError('Expected integer ratings 1–5')
    frame = frame.sort_values('_day', kind='stable')
    if limit is not None and limit > 0:
        frame = frame.iloc[:limit].copy()
    if frame.empty:
        raise ValueError("CSV contains no usable interactions")
    users, uniq_users = pd.factorize(frame[ucol], sort=False)
    items, uniq_items = pd.factorize(frame[icol], sort=False)
    ratings = frame[rcol].to_numpy(dtype=float)
    events = [Event(int(u),int(i),float(r),float(t))
              for u,i,r,t in zip(users,items,ratings,frame['_day'].to_numpy())]
    return Dataset(events,len(uniq_users),len(uniq_items),
                   1.,5.,str(path),
                   list(map(str,uniq_users)),list(map(str,uniq_items)))
