"""Sparsemax and the distance-domain threshold used by exact STIP."""
from __future__ import annotations
import math
import numpy as np
import torch
from numba import njit


def sparsemax(scores: torch.Tensor) -> torch.Tensor:
    """Differentiable sparse simplex projection along the last axis."""
    if scores.shape[-1] == 0:
        raise ValueError('Sparsemax needs at least one candidate')
    shifted = scores - scores.max(dim=-1, keepdim=True).values
    z = torch.sort(shifted, dim=-1, descending=True).values
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    cumulative = z.cumsum(dim=-1)
    support = (1 + k * z) > cumulative
    cardinality = support.sum(dim=-1, keepdim=True)
    threshold = (cumulative.gather(-1, cardinality.long() - 1) - 1) / cardinality
    return (shifted - threshold).clamp_min(0.0)


def sparsemax_threshold(distances: np.ndarray, tau: float = 1.0) -> float:
    """beta uniquely solving sum(max(beta - d_i, 0)) = tau for nonempty distances."""
    a = np.asarray(distances, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return float('inf')
    if tau <= 0:
        raise ValueError('tau must be positive')
    sorted_d = np.sort(a)
    k = np.arange(1, len(a) + 1, dtype=np.float64)
    candidate = (tau + np.cumsum(sorted_d)) / k
    support = sorted_d < candidate
    kstar = np.flatnonzero(support)[-1] + 1
    return float(candidate[kstar - 1])


def sparsemax_numpy(distances: np.ndarray, tau: float = 1.0) -> tuple[np.ndarray, float]:
    """Sparsemax(-distances/tau) expressed by distance threshold beta."""
    d = np.asarray(distances, dtype=np.float64).reshape(-1)
    if d.size == 0:
        return np.empty(0, dtype=np.float64), float('inf')
    beta = sparsemax_threshold(d, tau)
    return np.maximum(beta - d, 0.0) / tau, beta


def temporal_multiplier(age, tau, floor):
    """Shared BTD kernel, for nonnegative age in days."""
    decay = math.exp(-age / tau) if np.ndim(age) == 0 else np.exp(-age / tau)
    return floor + (1.0 - floor) * decay


@njit(cache=True)
def penalty_scalar(age, coefficient, scale, floor=-1.0):
    """Negative log BTD kernel; floor=-1 selects log-age comparison."""
    age = max(age, 0.0)
    if coefficient == 0.0:
        return 0.0
    if floor < 0.0:
        return coefficient * np.log1p(age / scale)
    if floor == 0.0:
        return coefficient * age / scale
    if floor == 1.0:
        return 0.0
    if age / scale < 0.5:
        return -coefficient * np.log1p((1.0 - floor) * np.expm1(-age / scale))
    return -coefficient * np.log(floor + (1.0 - floor) * np.exp(-age / scale))


def time_penalty(now, then, coefficient=0.0, scale=30.0, floor=-1.0):
    """Vector reference for exact search, snapshots, and bounds."""
    if not (np.isfinite(coefficient) and coefficient >= 0 and np.isfinite(scale) and scale > 0 and (floor == -1 or 0 <= floor <= 1)):
        raise ValueError('invalid temporal penalty')
    age = np.maximum(now - np.asarray(then, dtype=np.float64), 0)
    if coefficient == 0:
        return np.zeros_like(age)
    if floor == -1:
        return coefficient * np.log1p(age / scale)
    if floor == 0:
        return coefficient * age / scale
    return -coefficient * np.log(temporal_multiplier(age, scale, floor))
