"""Simple data normalization helpers.

These helpers accept a numpy array, Python list, or pandas Series and return
the same type that was passed in (Series preserved with index).
"""
from typing import Sequence, Tuple, Union, Optional

import numpy as np
import pandas as pd

ArrayLike = Union[np.ndarray, Sequence, pd.Series]


def _to_numpy(x: ArrayLike) -> Tuple[np.ndarray, Optional[pd.Index]]:
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=float), x.index
    arr = np.asarray(x, dtype=float)
    return arr, None


def _restore(x: np.ndarray, index: Optional[pd.Index]):
    if index is not None:
        return pd.Series(x, index=index)
    return x


def min_max_scale(x: ArrayLike, feature_range: Tuple[float, float] = (0.0, 1.0), clip: bool = False):
    arr, idx = _to_numpy(x)
    data_min = np.nanmin(arr)
    data_max = np.nanmax(arr)
    scale_min, scale_max = feature_range
    if np.isclose(data_max, data_min):
        out = np.full_like(arr, fill_value=(scale_min + scale_max) / 2.0)
        return _restore(out, idx)
    out = (arr - data_min) / (data_max - data_min)
    out = out * (scale_max - scale_min) + scale_min
    if clip:
        out = np.clip(out, scale_min, scale_max)
    return _restore(out, idx)


def z_score_scale(x: ArrayLike, ddof: int = 0):
    arr, idx = _to_numpy(x)
    mean = np.nanmean(arr)
    std = np.nanstd(arr, ddof=ddof)
    if np.isclose(std, 0.0):
        out = np.zeros_like(arr)
        return _restore(out, idx)
    out = (arr - mean) / std
    return _restore(out, idx)


def robust_scale(x: ArrayLike, quantile_range: Tuple[float, float] = (25.0, 75.0)):
    arr, idx = _to_numpy(x)
    q_low, q_high = np.nanpercentile(arr, [quantile_range[0], quantile_range[1]])
    median = np.nanmedian(arr)
    iqr = q_high - q_low
    if np.isclose(iqr, 0.0):
        out = arr - median
        return _restore(out, idx)
    out = (arr - median) / iqr
    return _restore(out, idx)


def unit_vector_scale(x: ArrayLike, axis: int = 0, eps: float = 1e-12):
    arr, idx = _to_numpy(x)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        if norm <= eps:
            out = np.zeros_like(arr)
        else:
            out = arr / norm
        return _restore(out, idx)
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    norms = np.where(norms <= eps, 1.0, norms)
    out = arr / norms
    return _restore(out, idx)


def log1p_scale(x: ArrayLike, shift: float = 0.0):
    arr, idx = _to_numpy(x)
    shifted = arr + float(shift)
    if np.nanmin(shifted) <= -1.0:
        raise ValueError("Values must satisfy (x + shift) > -1 for log1p")
    out = np.log1p(shifted)
    return _restore(out, idx)


__all__ = [
    "min_max_scale",
    "z_score_scale",
    "robust_scale",
    "unit_vector_scale",
    "log1p_scale",
]
