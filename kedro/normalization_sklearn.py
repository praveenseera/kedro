"""Scikit-learn-like normalization transformers.

These are lightweight, dependency-free (no sklearn required) transformer
classes implementing `fit`, `transform`, `fit_transform`, and where
meaningful `inverse_transform`.

They accept 1-D array-like inputs or pandas Series and preserve Series
indices on transform results.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ArrayLike = Union[np.ndarray, Sequence, pd.Series]


def _to_numpy(x: ArrayLike) -> Tuple[np.ndarray, Optional[pd.Index]]:
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=float), x.index
    return np.asarray(x, dtype=float), None


def _restore(x: np.ndarray, index: Optional[pd.Index]):
    if index is not None:
        return pd.Series(x, index=index)
    return x


class BaseTransformer:
    def fit(self, X: ArrayLike, y=None):
        return self

    def transform(self, X: ArrayLike):
        raise NotImplementedError

    def fit_transform(self, X: ArrayLike, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: ArrayLike):
        raise NotImplementedError


class MinMaxScaler(BaseTransformer):
    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0)):
        self.feature_range = feature_range
        self.min_: Optional[float] = None
        self.max_: Optional[float] = None

    def fit(self, X: ArrayLike, y=None):
        arr, _ = _to_numpy(X)
        self.min_ = float(np.nanmin(arr))
        self.max_ = float(np.nanmax(arr))
        return self

    def transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if self.min_ is None or self.max_ is None:
            raise ValueError("MinMaxScaler not fitted")
        data_min, data_max = self.min_, self.max_
        lo, hi = self.feature_range
        if np.isclose(data_max, data_min):
            out = np.full_like(arr, fill_value=(lo + hi) / 2.0)
            return _restore(out, idx)
        out = (arr - data_min) / (data_max - data_min)
        out = out * (hi - lo) + lo
        return _restore(out, idx)

    def inverse_transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if self.min_ is None or self.max_ is None:
            raise ValueError("MinMaxScaler not fitted")
        lo, hi = self.feature_range
        out = (arr - lo) / (hi - lo) * (self.max_ - self.min_) + self.min_
        return _restore(out, idx)


class StandardScaler(BaseTransformer):
    def __init__(self, ddof: int = 0):
        self.ddof = ddof
        self.mean_: Optional[float] = None
        self.scale_: Optional[float] = None

    def fit(self, X: ArrayLike, y=None):
        arr, _ = _to_numpy(X)
        self.mean_ = float(np.nanmean(arr))
        self.scale_ = float(np.nanstd(arr, ddof=self.ddof))
        return self

    def transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("StandardScaler not fitted")
        if np.isclose(self.scale_, 0.0):
            out = np.zeros_like(arr)
            return _restore(out, idx)
        out = (arr - self.mean_) / self.scale_
        return _restore(out, idx)

    def inverse_transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("StandardScaler not fitted")
        return _restore(arr * self.scale_ + self.mean_, idx)


class RobustScaler(BaseTransformer):
    def __init__(self, quantile_range: Tuple[float, float] = (25.0, 75.0)):
        self.quantile_range = quantile_range
        self.center_: Optional[float] = None
        self.scale_: Optional[float] = None

    def fit(self, X: ArrayLike, y=None):
        arr, _ = _to_numpy(X)
        self.center_ = float(np.nanmedian(arr))
        q_low, q_high = np.nanpercentile(arr, [self.quantile_range[0], self.quantile_range[1]])
        self.scale_ = float(q_high - q_low)
        return self

    def transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if self.center_ is None or self.scale_ is None:
            raise ValueError("RobustScaler not fitted")
        if np.isclose(self.scale_, 0.0):
            out = arr - self.center_
            return _restore(out, idx)
        out = (arr - self.center_) / self.scale_
        return _restore(out, idx)

    def inverse_transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if self.center_ is None or self.scale_ is None:
            raise ValueError("RobustScaler not fitted")
        return _restore(arr * self.scale_ + self.center_, idx)


class UnitVectorScaler(BaseTransformer):
    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    def transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        if arr.ndim == 1:
            norm = np.linalg.norm(arr)
            if norm <= self.eps:
                out = np.zeros_like(arr)
            else:
                out = arr / norm
            return _restore(out, idx)
        norms = np.linalg.norm(arr, axis=0, keepdims=True)
        norms = np.where(norms <= self.eps, 1.0, norms)
        out = arr / norms
        return _restore(out, idx)


class Log1pTransformer(BaseTransformer):
    def __init__(self, shift: float = 0.0):
        self.shift = float(shift)

    def transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        shifted = arr + self.shift
        if np.nanmin(shifted) <= -1.0:
            raise ValueError("(x + shift) must be > -1 for log1p")
        out = np.log1p(shifted)
        return _restore(out, idx)

    def inverse_transform(self, X: ArrayLike):
        arr, idx = _to_numpy(X)
        out = np.expm1(arr) - self.shift
        return _restore(out, idx)


def dataframe_scale(df: pd.DataFrame, transformer: BaseTransformer, columns=None, inplace=False):
    """Apply transformer column-wise to a DataFrame. Returns a new DataFrame
    by default unless `inplace=True`.
    """
    if columns is None:
        columns = df.columns.tolist()
    if not inplace:
        df = df.copy()
    for col in columns:
        t = transformer
        # If transformer needs fitting, call fit on column
        if hasattr(t, "fit") and hasattr(t, "transform"):
            try:
                t = t.fit(df[col])
            except Exception:
                # If fit fails for this column, re-raise with context
                raise
        df[col] = t.transform(df[col])
    return df


__all__ = [
    "MinMaxScaler",
    "StandardScaler",
    "RobustScaler",
    "UnitVectorScaler",
    "Log1pTransformer",
    "dataframe_scale",
]
