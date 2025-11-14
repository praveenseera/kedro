import numpy as np
import pandas as pd
import pytest

from kedro.normalization import (
    min_max_scale,
    z_score_scale,
    robust_scale,
    unit_vector_scale,
    log1p_scale,
)


def test_min_max_array():
    a = [2.0, 4.0, 6.0]
    out = min_max_scale(a)
    assert isinstance(out, np.ndarray)
    assert np.allclose(out, np.array([0.0, 0.5, 1.0]))


def test_min_max_series_preserve_index():
    s = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    out = min_max_scale(s)
    assert isinstance(out, pd.Series)
    assert list(out.index) == list(s.index)
    assert np.allclose(out.to_numpy(), np.array([0.0, 0.5, 1.0]))


def test_z_score_array():
    a = [1.0, 2.0, 3.0]
    out = z_score_scale(a)
    assert np.allclose(out, np.array([-1.22474487, 0.0, 1.22474487]), rtol=1e-6)


def test_robust_scale():
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    out = robust_scale(a)
    assert np.allclose(out, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))


def test_unit_vector_scale_1d():
    a = [3.0, 4.0]
    out = unit_vector_scale(a)
    assert np.allclose(out, np.array([0.6, 0.8]))


def test_log1p_scale_and_shift():
    a = [0.0, 1.0, 2.0]
    out = log1p_scale(a)
    assert np.allclose(out, np.log1p(np.array(a)))


def test_log1p_invalid_shift():
    a = [-5.0]
    with pytest.raises(ValueError):
        log1p_scale(a, shift=4.0)
