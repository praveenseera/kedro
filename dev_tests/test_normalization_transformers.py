import numpy as np
import pandas as pd
import pytest

from kedro.normalization_sklearn import (
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
    UnitVectorScaler,
    Log1pTransformer,
    dataframe_scale,
)


def test_minmax_scaler():
    s = pd.Series([2.0, 4.0, 6.0])
    scaler = MinMaxScaler()
    scaler.fit(s)
    out = scaler.transform(s)
    assert np.allclose(out, np.array([0.0, 0.5, 1.0]))
    inv = scaler.inverse_transform(out)
    assert np.allclose(inv, s.to_numpy())


def test_standard_scaler():
    arr = [1.0, 2.0, 3.0]
    sc = StandardScaler()
    out = sc.fit_transform(arr)
    assert np.allclose(out, np.array([-1.22474487, 0.0, 1.22474487]), rtol=1e-6)
    inv = sc.inverse_transform(out)
    assert np.allclose(inv, np.array(arr))


def test_robust_scaler():
    arr = [1.0, 2.0, 3.0, 4.0, 5.0]
    rs = RobustScaler()
    out = rs.fit_transform(arr)
    assert np.allclose(out, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    inv = rs.inverse_transform(out)
    assert np.allclose(inv, np.array(arr))


def test_unit_vector_scaler():
    arr = [3.0, 4.0]
    uv = UnitVectorScaler()
    out = uv.transform(arr)
    assert np.allclose(out, np.array([0.6, 0.8]))


def test_log1p_transformer():
    arr = [0.0, 1.0, 2.0]
    t = Log1pTransformer(shift=0.0)
    out = t.transform(arr)
    assert np.allclose(out, np.log1p(np.array(arr)))
    inv = t.inverse_transform(out)
    assert np.allclose(inv, np.array(arr))


def test_dataframe_scale():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]})
    scaler = MinMaxScaler()
    out = dataframe_scale(df, scaler, columns=["b"])  # only scale column b
    # a unchanged
    assert np.allclose(out["a"].to_numpy(), df["a"].to_numpy())
    assert np.allclose(out["b"].to_numpy(), np.array([0.0, 0.5, 1.0]))
