import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _load_module_from_path(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore
    return module


ROOT = Path(__file__).resolve().parents[1]
mod_path = os.path.join(ROOT, "kedro", "normalization_sklearn.py")
mod = _load_module_from_path(mod_path, "kedro_normalization_sklearn")


def test_minmax_scaler():
    s = pd.Series([2.0, 4.0, 6.0])
    scaler = mod.MinMaxScaler()
    scaler.fit(s)
    out = scaler.transform(s)
    assert np.allclose(out, np.array([0.0, 0.5, 1.0]))
    inv = scaler.inverse_transform(out)
    assert np.allclose(inv, s.to_numpy())


def test_dataframe_scale():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]})
    scaler = mod.MinMaxScaler()
    out = mod.dataframe_scale(df, scaler, columns=["b"])  # only scale column b
    assert np.allclose(out["a"].to_numpy(), df["a"].to_numpy())
    assert np.allclose(out["b"].to_numpy(), np.array([0.0, 0.5, 1.0]))
