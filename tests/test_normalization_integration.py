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
normalization_path = os.path.join(ROOT, "kedro", "normalization.py")
mod = _load_module_from_path(normalization_path, "kedro_normalization")


def test_min_max_array():
    a = [2.0, 4.0, 6.0]
    out = mod.min_max_scale(a)
    assert isinstance(out, np.ndarray)
    assert np.allclose(out, np.array([0.0, 0.5, 1.0]))


def test_min_max_series_preserve_index():
    s = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    out = mod.min_max_scale(s)
    assert isinstance(out, pd.Series)
    assert list(out.index) == list(s.index)
    assert np.allclose(out.to_numpy(), np.array([0.0, 0.5, 1.0]))
