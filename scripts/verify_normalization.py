"""Lightweight verification script for `kedro.normalization`.

Run this with plain Python (no pytest required). It performs the same
assertions as the unit tests and exits with non-zero status on failure.
"""
import sys
import traceback

import numpy as np
import pandas as pd

from kedro.normalization import (
    min_max_scale,
    z_score_scale,
    robust_scale,
    unit_vector_scale,
    log1p_scale,
)


def run_checks() -> int:
    try:
        # min-max array
        a = [2.0, 4.0, 6.0]
        out = min_max_scale(a)
        assert isinstance(out, np.ndarray), "min_max_scale(array) should return ndarray"
        assert np.allclose(out, np.array([0.0, 0.5, 1.0])), "min_max_scale(array) values incorrect"

        # min-max series preserves index
        s = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
        out = min_max_scale(s)
        assert isinstance(out, pd.Series), "min_max_scale(Series) should return Series"
        assert list(out.index) == list(s.index), "Series index not preserved"
        assert np.allclose(out.to_numpy(), np.array([0.0, 0.5, 1.0])), "min_max_scale(Series) values incorrect"

        # z-score
        out = z_score_scale([1.0, 2.0, 3.0])
        assert np.allclose(out, np.array([-1.22474487, 0.0, 1.22474487]), rtol=1e-6), "z_score_scale values incorrect"

        # robust
        out = robust_scale([1.0, 2.0, 3.0, 4.0, 5.0])
        assert np.allclose(out, np.array([-1.0, -0.5, 0.0, 0.5, 1.0])), "robust_scale values incorrect"

        # unit vector
        out = unit_vector_scale([3.0, 4.0])
        assert np.allclose(out, np.array([0.6, 0.8])), "unit_vector_scale values incorrect"

        # log1p
        arr = [0.0, 1.0, 2.0]
        out = log1p_scale(arr)
        assert np.allclose(out, np.log1p(np.array(arr))), "log1p_scale values incorrect"

        # log1p invalid shift raises
        try:
            log1p_scale([-5.0], shift=4.0)
            raise AssertionError("log1p_scale should have raised ValueError for invalid shift")
        except ValueError:
            pass

        print("OK: all normalization checks passed")
        return 0
    except AssertionError as exc:
        print("ASSERTION FAILED:", exc)
        return 1
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(run_checks())
