"""Comprehensive unit tests for kedro.normalization functional API."""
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


class TestMinMaxScale:
    def test_array_0_to_1(self):
        """Test min-max scaling to [0, 1] range."""
        result = min_max_scale([2.0, 4.0, 6.0])
        assert np.allclose(result, [0.0, 0.5, 1.0])

    def test_series_preserves_index(self):
        """Test that pandas Series index is preserved."""
        s = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
        result = min_max_scale(s)
        assert isinstance(result, pd.Series)
        assert list(result.index) == ["a", "b", "c"]

    def test_custom_range(self):
        """Test scaling to custom range."""
        result = min_max_scale([0.0, 10.0], feature_range=(-1.0, 1.0))
        assert np.allclose(result, [-1.0, 1.0])

    def test_constant_array(self):
        """Test behavior with constant values."""
        result = min_max_scale([5.0, 5.0, 5.0])
        # Should return midpoint of range
        assert np.allclose(result, [0.5, 0.5, 0.5])

    def test_single_element(self):
        """Test with single element."""
        result = min_max_scale([42.0])
        assert np.allclose(result, [0.5])

    def test_numpy_array_input(self):
        """Test with numpy array input."""
        arr = np.array([1.0, 2.0, 3.0])
        result = min_max_scale(arr)
        assert isinstance(result, np.ndarray)

    def test_list_input(self):
        """Test with Python list input."""
        result = min_max_scale([1, 2, 3])
        assert isinstance(result, np.ndarray)


class TestZScoreScale:
    def test_standardization(self):
        """Test z-score standardization."""
        result = z_score_scale([1.0, 2.0, 3.0])
        # mean=2, std~=0.816
        assert np.allclose(result, [-1.22474487, 0.0, 1.22474487], rtol=1e-6)

    def test_mean_zero_std_one(self):
        """Verify standardized data has mean≈0 and std≈1."""
        result = z_score_scale([1.0, 2.0, 3.0, 4.0, 5.0])
        assert np.isclose(result.mean(), 0.0, atol=1e-10)
        assert np.isclose(result.std(), 1.0, atol=1e-10)

    def test_series_preserved(self):
        """Test that Series index is preserved."""
        s = pd.Series([10.0, 20.0, 30.0], index=["x", "y", "z"])
        result = z_score_scale(s)
        assert isinstance(result, pd.Series)
        assert list(result.index) == ["x", "y", "z"]

    def test_constant_array(self):
        """Test behavior with constant values."""
        result = z_score_scale([7.0, 7.0, 7.0])
        # All constant values should scale to 0
        assert np.allclose(result, [0.0, 0.0, 0.0])

    def test_ddof_parameter(self):
        """Test ddof (delta degrees of freedom) parameter."""
        data = [1.0, 2.0, 3.0]
        result_ddof0 = z_score_scale(data, ddof=0)
        result_ddof1 = z_score_scale(data, ddof=1)
        # For this dataset ddof=0 (population) yields a smaller denominator
        # (std ~= 0.816), so the magnitudes are larger than ddof=1 (std=1.0).
        assert np.abs(result_ddof0[0]) > np.abs(result_ddof1[0])


class TestRobustScale:
    def test_basic_scaling(self):
        """Test robust scaling with standard quantile range."""
        result = robust_scale([1.0, 2.0, 3.0, 4.0, 5.0])
        # median=3, IQR=2 (4-2)
        assert np.allclose(result, [-1.0, -0.5, 0.0, 0.5, 1.0])

    def test_custom_quantile_range(self):
        """Test with custom quantile range."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = robust_scale(data, quantile_range=(10.0, 90.0))
        # Should use different quantiles
        assert result is not None

    def test_series_preserved(self):
        """Test that Series index is preserved."""
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=list("abcde"))
        result = robust_scale(s)
        assert isinstance(result, pd.Series)
        assert list(result.index) == list("abcde")

    def test_constant_array(self):
        """Test behavior with constant values."""
        result = robust_scale([10.0, 10.0, 10.0])
        # All values centered at median = 0
        assert np.allclose(result, [0.0, 0.0, 0.0])


class TestUnitVectorScale:
    def test_unit_norm(self):
        """Test that result has unit L2 norm."""
        result = unit_vector_scale([3.0, 4.0])
        assert np.isclose(np.linalg.norm(result), 1.0)

    def test_3_4_5_triangle(self):
        """Test with 3-4-5 right triangle (norm=5)."""
        result = unit_vector_scale([3.0, 4.0])
        assert np.allclose(result, [0.6, 0.8])

    def test_zero_vector(self):
        """Test behavior with zero vector."""
        result = unit_vector_scale([0.0, 0.0])
        assert np.allclose(result, [0.0, 0.0])

    def test_series_preserved(self):
        """Test that Series index is preserved."""
        s = pd.Series([3.0, 4.0], index=["a", "b"])
        result = unit_vector_scale(s)
        assert isinstance(result, pd.Series)
        assert list(result.index) == ["a", "b"]


class TestLog1pScale:
    def test_log1p_transform(self):
        """Test log1p transformation."""
        result = log1p_scale([0.0, 1.0, 2.0])
        expected = np.log1p([0.0, 1.0, 2.0])
        assert np.allclose(result, expected)

    def test_with_shift(self):
        """Test log1p with positive shift."""
        result = log1p_scale([-0.5, 0.0, 0.5], shift=1.0)
        # Shifted: [0.5, 1.0, 1.5] -> log1p
        expected = np.log1p([0.5, 1.0, 1.5])
        assert np.allclose(result, expected)

    def test_invalid_domain_raises(self):
        """Test that invalid domain raises ValueError."""
        with pytest.raises(ValueError, match="x \\+ shift"):
            log1p_scale([-5.0], shift=4.0)  # -5 + 4 = -1 (invalid)

    def test_series_preserved(self):
        """Test that Series index is preserved."""
        s = pd.Series([0.0, 1.0, 2.0], index=["p", "q", "r"])
        result = log1p_scale(s)
        assert isinstance(result, pd.Series)
        assert list(result.index) == ["p", "q", "r"]

    def test_boundary_case_x_equals_minus_one(self):
        """Test that x = -1 (boundary) is rejected."""
        with pytest.raises(ValueError):
            log1p_scale([-1.0])


class TestTypePreservation:
    """Test that input types are preserved in output."""

    def test_series_returns_series(self):
        """Verify Series input returns Series output."""
        s = pd.Series([1.0, 2.0, 3.0])
        for func in [min_max_scale, z_score_scale, robust_scale, unit_vector_scale, log1p_scale]:
            result = func(s)
            assert isinstance(result, pd.Series), f"{func.__name__} should preserve Series type"

    def test_array_returns_array(self):
        """Verify array input returns array output."""
        arr = np.array([1.0, 2.0, 3.0])
        for func in [min_max_scale, z_score_scale, robust_scale, unit_vector_scale, log1p_scale]:
            result = func(arr)
            assert isinstance(result, np.ndarray), f"{func.__name__} should return ndarray for array input"

    def test_list_returns_array(self):
        """Verify list input returns array output."""
        lst = [1.0, 2.0, 3.0]
        for func in [min_max_scale, z_score_scale, robust_scale, unit_vector_scale, log1p_scale]:
            result = func(lst)
            assert isinstance(result, np.ndarray), f"{func.__name__} should return ndarray for list input"


class TestNaNHandling:
    """Test behavior with NaN and inf values."""

    def test_nan_in_data(self):
        """Test handling of NaN values."""
        data = [1.0, np.nan, 3.0]
        # Most functions use nanmin/nanmax/nanmean, so NaN should be ignored
        result = min_max_scale(data)
        assert not np.isnan(result[0])
        assert np.isnan(result[1])  # NaN propagates
        assert not np.isnan(result[2])


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_negative_values(self):
        """Test with negative values."""
        result = min_max_scale([-10.0, -5.0, 0.0, 5.0, 10.0])
        assert np.allclose(result, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_large_values(self):
        """Test with very large values."""
        result = min_max_scale([1e6, 2e6, 3e6])
        assert np.allclose(result, [0.0, 0.5, 1.0])

    def test_small_values(self):
        """Test with very small values."""
        result = min_max_scale([1e-6, 2e-6, 3e-6])
        assert np.allclose(result, [0.0, 0.5, 1.0])

    def test_two_element_array(self):
        """Test with exactly two elements."""
        result = min_max_scale([1.0, 10.0])
        assert np.allclose(result, [0.0, 1.0])
