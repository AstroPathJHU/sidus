"""Tests for math utilities."""

import awkward as ak
import numpy as np
import pytest
from scipy.sparse import csr_array
from scipy.spatial.distance import cdist

from sidus.testing import refuse_densify
from sidus.utils._math import (
    _average_degree,
    _estimate_points_per_bin,
    _freedman_diaconis_step_size,
    _scotts_step_size,
    choose_bandwidth,
    cluster_means,
    estimate_2d_grid_size,
    get_histogram,
    get_histogram_parameters,
    nest_by_group,
    relative_error,
    sparse_group_all,
    sparse_group_any,
    sparse_group_count,
    sparse_group_max,
    sparse_group_mean,
    sparse_group_min,
    sparse_group_sum,
)


class TestScottsStepSize:
    """Tests for `_scotts_step_size`."""

    def test_returns_positive_step_size_for_varied_data(self):
        """Data with non-zero spread yields a positive step size."""
        rng = np.random.default_rng(0)
        data = rng.normal(size=1000)
        assert _scotts_step_size(data) > 0


class TestFreedmanDiaconisStepSize:
    """Tests for `_freedman_diaconis_step_size`."""

    def test_tiny_input_returns_one(self):
        """Fewer than `EMPTY_DATA_N` points falls back to a step size of 1.0."""
        assert _freedman_diaconis_step_size(np.array([5.0])) == 1.0

    def test_outlier_clipping_matches_step_size_of_clean_data(self):
        """Extreme outliers are clipped away, leaving the step size unchanged."""
        rng = np.random.default_rng(0)
        core = rng.normal(size=1000)
        with_outliers = np.concatenate([core, [1e6, -1e6]])
        assert _freedman_diaconis_step_size(core) == _freedman_diaconis_step_size(
            with_outliers
        )

    def test_narrow_clip_falls_back_to_full_data_when_too_few_points_remain(self):
        """A clip narrow enough to leave under `EMPTY_DATA_N` points reuses full data."""
        data = np.array([1.0, 2.0, 100.0])
        assert _freedman_diaconis_step_size(data, clip=0.9995) > 0


class TestGetHistogramParameters:
    """Tests for `get_histogram_parameters`."""

    def test_raises_when_data_empty(self):
        """Empty input raises a clear `ValueError` instead of a numpy error."""
        with pytest.raises(ValueError, match="must not be empty"):
            get_histogram_parameters(np.array([]))

    def test_explicit_step_passes_through_when_within_bounds(self):
        """An explicit step size smaller than the bound span is returned unchanged."""
        assert get_histogram_parameters(np.arange(10), 0.5, (0, 9)) == (0.5, (0, 9))


class TestGetHistogram:
    """Tests for `get_histogram`."""

    def test_bins_have_step_width_when_data_spans_bounds(self):
        """Step 0.1 over [0, 1] gives 10 bins, 20 at ``epsilon=1``; density sums to 1."""
        data = np.random.default_rng(0).uniform(0, 1, size=500)
        mids, density, counts = get_histogram(data, step_size=0.1, bounds=(0, 1))
        wide, _, _ = get_histogram(data, step_size=0.1, bounds=(0, 1), epsilon=1)

        expected = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        np.testing.assert_allclose(mids, expected, atol=1e-12)
        assert len(wide) == 20
        assert density.sum() == pytest.approx(1.0)
        assert counts.sum() == 500

    def test_one_bin_of_unit_step_when_data_is_constant(self):
        """Constant data resolves to step 1.0 over its own value and bins into one bin."""
        data = np.full(20, 3.0)

        assert get_histogram_parameters(data, step_size=5) == (1.0, (3.0, 3.0))
        mids, density, counts = get_histogram(data)
        np.testing.assert_array_equal(mids, [3.0])
        np.testing.assert_array_equal(density, [1.0])
        np.testing.assert_array_equal(counts, [20])


class TestRelativeError:
    """Tests for `relative_error`."""

    def test_denominator_floors_when_reference_near_zero(self):
        """A near-zero reference value uses the `1e-10` floor as the denominator."""
        result = relative_error(np.array([0.0, 1.0]), np.array([1e-12, 1.0]))
        np.testing.assert_allclose(result, [0.01, 0.0], rtol=1e-12)


class TestChooseBandwidth:
    """Tests for `choose_bandwidth`."""

    @pytest.fixture
    def distance_matrix(self):
        """A symmetric pairwise-distance matrix with a zero diagonal."""
        rng = np.random.default_rng(42)
        pts = rng.uniform(0, 10, size=(30, 2))
        return cdist(pts, pts)

    def test_degree_within_tol_when_target_bracketed(self, distance_matrix):
        """Bisection converges to a bandwidth whose average degree is within `tol`."""
        bandwidth = choose_bandwidth(distance_matrix, k_target=5.0, tol=1e-2)
        assert _average_degree(distance_matrix, bandwidth) == pytest.approx(5.0, abs=1e-2)

    def test_endpoint_hit_returns_b_lo_directly(self, distance_matrix):
        """A target matching `b_lo`'s average degree returns `b_lo` without bisecting."""
        b_lo = 1e-6
        flo = _average_degree(distance_matrix, b_lo)
        bandwidth = choose_bandwidth(distance_matrix, k_target=flo, b_lo=b_lo, tol=1e-2)
        assert bandwidth == b_lo

    def test_endpoint_hit_returns_b_hi_directly(self, distance_matrix):
        """A target matching `b_hi`'s average degree returns `b_hi` without bisecting."""
        b_hi = np.linalg.norm(distance_matrix) / distance_matrix.shape[0]
        fhi = _average_degree(distance_matrix, b_hi)
        bandwidth = choose_bandwidth(distance_matrix, k_target=fhi, tol=1e-2)
        assert bandwidth == b_hi

    def test_raises_when_target_cannot_be_bracketed(self, distance_matrix):
        """A tiny `b_hi` that cannot reach a huge `k_target` raises `ValueError`."""
        with pytest.raises(ValueError, match=r"b_lo.*b_hi"):
            choose_bandwidth(distance_matrix, k_target=1e6, b_lo=1e-6, b_hi=1e-5, tol=1e-2)


class TestClusterMeans:
    """Tests for `cluster_means`."""

    def test_means_follow_label_order_when_labels_noncontiguous(self):
        """Each row of the result is one cluster's feature mean, in sorted label order."""
        z = np.arange(18.0).reshape(9, 2)
        labels = np.array([5, 5, 5, 10, 10, 20, 20, 20, 20])
        expected = [[2.0, 3.0], [7.0, 8.0], [13.0, 14.0]]
        np.testing.assert_allclose(cluster_means(z, labels), expected, rtol=1e-12)


class TestSparseGroupReducers:
    """Tests for the sparse grouped reducers, `sparse_group_count` and its siblings."""

    # each cell's present entries, by predicate
    #   none:          g0 c0 {2, 0}, c1 {0, 3}; g1 c0 {4, 1}, c1 {5, 0}; g2 none
    #   `v > 2`:       g0 c0 {},     c1 {3};    g1 c0 {4},    c1 {5};    g2 none
    #   `v != 5`:      g0 c0 {2, 0}, c1 {0, 3}; g1 c0 {4, 1}, c1 {0};    g2 none
    @pytest.mark.parametrize(
        ("reducer", "predicate", "expected"),
        [
            (sparse_group_count, None, [[2, 2], [2, 2], [0, 0]]),
            (sparse_group_sum, None, [[2, 3], [5, 5], [0, 0]]),
            (sparse_group_mean, None, [[1, 1.5], [2.5, 2.5], [np.nan, np.nan]]),
            (sparse_group_any, None, [[True, True], [True, True], [False, False]]),
            (sparse_group_all, None, [[False, False], [True, False], [False, False]]),
            (sparse_group_min, None, [[0, 0], [1, 0], [np.nan, np.nan]]),
            (sparse_group_max, None, [[2, 3], [4, 5], [np.nan, np.nan]]),
            (sparse_group_count, "rejects_zero", [[0, 1], [1, 1], [0, 0]]),
            (sparse_group_sum, "rejects_zero", [[0, 3], [4, 5], [0, 0]]),
            (sparse_group_any, "rejects_zero", [[False, True], [True, True], [False, False]]),
            (sparse_group_min, "rejects_zero", [[np.nan, 3], [4, 5], [np.nan, np.nan]]),
            (sparse_group_count, "keeps_zero", [[2, 2], [2, 1], [0, 0]]),
        ],
        ids=[
            "count",
            "sum",
            "mean",
            "any",
            "all",
            "min",
            "max",
            "count-rejects-zero",
            "sum-rejects-zero",
            "any-rejects-zero",
            "min-rejects-zero",
            "count-keeps-zero",
        ],
    )
    def test_reads_by_predicate_when_block_has_zeros(self, reducer, predicate, expected):
        """Implicit zeros follow the predicate at zero; a rejected stored value is no zero."""
        # rows 0-1 are group 0, rows 2-3 group 1, row 4 names no group, group 2 owns no row
        rows = [[2.0, 0.0], [0.0, 3.0], [4.0, 5.0], [1.0, 0.0], [9.0, 9.0]]
        block = csr_array(np.array(rows))
        codes = np.array([0, 0, 1, 1, -1])
        present = {
            None: None,
            "rejects_zero": lambda values: values > 2,
            "keeps_zero": lambda values: values != 5,
        }[predicate]
        with refuse_densify():
            out = reducer(block, codes, 3, present)
        np.testing.assert_array_equal(out, np.array(expected))

    @pytest.mark.parametrize(
        ("reducer", "expected"),
        [(sparse_group_sum, 16777217.0), (sparse_group_mean, 8388608.5)],
        ids=["sum", "mean"],
    )
    def test_reducer_accumulates_in_float64_when_block_is_float32(self, reducer, expected):
        """2**24 + 1 is not a float32, so the cell rounds unless it accumulates in float64."""
        block = csr_array(np.array([[2.0**24], [1.0]], dtype=np.float32))
        with refuse_densify():
            out = reducer(block, np.array([0, 0]), 1)
        assert out.dtype == np.float64
        assert out[0, 0] == expected


class TestNestByGroup:
    """Tests for `nest_by_group`."""

    @pytest.mark.parametrize(
        ("build", "values", "expected"),
        [
            (np.ma.masked_invalid, [1, np.nan, 3, 4, 5], [[1, None, 5], [], [3]]),
            (ak.Array, [[1, 2], [], [3, None], [9], [4]], [[1, 2, 4], [], [3, None]]),
            (np.ma.masked_invalid, [[0], [1], [2], [3], [4]], [[[0], [1], [4]], [], [[2]]]),
        ],
        ids=["flat", "pooled", "block"],
    )
    def test_members_follow_codes_when_a_row_names_no_group(self, build, values, expected):
        """Codes ``0, 0, 2, -1, 0`` over three groups: row 3 drops and group 1 stays empty."""
        out = nest_by_group(build(values), np.array([0, 0, 2, -1, 0]), 3)
        assert isinstance(out, ak.Array)
        assert out.to_list() == expected


class TestEstimatePointsPerBin:
    """Tests for `_estimate_points_per_bin`."""

    @pytest.mark.parametrize(
        ("method", "expected"),
        [("constant", 10.0), ("power", 104.563955), ("log", 16.989700), ("sqrt", 70.710678)],
        ids=["constant", "power", "log", "sqrt"],
    )
    def test_target_follows_method_formula_when_method_supported(self, method, expected):
        """Each supported method matches its closed-form scaling formula."""
        assert _estimate_points_per_bin(50, method, 10.0, 0.6) == pytest.approx(expected)

    def test_raises_when_method_unknown(self):
        """An unrecognized method raises `ValueError`."""
        with pytest.raises(ValueError, match="method must be one of"):
            _estimate_points_per_bin(50, "bogus", 10.0, 0.6)


class TestEstimate2dGridSize:
    """Tests for `estimate_2d_grid_size`."""

    def test_grid_matches_zero_origin_when_origin_negative(self):
        """A negative-origin bounding box yields the same grid as its zero-origin form."""
        zero_origin = estimate_2d_grid_size(50, (0, 0, 10, 10))
        assert estimate_2d_grid_size(50, (-1010, -1010, -1000, -1000)) == zero_origin == (2, 2)

    def test_bins_follow_span_ratio_when_aspect_not_kept(self):
        """`maintain_aspect=False` scales bin width/height by the x:y span ratio."""
        args = (100, (0, 0, 20, 10), "constant", 4.0)
        assert estimate_2d_grid_size(*args, maintain_aspect=True) == (8, 4)
        assert estimate_2d_grid_size(*args, maintain_aspect=False) == (5, 5)

    @pytest.mark.parametrize(
        ("n_points", "total_bounds"),
        [(0, (0, 0, 10, 10)), (10, (0, 0, 0, 10)), (10, (0, 0, 10, 0))],
        ids=["zero_points", "zero_xspan", "zero_yspan"],
    )
    def test_returns_one_by_one_when_count_or_span_zero(self, n_points, total_bounds):
        """Non-positive `n_points` or spatial span short-circuits to `(1, 1)`."""
        assert estimate_2d_grid_size(n_points, total_bounds) == (1, 1)

    def test_target_count_clips_when_outside_min_or_max(self):
        """The points-per-bin target clips to ``[min_count, max_count]`` before sizing bins."""
        args = (100000, (0, 0, 1000, 1000), "constant")
        assert estimate_2d_grid_size(*args, 0.5) == (317, 317)
        assert estimate_2d_grid_size(*args, 0.5, min_count=5) == (142, 142)
        assert estimate_2d_grid_size(*args, 2000) == (10, 10)
        assert estimate_2d_grid_size(*args, 2000, max_count=10**6) == (8, 8)
