"""Tests for math utilities."""

import awkward as ak
import numpy as np
import pandas as pd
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

    def test_zero_variance_falls_back_to_ptp_over_ten(self):
        """Constant data has zero std, so it hits the `np.ptp(data) / 10` fallback."""
        data = np.full(10, 5.0)
        assert _scotts_step_size(data) == 0.0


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

    def test_raises_for_empty_data(self):
        """Empty input raises a clear `ValueError` instead of a numpy error."""
        with pytest.raises(ValueError, match="must not be empty"):
            get_histogram_parameters(np.array([]))

    def test_returns_explicit_step_size_within_bounds(self):
        """An explicit step size smaller than the bound span is returned unchanged."""
        step_size, bounds = get_histogram_parameters(
            np.arange(10), step_size=0.5, bounds=(0, 9)
        )
        assert step_size == 0.5
        assert bounds == (0, 9)

    def test_constant_data_cascades_through_to_the_final_fallback(self):
        """Auto bounds, an out-of-span step size, and zero-variance data reach 1.0."""
        d = np.full(20, 3.0)
        step_size, bounds = get_histogram_parameters(d, step_size=5)
        assert step_size == 1.0
        assert bounds == (3.0, 3.0)


class TestGetHistogram:
    """Tests for `get_histogram`."""

    def test_raises_for_empty_data(self):
        """Empty input raises a clear `ValueError`."""
        with pytest.raises(ValueError, match="must not be empty"):
            get_histogram(np.array([]))

    def test_float_data_with_default_epsilon_yields_ten_bins_of_step_width(self):
        """Float data over [0, 1] with step 0.1 yields 10 bins spaced by step_size."""
        rng = np.random.default_rng(0)
        d = rng.uniform(0, 1, size=500)
        edges, _, _ = get_histogram(d, step_size=0.1, bounds=(0, 1))
        assert len(edges) == 10
        assert np.allclose(np.diff(edges), 0.1)

    def test_epsilon_one_reproduces_previous_inclusive_bin_count(self):
        """`epsilon=1` reproduces the previous unconditional +1 bin-count formula."""
        rng = np.random.default_rng(0)
        d = rng.uniform(0, 1, size=500)
        edges, _, _ = get_histogram(d, step_size=0.1, bounds=(0, 1), epsilon=1)
        old_bins = int(np.floor((1 - 0 + 1) / 0.1))
        assert len(edges) == old_bins == 20

    def test_density_sums_to_one_and_counts_are_raw(self):
        """Density values sum to 1 and raw counts sum to the input size."""
        rng = np.random.default_rng(0)
        d = rng.uniform(0, 1, size=500)
        _, density, counts = get_histogram(d, step_size=0.1, bounds=(0, 1))
        assert np.isclose(density.sum(), 1.0)
        assert counts.sum() == len(d)
        assert not np.allclose(counts, density)

    def test_constant_data_collapses_to_a_single_bin(self):
        """Zero-span constant data still yields one bin via the `max(1, ...)` guard."""
        d = np.full(20, 3.0)
        edges, density, counts = get_histogram(d)
        assert len(edges) == 1
        assert density == [1.0]
        assert counts == [20]


class TestEstimatePointsPerBin:
    """Tests for `_estimate_points_per_bin`."""

    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            ("constant", 10.0),
            ("power", 10.0 * (50**0.6)),
            ("log", 10.0 * np.log10(50)),
            ("sqrt", 10.0 * np.sqrt(50)),
        ],
        ids=["constant", "power", "log", "sqrt"],
    )
    def test_each_method_matches_its_formula(self, method, expected):
        """Each supported method matches its closed-form scaling formula."""
        got = _estimate_points_per_bin(
            n_points=50, method=method, resolution=10.0, exponent=0.6
        )
        assert np.isclose(got, expected)

    def test_invalid_method_raises(self):
        """An unrecognized method raises `ValueError`."""
        with pytest.raises(ValueError, match="method must be one of"):
            _estimate_points_per_bin(
                n_points=50, method="bogus", resolution=10.0, exponent=0.6
            )


class TestEstimate2dGridSize:
    """Tests for `estimate_2d_grid_size`."""

    @pytest.mark.parametrize(
        "total_bounds",
        [(1000, 1000, 1010, 1010), (-1010, -1010, -1000, -1000)],
        ids=["positive_offset", "negative_origin"],
    )
    def test_translated_bounds_match_zero_origin_bounds(self, total_bounds):
        """A translated bounding box yields the same grid size as its zero-origin form.

        The negative-origin case discriminates the fixed clip bound: the old code
        clipped bin width/height to the raw coordinate (`total_bounds[2]`/`[3]`)
        instead of the span, so a negative-origin box made the clip upper bound
        negative and raised `ValueError` instead of returning `(2, 2)`.
        """
        zero_origin = estimate_2d_grid_size(50, (0, 0, 10, 10))
        translated = estimate_2d_grid_size(50, total_bounds)
        assert zero_origin == translated == (2, 2)

    def test_maintain_aspect_false_uses_span_ratio_for_a_2to1_span(self):
        """`maintain_aspect=False` scales bin width/height by the x:y span ratio."""
        kwargs = {"method": "constant", "resolution": 4.0}
        aspect_true = estimate_2d_grid_size(
            100, (0, 0, 20, 10), maintain_aspect=True, **kwargs
        )
        aspect_false = estimate_2d_grid_size(
            100, (0, 0, 20, 10), maintain_aspect=False, **kwargs
        )
        assert aspect_true == (8, 4)
        assert aspect_false == (5, 5)

    @pytest.mark.parametrize(
        ("n_points", "total_bounds"),
        [
            (0, (0, 0, 10, 10)),
            (-5, (0, 0, 10, 10)),
            (10, (0, 0, 0, 10)),
            (10, (0, 0, 10, 0)),
        ],
        ids=["zero_points", "negative_points", "zero_xspan", "zero_yspan"],
    )
    def test_non_positive_inputs_return_one_by_one(self, n_points, total_bounds):
        """Non-positive `n_points` or spatial span short-circuits to `(1, 1)`."""
        assert estimate_2d_grid_size(n_points, total_bounds) == (1, 1)

    def test_max_count_clips_the_target_points_per_bin(self):
        """A large `max_count` allows a bigger target count, coarsening the grid."""
        kwargs = {"method": "sqrt", "resolution": 100}
        clipped = estimate_2d_grid_size(10000, (0, 0, 100, 100), **kwargs)
        unclipped = estimate_2d_grid_size(
            10000, (0, 0, 100, 100), max_count=1_000_000, **kwargs
        )
        assert clipped == (4, 4)
        assert unclipped == (1, 1)

    def test_min_count_clips_the_target_points_per_bin(self):
        """Raising `min_count` forces a coarser (fewer-bin) grid."""
        kwargs = {"method": "constant", "resolution": 0.5}
        default_min = estimate_2d_grid_size(100000, (0, 0, 1000, 1000), **kwargs)
        raised_min = estimate_2d_grid_size(100000, (0, 0, 1000, 1000), min_count=5, **kwargs)
        assert default_min == (317, 317)
        assert raised_min == (142, 142)

    @pytest.mark.parametrize(
        "method",
        ["constant", "power", "log", "sqrt"],
        ids=["constant", "power", "log", "sqrt"],
    )
    def test_each_valid_method_returns_positive_bin_counts(self, method):
        """Every supported method produces a valid positive-integer grid size."""
        nx, ny = estimate_2d_grid_size(500, (0, 0, 100, 50), method=method)
        assert nx > 0
        assert ny > 0

    def test_invalid_method_raises(self):
        """An unrecognized method propagates `ValueError`."""
        with pytest.raises(ValueError, match="method must be one of"):
            estimate_2d_grid_size(500, (0, 0, 100, 50), method="bogus")


class TestRelativeError:
    """Tests for `relative_error`."""

    def test_near_zero_denominator_is_floored(self):
        """A near-zero reference value uses the `1e-10` floor as the denominator."""
        x = np.array([0.0, 1.0])
        y = np.array([1e-12, 1.0])
        result = relative_error(x, y)
        assert np.allclose(result, [0.01, 0.0])


class TestAverageDegree:
    """Tests for `_average_degree`."""

    def test_larger_bandwidth_increases_average_degree(self):
        """A wider kernel bandwidth increases the average kernelized degree."""
        rng = np.random.default_rng(42)
        pts = rng.uniform(0, 10, size=(30, 2))
        adj = cdist(pts, pts)
        assert _average_degree(adj, 0.5) < _average_degree(adj, 5.0)


class TestChooseBandwidth:
    """Tests for `choose_bandwidth`."""

    @pytest.fixture
    def distance_matrix(self):
        """A symmetric pairwise-distance matrix with a zero diagonal."""
        rng = np.random.default_rng(42)
        pts = rng.uniform(0, 10, size=(30, 2))
        return cdist(pts, pts)

    def test_converges_within_tolerance_of_target_degree(self, distance_matrix):
        """Bisection converges to a bandwidth whose average degree is within `tol`."""
        tol = 1e-2
        bandwidth = choose_bandwidth(distance_matrix, k_target=5.0, tol=tol)
        assert abs(_average_degree(distance_matrix, bandwidth) - 5.0) <= tol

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

    def test_non_positive_bracket_doubles_b_hi_before_searching(self, distance_matrix):
        """`b_hi <= b_lo` is widened to `2 * b_lo` before bisection starts."""
        bandwidth = choose_bandwidth(
            distance_matrix, k_target=5.0, b_lo=1.0, b_hi=1.0, tol=1e-2
        )
        assert abs(_average_degree(distance_matrix, bandwidth) - 5.0) <= 1e-2

    def test_unbracketable_target_raises_value_error(self, distance_matrix):
        """A tiny `b_hi` that cannot reach a huge `k_target` raises `ValueError`."""
        with pytest.raises(ValueError, match=r"b_lo.*b_hi"):
            choose_bandwidth(distance_matrix, k_target=1e6, b_lo=1e-6, b_hi=1e-5, tol=1e-2)


class TestClusterMeans:
    """Tests for `cluster_means`."""

    def test_matches_pandas_groupby_mean_with_noncontiguous_labels(self):
        """Cluster means match `pandas.groupby(...).mean()` for non-contiguous labels."""
        rng = np.random.default_rng(7)
        z = rng.normal(size=(9, 3))
        labels = np.array([5, 5, 5, 10, 10, 20, 20, 20, 20])
        means = cluster_means(z, labels)
        expected = pd.DataFrame(z).groupby(labels).mean().to_numpy()
        assert np.allclose(means, expected)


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
            (sparse_group_mean, "rejects_zero", [[np.nan, 3], [4, 5], [np.nan, np.nan]]),
            (sparse_group_any, "rejects_zero", [[False, True], [True, True], [False, False]]),
            (sparse_group_all, "rejects_zero", [[False, True], [True, True], [False, False]]),
            (sparse_group_min, "rejects_zero", [[np.nan, 3], [4, 5], [np.nan, np.nan]]),
            (sparse_group_max, "rejects_zero", [[np.nan, 3], [4, 5], [np.nan, np.nan]]),
            (sparse_group_count, "keeps_zero", [[2, 2], [2, 1], [0, 0]]),
            (sparse_group_sum, "keeps_zero", [[2, 3], [5, 0], [0, 0]]),
            (sparse_group_mean, "keeps_zero", [[1, 1.5], [2.5, 0], [np.nan, np.nan]]),
            (sparse_group_any, "keeps_zero", [[True, True], [True, False], [False, False]]),
            (sparse_group_all, "keeps_zero", [[False, False], [True, False], [False, False]]),
            (sparse_group_min, "keeps_zero", [[0, 0], [1, 0], [np.nan, np.nan]]),
            (sparse_group_max, "keeps_zero", [[2, 3], [4, 0], [np.nan, np.nan]]),
        ],
    )
    def test_reducer_reads_entries_by_predicate_when_block_holds_zeros_and_rejects(
        self, reducer, predicate, expected
    ):
        """Implicit zeros follow the predicate at zero; a rejected stored value is no zero."""
        # rows 0-1 are group 0, rows 2-3 group 1, row 4 names no group, group 2 owns no row
        block = csr_array(
            np.array([[2.0, 0.0], [0.0, 3.0], [4.0, 5.0], [1.0, 0.0], [9.0, 9.0]])
        )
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
        ("members", "expected"),
        [
            (
                np.ma.masked_array([1, 2, 3, 4, 5], mask=[0, 1, 0, 0, 0]),
                [[1, None, 5], [], [3]],
            ),
            (
                ak.Array([[1.0, 2.0], [], [3.0, None], [9.0], [4.0]]),
                [[1.0, 2.0, 4.0], [], [3.0, None]],
            ),
            (
                np.ma.masked_array(np.arange(10).reshape(5, 2)),
                [[[0, 1], [2, 3], [8, 9]], [], [[4, 5]]],
            ),
        ],
        ids=["flat", "pooled", "block"],
    )
    def test_members_follow_codes_when_a_row_names_no_group(self, members, expected):
        """Codes ``0, 0, 2, -1, 0`` over three groups: row 3 drops and group 1 stays empty."""
        out = nest_by_group(members, np.array([0, 0, 2, -1, 0]), 3)
        assert isinstance(out, ak.Array)
        assert out.to_list() == expected  # pylint: disable=no-member
