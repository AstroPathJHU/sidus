"""Tests for math utilities."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array
from scipy.spatial.distance import cdist

from sidus.logging.exceptions import GroupedReductionError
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
    reduce_groups,
    relative_error,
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


class TestReduceGroups:
    """Tests for `reduce_groups` over masked, ragged, and sparse members."""

    # each cell's present members under codes 0, 0, 2, -1, 0 over three groups
    #   flat:            g0 {0, 5};                   g1 none; g2 {3}
    #   pooled:          g0 {0, 1, 5};                g1 none; g2 {3}
    #   block or sparse: g0 c0 {0, 2, 4}, c1 {1, 5};  g1 none; g2 c0 {3}, c1 none
    @pytest.mark.parametrize(
        ("op", "kind", "expected"),
        [
            ("count", "flat", [[2], [0], [1]]),
            ("sum", "flat", [[5], [0], [3]]),
            ("mean", "flat", [[2.5], [np.nan], [3]]),
            ("any", "flat", [[True], [False], [True]]),
            ("all", "flat", [[False], [False], [True]]),
            ("min", "flat", [[0], [np.nan], [3]]),
            ("max", "flat", [[5], [np.nan], [3]]),
            ("count", "pooled", [[3], [0], [1]]),
            ("sum", "pooled", [[6], [0], [3]]),
            ("mean", "pooled", [[2], [np.nan], [3]]),
            ("any", "pooled", [[True], [False], [True]]),
            ("all", "pooled", [[False], [False], [True]]),
            ("min", "pooled", [[0], [np.nan], [3]]),
            ("max", "pooled", [[5], [np.nan], [3]]),
            ("count", "block", [[3, 2], [0, 0], [1, 0]]),
            ("sum", "block", [[6, 6], [0, 0], [3, 0]]),
            ("mean", "block", [[2, 3], [np.nan, np.nan], [3, np.nan]]),
            ("any", "block", [[True, True], [False, False], [True, False]]),
            ("all", "block", [[False, True], [False, False], [True, False]]),
            ("min", "block", [[0, 1], [np.nan, np.nan], [3, np.nan]]),
            ("max", "block", [[4, 5], [np.nan, np.nan], [3, np.nan]]),
            ("count", "sparse", [[3, 2], [0, 0], [1, 0]]),
            ("sum", "sparse", [[6, 6], [0, 0], [3, 0]]),
            ("mean", "sparse", [[2, 3], [np.nan, np.nan], [3, np.nan]]),
            ("any", "sparse", [[True, True], [False, False], [True, False]]),
            ("all", "sparse", [[False, True], [False, False], [True, False]]),
            ("min", "sparse", [[0, 1], [np.nan, np.nan], [3, np.nan]]),
            ("max", "sparse", [[4, 5], [np.nan, np.nan], [3, np.nan]]),
        ],
        ids=[
            *["count-flat", "sum-flat", "mean-flat", "any-flat", "all-flat", "min-flat"],
            *["max-flat", "count-pooled", "sum-pooled", "mean-pooled", "any-pooled"],
            *["all-pooled", "min-pooled", "max-pooled", "count-block", "sum-block"],
            *["mean-block", "any-block", "all-block", "min-block", "max-block"],
            *["count-sparse", "sum-sparse", "mean-sparse", "any-sparse", "all-sparse"],
            *["min-sparse", "max-sparse"],
        ],
    )
    def test_missing_member_reaches_no_cell_when_rows_scatter(self, op, kind, expected):
        """A masked, ``None``, or ``NaN`` member and row 3, naming no group, reach no cell.

        The sparse block's ``0`` at ``[0, 0]`` is an implicit zero, present like the dense one.
        """
        block = [[0.0, 1.0], [2.0, 9.0], [3.0, np.nan], [9.0, 9.0], [4.0, 5.0]]
        stored = [[0.0, 1.0], [2.0, np.nan], [3.0, np.nan], [9.0, 9.0], [4.0, 5.0]]
        members = {
            "flat": np.ma.masked_array([0, 2, 3, 4, 5], mask=[0, 1, 0, 0, 0]),
            "pooled": ak.Array([[0.0, 1.0], [], [3.0, None], [9.0], [5.0, np.nan]]),
            "block": np.ma.masked_array(block, mask=[[0, 0], [0, 1], [0, 0], [0, 0], [0, 0]]),
            "sparse": csr_array(np.array(stored)),
        }[kind]
        with refuse_densify():
            out = reduce_groups(op, members, np.array([0, 0, 2, -1, 0]), 3)
        np.testing.assert_array_equal(out, np.array(expected))

    # each cell's present entries, by predicate
    #   `v > 2`:       g0 c0 {},     c1 {3};    g1 c0 {4},    c1 {5};    g2 none
    #   `v != 5`:      g0 c0 {2, 0}, c1 {0, 3}; g1 c0 {4, 1}, c1 {0};    g2 none
    @pytest.mark.parametrize("store", [np.ma.masked_array, csr_array], ids=["dense", "sparse"])
    @pytest.mark.parametrize(
        ("op", "predicate", "expected"),
        [
            ("count", "rejects_zero", [[0, 1], [1, 1], [0, 0]]),
            ("sum", "rejects_zero", [[0, 3], [4, 5], [0, 0]]),
            ("any", "rejects_zero", [[False, True], [True, True], [False, False]]),
            ("min", "rejects_zero", [[np.nan, 3], [4, 5], [np.nan, np.nan]]),
            ("count", "keeps_zero", [[2, 2], [2, 1], [0, 0]]),
        ],
        ids=[
            "count-rejects-zero",
            "sum-rejects-zero",
            "any-rejects-zero",
            "min-rejects-zero",
            "count-keeps-zero",
        ],
    )
    def test_zero_follows_predicate_when_block_has_zeros(self, store, op, predicate, expected):
        """A zero, implicit or dense, is present when ``present`` keeps it; so is a value."""
        # rows 0-1 are group 0, rows 2-3 group 1, row 4 names no group, group 2 owns no row
        rows = [[2.0, 0.0], [0.0, 3.0], [4.0, 5.0], [1.0, 0.0], [9.0, 9.0]]
        block, codes = store(np.array(rows)), np.array([0, 0, 1, 1, -1])
        present = {
            "rejects_zero": lambda values: values > 2,
            "keeps_zero": lambda values: values != 5,
        }[predicate]
        with refuse_densify():
            out = reduce_groups(op, block, codes, 3, present=present)
        np.testing.assert_array_equal(out, np.array(expected))

    # each cell's present values under codes 0, 0, 2, -1, 0, a repeated value counting once
    #   flat:   g0 {1, 1};                   g1 none; g2 {4}
    #   pooled: g0 {1, 2, 1, 1};             g1 none; g2 {4}
    #   block:  g0 c0 {1, 1, 2}, c1 {3, 3};  g1 none; g2 c0 {4}, c1 {0}
    #   large:  g0 {1, 2**62, 2**62};        g1 none; g2 {4}, a value near the int64 limit
    #           counting once like any other
    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            ("flat", [[1], [0], [1]]),
            ("pooled", [[2], [0], [1]]),
            ("block", [[2, 1], [0, 0], [1, 1]]),
            ("large", [[2], [0], [1]]),
        ],
        ids=["flat", "pooled", "block", "codes-past-2-to-the-62"],
    )
    def test_distinct_count_ignores_repeats_when_rows_scatter(self, kind, expected):
        """A repeated code counts once; a missing code and the unnamed row reach no cell."""
        block = [[1, 3], [1, 3], [4, 0], [9, 9], [2, 3]]
        members = {
            "flat": np.ma.masked_array([1, 1, 4, 2, 7], mask=[0, 0, 0, 0, 1]),
            "pooled": ak.Array([[1, 2], [], [4, None], [2], [1, 1]]),
            "block": np.ma.masked_array(block, mask=[[0, 0], [0, 1], [0, 0], [0, 0], [0, 0]]),
            "large": np.ma.masked_array([1, 2**62, 4, 2, 2**62]),
        }[kind]
        out = reduce_groups("nunique", members, np.array([0, 0, 2, -1, 0]), 3)
        np.testing.assert_array_equal(out, np.array(expected), strict=True)

    @pytest.mark.parametrize(
        ("build", "values", "stored", "op", "expected"),
        [
            (np.array, [2.5, np.nan], "float32", "count", 1),
            (np.array, [2.5, np.nan], "float32", "sum", 2.5),
            (pd.array, [3, None], "Int32", "count", 1),
            (pd.array, [3, None], "Int32", "sum", 3),
            (pd.Series, ["a", None], "category", "count", 1),
            (np.array, ["a", None], object, "count", 1),
        ],
        ids=[
            *["float-count", "float-sum", "nullable-int-count", "nullable-int-sum"],
            *["categorical-count", "strings-count"],
        ],
    )
    def test_read_reduces_as_stored_when_the_caller_converts_nothing(
        self, build, values, stored, op, expected
    ):
        """A float, nullable, categorical, or object read reduces as the engine holds it."""
        members = build(values, dtype=stored)
        out = reduce_groups(op, members, np.zeros(len(values), dtype=np.intp), 1)
        assert out[0, 0] == expected

    def test_distinct_count_is_refused_when_members_are_a_sparse_block(self):
        """A sparse block's implicit zeros carry no code to count."""
        with pytest.raises(GroupedReductionError, match="sparse block"):
            reduce_groups("nunique", csr_array(np.eye(2)), np.array([0, 0]), 1)

    # 2**53 + 1 and 2**53 + 2 are exact only before a float64 cast or accumulator rounds
    # them; 2**24 + 1 is not a float32 and 2**62 + 2**62 wraps in int64, so a float32 or
    # int64 cell rounds or wraps unless it accumulates in float64
    @pytest.mark.parametrize("kind", ["flat", "pooled", "block", "sparse"])
    @pytest.mark.parametrize(
        ("op", "dtype", "values", "out_dt", "expected"),
        [
            ("sum", "int64", [2**53, 1], "int64", 9007199254740993),
            ("sum", "uint8", [200, 100], "int64", 300),
            ("sum", "uint64", [2**63 + 5, 1, 2], "float64", 9223372036854775808.0),
            ("sum", "uint64", [2**53, 1, 1], "float64", 9007199254740994.0),
            ("sum", "float32", [2.0**24, 1.0], "float64", 16777217.0),
            ("mean", "float32", [2.0**24, 1.0], "float64", 8388608.5),
            ("mean", "int64", [2**62, 2**62], "float64", 4611686018427387904.0),
        ],
        ids=[
            "int64",
            "uint8",
            "uint64-past-2-to-the-63",
            "uint64-exact-before-cast",
            "float32-sum",
            "float32-mean",
            "int64-mean",
        ],
    )
    def test_cell_is_exact_when_dtype_would_round_or_wrap(
        self, kind, op, dtype, values, out_dt, expected
    ):
        """A sum is exact in int64 or uint64; float32 and int64 cells accumulate in float64."""
        typed = np.array(values, dtype=dtype)
        members = {
            "flat": np.ma.masked_array(typed),
            "pooled": ak.unflatten(typed, 1),
            "block": np.ma.masked_array(typed[:, None]),
            "sparse": csr_array(typed[:, None]),
        }[kind]
        with refuse_densify():
            out = reduce_groups(op, members, np.zeros(len(values), dtype=np.intp), 1)
        assert out.dtype == out_dt
        assert out[0, 0] == expected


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
