"""Test array utility functions."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_array

from sidus.utils._array_utils import (
    _awkward_mask_like,
    _check_awkward_compatibility,
    _get_awkward_field_from_iter,
    _validate_awkward_field,
    explode,
    fill_mask,
    fill_missing,
    is_missing,
    list_lengths,
    to_masked_numeric,
)


class TestAwkwardUtilities:
    """Tests for the awkward utilities defined in the module.

    Includes tests for `_awkward_mask_like`, `_get_awkward_field_from_iter`,
    and `_check_awkward_compatibility`
    """

    @pytest.mark.parametrize(
        ("include", "expected"),
        [
            pytest.param(True, [[True, True], [True]], id="whole-array-include"),
            pytest.param(False, [[False, False], [False]], id="whole-array-exclude"),
        ],
    )
    def test_mask_without_field_matches_ragged_shape(self, include, expected):
        """Without a `field`, the mask matches the ragged shape of the whole array."""
        array = ak.Array([[1, 2], [3]])
        result = _awkward_mask_like(array, include=include)
        # pylint: disable=no-member
        assert result.to_list() == expected

    @pytest.mark.parametrize(
        ("include", "expected"),
        [
            pytest.param(True, [[True], [True, True]], id="field-include"),
            pytest.param(False, [[False], [False, False]], id="field-exclude"),
        ],
    )
    def test_mask_with_field_matches_field_ragged_shape(self, include, expected):
        """With a `field`, the mask matches the ragged shape of that field only."""
        array = ak.Array([[{"a": 1}], [{"a": 2}, {"a": 3}]])
        result = _awkward_mask_like(array, field="a", include=include)
        # pylint: disable=no-member
        assert result.to_list() == expected

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("awk:a", ([[None], [None, None], [4, 5, None], []])),
            (["awk", "b"], ([[None], [2, None], [None, None, 3], []])),
        ],
    )
    def test_get_awkward_field_from_iter_validates_table(self, adata_awkward, field, expected):
        """Getting a valid field from an awkward array should succeed."""
        result = _get_awkward_field_from_iter(field, table=adata_awkward)
        assert isinstance(result, ak.Array)
        assert result.to_list() == expected

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("a", ([[None], [None, None], [4, 5, None], []])),
            (["b"], ([[None], [2, None], [None, None, 3], []])),
        ],
    )
    def test_get_awkward_field_from_iter_validates_array(
        self, adata_awkward: AnnData, field, expected
    ):
        """Getting a valid field from an awkward array should succeed."""
        result = _get_awkward_field_from_iter(field, array=adata_awkward.obsm["awk"])
        assert isinstance(result, ak.Array)
        assert result.to_list() == expected

    def test_get_awkward_field_from_iter_single_field(self, adata_awkward):
        """Getting a single field from an awkward array should succeed."""
        result = _get_awkward_field_from_iter("awk", table=adata_awkward)
        assert isinstance(result, ak.Array)
        assert result.to_list() == adata_awkward.obsm["awk"].to_list()
        #
        result = _get_awkward_field_from_iter("a", array=adata_awkward.obsm["awk"])
        assert isinstance(result, ak.Array)
        assert result.to_list() == [[None], [None, None], [4, 5, None], []]

    def test_get_awkward_field_from_iter_raises_for_invalid_inputs(self, adata_awkward):
        """Getting an invalid field from an awkward array should raise."""
        # not array or table
        with pytest.raises(ValueError, match="provide either a table or an array"):
            _get_awkward_field_from_iter("missing")
        # both table and array provided
        with pytest.raises(ValueError, match="provide either a table or an array"):
            _get_awkward_field_from_iter(
                "awk:a", table=adata_awkward, array=adata_awkward.obsm["awk"]
            )
        # invalid entry point for table
        with pytest.raises(KeyError, match="Field was not found"):
            _get_awkward_field_from_iter("missing", table=adata_awkward)
        # field not in array
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _get_awkward_field_from_iter("missing", array=adata_awkward.obsm["awk"])

        # sub field not found
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _get_awkward_field_from_iter("awk:missing", table=adata_awkward)

    def test_validate_awkward_field_raises_for_invalid_field(self, adata_awkward):
        """Validating a field absent from the Awkward array raises KeyError directly."""
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _validate_awkward_field(adata_awkward.obsm["awk"], "missing")

    def test_equal_offsets_returns_true(self):
        """Two ragged arrays with identical row lengths are compatible."""
        left = ak.Array([[1, 2], [3], []])
        right = ak.Array([[4, 5], [6], []])
        assert _check_awkward_compatibility([left, right]) is True

    def test_different_counts_returns_false(self):
        """Two ragged arrays with different row lengths are incompatible."""
        left = ak.Array([[1, 2], [3], []])
        right = ak.Array([[4], [6, 7], []])
        assert _check_awkward_compatibility([left, right]) is False

    def test_layout_fast_path_is_used_for_matching_list_offset_arrays(self, mocker):
        """Equal-offset ListOffsetArray inputs skip the slower `ak.num` comparison."""
        spy = mocker.spy(ak, "num")
        left = ak.Array([[1, 2], [3], []])
        right = ak.Array([[4, 5], [6], []])

        assert _check_awkward_compatibility([left, right]) is True
        spy.assert_not_called()


class TestMissingValues:
    """A dense read marks a missing entry with a mask, a ragged read with ``None``."""

    def test_a_stored_nan_is_reported_missing_and_kept_when_missing_entries_are_filled(self):
        """``is_missing`` reports a stored ``NaN``; ``fill_missing`` fills only the others."""
        dense = np.ma.masked_array([1.0, 2.0, np.nan], mask=[False, True, False])
        np.testing.assert_array_equal(is_missing(dense), [False, True, True])
        np.testing.assert_array_equal(fill_missing(dense, 0.0), [1.0, 0.0, np.nan])
        #
        ragged = ak.Array([[1.0, None, np.nan], []])
        assert ak.to_list(is_missing(ragged)) == [[False, True, True], []]
        filled = fill_missing(ragged, 0.0)
        assert ak.to_list(ak.num(filled)) == [3, 0]
        np.testing.assert_array_equal(ak.to_numpy(ak.flatten(filled)), [1.0, 0.0, np.nan])

    def test_each_missing_entry_selects_nothing_when_a_mask_is_filled(self):
        """A masked entry or ``None`` element fills ``False``; a dense mask comes back plain."""
        plain = fill_mask(np.array([True, False]))
        masked = fill_mask(np.ma.masked_array([True, True], mask=[False, True]))
        ragged = fill_mask(ak.Array([[True, None], [None]]))
        assert (type(plain), type(masked)) == (np.ndarray, np.ndarray)
        assert masked.dtype == bool
        np.testing.assert_array_equal(plain, [True, False])
        np.testing.assert_array_equal(masked, [True, False])
        assert ak.to_list(ragged) == [[True, False], [False]]


class TestExplode:
    """A ragged array's lists set the element count every exploded array takes."""

    def test_flat_entries_repeat_and_ragged_flatten_when_exploded(self):
        """A ``None`` list has length ``0``; a ragged ``None`` element explodes to ``NA``."""
        ragged = ak.Array([[1, None], None, [], [3]])
        counts = list_lengths(ragged)
        np.testing.assert_array_equal(counts, [2, 0, 0, 1])
        #
        expected = pd.array([1, pd.NA, 3])
        pd.testing.assert_extension_array_equal(explode(ragged, counts), expected)
        flat = np.array(["a", "b", "c", "d"])
        np.testing.assert_array_equal(explode(flat, counts), ["a", "a", "d"])


class TestToMaskedNumeric:
    """Any array becomes numeric, each missing entry masked or ``None``."""

    @pytest.mark.parametrize(
        ("values", "first", "dtype"),
        [
            pytest.param(np.float32([2.5, np.nan]), 2.5, np.float64, id="float"),
            pytest.param(pd.array([3, pd.NA], dtype="Int32"), 3, np.int32, id="nullable-int"),
            pytest.param(pd.Series(pd.Categorical(["a", None])), 0, np.int8, id="categorical"),
            pytest.param(np.array(["a", None], dtype=object), 0, np.int8, id="strings"),
        ],
    )
    def test_dense_input_is_masked_where_missing_when_converted(self, values, first, dtype):
        """A float widens to ``float64``; a non-numeric array keeps only its presence."""
        out = to_masked_numeric(values)
        assert (out.dtype, out[0]) == (dtype, first)
        np.testing.assert_array_equal(np.ma.getmaskarray(out), [False, True])

    def test_ragged_keeps_lists_and_sparse_passes_when_converted(self):
        """A ragged array keeps its lists, each missing element ``None``; sparse is as stored."""
        out = to_masked_numeric(ak.Array([[1.0, None], [], [np.nan]]))
        assert ak.to_list(out) == [[1.0, None], [], [None]]
        block = csr_array(np.eye(2))
        assert to_masked_numeric(block) is block
