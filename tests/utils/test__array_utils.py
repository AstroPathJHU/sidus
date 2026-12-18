"""Test array utility functions."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array

from sidus.utils._array_utils import (
    _awkward_mask_like,
    _check_awkward_compatibility,
    _get_awkward_field_from_iter,
    explode,
    fill_mask,
    fill_missing,
    is_missing,
    list_lengths,
    to_masked_numeric,
)


class TestAwkwardUtilities:
    """Awkward helpers build masks, read nested ``obsm`` fields, and compare layouts."""

    @pytest.mark.parametrize(
        ("rows", "field", "include", "expected"),
        [
            ([[{"a": 1}], [{"a": 2}, {"a": 3}]], "a", True, [[True], [True, True]]),
            ([[1, 2], [3]], None, False, [[False, False], [False]]),
        ],
        ids=["field-include", "whole-array-exclude"],
    )
    def test_mask_matches_ragged_shape_when_built(self, rows, field, include, expected):
        """The mask takes the ragged shape of ``field``, or of the whole array without one."""
        result = _awkward_mask_like(ak.Array(rows), field=field, include=include)

        assert result.to_list() == expected  # pylint: disable=no-member

    def test_field_path_reads_nested_values_when_given_table_or_array(self, adata_awkward):
        """A ``:``-joined or listed path reads an ``obsm`` entry or a given array's field."""
        awk = adata_awkward.obsm["awk"]
        a_values = [[None], [None, None], [4, 5, None], []]
        whole = _get_awkward_field_from_iter("awk", table=adata_awkward)

        assert whole.to_list() == awk.to_list()
        assert _get_awkward_field_from_iter("awk:a", table=adata_awkward).to_list() == a_values
        b_values = _get_awkward_field_from_iter(["awk", "b"], table=adata_awkward).to_list()
        assert b_values == [[None], [2, None], [None, None, 3], []]
        assert _get_awkward_field_from_iter("a", array=awk).to_list() == a_values

    def test_field_path_raises_when_source_or_field_invalid(self, adata_awkward):
        """Neither or both sources, a missing ``obsm`` key, or a missing field raises."""
        awk = adata_awkward.obsm["awk"]

        with pytest.raises(ValueError, match="provide either a table or an array"):
            _get_awkward_field_from_iter("missing")
        with pytest.raises(ValueError, match="provide either a table or an array"):
            _get_awkward_field_from_iter("awk:a", table=adata_awkward, array=awk)
        with pytest.raises(KeyError, match="Field was not found"):
            _get_awkward_field_from_iter("missing", table=adata_awkward)
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _get_awkward_field_from_iter("missing", array=awk)
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _get_awkward_field_from_iter("awk:missing", table=adata_awkward)

    def test_arrays_compatible_when_row_lengths_match(self):
        """Arrays are compatible when their row lengths match, whatever their layout class."""
        left = ak.Array([[1, 2], [3], []])

        assert _check_awkward_compatibility([left, ak.Array([[4, 5], [6], []])]) is True
        assert _check_awkward_compatibility([left, ak.Array([[4], [6, 7], []])]) is False
        list_array = ak.Array([[4, 5], [6], []])[[0, 1, 2]]
        assert _check_awkward_compatibility([left, list_array]) is True


class TestMissingValues:
    """A dense read marks a missing entry with a mask, a ragged read with ``None``."""

    def test_stored_nan_missing_but_kept_when_filled(self):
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
        """A masked entry or ``None`` element fills ``False``; a dense mask returns plain."""
        masked = fill_mask(np.ma.masked_array([True, True], mask=[False, True]))
        ragged = fill_mask(ak.Array([[True, None], [None]]))
        assert (type(masked), masked.dtype) == (np.ndarray, bool)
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

    @pytest.mark.parametrize(
        ("rows", "stored", "elements", "dtype"),
        [
            ([[], [-2, 2**31 - 1]], np.int32, [-2, 2**31 - 1], "Int32"),
            ([[200], [None, 7]], np.uint8, [200, pd.NA, 7], "UInt8"),
            ([[1.5, np.nan], [None]], np.float64, [1.5, pd.NA, pd.NA], "Float64"),
            ([[1.5, None], [2.5]], np.float16, [1.5, pd.NA, 2.5], "Float32"),
            ([[True, None], [False]], np.bool_, [True, pd.NA, False], "boolean"),
        ],
        ids=["int32", "uint8", "float-nan", "float16", "bool"],
    )
    def test_ragged_numbers_keep_dtype_when_exploded(self, rows, stored, elements, dtype):
        """Numbers keep their dtype as nullable, ``float16`` widened to ``Float32``.

        A ``None`` or a float ``NaN`` is ``NA``.
        """
        values = ak.values_astype(ak.Array(rows), stored)
        out = explode(values, list_lengths(values))
        pd.testing.assert_extension_array_equal(out, pd.array(elements, dtype=dtype))

    def test_ragged_numbers_view_store_read_only_when_exploded(self):
        """Exploded numbers share the store's buffer, and a write through them raises."""
        store = ak.to_packed(ak.Array([[1, 2], [3]]))
        out = explode(store, list_lengths(store))
        #
        assert np.shares_memory(out.to_numpy(), ak.to_numpy(ak.flatten(store, axis=1)))
        with pytest.raises(ValueError, match="read-only"):
            out[0] = 9

    @pytest.mark.parametrize("sliced", [False, True], ids=["whole", "sliced"])
    @pytest.mark.parametrize(
        ("rows", "elements"),
        [
            ([["a", "a\x00"], None, [], ["", "é"]], ["a", "a\x00", "", "é"]),
            ([["b\x00", None], ["x\x00y", "b"]], ["b\x00", pd.NA, "x\x00y", "b"]),
        ],
        ids=["strings", "strings-with-missing-records"],
    )
    def test_ragged_strings_keep_each_value_when_exploded(self, rows, elements, sliced):
        """Strings keep every NUL, read from a store's start or past a sliced-off row.

        A ``None`` element is ``NA``; a ``None`` list adds none.
        """
        values = ak.Array([["lead"], *rows])[1:] if sliced else ak.Array(rows)
        expected = pd.array(elements, dtype="string[pyarrow]")
        out = explode(values, list_lengths(values))
        pd.testing.assert_extension_array_equal(out, expected)

    def test_gathered_strings_match_packed_when_exploded_across_chunks(self):
        """Strings gathered by a ragged index explode as their packed copy, ``None`` ``NA``."""
        vocabulary = ["", "a", "a\x00", "é☃", "\x00b"]
        n_gathered = 40_000  # more than one chunk of ``_STRINGS_PER_GATHER`` (1 << 15)
        positions = [None if i % 7 == 0 else i % 5 for i in range(n_gathered)]
        gathered = ak.Array([vocabulary])[ak.Array([positions])]
        kept = [None if p is None else vocabulary[p] for p in positions]
        expected = pd.array(kept, dtype="string[pyarrow]")
        #
        counts = list_lengths(gathered)
        packed = explode(ak.to_packed(gathered), counts)
        pd.testing.assert_extension_array_equal(explode(gathered, counts), expected)
        pd.testing.assert_extension_array_equal(packed, expected)


class TestToMaskedNumeric:
    """Any array becomes numeric, each missing entry masked or ``None``."""

    @pytest.mark.parametrize(
        ("build", "values", "stored", "first", "dtype"),
        [
            (np.array, [2.5, np.nan], "float32", 2.5, np.float64),
            (pd.array, [3, None], "Int32", 3, np.int32),
            (pd.Series, ["a", None], "category", 0, np.int8),
            (np.array, ["a", None], object, 0, np.int8),
        ],
        ids=["float", "nullable-int", "categorical", "strings"],
    )
    def test_dense_masked_numeric_when_converted(self, build, values, stored, first, dtype):
        """A float widens to ``float64``; a non-numeric array keeps only its presence."""
        out = to_masked_numeric(build(values, dtype=stored))
        assert (out.dtype, out[0]) == (dtype, first)
        np.testing.assert_array_equal(np.ma.getmaskarray(out), [False, True])

    def test_ragged_keeps_lists_and_sparse_passes_when_converted(self):
        """A ragged array keeps its lists, missing elements ``None``; sparse is as stored."""
        out = to_masked_numeric(ak.Array([[1.0, None], [], [np.nan]]))
        assert ak.to_list(out) == [[1.0, None], [], [None]]
        block = csr_array(np.eye(2))
        assert to_masked_numeric(block) is block
