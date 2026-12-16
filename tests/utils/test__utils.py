"""Tests for general shared utility helpers."""

from dataclasses import dataclass

import dask
import dask.base
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from sidus.testing import refuse_compute
from sidus.utils._utils import (
    StratifiedSampler,
    _as_2d,
    _as_list,
    _column_to_category,
    _get_index_name,
    _get_std_label,
    _get_std_title,
    _is_discrete,
    _is_seq,
    _parse_dataclass_fields,
    _series_to_category,
    _unique_categories,
    number_groups,
    zero_padded_dataframe,
)


class TestGetStdLabelTitle:
    """A label id and title normalization tests."""

    def test_normalizes_label_when_extension_is_appended(self):
        """Whitespace is trimmed, inner spaces become underscores, the extension is added."""
        assert _get_std_label(" My Label ", "score") == "my_label_score"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("my_title", "My Title", id="underscored"),
            pytest.param("myTitle_ABC", "myTitle ABC", id="mixed-case-preserved"),
            pytest.param(123, "123", id="non-string"),
        ],
    )
    def test_formats_title_when_input_varies(self, value, expected):
        """Underscores become spaces; words already holding a capital letter are kept."""
        assert _get_std_title(value) == expected


class TestAs2d:
    """Tests for `_as_2d`."""

    @pytest.mark.parametrize(
        ("arr", "expected"),
        [(3, [3, 3]), ([3], [3, 3]), ([3, 4], [3, 4])],
        ids=["scalar", "one-element-list", "two-element-list-passthrough"],
    )
    def test_broadcasts_when_single_and_passes_through_otherwise(self, arr, expected):
        """Scalar and 1-element inputs repeat to length 2; 2-element inputs pass through."""
        assert _as_2d(arr).tolist() == expected

    def test_applies_dtype_when_given(self):
        """An explicit dtype is applied to the output array."""
        assert _as_2d(3, dtype=float).dtype == np.float64


class TestSequenceUtils:
    """Tests for internal python helper functions."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [([1, 2], True), ("abc", False), (b"abc", False), (np.array([1, 2]), False)],
        ids=["list", "str-excluded", "bytes-excluded", "ndarray-not-sequence"],
    )
    def test_is_sequence_when_list_like_and_not_text_or_array(self, value, expected):
        """Lists are sequences; strings, bytes, and arrays are not."""
        assert _is_seq(value) is expected

    @pytest.mark.parametrize(
        ("value", "allow_none", "expected"),
        [
            ("abc", False, ["abc"]),
            ("", False, [""]),
            ([1, 2], False, [1, 2]),
            ([], False, []),
            (None, False, []),
            (None, True, [None]),
        ],
        ids=["str", "empty-str", "list", "empty-list", "none", "none-allowed"],
    )
    def test_normalizes_to_list_when_value_varies(self, value, allow_none, expected):
        """Scalars wrap, sequences list, and None or empty gives [] or `[None]` if allowed."""
        assert _as_list(value, allow_none=allow_none) == expected


class TestSeriesToCategory:
    """`_series_to_category` converts a Series, or a DataFrame column, to a categorical."""

    @pytest.mark.parametrize(
        ("categories", "as_string", "cats", "expected"),
        [
            (None, True, ["1", "2"], ["2", "1", "2"]),
            ([2, 1], True, ["2", "1"], ["2", "1", "2"]),
            ([2, 1], False, [2, 1], [2, 1, 2]),
        ],
        ids=["ints-stringified", "explicit-ints-stringified", "explicit-ints-kept-numeric"],
    )
    def test_categorizes_series_when_options_vary(self, categories, as_string, cats, expected):
        """Categories sort unless given; values stringify unless `as_string` is off."""
        series = pd.Series([2, 1, 2])

        out = _series_to_category(series, categories=categories, as_string=as_string)

        assert out.cat.categories.tolist() == cats
        assert out.tolist() == expected

    @pytest.mark.parametrize(
        ("ordered", "expected_categories"),
        [
            pytest.param(False, ["a", "b"], id="unordered-sorted"),
            pytest.param(True, ["b", "a"], id="ordered-preserved"),
        ],
    )
    def test_sorts_a_categorical_only_when_unordered(self, ordered, expected_categories):
        """A categorical keeps its values and order flag; `categories` is ignored for it."""
        series = pd.Series(pd.Categorical(["b", "a"], categories=["b", "a"], ordered=ordered))

        out = _series_to_category(series, categories=["z"])

        assert out.cat.categories.tolist() == expected_categories
        assert out.tolist() == ["b", "a"]
        assert out.cat.ordered is ordered

    def test_selects_column_when_input_is_a_dataframe(self):
        """A DataFrame input converts the column named by `col`; a dask frame stays lazy."""
        df = pd.DataFrame({"x": ["a", "b"], "y": ["d", "c"]})
        ddf = dd.from_pandas(df, npartitions=2)

        out = _series_to_category(df, col="y")
        lazy = _series_to_category(ddf, col="y")

        assert out.cat.categories.tolist() == ["c", "d"]
        assert out.tolist() == ["d", "c"]
        assert isinstance(lazy, dd.Series)
        assert isinstance(lazy.dtype, pd.CategoricalDtype)
        assert lazy.compute().tolist() == ["d", "c"]

    @pytest.mark.parametrize("col", [None, "missing"], ids=["no-col", "unknown-col"])
    def test_raises_when_dataframe_column_cannot_be_resolved(self, col):
        """A DataFrame input needs `col` to name an existing column."""
        with pytest.raises(ValueError, match="Column name must be provided"):
            _series_to_category(pd.DataFrame({"x": ["a", "b"]}), col=col)


class TestColumnToCategory:
    """`_column_to_category` converts a DataFrame column in place."""

    def test_casts_column_in_place_when_options_are_given(self):
        """The named column is cast in place with the given categories and value form."""
        df = pd.DataFrame({"n": [2.0, 1.0]})

        _column_to_category(df, "n", categories=[2.0, 1.0], as_string=False)

        assert df["n"].cat.categories.tolist() == [2.0, 1.0]
        assert df["n"].tolist() == [2.0, 1.0]


class TestIsDiscrete:
    """`_is_discrete` classifies a column by dtype, then by cardinality."""

    @pytest.fixture
    def frame(self):
        """Sixty rows with string, categorical, few-unique, and many-unique columns."""
        return pd.DataFrame(
            {
                "text": ["b", None, "a", "b"] * 15,
                "cat": pd.Categorical(["x", "y", "x", "y"] * 15),
                "few": [1.0, 2.0, None, 1.0] * 15,
                "many": np.arange(60.0),
            }
        )

    @pytest.mark.parametrize(
        ("col", "discrete", "n", "n_dropna", "cats"),
        [
            pytest.param("text", True, 3, 2, ["a", "b"], id="string-dtype"),
            pytest.param("cat", True, 2, 2, ["x", "y"], id="categorical-dtype"),
            pytest.param("few", True, 3, 2, [1.0, 2.0], id="few-unique-numeric"),
            pytest.param("many", False, 60, 60, None, id="many-unique-numeric"),
        ],
    )
    def test_discrete_when_dtype_or_few_uniques(self, frame, col, discrete, n, n_dropna, cats):
        """Dtype then cardinality settle discreteness; nulls count unless dropped."""
        out = _is_discrete(frame, col=col, return_n=True, return_categories=True, dropna=True)

        assert _is_discrete(frame, col=col) is discrete
        assert _is_discrete(frame, col=col, return_n=True) == (discrete, n)
        assert out == (discrete, n_dropna, cats)

    def test_computes_dask_graph_once_when_column_is_numeric(self, frame, mocker):
        """A dask column computes only when numeric, once, with uniques capped at `nunique`."""
        ddf = dd.from_pandas(frame, npartitions=2)
        # dtype settles discreteness without executing the graph
        with dask.config.set(scheduler=refuse_compute):
            assert _is_discrete(ddf, col="text") is True
            assert _is_discrete(ddf, col="cat") is True
        # a numeric column resolves count and categories in one execution
        spy = mocker.spy(dask.base, "compute")
        out = _is_discrete(ddf, col="few", return_n=True, return_categories=True, dropna=True)
        assert out == (True, 2, [1.0, 2.0])
        assert spy.call_count == 1
        # a continuous column reports at most `nunique` uniques and no categories
        out = _is_discrete(ddf, col="many", nunique=50, return_n=True, return_categories=True)
        assert out == (False, 50, None)


class TestUniqueCategories:
    """`_unique_categories` returns present values in an order that ignores row layout."""

    def test_orders_values_by_value_when_row_layout_varies(self):
        """Forward, reversed, and partitioned rows give the same category order."""
        frame = pd.DataFrame({"g": ["b", "a", "c", "b"]})
        layouts = [frame, frame.iloc[::-1], dd.from_pandas(frame, npartitions=3)]

        assert [_unique_categories(layout, "g") for layout in layouts] == [["a", "b", "c"]] * 3

    def test_keeps_the_declared_order_when_the_series_is_categorical(self):
        """A categorical series follows its dtype's category order, eagerly and lazily."""
        series = pd.Series(pd.Categorical(["b", "a", "c"], categories=["c", "b", "a"]))

        assert _unique_categories(series) == ["c", "b", "a"]
        assert _unique_categories(dd.from_pandas(series, npartitions=2)) == ["c", "b", "a"]

    def test_places_missing_values_last_unless_dropped(self):
        """A missing value sorts last and `dropna` removes it."""
        series = pd.Series([2.0, None, 1.0])
        kept = _unique_categories(series)

        assert kept[:2] == [1.0, 2.0]
        assert np.isnan(kept[2])
        assert _unique_categories(series, dropna=True) == [1.0, 2.0]

    def test_caps_dask_values_when_limit_is_given(self):
        """A dask series yields at most `limit` values; without one it reads them all."""
        ddf = dd.from_pandas(pd.DataFrame({"g": np.arange(6)}), npartitions=2)

        assert _unique_categories(ddf, "g", limit=4) == [0, 1, 2, 3]
        assert _unique_categories(ddf, "g") == [0, 1, 2, 3, 4, 5]


class TestNumberGroups:
    """`number_groups` numbers each row's key tuple and reads the key relation."""

    def test_codes_follow_first_sight_when_keys_compose(self):
        """Codes follow first sight; keys keep dtype and categories, unobserved ``NK`` too."""
        categories = ["NK", "B", "T"]
        cells = pd.Categorical(["T", "B", "T", "B", "T"], categories=categories)
        cell = pd.Series(cells, index=[9, 8, 7, 6, 5])
        locus = pd.array(["TRB", "TRA", "TRA", "TRA", "TRB"], dtype="string[pyarrow]")
        keys = {"cell": cell, "locus": locus, "n": np.array([1, 1, 1, 2, 1])}
        codes, relation = number_groups(keys)
        cell_kept = pd.Categorical(["T", "B", "T", "B"], categories=categories)
        locus_kept = pd.array(["TRB", "TRA", "TRA", "TRA"], dtype="string[pyarrow]")
        expected = pd.DataFrame({"cell": cell_kept, "locus": locus_kept, "n": [1, 1, 1, 2]})

        np.testing.assert_array_equal(codes, [0, 1, 2, 3, 0])
        pd.testing.assert_frame_equal(relation, expected)

    @pytest.mark.parametrize(
        ("values", "dtype", "codes", "group_kept", "m_kept"),
        [
            ([None, 1, 2, 1], "Int64", [-1, 0, 1, 0], [1, 2], [1, 2]),
            ([None, "x", "y", "x"], "category", [-1, 0, 1, 0], [1, 2], ["x", "y"]),
            ([None, "x", "y", "x"], "string[pyarrow]", [-1, 0, 1, 0], [1, 2], ["x", "y"]),
            ([None, None, None, None], "Int64", [-1, -1, -1, -1], [], []),
        ],
        ids=["nullable-na", "category-without-code", "exploded-none", "every-row-missing"],
    )
    def test_row_has_no_group_when_key_missing(self, values, dtype, codes, group_kept, m_kept):
        """Row 0, whose ``m`` is missing, numbers ``-1`` and leaves ``0`` to the next row."""
        m = pd.array(values, dtype=dtype)
        out, relation = number_groups({"m": m, "group": np.array([2, 1, 2, 1])})
        group = np.array(group_kept, dtype=np.int64)
        expected = pd.DataFrame({"m": pd.array(m_kept, dtype=m.dtype), "group": group})

        np.testing.assert_array_equal(out, codes)
        pd.testing.assert_frame_equal(relation, expected)

    @pytest.mark.parametrize(
        ("values", "codes", "kept", "dtype"),
        [
            ([0, 0, 6, 9], [0, -1, 1, 2], [0, 6, 9], "Int64"),
            ([True, True, False, True], [0, -1, 1, 0], [True, False], "boolean"),
            # 2**53 + 1 is not a float64, so the keys stay apart and exact only unwidened
            ([2**53, 2**53, 2**53 + 1, 2**53], [0, -1, 1, 0], [2**53, 2**53 + 1], "Int64"),
            ([2**63, 2**63, 2**63 + 1, 2**63], [0, -1, 1, 0], [2**63, 2**63 + 1], "UInt64"),
        ],
        ids=["integer", "boolean", "integer-past-2-to-the-53", "uint64-past-2-to-the-63"],
    )
    def test_masked_entry_takes_no_group_when_value_is_seen(self, values, codes, kept, dtype):
        """Row 1's masked entry numbers ``-1`` though row 0 holds it; the key is nullable."""
        var1 = np.ma.masked_array(values, mask=[False, True, False, False])
        out, relation = number_groups({"var1": var1})
        expected = pd.DataFrame({"var1": pd.array(kept, dtype=dtype)})

        np.testing.assert_array_equal(out, codes)
        pd.testing.assert_frame_equal(relation, expected)

    def test_codes_stay_distinct_when_packing_would_overflow(self):
        """65 keys multiply past ``2**63``; rows 0 and 1 differ in ``k0``, missing in row 4."""
        rest = {f"k{at}": np.array([5, 5, 6, 5, 5]) for at in range(1, 65)}
        codes, relation = number_groups({"k0": np.array([0, 1, 0, 1, np.nan]), **rest})
        kept = {f"k{at}": [5, 5, 6] for at in range(1, 65)}
        expected = pd.DataFrame({"k0": [0.0, 1.0, 0.0], **kept})

        np.testing.assert_array_equal(codes, [0, 1, 2, 1, -1])
        pd.testing.assert_frame_equal(relation, expected)


class TestGetIndexName:
    """Tests for `_get_index_name`."""

    def test_returns_named_levels_when_index_is_a_multiindex(self):
        """Only named MultiIndex levels are returned; unnamed levels are dropped."""
        index = pd.MultiIndex.from_tuples([(1, "a")], names=["sample", None])
        df = pd.DataFrame({"v": [1]}, index=index)

        assert _get_index_name(df) == ["sample"]

    def test_returns_index_name_when_frame_is_dask(self):
        """A Dask DataFrame's single index name is returned."""
        df = pd.DataFrame({"v": [1, 2]}, index=pd.Index([0, 1], name="obs_id"))
        ddf = dd.from_pandas(df, npartitions=1)

        assert _get_index_name(ddf) == ["obs_id"]


@dataclass
class _DataclassFields:
    """Small dataclass used to exercise field parsing."""

    name: str
    count: int = 0


class _PydanticFields(BaseModel):
    """Small Pydantic model used to exercise field parsing."""

    name: str
    enabled: bool = False


@dataclass
class _DataclassWithKwargsField:
    """Small dataclass whose own field is literally named `kwargs`."""

    name: str
    kwargs: dict | None = None


class TestParseDataclassFields:
    """Tests for `_parse_dataclass_fields`."""

    @pytest.mark.parametrize(
        ("cls", "given", "fields", "extras"),
        [
            (_DataclassFields, {"tint": 1, "kwargs": {"size": 4}}, {}, {"tint": 1, "size": 4}),
            (_PydanticFields, {"enabled": True}, {"enabled": True}, {}),
        ],
        ids=["dataclass", "pydantic"],
    )
    def test_splits_fields_from_extras_when_class_varies(self, cls, given, fields, extras):
        """Fields are kept and other values, provided kwargs flattened in, are collected."""
        parsed = _parse_dataclass_fields(cls, {"name": "sample", **given})

        assert parsed == {"name": "sample", **fields, "kwargs": extras}

    def test_merges_extras_when_a_field_is_named_kwargs(self):
        """A dataclass field literally named `kwargs` absorbs remaining unrecognized values."""
        given = {"name": "sample", "kwargs": {"kwargs": {"nested": 1}, "extra": 2}}

        parsed = _parse_dataclass_fields(_DataclassWithKwargsField, given)

        assert parsed == {"name": "sample", "kwargs": {"nested": 1, "extra": 2}}

    def test_keeps_named_extra_and_raises_on_others_when_strict(self):
        """Strict parsing keeps the configured extra field and rejects any other."""
        given = {"name": "sample", "color": "green"}

        parsed = _parse_dataclass_fields(_DataclassFields, given, extra="color", strict=True)

        assert parsed == {"name": "sample", "color": "green"}
        with pytest.raises(ValueError, match="Invalid keyword arguments"):
            _parse_dataclass_fields(_DataclassFields, given, strict=True)

    def test_raises_when_class_has_no_supported_fields(self):
        """Only dataclasses and Pydantic models can supply parseable fields."""
        with pytest.raises(TypeError, match="is not a dataclass or Pydantic model"):
            _parse_dataclass_fields(object, {"name": "sample"})


class TestZeroPaddedDataframe:
    """Tests for `zero_padded_dataframe`."""

    def test_returns_input_when_nothing_to_pad(self):
        """No groups, or groups already holding `n_rows` rows, return the input itself."""
        df = pd.DataFrame({"group": ["a", "a", "b", "b"], "x": [1.0, 2.0, 3.0, 4.0]})

        assert zero_padded_dataframe(df, groups=[]) is df
        assert zero_padded_dataframe(df, groups=["group"], n_rows=2) is df

    def test_pads_only_named_groups_when_groupby_groups_is_given(self):
        """Explicit `groupby_groups` limits padding to only the named groups."""
        df = pd.DataFrame({"group": ["a", "a", "b", "c"], "x": [1.0, 2.0, 3.0, 4.0]})

        out = zero_padded_dataframe(df, groups=["group"], n_rows=2, groupby_groups=["a", "b"])

        assert (out["group"] == "b").sum() == 2
        assert (out["group"] == "c").sum() == 1

    def test_pads_with_seeded_jitter_when_group_is_underfilled(self):
        """An underfilled group gains jitter rows in each value column, repeatable by seed."""
        values = [1.0, 2.0, 3.0]
        df = pd.DataFrame({"group": ["All", "All", "Bee"], "x": values, "y": values})

        out = zero_padded_dataframe(df, groups=["group"], seed=0)

        assert out["group"].tolist() == ["All", "All", "Bee", "Bee"]
        pad = out.loc[3, ["x", "y"]].to_numpy(dtype=float)
        assert ((pad >= 0) & (pad < 1e-6)).all()
        pd.testing.assert_frame_equal(out, zero_padded_dataframe(df, groups=["group"], seed=0))


class TestStratifiedSamplerValidateGroupbyGroups:
    """Tests for `StratifiedSampler.__validate_groupby_groups` (multi-group construction)."""

    @pytest.mark.parametrize(
        ("groups", "groupby_groups", "error", "match"),
        [
            (["g1"], {"x"}, TypeError, "must be a list, dict, or None"),
            (["g1", "g2"], {"g1": ["x"]}, ValueError, "mapping is missing group"),
            (["g1", "g2"], [["x"]], ValueError, "must match the number of groups"),
        ],
        ids=["unsupported-type", "incomplete-mapping", "length-mismatch"],
    )
    def test_raises_when_groupby_groups_invalid(self, groups, groupby_groups, error, match):
        """An unsupported type, a mapping missing a group, or a length mismatch raises."""
        df = pd.DataFrame({"g1": ["x"], "g2": ["p"]})

        with pytest.raises(error, match=match):
            StratifiedSampler(df, groups=groups, groupby_groups=groupby_groups)

    def test_coerces_groupby_groups_when_column_is_categorical(self):
        """A categorical group column coerces groupby_groups to its categories' dtype."""
        df = pd.DataFrame({"g": pd.Categorical([1, 2, 1])})

        sampler = StratifiedSampler(df, groups=["g"], groupby_groups=["1", "2"])

        assert sampler.groupby_groups == [1, 2]

    def test_matches_mapping_by_group_name_when_key_order_varies(self):
        """Mapping values are matched by group name, not by the mapping's iteration order."""
        df = pd.DataFrame({"g1": ["x", "y"], "g2": ["p", "q"]})
        forward = {"g1": ["x", "y"], "g2": ["p", "q"]}
        expected = [("x", "p"), ("x", "q"), ("y", "p"), ("y", "q")]

        for mapping in (forward, dict(reversed(forward.items()))):
            sampler = StratifiedSampler(df, groups=["g1", "g2"], groupby_groups=mapping)
            assert sampler.groupby_groups == expected


class TestStratifiedSamplerSelectIndices:
    """Tests for `StratifiedSampler.select_indices` and `get_sampled_df`."""

    def test_selects_all_or_random_subset_when_ungrouped(self):
        """Ungrouped, `n_rows` covering the frame selects every row, otherwise a subset."""
        df = pd.DataFrame({"v": range(5)})

        everything = StratifiedSampler(df, groups=None, n_rows=100).select_indices()
        subset = StratifiedSampler(df, groups=None, n_rows=3, seed=0).select_indices()

        assert sorted(everything) == [0, 1, 2, 3, 4]
        assert len(subset) == len(set(subset)) == 3
        assert set(subset) <= {0, 1, 2, 3, 4}

    def test_flattens_and_repeats_selection_when_allocation_is_needed(self):
        """An allocated selection flattens to `n_rows` indices and repeats under one seed."""
        df = pd.DataFrame({"g": ["a"] * 10 + ["b"] * 2, "v": range(12)})

        samplers = [StratifiedSampler(df, groups=["g"], n_rows=6, seed=3) for _ in range(2)]
        flat, again = (sampler.select_indices(as_dict=False) for sampler in samplers)

        assert len(flat) == 6
        assert set(flat.tolist()) <= set(range(12))
        np.testing.assert_array_equal(flat, again)

    def test_returns_empty_dict_when_no_groupby_groups_match(self):
        """Groupby groups absent from the data return an empty result, not an error."""
        df = pd.DataFrame({"g": ["a", "b"], "v": [1, 2]})
        sampler = StratifiedSampler(df, groups=["g"], groupby_groups=["z"])

        assert not sampler.select_indices()

    def test_uses_scalar_keys_when_groups_is_a_string(self):
        """Passing `groups` as a bare string yields scalar (not tuple) dict keys."""
        df = pd.DataFrame({"g": ["a", "a", "b"], "v": range(3)})
        sampler = StratifiedSampler(df, groups="g", n_rows=100)

        assert set(sampler.select_indices().keys()) == {"a", "b"}

    def test_returns_every_row_when_n_rows_covers_all_groups(self):
        """Covering `n_rows` selects every row, keyed by group tuple, flat, or as a frame."""
        df = pd.DataFrame({"g1": list("xxyy"), "g2": list("pqpq"), "v": range(4)})
        sampler = StratifiedSampler(df, groups=["g1", "g2"], n_rows=100)
        expected = {("x", "p"): [0], ("x", "q"): [1], ("y", "p"): [2], ("y", "q"): [3]}

        result = sampler.select_indices()
        sampled = sampler.get_sampled_df()

        assert {key: value.tolist() for key, value in result.items()} == expected
        assert sorted(sampler.select_indices(as_dict=False).tolist()) == [0, 1, 2, 3]
        assert sorted(sampled.index.tolist()) == [0, 1, 2, 3]
        assert list(sampled.columns) == list(df.columns)

    @pytest.mark.parametrize("equal", [True, False], ids=["equal", "proportional"])
    def test_selects_n_rows_when_allocation_is_equal_or_proportional(self, equal):
        """Both allocators select exactly `n_rows`, a floor-rounding remainder included."""
        df = pd.DataFrame({"g": ["a"] * 7 + ["b"] * 3, "v": range(10)})
        sampler = StratifiedSampler(df, groups=["g"], n_rows=4, seed=7)

        result = sampler.select_indices(equal=equal)

        assert sum(len(v) for v in result.values()) == 4

    def test_selects_top_scores_when_rank_by_is_given(self):
        """`rank_by` selects each group's highest-scoring rows, not a random sample."""
        df = pd.DataFrame({"g": ["a"] * 5, "score": [10, 50, 30, 20, 40]})
        sampler = StratifiedSampler(df, groups=["g"], n_rows=3, rank_by="score")

        result = sampler.select_indices()

        np.testing.assert_array_equal(result["a"], np.array([1, 4, 2]))

    def test_maps_unobserved_combination_to_empty_when_groups_are_categorical(self):
        """Categorical group combinations absent from the data map to empty arrays."""
        df = pd.DataFrame(
            {
                "sampleid": pd.Categorical(["s1"] * 5 + ["s2"] * 5),
                "arm": pd.Categorical(["A"] * 5 + ["B"] * 5),
            }
        )
        sampler = StratifiedSampler(
            df,
            groups=["sampleid", "arm"],
            n_rows=100,
            groupby_groups={"sampleid": ["s1", "s2"], "arm": ["A", "B"]},
        )

        result = sampler.select_indices()

        assert result[("s1", "B")].tolist() == []
        assert result[("s2", "A")].tolist() == []
        assert sorted(result[("s1", "A")].tolist()) == [0, 1, 2, 3, 4]
        assert sorted(result[("s2", "B")].tolist()) == [5, 6, 7, 8, 9]
