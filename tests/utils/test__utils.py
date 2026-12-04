"""Tests for general shared utility helpers."""

import re
from dataclasses import dataclass

import dask.base
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from geopandas import GeoDataFrame
from pydantic import BaseModel
from shapely.geometry import Point
from xarray import DataTree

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
    zero_padded_dataframe,
)


class TestGetStdLabelTitle:
    """A label id and title normalization tests."""

    def test_normalizes_label_and_appends_extension(self):
        """Whitespace is trimmed, inner spaces become underscores, the extension is appended."""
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
        [
            pytest.param(3, [3, 3], id="scalar"),
            pytest.param([3], [3, 3], id="one-element-list"),
            pytest.param([3, 4], [3, 4], id="two-element-list-passthrough"),
        ],
    )
    def test_broadcasts_scalar_or_one_element_input_to_length_two(self, arr, expected):
        """Scalar and 1-element inputs are repeated to length 2; 2-element inputs pass through."""
        out = _as_2d(arr)

        assert out.tolist() == expected
        assert out.ndim == 1

    def test_dtype_is_inferred_from_input_when_not_given(self):
        """Without an explicit dtype, the output dtype matches the input."""
        assert _as_2d([3]).dtype == np.asarray([3]).dtype

    def test_dtype_argument_overrides_inferred_dtype(self):
        """An explicit dtype is applied to the output array."""
        out = _as_2d(3, dtype=float)

        assert out.dtype == np.float64


class TestSequenceUtils:
    """Tests for internal python helper functions."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param([1, 2], True, id="list"),
            pytest.param((1, 2), True, id="tuple"),
            pytest.param("abc", False, id="str-excluded"),
            pytest.param(b"abc", False, id="bytes-excluded"),
            pytest.param({"a": 1}, False, id="mapping-excluded"),
            pytest.param(np.array([1, 2]), False, id="ndarray-not-sequence"),
            pytest.param(1, False, id="int"),
        ],
    )
    def test_classifies_sequence_like_values(self, value, expected):
        """Lists and tuples are sequences; strings, bytes, mappings, and arrays are not."""
        assert _is_seq(value) is expected

    def test_is_seq_excludes_datatree(self, image_multiscale: DataTree):
        """A DataTree is excluded from the sequence classification."""
        assert _is_seq(image_multiscale) is False

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(1, [1], id="scalar-int"),
            pytest.param("abc", ["abc"], id="non-empty-str"),
            pytest.param("", [""], id="empty-str-is-scalar"),
            pytest.param([1, 2], [1, 2], id="list"),
            pytest.param((1, 2), [1, 2], id="tuple"),
            pytest.param([], [], id="empty-list"),
        ],
    )
    def test_normalizes_value_to_list(self, value, expected):
        """Scalars are wrapped, sequences are converted, empty sequences become []."""
        assert _as_list(value) == expected

    @pytest.mark.parametrize(
        ("value", "allow_none", "expected"),
        [
            pytest.param(None, False, [], id="none-disallowed"),
            pytest.param(None, True, [None], id="none-allowed"),
            pytest.param([], True, [None], id="empty-list-allowed"),
        ],
    )
    def test_allow_none_controls_empty_and_none_handling(self, value, allow_none, expected):
        """`allow_none` substitutes `[None]` for None or empty-sequence input."""
        assert _as_list(value, allow_none=allow_none) == expected


class TestSeriesToCategory:
    """`_series_to_category` converts a Series, or a DataFrame column, to a categorical."""

    @pytest.mark.parametrize(
        ("values", "categories", "as_string", "expected_categories", "expected_values"),
        [
            (["b", "a", "b"], None, True, ["a", "b"], ["b", "a", "b"]),
            ([2, 1, 2], None, True, ["1", "2"], ["2", "1", "2"]),
            ([2.0, 1.0], None, False, [1.0, 2.0], [2.0, 1.0]),
            (["b", "a"], ["b", "a", "c"], True, ["b", "a", "c"], ["b", "a"]),
            ([2, 1], [2, 1], True, ["2", "1"], ["2", "1"]),
            ([2, 1], [2, 1], False, [2, 1], [2, 1]),
        ],
        ids=[
            "strings-sorted",
            "ints-stringified",
            "floats-kept-numeric",
            "explicit-order",
            "explicit-ints-stringified",
            "explicit-ints-kept-numeric",
        ],
    )
    def test_converts_series_when_categories_and_as_string_vary(
        self, values, categories, as_string, expected_categories, expected_values
    ):
        """Categories sort unless given; values stringify unless `as_string` is off."""
        out = _series_to_category(
            pd.Series(values), categories=categories, as_string=as_string
        )

        assert out.cat.categories.tolist() == expected_categories
        assert out.tolist() == expected_values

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

    def test_replaces_column_in_place_and_forwards_options(self):
        """The named column is cast in place with the given categories; others are untouched."""
        df = pd.DataFrame({"n": [2.0, 1.0], "v": [1, 2]})

        _column_to_category(df, "n", categories=[2.0, 1.0], as_string=False)

        assert df["n"].cat.categories.tolist() == [2.0, 1.0]
        assert df["n"].tolist() == [2.0, 1.0]
        assert df["v"].tolist() == [1, 2]

    def test_raises_when_column_is_missing(self):
        """A missing column raises instead of silently skipping the conversion."""
        with pytest.raises(ValueError, match="it must exist"):
            _column_to_category(pd.DataFrame({"g": ["a"]}), "missing")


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
        ("col", "expected", "expected_n", "expected_n_dropna", "expected_categories"),
        [
            pytest.param("text", True, 3, 2, ["a", "b"], id="string-dtype"),
            pytest.param("cat", True, 2, 2, ["x", "y"], id="categorical-dtype"),
            pytest.param("few", True, 3, 2, [1.0, 2.0], id="few-unique-numeric"),
            pytest.param("many", False, 60, 60, None, id="many-unique-numeric"),
        ],
    )
    def test_classifies_column_by_dtype_then_cardinality(
        self, frame, col, expected, expected_n, expected_n_dropna, expected_categories
    ):
        """Dtype then cardinality settle discreteness; nulls count unless dropped."""
        assert _is_discrete(frame, col=col) is expected
        assert _is_discrete(frame, col=col, return_n=True) == (expected, expected_n)
        assert _is_discrete(
            frame, col=col, return_n=True, return_categories=True, dropna=True
        ) == (expected, expected_n_dropna, expected_categories)

    def test_accepts_a_bare_series_with_dropna(self, frame):
        """A Series input needs no `col`; `dropna` removes nulls before counting."""
        assert _is_discrete(frame["few"], return_n=True, dropna=True) == (True, 2)

    def test_computes_dask_graph_once_when_column_is_numeric(self, frame, mocker):
        """A dask column computes only when numeric, once, with uniques capped at `nunique`."""
        spy = mocker.spy(dask.base, "compute")
        ddf = dd.from_pandas(frame, npartitions=2)
        # dtype settles discreteness without executing the graph
        assert _is_discrete(ddf, col="text") is True
        assert _is_discrete(ddf, col="cat") is True
        spy.assert_not_called()
        # a numeric column resolves count and categories in one execution
        discrete, count, categories = _is_discrete(
            ddf, col="few", return_n=True, return_categories=True, dropna=True
        )
        assert (discrete, count, categories) == (True, 2, [1.0, 2.0])
        assert spy.call_count == 1
        # a continuous column reports at most `nunique` uniques and no categories
        assert _is_discrete(
            ddf, col="many", nunique=50, return_n=True, return_categories=True
        ) == (False, 50, None)


class TestUniqueCategories:
    """`_unique_categories` returns present values in an order that ignores row layout."""

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param(["b", "a", "c", "b"], ["a", "b", "c"], id="strings"),
            pytest.param([3, 1, 2, 3], [1, 2, 3], id="integers"),
        ],
    )
    def test_orders_values_by_value_when_row_layout_varies(self, values, expected):
        """Forward, reversed, and any partition count give the same category order."""
        frame = pd.DataFrame({"g": values})
        layouts = [
            frame,
            frame.iloc[::-1],
            dd.from_pandas(frame, npartitions=1),
            dd.from_pandas(frame, npartitions=3),
        ]

        assert [_unique_categories(layout, "g") for layout in layouts] == [expected] * 4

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

    def test_caps_the_values_read_from_a_dask_series_at_the_limit(self):
        """A dask series yields at most `limit` values; without one it reads them all."""
        ddf = dd.from_pandas(pd.DataFrame({"g": np.arange(6)}), npartitions=2)

        assert len(_unique_categories(ddf, "g", limit=4)) == 4
        assert _unique_categories(ddf, "g") == [0, 1, 2, 3, 4, 5]


class TestGetIndexName:
    """Tests for `_get_index_name`."""

    def test_returns_named_levels_of_pandas_multiindex(self):
        """Only named MultiIndex levels are returned; unnamed levels are dropped."""
        index = pd.MultiIndex.from_tuples([(1, "a")], names=["sample", None])
        df = pd.DataFrame({"v": [1]}, index=index)

        assert _get_index_name(df) == ["sample"]

    def test_returns_dask_index_name(self):
        """A Dask DataFrame's single index name is returned."""
        df = pd.DataFrame({"v": [1, 2]}, index=pd.Index([0, 1], name="obs_id"))
        ddf = dd.from_pandas(df, npartitions=1)

        assert _get_index_name(ddf) == ["obs_id"]

    def test_returns_geodataframe_index_name(self):
        """A GeoDataFrame's index name is returned like any other pandas index."""
        gdf = GeoDataFrame({"geometry": [Point(0, 0)]}, index=pd.Index([0], name="cell_id"))

        assert _get_index_name(gdf) == ["cell_id"]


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

    def test_separates_dataclass_fields_from_unrecognized_values(self):
        """Recognized dataclass fields are retained and other values become kwargs."""
        parsed = _parse_dataclass_fields(
            _DataclassFields,
            {"name": "sample", "count": 2, "color": "red"},
        )

        assert parsed == {"name": "sample", "count": 2, "kwargs": {"color": "red"}}

    def test_merges_nested_kwargs_into_a_field_literally_named_kwargs(self):
        """A dataclass field literally named `kwargs` absorbs remaining unrecognized values."""
        parsed = _parse_dataclass_fields(
            _DataclassWithKwargsField,
            {"name": "sample", "kwargs": {"kwargs": {"nested": 1}, "extra": 2}},
        )

        assert parsed == {"name": "sample", "kwargs": {"nested": 1, "extra": 2}}

    def test_merges_provided_kwargs_mapping_with_unrecognized_values(self):
        """Existing kwargs values are flattened before remaining extras are collected."""
        parsed = _parse_dataclass_fields(
            _DataclassFields,
            {"name": "sample", "color": "blue", "kwargs": {"size": 4}},
        )

        assert parsed == {
            "name": "sample",
            "kwargs": {"color": "blue", "size": 4},
        }

    def test_recognizes_pydantic_model_fields(self):
        """Pydantic model fields are parsed the same as dataclass fields."""
        parsed = _parse_dataclass_fields(
            _PydanticFields,
            {"name": "sample", "enabled": True},
        )

        assert parsed == {"name": "sample", "enabled": True, "kwargs": {}}

    def test_accepts_extra_field_when_strict(self):
        """Configured extra fields are retained rather than rejected in strict mode."""
        parsed = _parse_dataclass_fields(
            _DataclassFields,
            {"name": "sample", "color": "green"},
            extra="color",
            strict=True,
        )

        assert parsed == {"name": "sample", "color": "green"}

    def test_raises_for_unrecognized_field_when_strict(self):
        """Strict parsing reports the invalid keys and expected dataclass fields."""
        with pytest.raises(ValueError, match=re.escape("Invalid keyword arguments ['color']")):
            _parse_dataclass_fields(
                _DataclassFields,
                {"name": "sample", "color": "green"},
                strict=True,
            )

    def test_raises_for_class_without_supported_field_definitions(self):
        """Only dataclasses and Pydantic models can supply parseable fields."""
        with pytest.raises(
            TypeError,
            match="Class object is not a dataclass or Pydantic model",
        ):
            _parse_dataclass_fields(object, {"name": "sample"})


class TestZeroPaddedDataframe:
    """Tests for `zero_padded_dataframe`."""

    def test_returns_df_unchanged_when_groups_is_empty(self):
        """An empty `groups` list is a no-op, returning the input DataFrame as-is."""
        df = pd.DataFrame({"x": [1.0, 2.0]})

        assert zero_padded_dataframe(df, groups=[]) is df

    def test_groupby_groups_restricts_which_groups_are_padded(self):
        """Explicit `groupby_groups` limits padding to only the named groups."""
        df = pd.DataFrame({"group": ["a", "a", "b", "c"], "x": [1.0, 2.0, 3.0, 4.0]})

        out = zero_padded_dataframe(df, groups=["group"], n_rows=2, groupby_groups=["a", "b"])

        assert (out["group"] == "b").sum() == 2
        assert (out["group"] == "c").sum() == 1

    def test_pads_underfilled_single_group_with_multichar_labels(self):
        """A group with fewer than n_rows observations is padded up to n_rows."""
        df = pd.DataFrame({"group": ["All", "All", "Bee"], "value": [1.0, 2.0, 3.0]})

        out = zero_padded_dataframe(df, groups=["group"])

        assert (out["group"] == "Bee").sum() == 2
        assert (out["group"] == "All").sum() == 2

    def test_defaults_value_cols_to_columns_not_in_groups(self):
        """value_cols=None fills every non-group column with jitter values."""
        df = pd.DataFrame({"group": ["a", "b"], "x": [1.0, 2.0], "y": [3.0, 4.0]})

        out = zero_padded_dataframe(df, groups=["group"], n_rows=2, seed=0)

        padded = out[out["group"] == "a"]
        assert len(padded) == 2
        assert set(out.columns) == {"group", "x", "y"}
        assert padded["x"].notna().all()
        assert padded["y"].notna().all()

    def test_same_seed_produces_identical_padding(self):
        """Repeated calls with the same seed produce identical padded values."""
        df = pd.DataFrame({"group": ["a"], "x": [1.0]})

        out1 = zero_padded_dataframe(df, groups=["group"], n_rows=2, seed=42)
        out2 = zero_padded_dataframe(df, groups=["group"], n_rows=2, seed=42)

        pd.testing.assert_frame_equal(out1, out2)

    def test_returns_df_unchanged_when_nothing_to_pad(self):
        """Categorical group dtypes are preserved when no group needs padding."""
        df = pd.DataFrame(
            {
                "group": pd.Categorical(["a", "a", "b", "b"]),
                "x": [1.0, 2.0, 3.0, 4.0],
            }
        )

        out = zero_padded_dataframe(df, groups=["group"], n_rows=2)

        assert out is df
        assert isinstance(out["group"].dtype, pd.CategoricalDtype)


class TestStratifiedSamplerValidateGroupbyGroups:
    """Tests for `StratifiedSampler.__validate_groupby_groups` (multi-group construction)."""

    def test_no_groups_leaves_groupby_groups_as_none(self):
        """Without a groupby column, groupby_groups stays None (no error)."""
        df = pd.DataFrame({"x": [1, 2]})

        sampler = StratifiedSampler(df, groups=None)

        assert sampler.groupby_groups is None

    def test_raises_type_error_for_unsupported_groupby_groups_type(self):
        """A groupby_groups value that is neither a mapping nor a list raises TypeError."""
        df = pd.DataFrame({"g": ["a", "b"]})

        with pytest.raises(TypeError, match="must be a list, dict, or None"):
            StratifiedSampler(df, groups=["g"], groupby_groups={"a", "b"})

    def test_coerces_groupby_groups_to_categorical_column_categories_dtype(self):
        """A categorical group column coerces groupby_groups values via its categories dtype."""
        df = pd.DataFrame({"g": pd.Categorical([1, 2, 1])})

        sampler = StratifiedSampler(df, groups=["g"], groupby_groups=["1", "2"])

        assert sampler.groupby_groups == [1, 2]

    def test_mapping_in_reversed_key_order_yields_same_result_as_forward_order(self):
        """Mapping values are matched by group name, not by the mapping's iteration order."""
        df = pd.DataFrame({"g1": ["x", "y"], "g2": ["p", "q"]})
        forward = StratifiedSampler(
            df, groups=["g1", "g2"], groupby_groups={"g1": ["x", "y"], "g2": ["p", "q"]}
        )
        reversed_order = StratifiedSampler(
            df, groups=["g1", "g2"], groupby_groups={"g2": ["p", "q"], "g1": ["x", "y"]}
        )

        assert forward.groupby_groups == reversed_order.groupby_groups

    def test_raises_naming_missing_group_when_mapping_is_incomplete(self):
        """A mapping missing a required group raises, naming the missing group."""
        df = pd.DataFrame({"g1": ["x"], "g2": ["p"]})

        with pytest.raises(ValueError, match=re.escape("['g2']")):
            StratifiedSampler(df, groups=["g1", "g2"], groupby_groups={"g1": ["x"]})

    def test_does_not_mutate_callers_list(self):
        """Coercing per-group lists builds a new list rather than mutating the caller's."""
        inner_g1, inner_g2 = ["x"], ["p"]
        my_list = [inner_g1, inner_g2]
        df = pd.DataFrame({"g1": ["x", "y"], "g2": ["p", "q"]})

        StratifiedSampler(df, groups=["g1", "g2"], groupby_groups=my_list)

        assert my_list[0] is inner_g1
        assert my_list[1] is inner_g2
        assert my_list == [["x"], ["p"]]

    def test_raises_value_error_not_index_error_on_length_mismatch(self):
        """A list shorter than `groups` raises ValueError before any indexing occurs."""
        df = pd.DataFrame({"g1": ["x"], "g2": ["p"]})

        with pytest.raises(ValueError, match="must match the number of groups"):
            StratifiedSampler(df, groups=["g1", "g2"], groupby_groups=[["x"]])


class TestStratifiedSamplerSelectIndices:
    """Tests for `StratifiedSampler.select_indices` and `_group_and_summarize_rows`."""

    def test_returns_all_indices_when_ungrouped_and_n_rows_covers_the_frame(self):
        """Without a groupby column, all row indices are returned when n_rows >= len(df)."""
        df = pd.DataFrame({"v": range(5)})
        sampler = StratifiedSampler(df, groups=None, n_rows=100)

        assert sorted(sampler.select_indices()) == [0, 1, 2, 3, 4]

    def test_returns_random_subset_when_ungrouped_and_n_rows_is_smaller(self):
        """Without a groupby column, a random n_rows-sized subset of indices is returned."""
        df = pd.DataFrame({"v": range(5)})
        sampler = StratifiedSampler(df, groups=None, n_rows=3, seed=0)

        result = sampler.select_indices()

        assert len(result) == 3
        assert set(result) <= {0, 1, 2, 3, 4}

    def test_as_dict_false_returns_flat_array_when_allocation_is_needed(self):
        """`as_dict=False` concatenates allocated (not just fully-included) group indices."""
        df = pd.DataFrame({"g": ["a"] * 10 + ["b"] * 2, "v": range(12)})
        sampler = StratifiedSampler(df, groups=["g"], n_rows=6, seed=3)

        flat = sampler.select_indices(as_dict=False)

        assert len(flat) == 6
        assert set(flat.tolist()) <= set(range(12))

    def test_two_samplers_with_same_seed_pick_same_indices(self):
        """Identical seeds produce identical random selections."""
        df = pd.DataFrame({"g": ["a"] * 10 + ["b"] * 2, "v": range(12)})

        first = StratifiedSampler(df, groups=["g"], n_rows=6, seed=99).select_indices()
        second = StratifiedSampler(df, groups=["g"], n_rows=6, seed=99).select_indices()

        assert first.keys() == second.keys()
        assert all(np.array_equal(first[k], second[k]) for k in first)

    def test_returns_empty_dict_when_no_groupby_groups_match(self):
        """Groupby groups absent from the data return an empty result, not an error."""
        df = pd.DataFrame({"g": ["a", "b"], "v": [1, 2]})
        sampler = StratifiedSampler(df, groups=["g"], groupby_groups=["z"])

        assert not sampler.select_indices()

    def test_single_str_group_uses_scalar_dict_keys(self):
        """Passing `groups` as a bare string yields scalar (not tuple) dict keys."""
        df = pd.DataFrame({"g": ["a", "a", "b"], "v": range(3)})
        sampler = StratifiedSampler(df, groups="g", n_rows=100)

        assert set(sampler.select_indices().keys()) == {"a", "b"}

    def test_multi_group_uses_tuple_dict_keys(self):
        """Passing multiple `groups` yields tuple dict keys, one per combination present."""
        df = pd.DataFrame(
            {
                "g1": ["x", "x", "y", "y"],
                "g2": ["p", "q", "p", "q"],
                "v": range(4),
            }
        )
        sampler = StratifiedSampler(df, groups=["g1", "g2"], n_rows=100)

        result = sampler.select_indices()

        assert set(result.keys()) == {("x", "p"), ("x", "q"), ("y", "p"), ("y", "q")}
        assert all(len(v) == 1 for v in result.values())

    def test_as_dict_false_returns_flat_array_of_all_indices(self):
        """`as_dict=False` concatenates every group's indices into one flat array."""
        df = pd.DataFrame(
            {
                "g1": ["x", "x", "y", "y"],
                "g2": ["p", "q", "p", "q"],
                "v": range(4),
            }
        )
        sampler = StratifiedSampler(df, groups=["g1", "g2"], n_rows=100)

        flat = sampler.select_indices(as_dict=False)

        assert sorted(flat.tolist()) == [0, 1, 2, 3]

    @pytest.mark.parametrize("equal", [True, False], ids=["equal", "proportional"])
    def test_equal_and_proportional_allocation_totals_equal_n_rows(self, equal):
        """Both allocation strategies select exactly `n_rows` observations overall.

        Group sizes (7, 3) with n_rows=4 leave a non-zero floor-rounding remainder,
        exercising the proportional allocator's remainder-distribution loop.
        """
        df = pd.DataFrame({"g": ["a"] * 7 + ["b"] * 3, "v": range(10)})
        sampler = StratifiedSampler(df, groups=["g"], n_rows=4, seed=7)

        result = sampler.select_indices(equal=equal)

        assert sum(len(v) for v in result.values()) == 4

    def test_rank_by_selects_top_scoring_rows_per_group(self):
        """`rank_by` selects the highest-scoring rows within each group, not a random sample."""
        df = pd.DataFrame({"g": ["a"] * 5, "score": [10, 50, 30, 20, 40]})
        sampler = StratifiedSampler(df, groups=["g"], n_rows=3, rank_by="score")

        result = sampler.select_indices()

        np.testing.assert_array_equal(result["a"], np.array([1, 4, 2]))

    def test_n_rows_at_least_total_returns_every_observation(self):
        """When `n_rows` covers every observation, all indices are returned per group."""
        df = pd.DataFrame(
            {
                "g1": ["x", "x", "y", "y"],
                "g2": ["p", "q", "p", "q"],
                "v": range(4),
            }
        )
        sampler = StratifiedSampler(df, groups=["g1", "g2"], n_rows=100)

        result = sampler.select_indices()

        assert result == {
            ("x", "p"): np.array([0]),
            ("x", "q"): np.array([1]),
            ("y", "p"): np.array([2]),
            ("y", "q"): np.array([3]),
        }

    def test_unobserved_categorical_combination_maps_to_empty_array(self):
        """With `observed=False`, categorical combinations absent from the data don't raise.

        The full categorical cross product (`("s1", "A")`, `("s1", "B")`,
        `("s2", "A")`, `("s2", "B")`) is wanted, but only `("s1", "A")` and
        `("s2", "B")` are actually present in `df`.
        """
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


class TestStratifiedSamplerGetSampledDf:
    """Tests for `StratifiedSampler.get_sampled_df`."""

    def test_returns_dataframe_of_selected_rows(self):
        """The sampled DataFrame contains exactly the rows selected by `select_indices`."""
        df = pd.DataFrame(
            {
                "g1": ["x", "x", "y", "y"],
                "g2": ["p", "q", "p", "q"],
                "v": range(4),
            }
        )
        sampler = StratifiedSampler(df, groups=["g1", "g2"], n_rows=100)

        sampled = sampler.get_sampled_df()

        assert sorted(sampled.index.tolist()) == [0, 1, 2, 3]
        assert list(sampled.columns) == list(df.columns)
