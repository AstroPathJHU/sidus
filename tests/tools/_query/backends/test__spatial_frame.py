"""Behavior tests for the spatial frame query backend: what compiles, computes, and merges."""

import dask
import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from dask.dataframe.dask_expr._shuffle import Shuffle

from sidus.logging.exceptions import (
    CompileError,
    MergeKeyTypeError,
    QueryFormRefusalError,
    SidusValueError,
)
from sidus.testing import SpatialFrameTestData, computed_values, label_values, refuse_compute
from sidus.tools._query import agg, alias, and_, col, groupby, not_, or_, select, where
from sidus.tools._query._expr import GroupBy
from sidus.tools._query._types import JoinType
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine
from sidus.utils._utils import _safe_compute


@pytest.fixture(params=["pandas", "dask"])
def missing_frame(request):
    """Three rows of every missing-capable dtype, the middle one missing, and a full column."""
    data = pd.DataFrame(
        {
            "nullable_int": pd.array([1, None, 2], dtype="Int64"),
            "nullable_str": pd.array(["a", None, "b"], dtype="string"),
            "categorical": pd.Categorical(["a", None, "b"]),
            "float_nan": np.array([1.0, np.nan, 2.0]),
            "full": [1, 2, 3],
        }
    )
    return data if request.param == "pandas" else dd.from_pandas(data, npartitions=2)


class TestColumnSelection:
    """Columns resolve to the frame's columns or its index, or fail naming why not."""

    def test_the_column_is_read_when_the_field_names_it(self, frame):
        """A plain field reads the column unchanged; ``obs`` is the one table key accepted."""
        engine = SpatialFrameEngine(frame)
        expected = [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        assert computed_values(engine.execute(col("score"))) == expected
        assert computed_values(engine.execute(col("score", table_key="obs"))) == expected

    def test_index_is_read_when_field_names_it_and_no_column_does(self, gdf):
        """A field naming the index reads it as a named series; a same-named column wins."""
        out = SpatialFrameEngine(gdf).execute(col("cell_id"))
        assert out.name == "cell_id"
        assert out.tolist() == SpatialFrameTestData.CELL_IDS
        gdf["cell_id"] = ["c1", "c2", "c3", "c4", "c5", "c6"]
        out = SpatialFrameEngine(gdf).execute(col("cell_id"))
        assert out.tolist() == ["c1", "c2", "c3", "c4", "c5", "c6"]

    def test_output_is_labeled_and_values_unchanged_when_aliased(self, frame):
        """An alias sets the output name wherever a label applies; values are unaffected."""
        engine = SpatialFrameEngine(frame)
        column = alias(col("score"), "s")
        assert computed_values(engine.execute(column)) == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        out = engine.execute(select(column=column))
        assert out.name == "s"
        assert computed_values(out) == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        out = engine.execute(select(column=[column, col("count")]))
        assert list(out.columns) == ["s", "count"]

    @pytest.mark.parametrize(
        ("field", "facet", "match"),
        [
            pytest.param("score", {"layer_name": "raw"}, "layer_name='raw'", id="layer-name"),
            pytest.param("score", {"id_column": "gene"}, "id_column='gene'", id="id-column"),
            pytest.param("score", {"table_key": "obsm"}, "table_key='obsm'", id="table-key"),
            pytest.param("score", {"table_name": "t"}, "at the table 't'", id="table"),
            pytest.param("missing", {}, "could not be found", id="unknown-field"),
        ],
    )
    def test_column_is_refused_when_frame_cannot_resolve_it(self, gdf, field, facet, match):
        """A table-addressed column, an AnnData-only facet, or an unknown field raises."""
        with pytest.raises(CompileError, match=match):
            SpatialFrameEngine(gdf).compile(col(field, **facet))


class TestWhereEvaluation:
    """Comparisons over a frame column produce a row mask."""

    @pytest.mark.parametrize(
        ("field", "value", "operator", "out"),
        [
            ("phenotype", "CD8", "eq", [True, False, True, False, False, True]),
            ("phenotype", "CD8", "ne", [False, True, False, True, True, False]),
            ("score", 0.5, "gt", [False, False, True, False, True, False]),
            ("score", 0.5, "lt", [True, False, False, True, False, True]),
            ("score", 0.5, "ge", [False, True, True, False, True, False]),
            ("score", 0.5, "le", [True, True, False, True, False, True]),
            ("phenotype", ["CD8", "Treg"], "isin", [True, False, True, True, False, True]),
            ("phenotype", ["CD8", "Treg"], "not_in", [False, True, False, False, True, False]),
            ("score", (0.3, 0.7), "between", [False, True, False, True, True, False]),
            ("count", 1, "bitwise_and", [True, False, True, False, True, False]),
            ("count", 0, "bitwise_or", [True, True, True, True, True, True]),
        ],
        ids=["eq", "ne", "gt", "lt", "ge", "le", "in", "not-in", "between", "and", "or"],
    )
    def test_operator_yields_its_mask_when_evaluated(self, frame, field, value, operator, out):
        """Every operator produces the mask its name promises."""
        mask = SpatialFrameEngine(frame).execute(where(field, value, operator))
        assert computed_values(mask) == out

    def test_right_side_is_evaluated_when_it_is_an_expression(self, frame):
        """A column compares row-wise against a column and broadcasts against a reduction."""
        engine = SpatialFrameEngine(frame)
        out = engine.execute(where(col("count"), col("count"), ">="))
        assert computed_values(out) == [True, True, True, True, True, True]
        out = engine.execute(where(col("score"), agg("score", "mean"), ">"))
        assert computed_values(out) == [False, True, True, False, True, False]

    @pytest.mark.parametrize(
        ("field", "value"),
        [("nullable_int", 1), ("nullable_str", "a"), ("categorical", "a"), ("float_nan", 1.0)],
        ids=["nullable-int", "nullable-str", "categorical", "float-nan"],
    )
    @pytest.mark.parametrize(
        ("operator", "expected"),
        [("eq", [1]), ("ne", [3]), ("not_in", [3])],
        ids=["eq", "ne", "not-in"],
    )
    def test_missing_row_is_never_selected_when_compared(
        self, missing_frame, field, value, operator, expected
    ):
        """No comparison selects a missing value, whatever the dtype's raw answer there."""
        engine = SpatialFrameEngine(missing_frame)
        plan = select(column="full", where=where(field, value, operator))
        assert computed_values(engine.select_data(plan)) == expected

    def test_the_filter_is_refused_when_it_addresses_the_geometry_column(self, gdf):
        """A spatial predicate is not compiled; the message names the handler's bbox path."""
        with pytest.raises(CompileError, match=r"geometry column 'geometry'.*'bbox'"):
            SpatialFrameEngine(gdf).compile(where("geometry", None))


class TestLogicalEvaluation:
    """Predicates combine with a connective or invert."""

    @pytest.mark.parametrize(
        ("combine", "expected"),
        [
            pytest.param(and_, [True, False, False, False, False, True], id="and"),
            pytest.param(or_, [True, False, True, True, False, True], id="or"),
        ],
    )
    def test_the_masks_combine_when_a_connective_is_applied(self, frame, combine, expected):
        """``and`` keeps rows both predicates select; ``or`` rows either selects."""
        predicate = combine(where("phenotype", "CD8"), where("score", 0.5, "<"))
        assert computed_values(SpatialFrameEngine(frame).execute(predicate)) == expected

    def test_the_mask_inverts_when_negated(self, frame):
        """``not`` inverts its one operand."""
        out = SpatialFrameEngine(frame).execute(not_(where("phenotype", "CD8")))
        assert computed_values(out) == [False, True, False, True, True, False]

    @pytest.mark.parametrize(
        ("other", "expected"),
        [((2, "eq"), [True, False, True]), ((2, "ne"), [False, True, False])],
        ids=["unknown-conjunction", "false-conjunction"],
    )
    def test_negated_conjunction_is_kleene_when_an_operand_is_missing(
        self, missing_frame, other, expected
    ):
        """``missing and False`` is ``False`` so ``not`` selects; else it stays missing."""
        predicate = not_(and_(where("nullable_int", 0, ">"), where("full", *other)))
        mask = SpatialFrameEngine(missing_frame).select_masks(select(where=predicate))
        assert computed_values(mask) == expected

    def test_every_row_is_kept_when_the_predicate_is_a_noop(self, missing_frame):
        """The no-op is an all-``True`` mask, the missing row included."""
        plan = select(where=where("nullable_int", None))
        mask = SpatialFrameEngine(missing_frame).select_masks(plan)
        assert computed_values(mask) == [True, True, True]


class TestAggEvaluation:
    """Reductions over the row axis yield scalars that broadcast."""

    @pytest.mark.parametrize(
        ("field", "operator", "expected"),
        [
            pytest.param("score", "mean", 0.45, id="mean"),
            pytest.param("immune", "any", True, id="any"),
            pytest.param("immune", "all", False, id="all"),
            pytest.param("count", "sum", 21, id="sum"),
            pytest.param("count", "count", 6, id="count"),
            pytest.param("count", "min", 1, id="min"),
            pytest.param("count", "max", 6, id="max"),
        ],
    )
    def test_column_collapses_to_a_scalar_when_reduced(self, frame, field, operator, expected):
        """A reduction collapses the one axis there is to a single value."""
        out = SpatialFrameEngine(frame).execute(agg(field, operator))
        assert computed_values(out) == pytest.approx(expected)

    def test_missing_entries_are_skipped_or_false_when_reduced(self, missing_frame):
        """A stored ``NaN`` is skipped; ``any`` and ``all`` read a missing entry as False."""
        engine = SpatialFrameEngine(missing_frame)
        predicate = where("nullable_int", 0, ">")
        assert computed_values(engine.execute(agg("float_nan", "mean"))) == pytest.approx(1.5)
        assert computed_values(engine.execute(agg("float_nan", "count"))) == 2
        assert bool(computed_values(engine.execute(agg(predicate, "any")))) is True
        assert bool(computed_values(engine.execute(agg(predicate, "all")))) is False

    def test_reductions_broadcast_or_form_one_row_when_projected(self, frame):
        """Beside a column a reduction fills every row; reductions alone project one row."""
        engine = SpatialFrameEngine(frame)
        out = engine.execute(select(column=[col("count"), alias(agg("score", "mean"), "m")]))
        assert list(out.columns) == ["count", "m"]
        assert computed_values(out["count"]) == [1, 2, 3, 4, 5, 6]
        assert computed_values(out["m"]) == pytest.approx([0.45] * 6)
        plan = select(column=[agg("score", "mean"), alias(agg("immune", "any"), "has_immune")])
        out = _safe_compute(engine.execute(plan))
        assert list(out.columns) == ["score", "has_immune"]
        assert out.shape == (1, 2)
        assert out["score"].iloc[0] == pytest.approx(0.45)
        assert bool(out["has_immune"].iloc[0]) is True

    def test_the_geometry_is_refused_when_it_is_reduced(self, gdf):
        """Reducing the geometry is refused ungrouped, alone or projected."""
        engine = SpatialFrameEngine(gdf)
        for expr in (agg("geometry", "count"), select(column=agg("geometry", "count"))):
            with pytest.raises(CompileError, match="Cannot reduce the geometry"):
                engine.compile(expr)

    def test_comparison_is_scalar_and_refused_as_mask_when_both_sides_reduce(self, frame):
        """Comparing reductions yields one boolean, which cannot filter, alone or combined."""
        engine = SpatialFrameEngine(frame)
        predicate = where(agg("score", "mean"), agg("count", "mean"), "<")
        assert bool(computed_values(engine.execute(predicate))) is True
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.select_masks(select(where=and_(predicate, predicate)))


class TestSelectEvaluation:
    """A plan filters the frame first, then projects."""

    def test_the_whole_frame_is_returned_when_nothing_is_projected(self, frame):
        """An empty plan is the frame itself; a filter-only plan keeps columns and class."""
        engine = SpatialFrameEngine(frame)
        assert engine.execute(select()) is frame
        out = engine.select_data(select(where=where("phenotype", "CD8")))
        assert type(out) is type(frame)
        assert list(out.columns) == list(frame.columns)
        assert computed_values(out["score"]) == [0.1, 0.9, 0.2]

    def test_filter_selects_rows_before_projecting_when_the_plan_filters(self, frame):
        """A projection reads, and a reduction summarizes, the rows the plan's mask selects."""
        engine = SpatialFrameEngine(frame)
        selected = where("phenotype", "CD8")
        assert engine.select_masks(select(column="score")) is None
        mask = engine.select_masks(select(column="score", where=selected))
        assert computed_values(mask) == [True, False, True, False, False, True]
        column = engine.execute(select(column="score", where=selected))
        assert computed_values(column) == [0.1, 0.9, 0.2]
        reduced = engine.execute(select(column=agg("score", "mean"), where=selected))
        assert computed_values(reduced) == pytest.approx(0.4)

    def test_the_geometry_passes_through_when_it_is_projected(self, gdf):
        """Geometry is data to a projection; the geometries come back untouched."""
        out = SpatialFrameEngine(gdf).execute(select(column=["geometry", "score"]))
        assert list(out.columns) == ["geometry", "score"]
        assert out["geometry"].tolist() == gdf["geometry"].tolist()

    @pytest.mark.parametrize("name", ["on_sampleid", "on_region"])
    def test_the_plan_is_returned_unchanged_when_a_restriction_is_given(self, frame, name):
        """Sample and region restriction are the annotation side's; the frame plan passes."""
        plan = select(column="score", where=where("phenotype", "CD8"))
        assert getattr(SpatialFrameEngine(frame), name)(plan, "test") is plan


class TestEngineConstruction:
    """The engine pins the row axis."""

    def test_the_axis_is_pinned_to_obs_when_the_engine_is_built(self, gdf):
        """A frame has rows only, so queries join on ``obs`` and ``var`` is refused."""
        engine = SpatialFrameEngine(gdf)
        assert engine.axis == "obs"
        assert engine.data is gdf
        with pytest.raises(SidusValueError, match="rows only"):
            SpatialFrameEngine(gdf, axis="var")


class TestMergeSemantics:
    """Annotation labels merge onto the frame column-to-column."""

    def test_keys_merge_into_one_column_unless_their_names_differ(self, frame):
        """Matched rows keep frame order: frame columns, a renamed annotation key, labels."""
        engine = SpatialFrameEngine(frame)
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": ["a", "b", "c"]})
        out = engine.merge(other, "cell_id", "cell_id", "inner")
        assert type(out) is type(frame)
        assert list(out.columns) == [*frame.columns, "label"]
        assert computed_values(out["label"]) == ["a", "b", "c"]
        assert computed_values(out["score"]) == [0.1, 0.5, 0.9]
        out = engine.merge(other.rename(columns={"cell_id": "cid"}), "cell_id", "cid", "inner")
        assert list(out.columns) == [*frame.columns, "cid", "label"]
        assert computed_values(out["cid"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]

    def test_the_index_is_kept_and_attrs_survive_when_a_geodataframe_is_merged(self, gdf):
        """A named index binds and stays the index, the labels follow the columns."""
        gdf.attrs = {"transform": {"global": "marker"}}
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": [1, 2, 3]})
        out = SpatialFrameEngine(gdf).merge(other, "cell_id", "cell_id", "inner")
        assert isinstance(out, gpd.GeoDataFrame)
        assert list(out.columns) == [*gdf.columns, "label"]
        assert out.index.name == "cell_id"
        assert out.index.tolist() == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert out.attrs == {"transform": {"global": "marker"}}

    def test_a_named_index_is_kept_when_it_is_not_the_binding_key(self, gdf):
        """Every named index level survives as the index, whatever ``left_on`` names."""
        cells = SpatialFrameTestData.CELL_IDS
        gdf = gdf.rename_axis("cell_name").assign(instance_id=cells)
        other = pd.DataFrame({"instance_id": cells[:3], "label": ["a", "b", "c"]})
        out = SpatialFrameEngine(gdf).merge(other, "instance_id", "instance_id", "inner")
        assert out.index.name == "cell_name"
        assert out.index.tolist() == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert out["instance_id"].tolist() == ["test_cell_1", "test_cell_2", "test_cell_3"]

    def test_both_levels_are_kept_when_a_compound_key_names_a_multi_index(self, gdf):
        """A MultiIndex's levels bind together and come back as the index."""
        gdf = gdf.reset_index().set_index(["cell_id", "phenotype"])
        rows = {"cell_id": ["test_cell_1", "test_cell_2"], "phenotype": ["CD8", "Tumor"]}
        other, keys = pd.DataFrame({**rows, "label": [1, 2]}), ("cell_id", "phenotype")
        out = SpatialFrameEngine(gdf).merge(other, keys, keys, "inner")
        assert out.index.names == ["cell_id", "phenotype"]
        assert out.index.tolist() == [("test_cell_1", "CD8"), ("test_cell_2", "Tumor")]
        assert out["label"].tolist() == [1, 2]

    def test_the_annotation_wins_when_a_label_collides_with_a_frame_column(self, frame):
        """A frame column the relation also carries is replaced, never suffixed."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "score": [10.0, 20.0, 30.0]})
        out = SpatialFrameEngine(frame).merge(other, "cell_id", "cell_id", "inner")
        assert list(out.columns).count("score") == 1
        assert computed_values(out["score"]) == [10.0, 20.0, 30.0]

    def test_every_frame_row_is_kept_when_the_frame_key_repeats(self, frame):
        """A many-to-one merge labels each repeated frame key from its one annotation row."""
        other = pd.DataFrame({"phenotype": ["CD8", "Tumor", "Treg"], "label": ["t", "n", "r"]})
        out = SpatialFrameEngine(frame).merge(other, "phenotype", "phenotype", "inner")
        assert computed_values(out["label"]) == ["t", "n", "t", "r", "n", "t"]

    def test_a_compound_key_merges_when_the_keys_are_given_as_pairs(self, frame):
        """A pair of keys on each side binds row-wise on both."""
        rows = {"sampleid": ["test", "test", "other"], "phenotype": ["CD8", "Tumor", "Treg"]}
        other, keys = pd.DataFrame({**rows, "label": [1, 2, 3]}), ("sampleid", "phenotype")
        out = SpatialFrameEngine(frame).merge(other, keys, keys, "inner")
        assert computed_values(out["label"]) == [1, 2, 1, 2, 1]
        assert computed_values(out["score"]) == [0.1, 0.5, 0.9, 0.7, 0.2]

    def test_unmatched_rows_keep_missing_labels_when_the_policy_is_left(self, frame):
        """A left merge keeps every frame row; unmatched rows carry a missing label."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": [1.0, 2.0, 3.0]})
        out = SpatialFrameEngine(frame).merge(other, "cell_id", "cell_id", JoinType.LEFT)
        labels = label_values(_safe_compute(out["label"]))
        assert labels == [1.0, 2.0, 3.0, None, None, None]
        assert computed_values(out["score"]) == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]

    def test_the_given_frame_is_merged_when_data_is_passed(self, frame):
        """``data`` replaces the engine's frame, so a filtered sub-plan result is merged."""
        engine = SpatialFrameEngine(frame)
        filtered = engine.select_data(select(where=where("phenotype", "CD8")))
        cells = SpatialFrameTestData.CELL_IDS
        other = pd.DataFrame({"cell_id": cells, "label": [1, 2, 3, 4, 5, 6]})
        out = engine.merge(other, "cell_id", "cell_id", "inner", left=filtered)
        assert computed_values(out["label"]) == [1, 3, 6]


class TestMergeKeyPromotion:
    """Key dtypes are promoted to a common dtype, or the pair is refused."""

    @pytest.mark.parametrize(
        ("frame_dtype", "other_dtype", "out"),
        [
            pytest.param("int32", "int64", "int64", id="int32-widens-to-int64"),
            pytest.param("int64", "int32", "int64", id="int64-absorbs-int32"),
            pytest.param("Int64", "int64", "Int64", id="nullable-int64-stays-nullable"),
            pytest.param("int64", "Int64", "Int64", id="int64-widens-to-nullable"),
        ],
    )
    def test_keys_widen_to_int64_when_integers(self, gdf, frame_dtype, other_dtype, out):
        """Integer keys meet at ``int64``, nullable when either side is."""
        gdf = gdf.astype({"count": frame_dtype})
        other = pd.DataFrame({"count": [2, 4], "label": ["a", "b"]})
        other = other.astype({"count": other_dtype})
        merged = SpatialFrameEngine(gdf).merge(other, "count", "count", "inner")
        assert merged["count"].dtype == out
        assert merged["label"].tolist() == ["a", "b"]

    @pytest.mark.parametrize(
        ("frame_dtype", "other_dtype", "out"),
        [
            pytest.param("object", "str", "object", id="object-absorbs-str"),
            pytest.param("str", "object", "str", id="str-absorbs-object"),
            pytest.param("category", "str", "category", id="known-categorical-absorbs-str"),
            pytest.param("str", "category", "str", id="str-absorbs-categorical"),
        ],
    )
    def test_frame_dtype_wins_when_keys_are_strings(self, gdf, frame_dtype, other_dtype, out):
        """A string-kind frame key keeps its dtype and casts the annotation key to it."""
        gdf = gdf.astype({"phenotype": frame_dtype})
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        other = other.astype({"phenotype": other_dtype})
        merged = SpatialFrameEngine(gdf).merge(other, "phenotype", "phenotype", "inner")
        assert merged["phenotype"].dtype == out
        assert merged["label"].tolist() == ["a", "a", "b", "a"]

    @pytest.mark.parametrize(
        ("how", "scores"),
        [("inner", [0.1, 0.9, 0.2]), ("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2])],
        ids=["inner", "left"],
    )
    def test_out_of_category_keys_match_nothing_when_categorical(self, gdf, how, scores):
        """An annotation key outside the frame's categories never binds a null frame key."""
        categories = ["CD8", "Treg", "Tumor"]
        values = ["CD8", None, "CD8", "Treg", "Tumor", "CD8"]
        gdf["phenotype"] = pd.Categorical(values, categories=categories)
        other = pd.DataFrame({"phenotype": ["CD8", "zz"], "label": ["a", "z"]})
        out = SpatialFrameEngine(gdf).merge(other, "phenotype", "phenotype", how)
        assert out["phenotype"].dtype == pd.CategoricalDtype(categories)
        assert out["score"].tolist() == scores
        matched = out[out["label"].notna()]
        assert matched["label"].tolist() == ["a", "a", "a"]
        assert matched["score"].tolist() == [0.1, 0.9, 0.2]

    def test_the_annotation_key_takes_the_frames_categories_when_they_are_known(self, ddf):
        """A known dask categorical absorbs a plain annotation key, categories intact."""
        dtype = pd.CategoricalDtype(["CD8", "Treg", "Tumor"])
        ddf = ddf.assign(phenotype=ddf["phenotype"].astype(dtype))
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        out = SpatialFrameEngine(ddf).merge(other, "phenotype", "phenotype", "inner")
        assert out.dtypes["phenotype"] == dtype
        assert out.compute()["phenotype"].dtype == dtype
        assert computed_values(out["label"]) == ["a", "a", "b", "a"]

    @pytest.mark.parametrize("other_dtype", ["str", "category"], ids=["str", "categorical"])
    def test_frame_key_takes_annotations_dtype_when_categories_unknown(self, ddf, other_dtype):
        """Unknown dask categories cannot be checked without a compute; it casts per chunk."""
        ddf = ddf.assign(phenotype=ddf["phenotype"].astype("category"))
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        other = other.astype({"phenotype": other_dtype})
        with dask.config.set(scheduler=refuse_compute):
            out = SpatialFrameEngine(ddf).merge(other, "phenotype", "phenotype", "inner")
        assert out.dtypes["phenotype"] == "str"
        assert out.compute()["phenotype"].dtype == "str"
        assert computed_values(out["label"]) == ["a", "a", "b", "a"]

    @pytest.mark.parametrize(
        ("key", "dtype", "vals"),
        [
            pytest.param("count", "int32", ["1", "2"], id="int-against-str"),
            pytest.param("phenotype", "str", [1, 2], id="str-against-int"),
            pytest.param("count", "uint64", [1, 2], id="uint64-against-int64"),
            pytest.param("phenotype", "category", [1, 2], id="unknown-category-against-int"),
        ],
    )
    def test_merge_is_refused_when_keys_have_no_common_dtype(self, ddf, key, dtype, vals):
        """A cross-kind pair, a ``uint64`` key, or a non-string key on unknown categories."""
        ddf = ddf.astype({key: dtype})
        other = pd.DataFrame({key: vals, "label": ["a", "b"]})
        with pytest.raises(MergeKeyTypeError, match=f"promotable with the frame key '{key}'"):
            SpatialFrameEngine(ddf).merge(other, key, key, "inner")


class TestDaskExecution:
    """On a dask frame nothing computes, nothing shuffles, and partitions are preserved."""

    def test_the_merge_is_lazy_and_shuffle_free_when_the_frame_is_dask(self, ddf):
        """The merged graph has no shuffle, keeps the partitions and the named index."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": ["a", "b", "c"]})
        ddf = ddf.map_partitions(pd.DataFrame.rename_axis, "point_id")
        with dask.config.set(scheduler=refuse_compute):
            out = SpatialFrameEngine(ddf).merge(other, "cell_id", "cell_id", "inner")
        assert isinstance(out, dd.DataFrame)
        assert out.npartitions == ddf.npartitions == 2
        assert not out.known_divisions
        assert not list(out.optimize().expr.find_operations(Shuffle))
        assert out.index.name == "point_id"
        assert "point_id" not in out.columns
        computed = out.compute()
        assert computed.index.tolist() == [0, 1, 2]
        assert computed["label"].tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize(
        ("how", "expected"), [("inner", "int64"), ("left", "float64")], ids=["inner", "left"]
    )
    def test_meta_reports_computed_label_dtype_when_policy_differs(self, ddf, how, expected):
        """Unmatched ``left`` rows make an integer label float; the meta says so up front."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": [1, 2, 3]})
        out = SpatialFrameEngine(ddf).merge(other, "cell_id", "cell_id", how)
        assert out.dtypes["label"] == expected
        assert out.compute()["label"].dtype == expected

    def test_masks_projections_and_reductions_stay_lazy_when_the_frame_is_dask(self, ddf):
        """Every read comes back as a dask collection without triggering a compute."""
        engine = SpatialFrameEngine(ddf)
        plan = select(column=["score", "phenotype"], where=where("phenotype", "CD8"))
        with dask.config.set(scheduler=refuse_compute):
            mask = engine.select_masks(plan)
            projected = engine.select_data(plan)
            filtered = engine.select_data(select(where=where("phenotype", "CD8")))
            reduced = engine.execute(agg("score", "mean"))
        assert isinstance(mask, dd.Series)
        assert isinstance(projected, dd.DataFrame)
        assert isinstance(filtered, dd.DataFrame)
        assert isinstance(reduced, dd.Scalar)
        assert mask.compute().tolist() == [True, False, True, False, False, True]
        assert projected.compute()["score"].tolist() == [0.1, 0.9, 0.2]

    def test_mask_is_plain_boolean_and_lazy_when_filter_meets_missing(self, missing_frame):
        """The mask form fills missing to ``False`` and carries no nullable dtype."""
        plan = select(where=not_(where("nullable_int", 1)))
        with dask.config.set(scheduler=refuse_compute):
            mask = SpatialFrameEngine(missing_frame).select_masks(plan)
        assert mask.dtype == bool
        computed = _safe_compute(mask)
        assert computed.dtype == bool
        assert computed.tolist() == [False, False, True]


class TestGroupStep:
    """A grouped plan returns its computed grouped relation, filtered before grouping."""

    @staticmethod
    def _rows(frame: pd.DataFrame) -> list[tuple]:
        """Return ``frame``'s rows as plain tuples."""
        return list(frame.itertuples(index=False, name=None))

    @pytest.mark.parametrize(
        ("grouping", "expected"),
        [
            (groupby("cluster"), [("c", 0.55), ("b", 0.2), ("a", 0.6)]),
            (groupby("cluster", order="first_seen"), [("b", 0.2), ("a", 0.6), ("c", 0.55)]),
            (groupby("cluster", groups=["a", "d"]), [("a", 0.6), ("d", np.nan)]),
        ],
        ids=["sorted-by-category", "first-seen", "listed"],
    )
    def test_the_relation_is_a_computed_frame_in_the_plans_order(
        self, frame, grouping, expected
    ):
        """Keys lead over a positional index with every source category; ``d`` is unseen."""
        engine = SpatialFrameEngine(frame)
        out = engine.select_data(select(column=agg("score", "mean"), groupby=grouping))
        #
        assert isinstance(out, pd.DataFrame)
        assert (list(out.columns), out.index.tolist(), out.attrs) == (
            ["cluster", "score"],
            list(range(len(expected))),
            {},
        )
        assert out["cluster"].tolist() == [key for key, _ in expected]
        assert list(out["cluster"].cat.categories) == ["c", "b", "d", "a"]
        np.testing.assert_allclose(out["score"], [value for _, value in expected])
        keys = engine.select_data(select(groupby="cluster"))
        assert self._rows(keys) == [("c",), ("b",), ("a",)]

    @pytest.mark.parametrize(
        ("operand", "op", "expected"),
        [
            ("masked", "sum", [0.4, 0.0, 0.0]),
            ("masked", "count", [2, 0, 0]),
            ("masked", "mean", [0.2, np.nan, np.nan]),
            ("masked", "min", [0.1, np.nan, np.nan]),
            ("masked", "max", [0.3, np.nan, np.nan]),
            (where("masked", 0.2, ">"), "any", [True, False, False]),
            (where("masked", 0.05, ">"), "all", [True, False, False]),
        ],
        ids=["sum", "count", "mean", "min", "max", "any", "all"],
    )
    def test_each_reducer_takes_its_identity_when_a_group_has_no_present_value(
        self, frame, operand, op, expected
    ):
        """``c`` is observed with every value missing and ``d`` is listed but unseen."""
        masked = frame.assign(masked=frame["score"].mask(frame["cluster"] == "c"))
        plan = select(
            column=agg(operand, op), groupby=groupby("cluster", groups=["b", "c", "d"])
        )
        out = SpatialFrameEngine(masked).select_data(plan)
        #
        assert out["cluster"].tolist() == ["b", "c", "d"]
        np.testing.assert_allclose(out["masked"].to_numpy(dtype=float), expected)

    @pytest.mark.parametrize(
        "grouping",
        [
            groupby("cluster"),
            groupby("cluster", order="first_seen"),
            groupby("cluster", groups=["a", "d", "b"]),
        ],
        ids=["sorted", "first-seen", "listed"],
    )
    def test_the_dask_relation_equals_the_geodataframe_relation(self, gdf, ddf, grouping):
        """Two partitions compute to the frame the in-memory rows give, under each order."""
        plan = select(
            column=[
                agg("score", "mean"),
                agg("count", "sum"),
                agg(where("phenotype", "CD8"), "all"),
            ],
            groupby=grouping,
        )
        out = SpatialFrameEngine(ddf).select_data(plan)
        #
        assert isinstance(out, pd.DataFrame)
        pd.testing.assert_frame_equal(out, SpatialFrameEngine(gdf).select_data(plan))

    @pytest.mark.parametrize("listed", [False, True], ids=["observed", "listed"])
    @pytest.mark.parametrize(
        ("operand", "op", "expected", "dtype"),
        [
            ("nullable_int", "sum", [1, 2, 0], np.int64),
            ("nullable_int", "count", [1, 1, 0], np.int64),
            ("nullable_int", "mean", [1.0, 2.0, np.nan], np.float64),
            ("nullable_int", "min", [1.0, 2.0, np.nan], np.float64),
            ("full", "max", [1.0, 3.0, np.nan], np.float64),
        ],
        ids=["nullable-sum", "nullable-count", "nullable-mean", "nullable-min", "int-max"],
    )
    def test_a_reduced_column_takes_its_reducers_dtype_whatever_its_input(
        self, missing_frame, operand, op, expected, dtype, listed
    ):
        """Under ``nullable_str``, ``a`` and ``b`` are observed and ``z`` only when listed."""
        grouping = groupby("nullable_str", groups=["a", "b", "z"] if listed else None)
        out = SpatialFrameEngine(missing_frame).select_data(
            select(column=agg(operand, op), groupby=grouping)
        )
        #
        np.testing.assert_array_equal(out[operand], expected if listed else expected[:2])
        assert out[operand].dtype == dtype

    @pytest.mark.parametrize(
        ("key", "low", "high"),
        [("nullable_int", 1, 2), ("nullable_str", "a", "b"), ("categorical", "a", "b")],
        ids=["nullable-integer", "nullable-string", "categorical"],
    )
    def test_a_missing_key_names_no_group(self, missing_frame, key, low, high):
        """The middle row's missing key drops it alone, and as a component the composite."""
        engine = SpatialFrameEngine(missing_frame)
        single = engine.select_data(select(column=agg("full", "sum"), groupby=key))
        composite = engine.select_data(
            select(column=agg("float_nan", "count"), groupby=[key, "full"])
        )
        #
        assert self._rows(single) == [(low, 1), (high, 3)]
        assert self._rows(composite) == [(low, 1, 1), (high, 3, 1)]

    def test_each_key_leads_under_its_label_when_two_share_a_field(self, frame):
        """Two key columns over one field stay two keys, each under its alias.

        The alias names the key whether the projection or the grouping carries it.
        """
        first, second = col("phenotype"), col("phenotype", table_key="obs")
        engine = SpatialFrameEngine(frame)
        projected = select(
            column=[first.alias("p"), second.alias("q"), agg("count", "sum")],
            groupby=GroupBy(keys=(first, second)),
        )
        keyed = select(
            column=agg("count", "sum"),
            groupby=GroupBy(keys=(first.alias("p"), second.alias("q"))),
        )
        out = engine.select_data(projected)
        #
        assert list(out.columns) == ["p", "q", "count"]
        pd.testing.assert_frame_equal(engine.select_data(keyed), out)
        assert self._rows(out) == [
            ("CD8", "CD8", 10),
            ("Treg", "Treg", 4),
            ("Tumor", "Tumor", 7),
        ]

    @pytest.mark.parametrize(
        ("plan", "match"),
        [
            (select(groupby="score"), "a grouping key is a column"),
            (select(groupby="geometry"), "Cannot group by the geometry"),
            (
                select(column=agg("geometry", "count"), groupby="cluster"),
                "Cannot reduce the geometry",
            ),
            (select(groupby=groupby("cluster", groups=["z"])), "outside its categories"),
        ],
        ids=["float", "geometry-key", "geometry-reduced", "foreign"],
    )
    def test_a_participant_that_cannot_group_is_refused_at_compile(self, gdf, plan, match):
        """Each refusal names the column and its rule before any read."""
        with pytest.raises(CompileError, match=match):
            SpatialFrameEngine(gdf).compile(plan)

    def test_the_mask_form_refuses_a_grouped_plan(self, frame):
        """The mask form names the data form as the remedy."""
        plan = select(groupby="cluster", where=where("phenotype", "CD8"))
        with pytest.raises(QueryFormRefusalError, match="The mask form"):
            SpatialFrameEngine(frame).select_masks(plan)
