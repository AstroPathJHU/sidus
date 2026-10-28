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
    QueryPlanTypeError,
    SidusValueError,
)
from sidus.testing import SpatialFrameTestData, computed_values, label_values, refuse_compute
from sidus.tools._query import agg, alias, and_, col, not_, or_, select, where
from sidus.tools._query._expr import Column, Join, Select
from sidus.tools._query._types import JoinType
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine
from sidus.utils._utils import _safe_compute

MISSING_COLUMNS = {
    "nullable_int": (pd.array([1, None, 2], dtype="Int64"), 1),
    "nullable_str": (pd.array(["a", None, "b"], dtype="string"), "a"),
    "categorical": (
        pd.Categorical(["a", None, "b"], categories=["a", "b"], ordered=True),
        "a",
    ),
    "float_nan": (np.array([1.0, np.nan, 2.0]), 1.0),
}
"""Columns whose middle row is missing, each with the value its first row holds."""


@pytest.fixture(params=["pandas", "dask"])
def missing_frame(request):
    """Three rows over every missing-capable dtype, the middle one missing, and a full column."""
    columns = {name: values for name, (values, _) in MISSING_COLUMNS.items()}
    data = pd.DataFrame({**columns, "full": [1, 2, 3]})
    return data if request.param == "pandas" else dd.from_pandas(data, npartitions=2)


class TestColumnSelection:
    """Columns resolve to the frame's columns or its index, or fail naming why not."""

    def test_the_column_is_read_when_the_field_names_it(self, frame):
        """A plain field reads the column unchanged, and ``obs`` is the one table key accepted."""
        engine = SpatialFrameEngine(frame)
        expected = [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        assert computed_values(engine.execute(col("score"))) == expected
        assert computed_values(engine.execute(col("score", table_key="obs"))) == expected

    def test_the_index_is_read_as_a_named_series_when_the_field_names_it(self, gdf):
        """A field equal to the index name reads the index, named by it."""
        out = SpatialFrameEngine(gdf).execute(col("cell_id"))
        assert out.name == "cell_id"
        assert out.tolist() == [
            "test_cell_1",
            "test_cell_2",
            "test_cell_3",
            "test_cell_4",
            "test_cell_5",
            "test_cell_6",
        ]

    def test_the_column_wins_when_the_index_shares_its_name(self, gdf):
        """A column named like the index is read instead of the index."""
        gdf["cell_id"] = ["c1", "c2", "c3", "c4", "c5", "c6"]
        out = SpatialFrameEngine(gdf).execute(col("cell_id"))
        assert out.tolist() == ["c1", "c2", "c3", "c4", "c5", "c6"]

    def test_the_output_is_labeled_and_its_values_unchanged_when_aliased(self, frame):
        """An alias sets the output name wherever a label applies; values are unaffected."""
        engine = SpatialFrameEngine(frame)
        column = alias(col("score"), "s")
        assert engine.compile(column).label == "s"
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
    def test_the_column_is_refused_when_the_frame_cannot_resolve_it(
        self, frame, field, facet, match
    ):
        """A table-addressed column, an AnnData-only facet, or an unknown field raises."""
        with pytest.raises(CompileError, match=match):
            SpatialFrameEngine(frame).compile(col(field, **facet))


class TestWhereEvaluation:
    """Comparisons over a frame column produce a row mask."""

    @pytest.mark.parametrize(
        ("field", "value", "operator", "expected"),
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
            ("score", "*", None, [True, True, True, True, True, True]),
            ("score", None, None, [True, True, True, True, True, True]),
        ],
        ids=[
            "eq",
            "ne",
            "gt",
            "lt",
            "ge",
            "le",
            "isin",
            "not-in",
            "between-is-inclusive",
            "bitwise-and-tests-the-low-bit",
            "bitwise-or-tests-nonzero",
            "wildcard-is-a-noop",
            "none-is-a-noop",
        ],
    )
    def test_the_operator_lowers_to_its_mask_when_the_comparison_is_evaluated(
        self, frame, field, value, operator, expected
    ):
        """Every operator, and the no-op, produces the mask its name promises."""
        out = SpatialFrameEngine(frame).execute(where(field, value, operator))
        assert computed_values(out) == expected

    def test_the_right_side_is_evaluated_when_it_is_an_expression(self, frame):
        """A column compared against another expression compares the two reads row-wise."""
        out = SpatialFrameEngine(frame).execute(where(col("count"), col("count"), ">="))
        assert computed_values(out) == [True, True, True, True, True, True]

    @pytest.mark.parametrize(
        ("field", "predicate", "expected"),
        [
            *(
                pytest.param(field, predicate, expected, id=f"{name}-{field}")
                for field in MISSING_COLUMNS
                for name, predicate, expected in [
                    ("eq", where, [True, False, False]),
                    ("ne", lambda f, v: where(f, v, "ne"), [False, False, True]),
                    ("not-in", lambda f, v: where(f, [v], "not_in"), [False, False, True]),
                    ("not-eq", lambda f, v: not_(where(f, v)), [False, False, True]),
                ]
            ),
            *(
                pytest.param(
                    field,
                    lambda f, v: where(f, v, ">"),
                    [False, False, True],
                    id=f"gt-{field}",
                )
                for field in ["nullable_int", "float_nan"]
            ),
        ],
    )
    def test_the_missing_row_is_dropped_when_any_comparison_is_applied(
        self, missing_frame, field, predicate, expected
    ):
        """No spelling of a comparison selects a missing value; ``>`` takes numeric columns."""
        engine = SpatialFrameEngine(missing_frame)
        plan = select(column="full", where=predicate(field, MISSING_COLUMNS[field][1]))
        assert computed_values(engine.select_masks(plan)) == expected
        assert computed_values(engine.select_data(plan)) == [
            full for full, keep in zip([1, 2, 3], expected, strict=True) if keep
        ]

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
        [
            pytest.param(where("full", 2), [True, False, True], id="unknown-conjunction"),
            pytest.param(where("full", 2, "ne"), [False, True, False], id="false-conjunction"),
        ],
    )
    def test_the_negated_conjunction_follows_kleene_logic_when_one_operand_is_missing(
        self, missing_frame, other, expected
    ):
        """``missing and False`` is ``False``, so ``not`` selects; otherwise it stays missing."""
        predicate = not_(and_(where("nullable_int", 0, ">"), other))
        mask = SpatialFrameEngine(missing_frame).select_masks(select(where=predicate))
        assert computed_values(mask) == expected

    def test_every_row_is_kept_when_the_predicate_is_a_noop(self, missing_frame):
        """The no-op is an all-``True`` mask, the missing row included."""
        mask = SpatialFrameEngine(missing_frame).select_masks(
            select(where=where("nullable_int", None))
        )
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
    def test_the_column_collapses_to_a_scalar_when_a_reduction_is_applied(
        self, frame, field, operator, expected
    ):
        """A reduction collapses the one axis there is, so the artifact has no axis."""
        compiled = SpatialFrameEngine(frame).compile(agg(field, operator))
        assert computed_values(compiled(frame)) == pytest.approx(expected)
        assert (compiled.return_type, compiled.axis) == ("scalar", None)

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [pytest.param("mean", 1.5, id="mean"), pytest.param("count", 2, id="count")],
    )
    def test_the_stored_nan_is_skipped_when_a_float_column_reduces(
        self, missing_frame, operator, expected
    ):
        """``float_nan`` is ``[1, NaN, 2]``; the ``NaN`` is missing, as on the AnnData engine."""
        out = SpatialFrameEngine(missing_frame).execute(agg("float_nan", operator))
        assert computed_values(out) == pytest.approx(expected)

    def test_the_scalar_broadcasts_when_a_column_is_compared_against_it(self, frame):
        """A reduction on the right of a comparison applies to every row."""
        predicate = where(col("score"), agg("score", "mean"), ">")
        out = SpatialFrameEngine(frame).execute(predicate)
        assert computed_values(out) == [False, True, True, False, True, False]

    def test_the_scalar_broadcasts_when_projected_beside_a_column(self, frame):
        """A mixed projection carries the reduction on every row of the column."""
        plan = select(column=[col("count"), alias(agg("score", "mean"), "mean_score")])
        out = SpatialFrameEngine(frame).execute(plan)
        assert list(out.columns) == ["count", "mean_score"]
        assert computed_values(out["count"]) == [1, 2, 3, 4, 5, 6]
        assert computed_values(out["mean_score"]) == pytest.approx([0.45] * 6)

    def test_the_reductions_project_as_one_row_when_every_column_is_scalar(self, frame):
        """A projection of only reductions is one row, never a broadcast column."""
        plan = select(column=[agg("score", "mean"), alias(agg("immune", "any"), "has_immune")])
        out = _safe_compute(SpatialFrameEngine(frame).execute(plan))
        assert list(out.columns) == ["score", "has_immune"]
        assert out.shape == (1, 2)
        assert out["score"].iloc[0] == pytest.approx(0.45)
        assert bool(out["has_immune"].iloc[0]) is True

    def test_the_return_type_stays_scalar_when_two_reductions_are_compared(self, frame):
        """Comparing two scalar reductions returns a scalar, not a mask."""
        engine = SpatialFrameEngine(frame)
        predicate = where(agg("score", "mean"), agg("count", "mean"), "<")
        compiled = engine.compile(predicate)
        assert compiled.return_type == "scalar"
        assert bool(computed_values(compiled(frame))) is True
        assert engine.compile(and_(predicate, predicate)).return_type == "scalar"

    def test_the_predicate_is_refused_as_a_mask_when_it_is_scalar(self, frame):
        """A scalar comparison cannot filter a projection or be returned as a mask."""
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        with pytest.raises(CompileError, match="not a boolean mask"):
            SpatialFrameEngine(frame).compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            SpatialFrameEngine(frame).select_masks(select(where=predicate))

    @pytest.mark.parametrize("backend", ["pandas", "dask"])
    @pytest.mark.parametrize("operator", ["any", "all"])
    def test_the_reduction_is_false_when_the_predicate_is_missing_on_every_row(
        self, backend, operator
    ):
        """A missing entry fills to ``False`` before ``any`` or ``all`` reduces it (ADR 0011)."""
        data = pd.DataFrame({"value": pd.array([None, None, None], dtype="Int64")})
        if backend == "dask":
            data = dd.from_pandas(data, npartitions=2)
        reduced = agg(where("value", 0, ">"), operator)
        out = computed_values(SpatialFrameEngine(data).execute(reduced))
        assert bool(out) is False


class TestSelectEvaluation:
    """A plan filters the frame first, then projects."""

    def test_the_whole_frame_is_returned_when_nothing_is_projected(self, frame):
        """An empty plan is the frame itself; a filter-only plan keeps every column and class."""
        engine = SpatialFrameEngine(frame)
        assert engine.execute(select()) is frame
        out = engine.select_data(select(where=where("phenotype", "CD8")))
        assert type(out) is type(frame)
        assert list(out.columns) == list(frame.columns)
        assert computed_values(out["score"]) == [0.1, 0.9, 0.2]

    def test_the_filter_selects_rows_before_a_projection_or_a_reduction_when_the_plan_filters(
        self, frame
    ):
        """A projected column reads, and a projected reduction summarizes, the selected rows."""
        engine = SpatialFrameEngine(frame)
        selected = where("phenotype", "CD8")
        column = engine.execute(select(column="score", where=selected))
        assert computed_values(column) == [0.1, 0.9, 0.2]
        reduced = engine.execute(select(column=agg("score", "mean"), where=selected))
        assert computed_values(reduced) == pytest.approx(0.4)

    def test_the_geometry_passes_through_when_it_is_projected(self, gdf):
        """Geometry is data to a projection; the geometries come back untouched."""
        out = SpatialFrameEngine(gdf).execute(select(column=["geometry", "score"]))
        assert list(out.columns) == ["geometry", "score"]
        assert out["geometry"].tolist() == gdf["geometry"].tolist()

    def test_the_select_is_refused_when_it_groups(self, frame):
        """``groupby`` is accepted by the IR but has no frame lowering."""
        with pytest.raises(NotImplementedError, match=r"'groupby'.*phenotype"):
            SpatialFrameEngine(frame).compile(select(column="score", groupby="phenotype"))

    def test_the_mask_is_returned_when_the_plan_filters_and_none_otherwise(self, frame):
        """``select_masks`` is the filter alone, ``None`` without one."""
        engine = SpatialFrameEngine(frame)
        assert engine.select_masks(select(column="score")) is None
        mask = engine.select_masks(select(column="score", where=where("phenotype", "CD8")))
        assert computed_values(mask) == [True, False, True, False, False, True]

    @pytest.mark.parametrize("name", ["on_sampleid", "on_region"])
    def test_the_plan_is_returned_unchanged_when_a_restriction_is_given(self, frame, name):
        """Sample and region restriction are the annotation side's; the frame plan passes."""
        plan = select(column="score", where=where("phenotype", "CD8"))
        assert getattr(SpatialFrameEngine(frame), name)(plan, "test") is plan


class TestEngineConstruction:
    """The engine pins the row axis."""

    def test_the_axis_is_pinned_to_obs_when_the_engine_is_built(self, frame):
        """A frame has rows only, so queries join on ``obs`` and ``var`` is refused."""
        engine = SpatialFrameEngine(frame)
        assert engine.axis == "obs"
        assert engine.data is frame
        with pytest.raises(SidusValueError, match="rows only"):
            SpatialFrameEngine(frame, axis="var")


class TestEngineRefusesJoinedPlans:
    """A plan carrying a relational join is refused at every engine entry point."""

    @pytest.mark.parametrize(
        "name",
        ["execute", "select_data", "select_masks", "on_sampleid", "on_region", "compile"],
    )
    def test_every_entry_point_refuses_the_plan_when_it_carries_a_join(self, gdf, name):
        """Joins are resolved above the engines; the frame engine's join role is ``merge``."""
        plan = Select(
            join=Join(
                left=Column(field="cell_id"), right=Column(field="cell_id", table_name="t")
            )
        )
        with pytest.raises(NotImplementedError, match="relational join"):
            getattr(SpatialFrameEngine(gdf), name)(plan)


class TestEngineRefusesBareNodes:
    """The selection entry points take a plan; ``compile`` takes any expression."""

    @pytest.mark.parametrize(
        "name", ["select_data", "select_masks", "on_sampleid", "on_region"]
    )
    def test_every_entry_point_refuses_the_input_when_it_is_not_a_plan(self, frame, name):
        """A bare predicate and a raw plan mapping are refused rather than wrapped."""
        entry_point = getattr(SpatialFrameEngine(frame), name)
        with pytest.raises(QueryPlanTypeError, match="take a plan; got a 'where'"):
            entry_point(where("phenotype", "CD8"))
        with pytest.raises(QueryPlanTypeError, match="take a plan; got a 'dict'"):
            entry_point(select(where=where("phenotype", "CD8")).model_dump())

    def test_a_bare_column_compiles_when_handed_to_compile(self, frame):
        """``compile`` lowers a bare column, as the coordinator's existence check needs."""
        compiled = SpatialFrameEngine(frame).compile(col("score"))
        assert computed_values(compiled(frame)) == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]


class TestMergeSemantics:
    """Annotation labels merge onto the frame column-to-column."""

    def test_the_keys_merge_into_one_column_when_their_names_match(self, frame):
        """An inner merge keeps matched rows in frame order, one key column, and the labels last."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": ["a", "b", "c"]})
        out = SpatialFrameEngine(frame).merge(other, "cell_id", "cell_id", "inner")
        assert type(out) is type(frame)
        assert list(out.columns).count("cell_id") == 1
        assert list(out.columns)[-1] == "label"
        assert computed_values(out["label"]) == ["a", "b", "c"]
        assert computed_values(out["score"]) == [0.1, 0.5, 0.9]

    def test_the_index_is_promoted_and_attrs_survive_when_a_geodataframe_is_merged(self, gdf):
        """The named index becomes the first column, the result is re-indexed, ``attrs`` stay."""
        gdf.attrs = {"transform": {"global": "marker"}}
        other = pd.DataFrame(
            {"cell_id": SpatialFrameTestData.CELL_IDS[:3], "label": [1, 2, 3]}
        )
        out = SpatialFrameEngine(gdf).merge(other, "cell_id", "cell_id", "inner")
        assert isinstance(out, gpd.GeoDataFrame)
        assert list(out.columns) == [
            "cell_id",
            "geometry",
            "sampleid",
            "phenotype",
            "immune",
            "score",
            "region",
            "count",
            "label",
        ]
        assert out.index.tolist() == [0, 1, 2]
        assert out["cell_id"].tolist() == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert out.attrs == {"transform": {"global": "marker"}}

    def test_a_named_index_comes_back_as_a_column_when_it_is_not_the_binding_key(self, gdf):
        """Every named index level survives the merge as data, whatever ``left_on`` names."""
        cells = SpatialFrameTestData.CELL_IDS
        gdf = gdf.rename_axis("cell_name").assign(instance_id=cells)
        other = pd.DataFrame({"instance_id": cells[:3], "label": ["a", "b", "c"]})
        out = SpatialFrameEngine(gdf).merge(other, "instance_id", "instance_id", "inner")
        assert out["cell_name"].tolist() == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert out["instance_id"].tolist() == ["test_cell_1", "test_cell_2", "test_cell_3"]

    def test_both_levels_come_back_as_columns_when_a_compound_key_names_a_multi_index(
        self, gdf
    ):
        """A MultiIndex's levels are promoted together, so a pair of levels can bind."""
        gdf = gdf.reset_index().set_index(["cell_id", "phenotype"])
        other = pd.DataFrame(
            {
                "cell_id": ["test_cell_1", "test_cell_2"],
                "phenotype": ["CD8", "Tumor"],
                "label": [1, 2],
            }
        )
        keys = ("cell_id", "phenotype")
        out = SpatialFrameEngine(gdf).merge(other, keys, keys, "inner")
        assert out["cell_id"].tolist() == ["test_cell_1", "test_cell_2"]
        assert out["phenotype"].tolist() == ["CD8", "Tumor"]
        assert out["label"].tolist() == [1, 2]

    def test_both_keys_are_kept_when_their_names_differ(self, frame):
        """A differing annotation key name comes back as its own column before the labels."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cid": cells, "label": ["a", "b", "c"]})
        out = SpatialFrameEngine(frame).merge(other, "cell_id", "cid", "inner")
        assert list(out.columns)[-2:] == ["cid", "label"]
        assert computed_values(out["cid"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert computed_values(out["cell_id"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]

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
        other = pd.DataFrame(
            {
                "sampleid": ["test", "test", "other"],
                "phenotype": ["CD8", "Tumor", "Treg"],
                "label": [1, 2, 3],
            }
        )
        out = SpatialFrameEngine(frame).merge(
            other, ("sampleid", "phenotype"), ("sampleid", "phenotype"), "inner"
        )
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
        """``data`` replaces the engine's frame, so a filtered sub-plan result is what merges."""
        engine = SpatialFrameEngine(frame)
        filtered = engine.select_data(select(where=where("phenotype", "CD8")))
        other = pd.DataFrame(
            {"cell_id": SpatialFrameTestData.CELL_IDS, "label": [1, 2, 3, 4, 5, 6]}
        )
        out = engine.merge(other, "cell_id", "cell_id", "inner", data=filtered)
        assert computed_values(out["label"]) == [1, 3, 6]


class TestMergeKeyPromotion:
    """Key dtypes are promoted to a common dtype, or the pair is refused."""

    @pytest.mark.parametrize(
        ("frame_dtype", "other_dtype", "expected"),
        [
            pytest.param("int32", "int64", "int64", id="int32-widens-to-int64"),
            pytest.param("int64", "int32", "int64", id="int64-absorbs-int32"),
            pytest.param("Int64", "int64", "Int64", id="nullable-int64-stays-nullable"),
            pytest.param("int64", "Int64", "Int64", id="int64-widens-to-nullable"),
        ],
    )
    def test_both_keys_widen_to_int64_when_the_keys_are_integers(
        self, gdf, frame_dtype, other_dtype, expected
    ):
        """Integer keys meet at ``int64``, nullable when either side is."""
        gdf = gdf.astype({"count": frame_dtype})
        other = pd.DataFrame({"count": [2, 4], "label": ["a", "b"]})
        out = SpatialFrameEngine(gdf).merge(
            other.astype({"count": other_dtype}), "count", "count", "inner"
        )
        assert out["count"].dtype == expected
        assert out["label"].tolist() == ["a", "b"]

    @pytest.mark.parametrize(
        ("frame_dtype", "other_dtype", "expected"),
        [
            pytest.param("object", "str", "object", id="object-absorbs-str"),
            pytest.param("str", "object", "str", id="str-absorbs-object"),
            pytest.param("category", "str", "category", id="known-categorical-absorbs-str"),
            pytest.param("str", "category", "str", id="str-absorbs-categorical"),
        ],
    )
    def test_the_frames_dtype_absorbs_the_annotations_when_the_keys_are_strings(
        self, gdf, frame_dtype, other_dtype, expected
    ):
        """A string-kind frame key keeps its dtype and casts the annotation key to it."""
        gdf = gdf.astype({"phenotype": frame_dtype})
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        out = SpatialFrameEngine(gdf).merge(
            other.astype({"phenotype": other_dtype}), "phenotype", "phenotype", "inner"
        )
        assert out["phenotype"].dtype == expected
        assert out["label"].tolist() == ["a", "a", "b", "a"]

    @pytest.mark.parametrize(
        ("how", "expected_scores"),
        [("inner", [0.1, 0.9, 0.2]), ("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2])],
        ids=["inner", "left"],
    )
    def test_out_of_category_keys_match_nothing_when_the_frame_key_is_categorical(
        self, gdf, how, expected_scores
    ):
        """An annotation key outside the frame's categories never binds a null frame key."""
        categories = ["CD8", "Treg", "Tumor"]
        gdf["phenotype"] = pd.Categorical(
            ["CD8", None, "CD8", "Treg", "Tumor", "CD8"], categories=categories
        )
        other = pd.DataFrame({"phenotype": ["CD8", "zz"], "label": ["a", "z"]})
        out = SpatialFrameEngine(gdf).merge(other, "phenotype", "phenotype", how)
        assert out["phenotype"].dtype == pd.CategoricalDtype(categories)
        assert out["score"].tolist() == expected_scores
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

    @pytest.mark.parametrize(
        "other_dtype",
        [pytest.param("str", id="str"), pytest.param("category", id="string-categorical")],
    )
    def test_the_frame_key_takes_the_annotations_dtype_when_its_categories_are_unknown(
        self, ddf, other_dtype
    ):
        """An unknown dask categorical cannot be matched without a compute; it is cast per chunk."""
        ddf = ddf.assign(phenotype=ddf["phenotype"].astype("category"))
        assert not ddf["phenotype"].cat.known
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        other = other.astype({"phenotype": other_dtype})
        with dask.config.set(scheduler=refuse_compute):
            out = SpatialFrameEngine(ddf).merge(other, "phenotype", "phenotype", "inner")
        assert out.dtypes["phenotype"] == "str"
        assert out.compute()["phenotype"].dtype == "str"
        assert computed_values(out["label"]) == ["a", "a", "b", "a"]

    @pytest.mark.parametrize(
        ("key", "frame_dtype", "values"),
        [
            pytest.param("count", "int32", ["1", "2"], id="int-against-str"),
            pytest.param("phenotype", "str", [1, 2], id="str-against-int"),
            pytest.param("count", "uint64", [1, 2], id="uint64-against-int64"),
        ],
    )
    def test_the_merge_is_refused_when_the_keys_have_no_common_dtype(
        self, frame, key, frame_dtype, values
    ):
        """A cross-kind pair, or an unsigned 64-bit key, raises naming both keys and dtypes."""
        frame = frame.astype({key: frame_dtype})
        other = pd.DataFrame({key: values, "label": ["a", "b"]})
        with pytest.raises(MergeKeyTypeError, match=f"promotable with the frame key '{key}'"):
            SpatialFrameEngine(frame).merge(other, key, key, "inner")

    def test_the_unknown_categorical_is_refused_when_the_annotation_key_is_not_a_string(
        self, ddf
    ):
        """Only a string key can bind an unknown categorical, whose own kind cannot be checked."""
        ddf = ddf.assign(phenotype=ddf["phenotype"].astype("category"))
        other = pd.DataFrame({"phenotype": [1, 2], "label": ["a", "b"]})
        with pytest.raises(
            MergeKeyTypeError, match="promotable with the frame key 'phenotype'"
        ):
            SpatialFrameEngine(ddf).merge(other, "phenotype", "phenotype", "inner")


class TestDaskExecution:
    """On a dask frame nothing computes, nothing shuffles, and partitions are preserved."""

    def test_the_merge_is_lazy_and_shuffle_free_when_the_frame_is_dask(self, ddf):
        """The merged graph has no shuffle, keeps the partition count, and clears divisions."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": ["a", "b", "c"]})
        with dask.config.set(scheduler=refuse_compute):
            out = SpatialFrameEngine(ddf).merge(other, "cell_id", "cell_id", "inner")
        assert isinstance(out, dd.DataFrame)
        assert out.npartitions == ddf.npartitions == 2
        assert not out.known_divisions
        assert not list(out.optimize().expr.find_operations(Shuffle))
        assert out.compute()["label"].tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize(
        ("how", "expected"), [("inner", "int64"), ("left", "float64")], ids=["inner", "left"]
    )
    def test_the_meta_reports_the_computed_label_dtype_when_the_policy_differs(
        self, ddf, how, expected
    ):
        """Unmatched ``left`` rows make an integer label float; the meta says so up front."""
        other = pd.DataFrame(
            {"cell_id": SpatialFrameTestData.CELL_IDS[:3], "label": [1, 2, 3]}
        )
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

    def test_the_mask_is_plain_boolean_and_lazy_when_the_filter_meets_a_missing_value(
        self, missing_frame
    ):
        """The mask form fills missing to ``False`` and carries no nullable dtype."""
        plan = select(where=not_(where("nullable_int", 1)))
        with dask.config.set(scheduler=refuse_compute):
            mask = SpatialFrameEngine(missing_frame).select_masks(plan)
        assert mask.dtype == bool
        computed = _safe_compute(mask)
        assert computed.dtype == bool
        assert computed.tolist() == [False, False, True]
