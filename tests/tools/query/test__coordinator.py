"""Behavior tests for the query coordinator: how a resolved plan becomes an annotated frame."""

import dask
import dask.dataframe as dd
import pytest

from sidus.logging.exceptions import CompileError, CompileLookUpError, QueryCoordinationError
from sidus.tools.query import QueryCoordinator
from sidus.tools.query.backends._anndata import AnnDataEngine
from sidus.tools.query.backends._spatial_frame import SpatialFrameEngine
from sidus.tools.query.dsl import alias, and_, col, join, or_, select, where
from sidus.utils._utils import _safe_compute
from tests._factories import (
    AnnDataConfig,
    CellPolygonConfig,
    PointsConfig,
    create_anndata,
    create_points,
    create_polygons,
)

CELL_IDS = [f"test_cell_{i}" for i in range(1, 7)]
"""The cell ids: the GeoDataFrame's index and the dask frame's ``cell_id`` column."""

FRAME_COLUMNS = {
    "score": [0.1, 0.5, 0.9, 0.3, 0.7, 0.2],
    "phenotype": ["CD8", "Tumor", "CD8", "Treg", "Tumor", "CD8"],
}
"""Literal columns both frame fixtures carry, so expected values are shared."""


@pytest.fixture
def gdf():
    """Six cell polygons indexed by ``cell_id`` with the literal frame columns."""
    return create_polygons(CellPolygonConfig(count=6, cols=FRAME_COLUMNS))


@pytest.fixture
def ddf():
    """Six points over two partitions with the literal frame columns and a ``cell_id`` column."""
    return create_points(
        PointsConfig(count=6, npartitions=2, cols={**FRAME_COLUMNS, "cell_id": CELL_IDS})
    )


@pytest.fixture(params=["gdf", "ddf"], ids=["geodataframe", "dask"])
def frame(request):
    """Either frame fixture; the two carry identical frame columns in the same row order."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def table():
    """The first three cells, one row each, carrying a ``cluster`` and a ``phenotype``.

    The third cell's ``phenotype`` disagrees with the frame's, so a compound binding on
    ``cell_id`` and ``phenotype`` matches only the first two.
    """
    obs_cols = {"cluster": ["a", "b", "c"], "phenotype": ["CD8", "Tumor", "Treg"]}
    return create_anndata(AnnDataConfig(count=3, instance_ids=CELL_IDS[:3], obs_cols=obs_cols))


def _cell_join(how="inner", right=None):
    """A resolved join binding the frame's ``cell_id`` to table ``t``'s ``cell_id``."""
    right = col("cell_id", table_name="t") if right is None else right
    return join(col("cell_id"), "cell_id", right, "cell_id", how=how)


def _labels(series):
    """A label column's values as plain objects, missing labels as ``None``."""
    return series.astype(object).where(series.notna(), None).tolist()


def _refuse_compute(*_, **__):
    """A dask scheduler that fails the test: nothing on the frame side may compute."""
    msg = "the frame was computed"
    raise AssertionError(msg)


class TestJoinFreeEntry:
    """A plan without a join runs on the spatial frame engine alone."""

    def test_the_whole_filtered_frame_is_returned_when_the_plan_has_no_join(self, frame):
        """The frame side is filter-only: a frame projection never narrows the output."""
        plan = select(column=col("score"), where=where(col("phenotype"), "CD8"))
        out = QueryCoordinator(SpatialFrameEngine(frame)).execute(plan)
        assert isinstance(out, type(frame))
        assert list(out.columns) == list(frame.columns)
        assert _safe_compute(out)["score"].tolist() == [0.1, 0.9, 0.2]

    @pytest.mark.parametrize(
        "plan",
        [
            pytest.param(select(column=col("cluster", table_name="t")), id="projection"),
            pytest.param(
                select(where=where(col("cluster", table_name="t"), "a")), id="filter"
            ),
        ],
    )
    def test_the_plan_is_refused_when_it_addresses_a_table_without_a_join(self, frame, plan):
        """Without a join there is no annotation relation, so a table-side read is refused."""
        with pytest.raises(CompileError, match="addressed at the table 't'"):
            QueryCoordinator(SpatialFrameEngine(frame)).execute(plan)

    def test_the_frame_projection_is_refused_when_its_column_does_not_exist(self, frame):
        """A frame-side projection is validated to exist even though it never narrows."""
        plan = select(column=col("missing"))
        with pytest.raises(CompileLookUpError, match="could not be found"):
            QueryCoordinator(SpatialFrameEngine(frame)).execute(plan)


class TestJoinedEntry:
    """A joined plan splits by side and merges the annotation relation onto the frame."""

    @pytest.mark.parametrize(
        ("how", "scores", "clusters"),
        [
            pytest.param("inner", [0.1, 0.5, 0.9], ["a", "b", "c"], id="inner"),
            pytest.param(
                "left",
                [0.1, 0.5, 0.9, 0.3, 0.7, 0.2],
                ["a", "b", "c", None, None, None],
                id="left",
            ),
        ],
    )
    def test_the_labels_are_merged_onto_the_whole_frame_when_the_plan_joins(
        self, frame, table, how, scores, clusters
    ):
        """The output is the whole frame, one key column, and the projected labels."""
        plan = select(column=col("cluster", table_name="t"), join=_cell_join(how))
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, type(frame))
        computed = _safe_compute(out)
        assert {*FRAME_COLUMNS, "cell_id", "cluster"} <= set(computed.columns)
        assert list(computed.columns).count("cell_id") == 1
        assert computed["score"].tolist() == scores
        assert _labels(computed["cluster"]) == clusters

    def test_nothing_is_computed_when_a_dask_frame_is_joined(self, ddf, table):
        """The joined plan stays lazy: no compute on the frame side until the caller asks."""
        plan = select(
            column=col("cluster", table_name="t"),
            where=where(col("phenotype"), "CD8"),
            join=_cell_join(),
        )
        with dask.config.set(scheduler=_refuse_compute):
            out = QueryCoordinator(SpatialFrameEngine(ddf), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, dd.DataFrame)
        assert out.npartitions == ddf.npartitions
        computed = out.compute()
        assert computed["cell_id"].tolist() == ["test_cell_1", "test_cell_3"]
        assert _labels(computed["cluster"]) == ["a", "c"]


class TestBindingKeyProjection:
    """The annotation sub-plan always projects the binding key, once."""

    def test_the_key_is_not_projected_twice_when_the_plan_already_projects_it(
        self, frame, table
    ):
        """A projected key is the key: the relation carries it once beside the labels."""
        columns = [col("cell_id", table_name="t"), col("cluster", table_name="t")]
        plan = select(column=columns, join=_cell_join())
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert list(out.columns).count("cell_id") == 1
        assert _labels(out["cluster"]) == ["a", "b", "c"]

    def test_the_key_is_projected_beside_its_alias_when_the_plan_aliases_it(
        self, frame, table
    ):
        """An alias is a label, not the key, so both the alias and the key come out."""
        plan = select(column=alias(col("cell_id", table_name="t"), "cid"), join=_cell_join())
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert _labels(out["cid"]) == CELL_IDS[:3]
        assert out["cell_id"].tolist() == CELL_IDS[:3]

    def test_every_key_is_projected_when_the_binding_is_compound(self, frame, table):
        """A compound binding projects one column per name and matches on the pair."""
        keys = ("cell_id", "phenotype")
        compound = join(col("cell_id"), keys, col("cell_id", table_name="t"), keys)
        plan = select(column=col("cluster", table_name="t"), join=compound)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert out["cell_id"].tolist() == CELL_IDS[:2]
        assert _labels(out["cluster"]) == ["a", "b"]


class TestWhereSplitting:
    """Each relation applies the conjuncts that read it; none may read both."""

    def test_each_side_filters_its_own_relation_when_the_conjuncts_are_split(
        self, frame, table
    ):
        """A frame conjunct filters the frame and a table conjunct the annotation."""
        plan = select(
            column=col("cluster", table_name="t"),
            where=and_(
                where(col("phenotype"), "CD8"),
                where(col("cluster", table_name="t"), ["a", "b"]),
            ),
            join=_cell_join(),
        )
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert out["cell_id"].tolist() == ["test_cell_1"]
        assert _labels(out["cluster"]) == ["a"]

    @pytest.mark.parametrize(
        ("how", "cell_ids"),
        [
            pytest.param("inner", ["test_cell_2"], id="inner-semi-join"),
            pytest.param("left", CELL_IDS, id="left-keeps-every-row"),
        ],
    )
    def test_only_the_key_is_attached_when_the_table_side_only_filters(
        self, frame, table, how, cell_ids
    ):
        """A where-only side projects the key alone, and ``how`` applies to it uniformly."""
        plan = select(where=where(col("cluster", table_name="t"), "b"), join=_cell_join(how))
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert out["cell_id"].tolist() == cell_ids
        assert "cluster" not in out.columns

    @pytest.mark.parametrize(
        "predicate",
        [
            pytest.param(
                or_(
                    where(col("phenotype"), "CD8"), where(col("cluster", table_name="t"), "a")
                ),
                id="or-spanning-sides",
            ),
            pytest.param(
                where(col("phenotype"), col("phenotype", table_name="t")),
                id="frame-column-against-table-expression",
            ),
        ],
    )
    def test_the_plan_is_refused_when_a_predicate_reads_both_relations(
        self, gdf, table, predicate
    ):
        """A conjunct reading both relations cannot be split onto either engine."""
        plan = select(
            column=col("cluster", table_name="t"), where=predicate, join=_cell_join()
        )
        with pytest.raises(QueryCoordinationError, match="reads both the spatial frame"):
            _safe_compute(
                QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
            )


class _RenamingTableEngine(AnnDataEngine):
    """A table engine whose relation names its columns other than by the projected labels."""

    def select_data(self, expr, mask=None):
        """The relation, with every column renamed so no binding key survives by name."""
        out = super().select_data(expr, mask)
        return out.rename(columns=lambda name: f"read_{name}")


class TestCoordinationErrors:
    """Every contract violation raises through one coordination family, by case."""

    @pytest.mark.parametrize(
        "partial",
        [
            pytest.param(join(how="left"), id="policy-only"),
            pytest.param(join(col("cell_id"), "cell_id"), id="left-only"),
            pytest.param(
                join(right=col("cell_id", table_name="t"), right_on="cell_id"), id="right-only"
            ),
        ],
    )
    def test_the_plan_is_refused_when_its_join_is_partial(self, gdf, table, partial):
        """A partial join is refused, never completed: completion is the resolver's job."""
        plan = select(column=col("cluster", table_name="t"), join=partial)
        with pytest.raises(QueryCoordinationError, match="never completes a join"):
            _safe_compute(
                QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
            )

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            pytest.param(
                col("cell_id", table_name="t"),
                col("cell_id", table_name="t"),
                id="left-pinned",
            ),
            pytest.param(col("cell_id"), col("cell_id"), id="right-unpinned"),
            pytest.param(col("cell_id", table_name="t"), col("cell_id"), id="swapped"),
        ],
    )
    def test_the_plan_is_refused_when_its_join_breaks_the_side_contract(
        self, gdf, table, left, right
    ):
        """``left`` reads the frame and ``right`` a pinned table; sides are never swapped."""
        plan = select(
            column=col("cluster", table_name="t"),
            join=join(left, "cell_id", right, "cell_id"),
        )
        with pytest.raises(QueryCoordinationError, match="breaks the side contract"):
            _safe_compute(
                QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
            )

    @pytest.mark.parametrize(
        ("column", "predicate"),
        [
            pytest.param(col("cluster", table_name="u"), None, id="projection"),
            pytest.param(
                col("cluster", table_name="t"),
                where(col("cluster", table_name="u"), "a"),
                id="filter",
            ),
        ],
    )
    def test_the_plan_is_refused_when_a_table_side_column_names_another_table(
        self, gdf, table, column, predicate
    ):
        """Every table-side column reads the join's table; another table is never assumed."""
        plan = select(column=column, where=predicate, join=_cell_join())
        with pytest.raises(QueryCoordinationError, match="not the join's table 't'"):
            _safe_compute(
                QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
            )

    def test_the_plan_is_refused_when_it_joins_without_a_table_engine(self, gdf):
        """A coordinator built for one relation cannot execute a joined plan."""
        plan = select(column=col("cluster", table_name="t"), join=_cell_join())
        with pytest.raises(QueryCoordinationError, match="built without a table engine"):
            QueryCoordinator(SpatialFrameEngine(gdf)).execute(plan)

    def test_the_plan_is_refused_when_the_frame_engine_cannot_merge(self, table):
        """Join execution is the frame engine's capability, checked before anything runs."""
        plan = select(column=col("cluster", table_name="t"), join=_cell_join())
        coordinator = QueryCoordinator(AnnDataEngine(table), AnnDataEngine(table))
        with pytest.raises(QueryCoordinationError, match="cannot merge"):
            coordinator.execute(plan)

    @pytest.mark.parametrize(
        ("binding", "table_engine", "match"),
        [
            pytest.param(
                join(
                    alias(col("cell_id"), "cell_ref"),
                    "cell_ref",
                    _cell_join().right,
                    "cell_id",
                ),
                AnnDataEngine,
                "'cell_ref' is not a column or index level of the spatial frame",
                id="frame-key",
            ),
            pytest.param(
                _cell_join(),
                _RenamingTableEngine,
                "'cell_id' is not a column of the annotation relation",
                id="annotation-key",
            ),
        ],
    )
    def test_the_plan_is_refused_when_a_binding_key_is_missing_from_its_relation(
        self, frame, table, binding, table_engine, match
    ):
        """Keys are checked against the relations themselves; the frame from metadata only."""
        plan = select(column=col("cluster", table_name="t"), join=binding)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), table_engine(table))
        with (
            dask.config.set(scheduler=_refuse_compute),
            pytest.raises(QueryCoordinationError, match=match),
        ):
            coordinator.execute(plan)
