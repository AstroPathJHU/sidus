"""Tests for the executing ``query`` and ``query_mask`` in ``sidus.tools.query_api``.

``query`` is pinned for its delta over ``ElementHandler.query``: element-kind restriction,
single-result unwrapping, a bare element, the built plan, the ``as_sdata`` laziness, and the
grouped relation and its refusals. ``query_mask`` is pinned for its delta over
``ElementHandler.query_mask``: table-only resolution, the built plan, the grouped-plan
refusal, and the one-table requirement.
"""

import anndata as ad
import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from geopandas import GeoDataFrame
from pydantic import ValidationError
from xarray import DataArray

from sidus.logging.exceptions import CompileError, QueryFormRefusalError
from sidus.testing import (
    AnnDataConfig,
    PointsConfig,
    SpatialDataConfig,
    create_anndata,
    create_sdata,
    refuse_compute,
)
from sidus.tools import agg, groupby, query, query_mask, select


class TestQuery:
    """`query` runs a query on a `SpatialData` or a bare element and returns the result."""

    def test_returns_each_kinds_result_alone_when_one_element_resolves(self, sdata_image):
        """One resolved element unwraps to its kind's result, not a container."""
        image = query(sdata_image, "test", images="hires_image")
        shapes = query(sdata_image, "test", shapes="shapes", column="total_counts", how="left")
        points = query(sdata_image, "test", points="points", where={"genes": "CD8"})
        table = query(sdata_image, "test", tables="rna", column="total_counts")
        #
        assert isinstance(image, DataArray)
        assert dict(image.sizes) == {"c": 3, "y": 64, "x": 128}
        assert isinstance(shapes, GeoDataFrame)
        assert shapes["total_counts"].tolist() == [5, 10, 15, 20]
        assert isinstance(points, dd.DataFrame)
        assert set(points["genes"].compute()) == {"CD8"}
        assert list(table) == [5, 10, 15, 20]

    def test_a_filter_only_table_query_returns_the_filtered_matrix(self, sdata_image):
        """A filter with nothing projected restricts the matrix to the matching rows."""
        matrix = query(sdata_image, "test", tables="rna", where={"total_counts": [5, 10]})
        #
        np.testing.assert_array_equal(matrix, [[0, 1, 2], [3, 4, 5]])

    @pytest.mark.parametrize(
        ("sampleid", "expected"),
        [
            pytest.param("test", ["test_1", "test_2"], id="carried"),
            pytest.param(
                "absent", ["test_1", "test_2", "other_1", "other_2"], id="not-carried"
            ),
        ],
    )
    def test_a_merged_table_is_restricted_to_the_requested_sample(
        self, sdata_image, sampleid, expected
    ):
        """A carried sample keeps its rows of a merged table; an absent one restricts nothing."""
        samples = [
            create_anndata(
                AnnDataConfig(sampleid=sample, count=2, instance_prefix=f"{sample}_")
            )
            for sample in ("test", "other")
        ]
        merged = ad.concat(samples, index_unique="-")
        merged.uns = samples[0].uns
        sdata_image["merged_rna"] = merged

        out = query(sdata_image, sampleid, tables="merged_rna", column="cell_id")

        assert list(out) == expected

    def test_axis_var_aligns_a_table_query_to_the_features(self, sdata_image):
        """A var column is read along the features."""
        out = query(sdata_image, "test", tables="rna", column="var_col", axis="var")
        #
        assert list(out) == [5, 10, 15]

    def test_a_table_query_reads_the_layer_named_beside_its_clauses(self, sdata_image):
        """A top-level ``layer_name`` is the layer a ``field`` beside it or the matrix reads."""
        feature = query(
            sdata_image, "test", tables="rna", field="var2", layer_name="normalized"
        )
        matrix = query(sdata_image, "test", tables="rna", layer_name="normalized")
        #
        assert list(feature) == [101, 104, 107, 110]
        np.testing.assert_array_equal(matrix, np.arange(12).reshape(4, 3) + 100)

    @pytest.mark.parametrize(
        ("fixture", "where_clause", "expected"),
        [
            ("adata", {"group": "A"}, [[0, 1, 2], [6, 7, 8]]),
            ("cell_shapes", {"region": "tumor"}, {"tumor"}),
            ("points", {"genes": "CD8"}, {"CD8"}),
        ],
        ids=["table", "shapes", "points"],
    )
    def test_queries_a_bare_element(self, fixture, where_clause, expected, request):
        """A bare table returns its filtered matrix; a bare frame keeps the matching rows."""
        element = request.getfixturevalue(fixture)
        column = next(iter(where_clause))
        out = query(element, where=where_clause)
        #
        if fixture == "adata":
            np.testing.assert_array_equal(out, expected)
            return
        values = out[column].compute() if isinstance(out, dd.DataFrame) else out[column]
        #
        assert len(values) > 0
        assert set(values) == expected

    @pytest.mark.parametrize(
        ("selector", "field"), [("tables", None), ("shapes", "total_counts")]
    )
    def test_a_built_plan_returns_what_the_keyword_clauses_return(
        self, sdata_image, selector, field
    ):
        """``select=`` takes a plan built with `select` in place of the keyword clauses."""
        name = {"tables": "rna", "shapes": "shapes"}[selector]
        clauses = {"column": "total_counts", "where": {"total_counts": [10, 15]}}
        #
        built = query(sdata_image, "test", **{selector: name}, select=select(**clauses))
        keywords = query(sdata_image, "test", **{selector: name}, **clauses)
        #
        if field is None:
            assert list(built) == list(keywords) == [10, 15]
        else:
            assert built[field].tolist() == keywords[field].tolist() == [10, 15]

    @pytest.mark.parametrize(
        "selector", [{"tables": "rna"}, {"element_type": "tables"}], ids=["named", "type"]
    )
    def test_resolution_is_restricted_to_the_named_kinds(self, sdata_image, selector):
        """A named kind, or ``element_type``, keeps the sample's other elements out."""
        out = query(sdata_image, "test", **selector, column="total_counts")
        #
        assert list(out) == [5, 10, 15, 20]

    def test_as_sdata_of_a_sample_without_clauses_leaves_its_points_lazy(self):
        """A sample queried whole into a `SpatialData` computes none of its points."""
        sdata = create_sdata(
            SpatialDataConfig(points_config=PointsConfig(npartitions=3), points_table=True)
        )
        #
        with dask.config.set(scheduler=refuse_compute):
            out = query(sdata, "test", as_sdata=True)
        #
        assert isinstance(out["test_points"], dd.DataFrame)
        assert out["test_points"].npartitions == 3

    def test_a_grouped_table_query_returns_its_grouped_relation(self, sdata_image):
        """The element id and keys lead, each reduction named for its field, in built order."""
        sdata_image["test_rna"].obs["leiden"] = pd.Categorical(["1", "0", "1", "0"])
        #
        out = query(
            sdata_image,
            "test",
            tables="rna",
            column=agg("total_counts", "mean"),
            groupby="leiden",
        )
        keys = query(
            sdata_image, "test", tables="rna", groupby=groupby("leiden", order="first_seen")
        )
        #
        assert isinstance(out, pd.DataFrame)
        assert list(out.itertuples(index=False, name=None)) == [
            ("test_rna", "0", 15.0),
            ("test_rna", "1", 10.0),
        ]
        assert keys["leiden"].tolist() == ["1", "0"]

    @pytest.mark.parametrize(
        ("clauses", "error", "match"),
        [
            ({"column": "total_counts", "groupby": "leiden"}, ValidationError, "grouping key"),
            ({"groupby": "var_col"}, CompileError, "a grouping key is a column"),
        ],
        ids=["plan-shape", "compile"],
    )
    def test_a_grouped_plan_without_a_grouped_meaning_is_refused(
        self, sdata_image, clauses, error, match
    ):
        """A plan-shape refusal arrives wrapped by pydantic; a compile refusal arrives bare."""
        sdata_image["test_rna"].obs["leiden"] = pd.Categorical(["1", "0", "1", "0"])
        with pytest.raises(error, match=match):
            query(sdata_image, "test", tables="rna", **clauses)


class TestQueryMask:
    """`query_mask` returns the boolean mask of the one table it resolves."""

    def test_returns_the_mask_of_the_one_resolved_table(self, sdata_image, adata):
        """The filter's rows of the sample's table; a bare table without a filter, `None`."""
        mask = query_mask(sdata_image, "test", tables="rna", where={"total_counts": [5, 10]})
        #
        assert mask.tolist() == [True, True, False, False]
        assert query_mask(adata) is None

    def test_axis_var_aligns_the_mask_to_the_features(self, sdata_image):
        """A var filter masks the features."""
        mask = query_mask(sdata_image, "test", tables="rna", where={"var_col": 10}, axis="var")
        #
        assert mask.tolist() == [False, True, False]

    def test_a_built_plan_merges_with_where(self, sdata_image):
        """``select=`` supplies the filter, and ``where`` narrows it further."""
        plan = select(where={"total_counts": [10, 15]})
        #
        built = query_mask(sdata_image, "test", tables="rna", select=plan)
        merged = query_mask(
            sdata_image, "test", tables="rna", select=plan, where={"cell_id": "test_cell_2"}
        )
        #
        assert built.tolist() == [False, True, True, False]
        assert merged.tolist() == [False, True, False, False]

    def test_a_grouped_plan_is_refused_naming_the_data_form(self, sdata_image):
        """A grouped plan has no mask; its plan-shape refusal is raised building the plan."""
        with pytest.raises(
            QueryFormRefusalError, match="Read a grouped plan through the data"
        ):
            query_mask(sdata_image, "test", tables="rna", select=select(groupby="var_col"))
        with pytest.raises(ValidationError, match="grouping key"):
            select(column="total_counts", groupby="var_col")

    def test_resolves_multiple_element_masks(self, sdata_image):
        """Multiple element masks are returned as a dictionary."""
        sdata_image["test_mIF"] = sdata_image["test_rna"].copy()
        #
        out = query_mask(sdata_image, "test")
        assert isinstance(out, dict)
        assert out.keys() == {"test_rna", "test_mIF"}
