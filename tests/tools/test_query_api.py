"""Tests for the executing ``query`` and ``query_mask`` in ``sidus.tools.query_api``.

``query`` is pinned for its delta over ``ElementHandler.query``: the element kinds it
resolves and the arguments it forwards. ``query_mask`` is pinned for its delta over
``TablesHandler.query_mask``: table-only resolution and the arguments it forwards.
"""

import anndata as ad
import dask.dataframe as dd
import numpy as np
import pandas as pd
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray

from sidus.testing import AnnDataConfig, create_anndata
from sidus.tools import agg, query, query_mask, select


class TestQuery:
    """`query` runs a query on a `SpatialData` or a bare element and returns the result."""

    def test_returns_each_kinds_result_alone_when_one_element_resolves(self, sdata_image):
        """One named element, or ``element_type`` alone, unwraps to its kind's result."""
        image = query(sdata_image, "test", images="hires_image")
        shapes = query(sdata_image, "test", shapes="shapes", column="total_counts", how="left")
        points = query(sdata_image, "test", points="points", where={"genes": "CD8"})
        table = query(sdata_image, "test", tables="rna", column="total_counts")
        typed = query(sdata_image, "test", element_type="tables", column="total_counts")
        #
        assert isinstance(image, DataArray)
        assert dict(image.sizes) == {"c": 3, "y": 64, "x": 128}
        assert isinstance(shapes, GeoDataFrame)
        assert shapes["total_counts"].tolist() == [5, 10, 15, 20]
        assert isinstance(points, dd.DataFrame)
        assert set(points["genes"].compute()) == {"CD8"}
        assert list(table) == list(typed) == [5, 10, 15, 20]

    def test_merged_table_restricted_to_the_sample_when_it_carries_it(self, sdata_image):
        """A carried sample keeps only its rows of a merged table."""
        samples = [
            create_anndata(
                AnnDataConfig(sampleid=sample, count=2, instance_prefix=f"{sample}_")
            )
            for sample in ("test", "other")
        ]
        merged = ad.concat(samples, index_unique="-")
        merged.uns = samples[0].uns
        sdata_image["merged_rna"] = merged

        out = query(sdata_image, "test", tables="merged_rna", column="cell_id")

        assert list(out) == ["test_1", "test_2"]

    def test_each_argument_reaches_the_handler_when_forwarded(self, sdata_image):
        """``select``, ``axis``, a layer, ``groupby``, ``as_sdata`` each reach the handler."""
        sdata_image["test_rna"].obs["leiden"] = pd.Categorical(["1", "0", "1", "0"])
        clauses = {"column": "total_counts", "where": {"total_counts": [10, 15]}}
        projection = ["leiden", agg("total_counts", "mean")]
        rows = [("test_rna", "0", 15.0), ("test_rna", "1", 10.0)]
        #
        built = query(sdata_image, "test", tables="rna", select=select(**clauses))
        keywords = query(sdata_image, "test", tables="rna", **clauses)
        features = query(sdata_image, "test", tables="rna", column="var_col", axis="var")
        matrix = query(sdata_image, "test", tables="rna", layer_name="normalized")
        grouped = query(sdata_image, "test", tables="rna", column=projection, groupby="leiden")
        whole = query(sdata_image, "test", tables="rna", as_sdata=True)
        #
        assert list(built) == list(keywords) == [10, 15]
        assert list(features) == [5, 10, 15]
        np.testing.assert_array_equal(matrix, np.arange(12).reshape(4, 3) + 100)
        assert list(grouped.itertuples(index=False, name=None)) == rows
        assert isinstance(whole, SpatialData)

    def test_repeated_value_counts_once_when_raw_grammar_spells_nunique(self, sdata_image):
        """``leiden`` holds ``1`` and ``0`` twice each over four rows, so it counts 2."""
        sdata_image["test_rna"].obs["leiden"] = pd.Categorical(["1", "0", "1", "0"])
        out = query(sdata_image, "test", tables="rna", column={"leiden": {"agg": "nunique"}})
        assert out == 2


class TestQueryMask:
    """`query_mask` returns the boolean mask of each table it resolves."""

    def test_filter_reaches_the_mask_when_given_as_where_or_select(self, sdata_image):
        """``where``, ``select`` and ``axis`` each reach the resolved table's mask."""
        plan, on_var = select(where={"total_counts": [10, 15]}), {"var_col": 10}
        #
        mask = query_mask(sdata_image, "test", tables="rna", where={"total_counts": [5, 10]})
        built = query_mask(sdata_image, "test", tables="rna", select=plan)
        features = query_mask(sdata_image, "test", tables="rna", where=on_var, axis="var")
        #
        assert mask.tolist() == [True, True, False, False]
        assert built.tolist() == [False, True, True, False]
        assert features.tolist() == [False, True, False]

    def test_masks_keyed_by_table_when_several_tables_resolve(self, sdata_image):
        """Only tables resolve, and each mask is keyed by its table."""
        sdata_image["test_mIF"] = sdata_image["test_rna"].copy()
        #
        out = query_mask(sdata_image, "test")
        assert isinstance(out, dict)
        assert out.keys() == {"test_rna", "test_mIF"}
