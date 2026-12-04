"""tests for spatial data accessor utilities."""

import numpy as np
import pytest
import scanpy as sc
from pydantic import ValidationError
from spatialdata import SpatialData

from sidus.testing import SpatialDataConfig, create_sdata
from sidus.tools import agg, groupby
from sidus.tools.handlers._tables import TablesAnalyzer, TablesHandler


@pytest.fixture
def sdata_merged() -> SpatialData:
    """The root tables beside ``merged_rna``.

    Samples ``test`` and ``other``, ``X`` as ``arange(24)``.
    """
    return create_sdata(SpatialDataConfig(merged_samples=("test", "other")))


class TestTablesHandler:
    """Tests for `TablesHandler`."""

    @pytest.mark.parametrize(
        ("sdata", "dtype", "project_table_name"),
        [
            (False, None, "merged"),
            (True, "rna", "merged_rna"),
        ],
        indirect=["sdata"],
    )
    def test_anndata(self, sdata, dtype, project_table_name):
        """TablesHandler properties are inferred from AnnData."""
        table_name = "test_rna"
        adata = sdata[table_name]
        #
        dview = TablesHandler.from_inputs(adata)
        #
        assert dview.dtype == dtype
        assert dview.table_keys == ["input_0_table"]
        assert dview.project_table_name == project_table_name
        table_names = dview.get_tables_to_iter()
        assert table_names == ["input_0_table"]

    def test_properties_sampleid_sets_default_table(self, sdata):
        """When only one table exists, sampleid resolves that table."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        #
        assert dview.sampleid == "test"
        assert dview.table_name == "test_rna"
        table_names = dview.get_tables_to_iter()
        assert table_names == ["test_rna"]

    def test_table_lookup_variants(self, sdata):
        """TablesHandler.table resolves by default/sampleid/table_name."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")

        assert dview.table() is sdata["test_rna"]
        assert dview.table(sampleid="test") is sdata["test_rna"]
        assert dview.table(table_name="test_rna") is sdata["test_rna"]
        assert dview.table(table_name="test_rna", sampleid="test") is sdata["test_rna"]

    def test_table_invalid_sampleid_raises(self, sdata):
        """Unknown sampleid should raise during lookup."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        with pytest.raises(ValueError, match="Could not find any matching"):
            dview.table(sampleid="not_a_sampleid")

    def test_search_tables_multiple_datatypes(self, sdata):
        """When multiple datatypes exist, search_tables returns both."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        assert dview.sampleid == "test"
        assert dview.search_tables() == ["test_rna", "test_mIF"]
        assert dview.table_name is None

    def test_dtype_selects_single_table(self, sdata):
        """Dtype can be used to resolve an unambiguous table_name."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        dview = TablesHandler.from_inputs(sdata, sampleid="test", dtype="rna")
        assert dview.table_name == "test_rna"

    def test_multiple_tables_table_method_raises(self, sdata):
        """table(sampleid=...) raises when multiple tables match."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        with pytest.raises(ValueError, match="Multiple tables found for table_name"):
            dview.table(sampleid="test")

    def test_search_tables_filters(self, sdata):
        """search_tables filters by sampleid or table_name."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        assert dview.search_tables(sampleid="test") == ["test_rna", "test_mIF"]
        assert dview.search_tables(table_name="test_rna") == ["test_rna"]

    @pytest.mark.parametrize("use_merged", [False, True])
    @pytest.mark.parametrize("column", [None, "total_counts"])
    def test_properties(self, sdata, use_merged, column):
        """TablesHandler properties are inferred from SpatialData."""
        table_name = "test_rna"
        assert "total_counts" in sdata[table_name].obs.columns
        #
        if use_merged:
            sdata["merged_rna"] = sdata[table_name].copy()
        dview = TablesHandler.from_inputs(sdata, sampleid="test", column=column)
        #
        assert dview.dtype == "rna"
        assert dview.project_table_name == "merged_rna"
        assert dview.table_name == table_name
        #
        if use_merged:
            assert dview.has_project_table is True
        #
        assert dview.sample_keys == ["test"]
        assert dview.table_keys == [table_name]

    @pytest.mark.parametrize(
        ("kwargs", "x_row", "layer_row"),
        [
            ({"layer_name": "normalized"}, [0, 1, 2], [4.615121, 4.624973, 4.634729]),
            ({}, [0.0, 0.693147, 1.098612], [100, 101, 102]),
        ],
        ids=["named-layer", "x"],
    )
    def test_layer_placeholder_reads_handler_layer_when_named_and_x_otherwise(
        self, sdata, kwargs, x_row, layer_row
    ):
        """The ``"<layer_name>"`` placeholder passes the handler's layer, or ``X`` unnamed."""
        table = sdata["test_rna"]
        tables = TablesAnalyzer(sdata, sampleid="test", **kwargs).tables
        method = {"name": sc.pp.log1p, "layer": "<layer_name>"}
        tables.apply_method_to_tables_from_dict(
            method, input_kwargs=True, table_name="test_rna"
        )
        #
        np.testing.assert_allclose(table.X[0], x_row, rtol=1e-6)
        np.testing.assert_allclose(table.layers["normalized"][0], layer_row, rtol=1e-6)


class TestTablesHandlerQuery:
    """Tests for `TablesHandler.query`."""

    @pytest.fixture
    def handler(self, sdata) -> TablesHandler:
        """A handler resolved to two tables of the same sample."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        return TablesHandler.from_inputs(sdata, sampleid="test")

    def test_query_returns_one_tables_values_or_each_tables_values_by_id(self, handler):
        """One table returns its projected values; no table returns each table's by name."""
        one = handler.query("test_rna", column="total_counts")
        every = handler.query(column="total_counts")
        absent_sample = handler.query(sampleid="absent", column="total_counts")

        np.testing.assert_array_equal(one, [5, 10, 15, 20])
        assert list(every) == ["test_rna", "test_mIF"]
        np.testing.assert_array_equal(every["test_mIF"], [5, 10, 15, 20])
        assert absent_sample == {}

    def test_query_accepts_a_bare_table(self, sdata):
        """An AnnData in place of the table name is queried directly."""
        handler = TablesHandler.from_inputs(sdata, sampleid="test")

        out = handler.query(sdata["test_rna"], column="total_counts")

        np.testing.assert_array_equal(out, [5, 10, 15, 20])

    def test_query_mask_returns_the_filter_mask(self, sdata):
        """The attached filter's mask, joined with an added predicate, or keyed by table."""
        handler = TablesHandler.from_inputs(
            sdata, sampleid="test", tables="rna", where={"total_counts": [10, 15]}
        )
        unsampled = TablesHandler.from_inputs(
            sdata, where={"total_counts": [10, 15]}, strict=False
        )

        attached = handler.query_mask("test_rna")
        added = handler.query_mask("test_rna", where="cell_id", value="test_cell_2")
        by_sample = unsampled.query_mask()

        np.testing.assert_array_equal(attached, [False, True, True, False])
        np.testing.assert_array_equal(added, [False, True, False, False])
        np.testing.assert_array_equal(
            unsampled.query_mask("test_rna"), [False, True, True, False]
        )
        assert list(by_sample) == ["test_rna", "dummy"]
        np.testing.assert_array_equal(by_sample["test_rna"], [False, True, True, False])

    def test_query_filter_without_projection_returns_the_filtered_matrix(self, sdata):
        """A filter-only query returns the primary matrix of the rows the filter keeps."""
        handler = TablesHandler.from_inputs(
            sdata, sampleid="test", tables="rna", where={"total_counts": [10, 15]}
        )

        out = handler.query("test_rna")

        np.testing.assert_array_equal(out, [[3, 4, 5], [6, 7, 8]])

    def test_query_raises_for_an_unresolved_table(self, handler):
        """A table name outside the handler's tables is refused."""
        with pytest.raises(ValueError, match="Could not find any matching"):
            handler.query("absent_table")

    def test_query_as_table_folds_an_added_projection_into_the_attached_one(self, sdata):
        """An added field narrows the copy alongside the attached projection."""
        handler = TablesHandler.from_inputs(
            sdata, sampleid="test", tables="rna", column="total_counts"
        )

        out = handler.query("test_rna", column="var2", as_table=True)

        assert list(out.var_names) == ["var2"]
        assert list(out.obs.columns) == ["total_counts", "cell_id", "regions", "sampleid"]


class TestTablesHandlerSampleRestriction:
    """The requested sample restricts every result form of a merged multi-sample table."""

    @pytest.fixture
    def handler(self, sdata_merged) -> TablesHandler:
        """A handler over samples ``test`` and ``other``, four rows each, ``X`` ``arange(24)``."""
        return TablesHandler.from_inputs(sdata_merged, tables="merged_rna")

    @pytest.mark.parametrize(
        ("sampleid", "samples", "mask"),
        [
            pytest.param("test", ["test"], [True] * 4 + [False] * 4, id="carried"),
            pytest.param("absent", ["test", "other"], None, id="not-carried"),
        ],
    )
    def test_query_restricts_the_values_table_and_mask_to_a_carried_sample(
        self, handler, sampleid, samples, mask
    ):
        """A carried sample keeps its rows in every form, in one order; an absent one none."""
        values = handler.query("merged_rna", sampleid, column="cell_id")
        matrix = handler.query("merged_rna", sampleid)
        table = handler.query("merged_rna", sampleid, as_table=True)
        out_mask = handler.query_mask("merged_rna", sampleid)

        n_rows = 4 * len(samples)
        assert matrix.shape == (n_rows, 3)
        assert len(values) == n_rows
        assert list(table.obs["cell_id"]) == list(values)
        assert list(table.obs["sampleid"].unique()) == samples
        if mask is None:
            assert out_mask is None
        else:
            np.testing.assert_array_equal(out_mask, mask)

    def test_query_restricts_the_matrix_to_a_carried_sample_when_the_axis_is_var(
        self, handler
    ):
        """On ``var`` the sample restricts the rows the matrix reads."""
        matrix = handler.query("merged_rna", "other", axis="var")
        np.testing.assert_array_equal(matrix, np.arange(12, 24).reshape(4, 3))


class TestTablesHandlerGroupedRelation:
    """A grouped query over several tables is one relation led by ``element_id``."""

    @pytest.mark.parametrize(
        ("order", "rows"),
        [
            (
                "sorted",
                [
                    ("dummy", "dummy", 18),
                    ("merged_rna", "other", 66),
                    ("merged_rna", "test", 18),
                    ("test_rna", "test", 18),
                ],
            ),
            (
                "first_seen",
                [
                    ("test_rna", "test", 18),
                    ("dummy", "dummy", 18),
                    ("merged_rna", "test", 18),
                    ("merged_rna", "other", 66),
                ],
            ),
        ],
        ids=["sorted", "first_seen"],
    )
    def test_query_leads_with_the_element_id_unless_a_table_is_named(
        self, sdata_merged, order, rows
    ):
        """No table named concatenates every table's groups; a named table's stands bare."""
        handler = TablesHandler.from_inputs(
            sdata_merged,
            groupby=groupby("sampleid", order=order),
            column=agg("var1", "sum"),
            strict=False,
        )

        every = handler.query()
        bare = handler.query("merged_rna")

        assert list(every.columns) == ["element_id", "sampleid", "var1"]
        assert every["element_id"].cat.categories.tolist() == list(
            dict.fromkeys(row[0] for row in rows)
        )
        assert list(every.itertuples(index=False, name=None)) == rows
        assert list(bare.columns) == ["sampleid", "var1"]
        assert list(bare.itertuples(index=False, name=None)) == [
            row[1:] for row in rows if row[0] == "merged_rna"
        ]

    def test_a_call_time_column_merges_into_the_grouped_plan_or_is_refused(self, sdata):
        """A reduction joins the attached plan's reductions; a bare non-key column refuses."""
        handler = TablesHandler.from_inputs(
            sdata, tables="test_rna", groupby="sampleid", column=agg("var1", "sum")
        )
        #
        out = handler.query("test_rna", column=agg("var2", "sum"))
        #
        assert list(out.itertuples(index=False, name=None)) == [("test", 22, 18)]
        assert list(out.columns) == ["sampleid", "var2", "var1"]
        with pytest.raises(
            ValidationError, match="a grouping key or an aggregation over a non-key column"
        ):
            handler.query("test_rna", column="var2")


class TestTablesAnalyzer:
    """Tests for `TablesAnalyzer`."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [({"layer_name": "normalized"}, "normalized"), ({}, None)],
        ids=["named", "omitted"],
    )
    def test_handler_carries_layer_name_when_given(self, sdata, kwargs, expected):
        """The analyzer's handler carries the given layer name, ``None`` when omitted."""
        assert TablesAnalyzer(sdata, **kwargs).tables.layer_name == expected
