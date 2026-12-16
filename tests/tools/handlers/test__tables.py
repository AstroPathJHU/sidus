"""tests for spatial data accessor utilities."""

import numpy as np
import pytest
import scanpy as sc

from sidus.tools import agg, col, groupby
from sidus.tools.handlers._tables import TablesAnalyzer, TablesHandler


@pytest.fixture(name="two_datatypes")
def fixture_two_datatypes(sdata) -> TablesHandler:
    """A handler resolved to two tables of sample ``test``, ``rna`` and ``mIF``."""
    sdata["test_mIF"] = sdata["test_rna"].copy()
    sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
    return TablesHandler.from_inputs(sdata, sampleid="test")


class TestTablesHandler:
    """``TablesHandler`` infers its default table and keys, and finds tables by name."""

    def test_lone_table_is_default_when_selected_by_sample_or_bare(self, sdata):
        """A lone table is the default, its keys inferred and served by ``table``."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        bare = TablesHandler.from_inputs(sdata["test_rna"])

        assert dview.sampleid == "test"
        assert dview.table_name == "test_rna"
        assert dview.get_tables_to_iter() == ["test_rna"]
        assert (dview.dtype, dview.project_table_name) == ("rna", "merged_rna")
        assert (dview.sample_keys, dview.table_keys) == (["test"], ["test_rna"])
        assert dview.table() is sdata["test_rna"]
        assert bare.table_keys == bare.get_tables_to_iter() == ["input_0_table"]

    def test_search_finds_every_table_when_a_sample_holds_two_datatypes(self, two_datatypes):
        """Two datatypes leave no default: keys and a search span both, and ``table`` refuses."""
        assert (two_datatypes.dtype, two_datatypes.table_name) == (None, None)
        assert sorted(two_datatypes.table_keys) == ["test_mIF", "test_rna"]
        assert two_datatypes.search_tables() == ["test_rna", "test_mIF"]
        assert two_datatypes.search_tables(table_name="test_rna") == ["test_rna"]
        with pytest.raises(ValueError, match="Multiple tables found for table_name"):
            two_datatypes.table(sampleid="test")

    def test_project_table_is_served_when_selection_left_it_out(self, sdata_merged):
        """The project table left out of the selection is found by name and reads ``X``."""
        handler = TablesHandler.from_inputs(
            sdata_merged, tables=["test_rna", "dummy"], layer_name="normalized"
        )

        assert handler.element_ids() == ["test_rna", "dummy"]
        assert handler.search_tables("merged_rna") == ["merged_rna"]
        assert handler.table("merged_rna") is sdata_merged["merged_rna"]
        assert handler.layer_name("merged_rna") is None
        np.testing.assert_array_equal(handler.query("merged_rna"), np.arange(24).reshape(8, 3))

    @pytest.mark.parametrize(
        ("kwargs", "x", "layer"),
        [
            ({"layer_name": "normalized"}, [0, 1, 2], [4.615121, 4.624973, 4.634729]),
            ({"layer_name": "X"}, [0.0, 0.693147, 1.098612], [100, 101, 102]),
            ({}, [0.0, 0.693147, 1.098612], [100, 101, 102]),
        ],
        ids=["named-layer", "x-named", "x"],
    )
    def test_placeholder_is_layer_when_named_and_x_otherwise(self, sdata, kwargs, x, layer):
        """The ``"<layer_name>"`` placeholder passes the table's layer, or ``X`` unnamed."""
        table = sdata["test_rna"]
        dview = TablesHandler.from_inputs(sdata, sampleid="test", **kwargs)
        log1p = {"name": sc.pp.log1p, "layer": "<layer_name>"}

        dview.apply_method_to_tables_from_dict(log1p, input_kwargs=True, table_name="test_rna")

        np.testing.assert_allclose(table.X[0], x, rtol=1e-6)
        np.testing.assert_allclose(table.layers["normalized"][0], layer, rtol=1e-6)


class TestTablesHandlerQuery:
    """``TablesHandler.query`` reads each table by its attached query or a replacement."""

    def test_query_returns_one_table_or_each_by_id_when_tables_resolve(self, two_datatypes):
        """One table returns its values, no table each table's by name; none is refused."""
        one = two_datatypes.query("test_rna", column="total_counts")
        every = two_datatypes.query(column="total_counts")

        np.testing.assert_array_equal(one, [5, 10, 15, 20])
        assert list(every) == ["test_rna", "test_mIF"]
        np.testing.assert_array_equal(every["test_mIF"], [5, 10, 15, 20])
        assert two_datatypes.query(sampleid="absent", column="total_counts") == {}
        with pytest.raises(ValueError, match="Could not find any matching"):
            two_datatypes.query("absent_table")

    def test_query_mask_is_attached_filter_mask_when_no_where_replaces_it(self, sdata):
        """The attached filter's mask, a passed filter's in its place, or masks by table."""
        where = {"total_counts": [10, 15]}
        handler = TablesHandler.from_inputs(sdata, sampleid="test", tables="rna", where=where)
        unsampled = TablesHandler.from_inputs(sdata, where=where, strict=False)

        attached = handler.query_mask("test_rna")
        replaced = handler.query_mask("test_rna", where={"total_counts": [5, 10]})
        every = unsampled.query_mask()

        np.testing.assert_array_equal(attached, [False, True, True, False])
        np.testing.assert_array_equal(replaced, [True, True, False, False])
        assert list(every) == ["test_rna", "dummy"]
        np.testing.assert_array_equal(every["test_rna"], [False, True, True, False])

    def test_query_reads_selected_layer_when_no_column_replaces_it(self, sdata):
        """With no ``column`` the selected layer is read; a ``column`` is read in its place."""
        handler = TablesHandler.from_inputs(
            sdata, sampleid="test", tables="rna", layer_name="normalized"
        )

        layer = handler.query("test_rna")
        primary = handler.query("test_rna", column=col(layer_name="X"))

        np.testing.assert_array_equal(layer, np.arange(12).reshape(4, 3) + 100)
        np.testing.assert_array_equal(primary, np.arange(12).reshape(4, 3))

    def test_query_reads_every_row_when_column_replaces_attached_query(self, sdata):
        """A ``column`` replaces the attached filter and grouping in every result form."""
        handler = TablesHandler.from_inputs(
            sdata,
            tables=["test_rna", "dummy"],
            where={"total_counts": [10, 15]},
            groupby="sampleid",
            column=agg("var1", "sum"),
        )

        values = handler.query("test_rna", column="var2")
        table = handler.query("test_rna", column="var2", as_table=True)
        every = handler.query(column="var2")

        np.testing.assert_array_equal(values, [1, 4, 7, 10])
        assert (list(table.var_names), table.n_obs) == (["var2"], 4)
        assert list(every) == ["test_rna", "dummy"]
        np.testing.assert_array_equal(every["test_rna"], [1, 4, 7, 10])


class TestTablesHandlerSampleRestriction:
    """The requested sample restricts every result form of a merged multi-sample table."""

    def test_query_restricts_every_form_when_the_table_carries_the_sample(self, sdata_merged):
        """A carried sample keeps only its rows in the values, matrix, table and mask."""
        handler = TablesHandler.from_inputs(sdata_merged, tables="merged_rna")

        values = handler.query("merged_rna", "test", column="cell_id")
        matrix = handler.query("merged_rna", "test")
        table = handler.query("merged_rna", "test", as_table=True)
        mask = handler.query_mask("merged_rna", "test")

        assert (matrix.shape, len(values)) == ((4, 3), 4)
        assert list(table.obs["cell_id"]) == list(values)
        assert list(table.obs["sampleid"].unique()) == ["test"]
        np.testing.assert_array_equal(mask, [True] * 4 + [False] * 4)


class TestTablesHandlerGroupedRelation:
    """A grouped query over several tables is one relation led by ``element_id``."""

    def test_query_leads_with_element_id_when_no_table_is_named(self, sdata_merged):
        """Every table's groups concatenate in the plan's order; a named table's stand bare."""
        kwargs = {"column": ["sampleid", agg("var1", "sum")], "strict": False}
        seen = groupby("sampleid", order="first_seen")
        first_seen = TablesHandler.from_inputs(sdata_merged, groupby=seen, **kwargs)
        by_id = groupby("sampleid", order="sorted")
        ordered = TablesHandler.from_inputs(sdata_merged, groupby=by_id, **kwargs)

        every, bare = first_seen.query(), first_seen.query("merged_rna")
        sorted_every, sorted_bare = ordered.query(), ordered.query("merged_rna")

        rows = [("test_rna", "test", 18), ("dummy", "dummy", 18)]
        rows += [("merged_rna", "test", 18), ("merged_rna", "other", 66)]
        ids = ["test_rna", "dummy", "merged_rna"]
        bare_rows = [("test", 18), ("other", 66)]
        assert list(every.columns) == ["element_id", "sampleid", "var1"]
        assert every["element_id"].cat.categories.tolist() == ids
        assert list(every.itertuples(index=False, name=None)) == rows
        assert list(bare.columns) == ["sampleid", "var1"]
        assert list(bare.itertuples(index=False, name=None)) == bare_rows
        sorted_ids = ["dummy", "merged_rna", "test_rna"]
        sorted_rows = [("dummy", "dummy", 18), ("merged_rna", "other", 66)]
        sorted_rows += [("merged_rna", "test", 18), ("test_rna", "test", 18)]
        assert sorted_every["element_id"].cat.categories.tolist() == sorted_ids
        assert list(sorted_every.itertuples(index=False, name=None)) == sorted_rows
        sorted_bare_rows = [("other", 66), ("test", 18)]
        assert list(sorted_bare.itertuples(index=False, name=None)) == sorted_bare_rows


class TestTablesAnalyzer:
    """An analyzer forwards its selection to the tables handler it builds."""

    def test_analyzer_forwards_selection_when_tables_are_selected(self, sdata):
        """Samples, ``dtype``, extras, and a per-table layer mapping reach the tables."""
        sdata["dummy_rna"] = sdata["dummy"].copy()
        for sampleid in ("test", "dummy"):
            sdata[f"{sampleid}_mIF"] = sdata[f"{sampleid}_rna"].copy()
            sdata[f"{sampleid}_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        mapping = {"test_rna": {"layer_name": "normalized"}, "dummy": {}}

        tables = TablesAnalyzer(
            sdata, ["test", "dummy"], dtype="rna", allow_extras=["resolution"], resolution=0.5
        ).tables
        layered = TablesAnalyzer(sdata, tables=mapping).tables

        assert sorted(tables.element_ids()) == ["dummy_rna", "test_rna"]
        assert sorted(tables.get_tables_to_iter()) == ["dummy_rna", "test_rna"]
        assert [element.kwargs for element in tables.elements] == [{"resolution": 0.5}] * 2
        assert layered.element_ids() == list(mapping)
        assert [layered.layer_name(name) for name in mapping] == ["normalized", None]
