"""Tests for the factories and the executing ``query`` in ``sidus.tools.query_dsl``.

Each factory is a shorthand for one ``_expr`` node, so a test pins only what the
factory adds: forwarding its arguments, a default, or the route into the parser.
Node behavior is ``_query/test__expr.py``'s; grammar parsing is ``_query/test__parser.py``'s.
``query`` is pinned for its delta over ``ElementHandler.query``: element-kind restriction,
single-result unwrapping, and the ``SpatialData`` return with its warning.
"""

import dask.dataframe as dd
import numpy as np
import pytest
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray

from sidus.logging.exceptions import QueryMaskError, QueryReturnFormError
from sidus.tools import query
from sidus.tools._query._expr import Agg, Join, Logical, Where
from sidus.tools.query_dsl import (
    agg,
    alias,
    and_,
    col,
    join,
    logical,
    not_,
    or_,
    select,
    where,
)

MULTIPLE_ELEMENTS_WARNING = "returning a SpatialData holding each result"


class TestColumnConstruction:
    """The `col` factory is a shorthand for the column model."""

    def test_every_field_forwards_to_the_column_when_passed_to_col(self):
        """The factory is a faithful shorthand for the model."""
        column = col(
            field="gene",
            layer_name="raw",
            id_column="gene_id",
            table_name="cells",
            table_key="var",
            dtype="rna",
            instance_key="cell_id",
            namespace="ns",
            region_key="region",
        )
        assert column.field == "gene"
        assert column.layer_name == "raw"
        assert column.id_column == "gene_id"
        assert column.table_name == "cells"
        assert column.table_key == "var"
        assert column.dtype == "rna"
        assert column.instance_key == "cell_id"
        assert column.namespace == "ns"
        assert column.region_key == "region"


class TestAliasConstruction:
    """The `alias` factory is a shorthand for the `Alias` model."""

    def test_the_alias_node_matches_the_method_form_when_built_by_the_factory(self):
        """The alias factory builds the Alias node the method form builds."""
        assert alias(col("score"), "avg") == col("score").alias("avg")


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_column"),
        [
            pytest.param(("a", "all"), "all", "a", id="all"),
            pytest.param((None, "any"), "any", None, id="any-over-an-unnamed-column"),
        ],
    )
    def test_agg_builds_the_same_node_when_given_the_same_field_and_reduction(
        self, build, expected_operator, expected_column
    ):
        """`agg` builds the same node as `Agg` given the same field and operator."""
        assert agg(*build) == Agg(column=col(expected_column), operator=expected_operator)


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    def test_where_builds_the_same_node_when_given_the_same_arguments(self):
        """`where` builds the same node as `Where` given the same arguments."""
        built = where(field="gene", value=0, operator="in", table_key="var")
        assert built == Where(
            column=col(field="gene", table_key="var"), value=0, operator="in"
        )


class TestLogicalConstruction:
    """Predicates combine into logical nodes, whose arity the operator decides."""

    def test_logical_collapses_or_combines_when_operands_drop_out_or_survive(self):
        """`logical` forwards to ``safe_join``: a lone survivor is itself, two operands combine."""
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert logical((left, None)) is left
        assert logical((left, right), "or") == Logical(operator="or", operands=(left, right))

    @pytest.mark.parametrize(
        "symbol",
        [pytest.param("&", id="and"), pytest.param("|", id="or"), pytest.param("~", id="not")],
    )
    def test_helpers_build_the_same_logical_when_dunders_compose_predicates(self, symbol):
        """`&`/`|`/`~` compose predicates, and the helpers are equivalent.

        Nesting one logical node inside another keeps its children discriminated,
        so the tree stays made of concrete node types rather than collapsing to
        the base model.
        """
        left, right = where(field="a", value=1), where(field="b", value=2)
        dunders = {"&": left & right, "|": left | right, "~": ~left}
        helpers = {"&": and_(left, right), "|": or_(left, right), "~": not_(left)}
        assert dunders[symbol] == helpers[symbol]
        #
        nested = or_(dunders[symbol], right)
        assert isinstance(nested.operands[0], Logical)
        assert isinstance(nested.operands[1], Where)


class TestJoinConstruction:
    """The `join` factory is a shorthand for the `Join` model."""

    def test_every_slot_forwards_in_signature_order_when_given_positionally_or_how_alone(self):
        """The positional order is ``left, left_on, right, right_on, how``; ``how`` may be alone."""
        assert join(how="left") == Join(how="left")
        built = join(col("a"), "a", col("b", table_name="t"), "b", "left")
        assert built == Join(
            left=col("a"),
            left_on="a",
            right=col("b", table_name="t"),
            right_on="b",
            how="left",
        )


class TestSelectConstruction:
    """The plan node holds a projection, a filter, a grouping, and an optional join."""

    def test_a_comparison_is_built_when_field_and_value_are_given(self):
        """A literal value builds a comparison; a built predicate value is its right side as-is."""
        plan = select(field="group", value=["A", "B"])
        assert plan.where == Where(column=col("group"), value=["A", "B"], operator="in")
        built = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(field="a", value=built).where == Where(column=col("a"), value=built)

    def test_the_join_keywords_reach_the_plan_when_given_to_select(self):
        """``how`` and raw join grammar both reach ``parse_inputs`` and land on the plan's join."""
        assert select("x", how="left").join == Join(how="left")
        plan = select(join={"left": {"field": "a"}, "right": {"field": "b"}})
        assert plan.join == Join(left=col("a"), right=col("b"))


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

    def test_a_filter_only_table_query_returns_the_mask_or_the_filtered_matrix(
        self, sdata_image
    ):
        """``as_mask`` returns the filter's rows; without it the matrix is restricted."""
        selector = {"tables": "rna", "where": {"total_counts": [5, 10]}}
        #
        mask = query(sdata_image, "test", **selector, as_mask=True)
        matrix = query(sdata_image, "test", **selector)
        #
        assert mask.tolist() == [True, True, False, False]
        np.testing.assert_array_equal(matrix, [[0, 1, 2], [3, 4, 5]])

    def test_axis_var_aligns_a_table_query_to_the_features(self, sdata_image):
        """A var column is read along the features."""
        out = query(sdata_image, "test", tables="rna", column="var_col", axis="var")
        #
        assert list(out) == [5, 10, 15]

    @pytest.mark.parametrize(
        ("fixture", "where_clause", "expected"),
        [
            ("adata", {"group": "A"}, [True, False, True, False]),
            ("cell_shapes", {"region": "tumor"}, {"tumor"}),
            ("points", {"genes": "CD8"}, {"CD8"}),
        ],
        ids=["table", "shapes", "points"],
    )
    def test_queries_a_bare_element(self, fixture, where_clause, expected, request):
        """A bare table returns its mask; a bare frame keeps only the matching rows."""
        element = request.getfixturevalue(fixture)
        column = next(iter(where_clause))
        #
        if fixture == "adata":
            assert query(element, where=where_clause, as_mask=True).tolist() == expected
            return
        out = query(element, where=where_clause)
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

    def test_several_elements_warn_and_return_a_spatialdata(self, sdata_image, caplog):
        """Several resolved elements return one `SpatialData`, announced by a warning."""
        with caplog.at_level("WARNING", logger="sidus"):
            out = query(sdata_image, "test", shapes="shapes", tables="rna")
        #
        assert MULTIPLE_ELEMENTS_WARNING in caplog.text
        assert "['test_shapes', 'test_rna']" in caplog.text
        assert isinstance(out, SpatialData)
        assert list(out.shapes) == ["test_shapes"]
        assert list(out.tables) == ["test_rna"]

    def test_as_mask_over_several_elements_raises(self, sdata_image):
        """A mask needs one table; the error names the elements that resolved."""
        with pytest.raises(
            QueryMaskError,
            match=r"'as_mask' needs exactly one resolved table.*\['test_shapes', 'test_rna'\]",
        ):
            query(
                sdata_image,
                "test",
                shapes="shapes",
                tables="rna",
                where={"total_counts": 5},
                as_mask=True,
            )

    def test_as_mask_with_as_sdata_raises(self, sdata_image):
        """A `SpatialData` holds subset tables, so it cannot be asked for as a mask."""
        with pytest.raises(QueryReturnFormError, match="'as_sdata' and 'as_mask' cannot"):
            query(
                sdata_image,
                "test",
                tables="rna",
                where={"total_counts": 5},
                as_mask=True,
                as_sdata=True,
            )

    @pytest.mark.parametrize(
        ("selector", "element_ids"),
        [
            ({"tables": "rna"}, ["test_rna"]),
            ({"shapes": "shapes", "tables": "rna"}, ["test_shapes", "test_rna"]),
        ],
        ids=["one", "several"],
    )
    def test_as_sdata_returns_a_spatialdata_without_a_warning(
        self, sdata_image, caplog, selector, element_ids
    ):
        """``as_sdata`` asks for the `SpatialData` form, for one element or several."""
        with caplog.at_level("WARNING", logger="sidus"):
            out = query(sdata_image, "test", **selector, as_sdata=True)
        #
        assert MULTIPLE_ELEMENTS_WARNING not in caplog.text
        assert isinstance(out, SpatialData)
        assert [name for _, name, _ in out.gen_elements()] == element_ids
