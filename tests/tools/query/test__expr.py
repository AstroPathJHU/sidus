"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Covers node construction, validation and traversal. Nodes are built directly, so
these tests exercise the IR alone. Raw grammar input shapes are covered in
``test_dsl.py``, compiler dispatch in ``test__compiler.py``, and evaluation in
``backends/test__anndata.py``.

Test classes follow the source order of ``_expr.py``.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from sidus.logging.exceptions._base_exceptions import SidusTypeError
from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Join,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestExprTraversal:
    """Any node can be walked, and every column in it reached."""

    def test_walk_yields_the_tree_depth_first(self):
        """A node is yielded before its children, and tuple fields in order."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        plan = Select(
            column=(Column(field="p"),),
            where=Join(operator="and", operands=(left, right)),
            groupby=(Column(field="g"),),
        )
        assert [type(node).__name__ for node in plan.walk()] == [
            "Select",
            "Column",
            "Join",
            "Where",
            "Column",
            "Where",
            "Column",
            "Column",
        ]
        leaf = Column(field="a", table_key="obs")
        assert list(leaf.walk()) == [leaf]

    def test_iter_columns_yields_each_reference(self):
        """Every reference to a column is yielded, repeats included."""
        column = Column(field="dup")
        found = Select(column=(column, column)).iter_columns()
        assert [item.field for item in found] == ["dup", "dup"]

    def test_alias_binds_the_expression_to_the_output_name(self):
        """``alias`` wraps the expression it was called on under a name."""
        column = Column(field="score")
        assert column.alias("s") == Alias(expression=column, name="s")

    def test_a_predicate_can_be_aliased(self):
        """``alias`` is defined on the base, so a predicate is nameable too."""
        predicate = Where(column=Column(field="a"), value=1)
        assert predicate.alias("x") == Alias(expression=predicate, name="x")


class TestExprConfigKeys:
    """A node reports the keys that configure it."""

    @pytest.mark.parametrize(
        ("node_cls", "expected"),
        [
            (Where, {"column", "value", "operator", "kind"}),
            (Alias, {"expression", "name", "kind"}),
            (Select, {"column", "where", "groupby", "kind"}),
        ],
        ids=["where", "alias", "select"],
    )
    def test_config_keys_reports_every_field(self, node_cls, expected):
        """Field names are reported, the ``kind`` discriminator among them."""
        assert node_cls.config_keys() == expected

    def test_config_keys_reports_a_field_under_its_own_name(self):
        """``Column`` reports ``field``, the name it stores the alias under."""
        assert {"field", "table_key"} <= Column.config_keys()
        assert "name" not in Column.config_keys()

    def test_select_config_keys_unions_a_column_and_a_comparison(self):
        """The flat grammar is a column's coordinates plus a comparison's keys."""
        assert Column.config_keys() <= Select.CONFIG_KEYS
        assert {"agg", "operator", "value"} <= Select.CONFIG_KEYS
        assert "column" not in Select.CONFIG_KEYS


class TestValueExpressionFromEntry:
    """One raw entry resolves to the projection it describes."""

    def test_builds_a_column_when_no_reduction_is_given(self):
        """A bare name builds a column."""
        assert ValueExpression.from_entry("gene") == Column(field="gene")

    def test_keywords_become_the_columns_coordinates(self):
        """Leftover keywords locate the field."""
        built = ValueExpression.from_entry("gene", table_key="var")
        assert built == Column(field="gene", table_key="var")

    def test_reduction_falls_back_to_the_agg_keyword(self):
        """``agg`` is the grammar's spelling of a reduction."""
        built = ValueExpression.from_entry("gene", agg="mean")
        assert built == Agg(column=Column(field="gene"), operator=AggregateOperator.MEAN)

    def test_a_prebuilt_reduction_passes_through(self):
        """A built reduction is returned as given."""
        reduction = Agg(column=Column(field="gene"), operator=AggregateOperator.ANY)
        assert ValueExpression.from_entry("gene", reduction) is reduction

    def test_a_prebuilt_column_is_used_as_the_entry(self):
        """A built column is the entry itself."""
        built = Column(field="a", table_key="obs")
        assert ValueExpression.from_entry(built) is built

    def test_a_prebuilt_alias_is_used_as_the_entry(self):
        """A built alias is the entry itself."""
        built = Alias(expression=Column(field="a"), name="s")
        assert ValueExpression.from_entry(built) is built

    def test_wraps_a_prebuilt_column_when_a_reduction_is_given(self):
        """A reduction keeps the column it was given as its operand."""
        column = Column(field="a", table_key="obs")
        built = ValueExpression.from_entry(column, "mean")
        assert built == Agg(column=column, operator=AggregateOperator.MEAN)

    def test_keywords_are_dropped_beside_a_prebuilt_column(self):
        """A built column is taken as given, so coordinates beside it are dropped."""
        built = ValueExpression.from_entry(Column(field="a"), None, table_key="obs")
        assert built.table_key is None


class TestColumnConstruction:
    """A column names a field and the coordinates that locate it."""

    def test_name_resolves_to_field(self):
        """``name`` is the grammar's spelling of ``field``, and must agree with it."""
        assert Column(name="gene") == Column(field="gene")
        with pytest.raises(ValidationError, match="both a named 'field'"):
            Column(name="a", field="b")

    @pytest.mark.parametrize(
        ("field", "var_column", "layer_name", "table_key", "expected"),
        [
            pytest.param("ENSG1", "gene_id", None, None, "gene_id", id="var-column-override"),
            pytest.param("score", None, None, "obs", "score", id="plain-field"),
            pytest.param(None, None, "X", "layers", None, id="primary-layer"),
            pytest.param(None, None, "raw", "layers", "raw", id="named-layer"),
            pytest.param(None, None, "raw", "X", "raw", id="layer-under-another-key"),
            pytest.param("score", "g", None, "obs", "score", id="var-column-pinned-elsewhere"),
        ],
    )
    def test_column_key_resolves_the_lookup(
        self, field, var_column, layer_name, table_key, expected
    ):
        """The key identifying a column is derived from its coordinates.

        A ``var_column`` wins while the column is addressed at ``var`` or at no
        container, and the primary layer resolves to ``None``.
        """
        column = Column(
            field=field, var_column=var_column, layer_name=layer_name, table_key=table_key
        )
        assert column.column_key == expected

    @pytest.mark.parametrize(
        ("var_column", "table_key"),
        [
            pytest.param(None, "A.obs", id="no-coordinates"),
            pytest.param("g", "obs", id="var-column-with-no-field-pinned-to-obs"),
        ],
    )
    def test_column_key_reports_a_malformed_lookup(self, var_column, table_key):
        """Coordinates that address nothing name themselves in the error."""
        column = Column(var_column=var_column, table_key=table_key)
        with pytest.raises(ValueError, match="Malformed lookup"):
            _ = column.column_key


class TestPredicateOperators:
    """A predicate composes with the bitwise operators."""

    def test_raises_typeerror_when_a_predicate_is_truth_tested(self):
        """Truth-testing a predicate is refused, directing the caller to ``&``."""
        with pytest.raises(TypeError, match="Use &"):
            bool(Where(column=Column(field="a"), value=1))


class TestColumnClauseConfiguration:
    """A clause takes its column nested or flattened beside its own fields."""

    def test_flattened_fields_configure_the_column(self):
        """Coordinates given beside the clause's keys reach the column."""
        assert Where(field="gene", table_key="var", value=1).column == Column(
            field="gene", table_key="var"
        )

    def test_a_string_column_names_the_field(self):
        """A column given as a bare string is read as its field name."""
        assert Where(column="gene", value=1).column == Column(field="gene")

    def test_a_prebuilt_reduction_replaces_the_column(self):
        """``agg`` given as a built node becomes the clause's left side."""
        reduction = Agg(column=Column(field="a"), operator=AggregateOperator.MEAN)
        assert Where(agg=reduction, value=1).column == reduction

    def test_an_unrecognized_key_reaches_the_column(self):
        """Keys outside the clause's own are routed to the column, which judges them."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Where(value="CD8", unknown=True)

    @pytest.mark.parametrize(
        ("clause", "build"),
        [
            pytest.param(Where, {"value": 1}, id="where"),
            pytest.param(Agg, {"operator": "mean"}, id="agg"),
        ],
    )
    def test_raises_when_a_field_is_given_both_nested_and_flattened(self, clause, build):
        """A coordinate supplied both inside ``column`` and beside it is ambiguous."""
        with pytest.raises(ValidationError, match="Cannot specify a field in both"):
            clause(column={"field": "a"}, field="b", **build)


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    @pytest.mark.parametrize(
        ("value", "operator", "expected_operator", "expected_value"),
        [
            pytest.param(["CD8"], None, Operator.IN, ["CD8"], id="bare-sequence-implies-in"),
            pytest.param(
                ["CD8"], "eq", Operator.EQ, "CD8", id="one-item-sequence-with-eq-unwraps"
            ),
            pytest.param(
                ["CD8"], "ne", Operator.NE, "CD8", id="one-item-sequence-with-ne-unwraps"
            ),
            pytest.param("CD8", "in", Operator.IN, ["CD8"], id="scalar-with-in-wraps"),
            pytest.param(
                "CD8", "not_in", Operator.NOT_IN, ["CD8"], id="scalar-with-not-in-wraps"
            ),
            pytest.param(2, None, Operator.EQ, 2, id="scalar-implies-eq"),
            pytest.param(0, "in", Operator.IN, [0], id="falsy-value-is-a-constraint"),
        ],
    )
    def test_canonicalizes_the_operator_value_and_column(
        self, value, operator, expected_operator, expected_value
    ):
        """Operator and value are coerced when they are given implicitly.

        A clause given no column holds an empty one.
        """
        clause = Where(value=value, operator=operator)
        assert clause.operator == expected_operator
        assert clause.value == expected_value
        assert clause.is_noop() is False
        assert clause.column == Column()

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(None, True, id="none"),
            pytest.param("*", True, id="wildcard"),
            pytest.param("CD8", False, id="a-name-constrains"),
            pytest.param(0, False, id="a-falsy-value-constrains"),
            pytest.param([[np.array([1, 2])]], False, id="a-nested-array-constrains"),
        ],
    )
    def test_is_noop_identifies_unconstrained_values(self, value, expected):
        """``None`` and the wildcard are no-ops; any other value constrains.

        The nested-array case is why the wildcard test is a string comparison:
        an array operand compares element-wise and has no truth value.
        """
        assert Where(value=value).is_noop() is expected

    @pytest.mark.parametrize(
        "value", [pytest.param("*", id="wildcard"), pytest.param(None, id="none")]
    )
    def test_a_no_op_is_carried_through_a_wrapping_operator(self, value):
        """``in`` wraps a scalar, and carries a no-op through as it was given."""
        clause = Where(value=value, operator="in")
        assert clause.value == value
        assert clause.is_noop() is True

    @pytest.mark.parametrize(
        ("value", "operator", "expected"),
        [
            pytest.param("CD8", "not", "Invalid query operator 'not'", id="unknown-operator"),
            pytest.param(
                ["CD8", "CD4"], "eq", "a single scalar value", id="eq-wants-a-scalar"
            ),
            pytest.param("high", "gt", "a single numeric value", id="gt-wants-a-number"),
            pytest.param(
                "high", "bitwise_and", "a single numeric value", id="bitwise-wants-a-number"
            ),
            pytest.param("high", "|", "a single numeric value", id="a-bitwise-alias-too"),
            pytest.param("1,2", "between", "sequence of two", id="between-wants-a-sequence"),
            pytest.param(
                [1, 2, 3], "between", "sequence of two", id="between-wants-exactly-two"
            ),
            pytest.param(["a", "b"], "between", "sequence of two", id="between-wants-numbers"),
        ],
    )
    def test_rejects_an_invalid_operator_or_value_shape(self, value, operator, expected):
        """Unknown operators and values of the wrong shape are rejected.

        ``eq``/``ne`` want a scalar, the numerical operators want a number, and
        ``between`` wants exactly two numbers.
        """
        with pytest.raises(ValidationError, match=expected):
            Where(value=value, operator=operator)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    def test_aggregator_normalizes_and_composes_as_a_predicate(self):
        """The operator normalizes, the column stays a full expression, and ``&`` joins."""
        reduction = Agg(column=Column(field="score").alias("s"), operator="mean")
        assert reduction.operator == AggregateOperator("mean")
        assert reduction.column == Alias(expression=Column(field="score"), name="s")
        #
        combined = reduction & Where(column=Column(field="score"), value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined

    def test_reduces_a_flattened_column(self):
        """A reduction takes its column flattened beside it, like a comparison."""
        reduction = Agg(field="score", table_key="obs", operator="mean")
        assert reduction.column == Column(field="score", table_key="obs")


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    @pytest.mark.parametrize(
        ("operator", "operand_count"),
        [
            pytest.param("and", 2, id="and"),
            pytest.param("or", 2, id="or"),
            pytest.param("xor", 2, id="xor"),
            pytest.param("not", 1, id="not"),
        ],
    )
    def test_builds_a_join_for_each_operator(self, operator, operand_count):
        """A join keeps the operator it was given and its operands in order."""
        operands = [Where(value=index) for index in range(operand_count)]
        built = Join(operator=operator, operands=operands)
        assert built.operator == LogicalOperator(operator)
        assert built.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "operand_count", "expected"),
        [
            pytest.param(None, 2, LogicalOperator.AND, id="none-reads-as-and"),
            pytest.param("~", 1, LogicalOperator.NOT, id="not-alias"),
            pytest.param("|", 2, LogicalOperator.OR, id="or-alias"),
        ],
    )
    def test_normalizes_the_operator(self, operator, operand_count, expected):
        """``None`` reads as ``and``, and the symbolic aliases resolve."""
        operands = [Where(value=index) for index in range(operand_count)]
        assert Join(operator=operator, operands=operands).operator is expected

    @pytest.mark.parametrize(
        ("operator", "operand_count", "expected"),
        [
            pytest.param("not", 2, "requires exactly one operand", id="not-wants-one"),
            pytest.param("and", 1, "requires at least two operands", id="and-wants-two"),
            pytest.param("or", 1, "requires at least two operands", id="or-wants-two"),
        ],
    )
    def test_raises_when_the_operand_count_does_not_fit_the_operator(
        self, operator, operand_count, expected
    ):
        """Operand arity is validated against the logical operator."""
        operands = [Where(value=index) for index in range(operand_count)]
        with pytest.raises(ValidationError, match=expected):
            Join(operator=operator, operands=operands)


class TestSafeJoin:
    """``safe_join`` absorbs the degenerate arities."""

    @pytest.mark.parametrize(
        "operands",
        [pytest.param((), id="empty"), pytest.param((None, None), id="all-none")],
    )
    def test_returns_none_when_there_is_nothing_to_join(self, operands):
        """An empty set of operands resolves to ``None``."""
        assert Join.safe_join(operands) is None

    @pytest.mark.parametrize("operator", ["and", "or", "xor"])
    def test_returns_the_operand_itself_when_only_one_survives(self, operator):
        """A single operand is returned as itself, given bare or in a tuple."""
        only = Where(column=Column(field="a"), value=1)
        assert Join.safe_join((only,), operator) is only
        assert Join.safe_join(only, operator) is only

    def test_builds_a_join_when_the_operator_is_not(self):
        """``not`` is unary, so a single operand still yields a join."""
        only = Where(column=Column(field="a"), value=1)
        built = Join.safe_join((only,), "not")
        assert isinstance(built, Join)
        assert built.operator is LogicalOperator.NOT
        assert built.operands == (only,)

    def test_drops_none_entries(self):
        """``None`` entries are dropped before the operands are joined."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        joined = Join.safe_join((left, None, right), "or")
        assert joined == Join(operator="or", operands=(left, right))


class TestSelectProjection:
    """A projection names the columns to select."""

    @pytest.mark.parametrize(
        "column",
        [
            pytest.param(None, id="none"),
            pytest.param([], id="list"),
            pytest.param({}, id="mapping"),
        ],
    )
    def test_projection_is_empty_when_no_column_is_given(self, column):
        """An absent projection resolves to an empty tuple."""
        assert Select(column=column).column == ()

    def test_built_projections_pass_through(self):
        """Columns, aggregations and aliases are each preserved as given."""
        reduction = Agg(column=Column(field="a"), operator=AggregateOperator.MEAN)
        for built in (Column(field="a"), reduction, reduction.alias("s")):
            assert Select(column=built).column == (built,)


class TestSelectClauseSplit:
    """One entry may name a column and constrain it; the plan separates the two."""

    def test_a_column_condition_moves_into_the_filter(self):
        """The projection keeps the column, and the constraint becomes the filter."""
        clause = Where(column=Column(field="c"), value=3)
        plan = Select(column=(clause,))
        assert plan.column == (Column(field="c"),)
        assert plan.where == clause

    def test_a_column_condition_is_merged_with_an_existing_filter(self):
        """A lifted constraint joins the filter already there, after it."""
        existing = Where(column=Column(field="w"), value=1)
        clause = Where(column=Column(field="c"), value=3)
        plan = Select(column=(clause,), where=existing)
        assert plan.where == Join(operator="and", operands=(existing, clause))

    def test_an_unconstrained_column_condition_leaves_the_filter_empty(self):
        """A comparison that constrains nothing contributes only its column."""
        plan = Select(column=(Where(column=Column(field="c")),))
        assert plan.column == (Column(field="c"),)
        assert plan.where is None

    def test_an_unconstrained_grouping_keeps_its_column(self):
        """A grouping given as a bare comparison reduces to the column it names."""
        plan = Select(groupby=(Where(column=Column(field="g")),))
        assert plan.groupby == (Column(field="g"),)

    def test_raises_when_a_grouping_carries_a_condition(self):
        """A grouping has nowhere to carry a constraint, so it raises.

        ``SidusTypeError`` derives from ``TypeError``, so it propagates as
        itself through validation.
        """
        with pytest.raises(SidusTypeError, match="Invalid input type for 'Query expression'"):
            Select(groupby=(Where(column=Column(field="g"), value=1),))


class TestSelectTraversal:
    """A plan reaches every column it references."""

    def test_iter_clauses_yields_every_referenced_column(self):
        """Columns reached through grouping count alongside projected ones."""
        plan = Select(column=(Column(field="a"),), groupby=(Column(field="g"),))
        assert [column.field for column in plan.iter_clauses()] == ["a", "g"]

    def test_iter_clauses_filters_by_attribute(self):
        """Naming an attribute yields only the columns carrying it."""
        plan = Select(
            column=(Column(field="a"),), groupby=(Column(field="g", table_key="obs"),)
        )
        assert [column.field for column in plan.iter_clauses("table_key")] == ["g"]


class TestNodeSerialization:
    """A plan survives a round trip through JSON."""

    def test_json_round_trip_preserves_each_node_and_its_discriminator(self):
        """Each node dumps its ``kind`` and reconstructs as its own class."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        nodes = {
            "column": Column(field="a", table_key="obs"),
            "alias": Alias(expression=Column(field="a"), name="s"),
            "where": left,
            "agg": Agg(column=Column(field="a"), operator=AggregateOperator.MEAN),
            "join": Join(operator="or", operands=(left, right)),
            "select": Select(column=(Column(field="a"),), where=left),
        }
        for kind, node in nodes.items():
            assert node.model_dump()["kind"] == kind
            assert type(node).model_validate_json(node.model_dump_json()) == node
