"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Covers node construction, validation and traversal. Nodes are built directly, so
these tests exercise the IR alone. Raw grammar input shapes are covered in
``test__parser.py``, compiler dispatch in ``test__compiler.py``, and evaluation in
``backends/test__anndata.py``.

Test classes follow the source order of ``_expr.py``.
"""

import numpy as np
import pytest
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from sidus.logging.exceptions import SidusValueError
from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Join,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools.query.dsl import alias, col, where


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

    def test_walk_filtered_yields_each_reference(self):
        """Every reference to a column is yielded, repeats included."""
        column = Column(field="dup")
        found = Select(column=(column, column)).walk_filtered(Column)
        assert [item.field for item in found] == ["dup", "dup"]

    def test_alias_binds_the_expression_to_the_output_name(self):
        """``alias`` wraps the expression it was called on under a name."""
        column = Column(field="score")
        assert column.alias("s") == Alias(expression=column, label="s")

    def test_a_predicate_can_be_aliased(self):
        """``alias`` is defined on the base, so a predicate is nameable too."""
        predicate = Where(column=Column(field="a"), value=1)
        assert predicate.alias("x") == Alias(expression=predicate, label="x")


class TestAsProjection:
    """``as_projection`` builds the projection a raw or prebuilt shape describes."""

    def test_builds_a_column_when_no_reduction_is_given(self):
        """A bare name builds a column."""
        assert ValueExpression.as_projection("gene") == Column(field="gene")

    @pytest.mark.parametrize(
        ("column", "reduction", "fields", "expected"),
        [
            pytest.param("gene", None, {"table_key": "obs"}, "column"),
            pytest.param("prebuilt-column", None, {}, "column"),
            pytest.param("gene", None, {"agg": "mean", "table_key": "obs"}, "agg"),
            pytest.param("prebuilt-column", "mean", {}, "agg"),
            pytest.param("prebuilt-agg", None, {}, "agg"),
        ],
        ids=[
            "name-and-key",
            "prebuilt-column",
            "agg-keyword",
            "prebuilt-plus-reduction",
            "prebuilt-agg",
        ],
    )
    def test_every_accepted_projection_shape_builds(self, column, reduction, fields, expected):
        """Each accepted raw or prebuilt shape builds the same projection node."""
        built_column = Column(field="gene", table_key="obs")
        built_agg = Agg(column=built_column, operator=AggregateOperator.MEAN)
        inputs = {"prebuilt-column": built_column, "prebuilt-agg": built_agg}
        expecteds = {"column": built_column, "agg": built_agg}
        result = ValueExpression.as_projection(inputs.get(column, column), reduction, **fields)
        assert result == expecteds[expected]

    @pytest.mark.parametrize(
        ("prebuilt", "reduction", "fields"),
        [
            pytest.param(lambda: Column(field="a"), None, {"table_key": "obs"}),
            pytest.param(lambda: Agg(field="a", operator="all"), "mean", {}),
            pytest.param(lambda: Agg(field="a", operator="all"), None, {"table_key": "obs"}),
            pytest.param(lambda: {"field": "a"}, None, {"table_key": "obs"}),
        ],
        ids=["column-plus-field", "agg-plus-reduction", "agg-plus-field", "mapping-input"],
    )
    def test_raises_when_keywords_beside_a_prebuilt_column(self, prebuilt, reduction, fields):
        """A built column is taken as given: competing keys and mapping inputs raise."""
        with pytest.raises(SidusValueError, match="Cannot combine"):
            ValueExpression.as_projection(prebuilt(), reduction, **fields)


class TestColumnConstruction:
    """A column names a field and the field inputs that locate it."""

    def test_name_resolves_to_field(self):
        """``name`` is the grammar's spelling of ``field``, and must agree with it."""
        assert Column(name="gene") == Column(field="gene")
        with pytest.raises(ValidationError, match="input parameter:'field' and alias:'name'"):
            Column(name="a", field="b")

    @pytest.mark.parametrize(
        ("field", "id_column", "layer_name", "table_key", "expected"),
        [
            pytest.param("ENSG1", "gene_id", None, None, "gene_id", id="var-column-override"),
            pytest.param("score", None, None, "obs", "score", id="plain-field"),
            pytest.param(None, None, "X", "layers", None, id="primary-layer"),
            pytest.param(None, None, "raw", "layers", "raw", id="named-layer"),
            pytest.param(None, None, "raw", "X", "raw", id="layer-under-another-key"),
            pytest.param("score", "g", None, "obs", "g", id="id-column-pinned-on-obs"),
        ],
    )
    def test_column_key_resolves_the_lookup(
        self, field, id_column, layer_name, table_key, expected
    ):
        """The key identifying a column is derived from its field inputs.

        An ``id_column`` wins while the column is addressed at an axis-bearing
        container or at no container, and the primary layer resolves to ``None``.
        """
        column = Column(
            field=field, id_column=id_column, layer_name=layer_name, table_key=table_key
        )
        assert column.column_key == expected

    def test_column_key_reports_a_malformed_lookup(self):
        """Field inputs that address nothing name themselves in the error."""
        column = Column(id_column=None, table_key="A.obs")
        with pytest.raises(ValueError, match="Malformed lookup"):
            _ = column.column_key

    def test_identifier_aliases_fold_into_id_column(self):
        """Both spellings validate into ``id_column`` and round-trip as it."""
        built = Column.model_validate({"field": "ENSG1", "var_column": "gene_id"})
        assert built.id_column == "gene_id"
        assert Column.model_validate(built.model_dump()) == built
        assert (
            Column.model_validate({"field": "Y", "obs_column": "shared"}).id_column == "shared"
        )

    def test_disagreeing_identifier_aliases_are_rejected(self):
        """Disagreeing identifier spellings raise the key conflict."""
        with pytest.raises(ValidationError, match="non-matching assignment"):
            Column.model_validate({"field": "x", "var_column": "a", "obs_column": "b"})

    def test_agreeing_identifier_aliases_are_accepted(self):
        """Agreeing ``var_column``/``obs_column`` values collapse into ``id_column``."""
        assert Column.model_validate({"var_column": "g", "obs_column": "g"}).id_column == "g"

    def test_id_column_and_a_disagreeing_alias_raise(self):
        """``id_column`` given beside a disagreeing alias raises the key conflict."""
        with pytest.raises(ValidationError, match="non-matching assignment"):
            Column.model_validate({"id_column": "a", "obs_column": "b"})


class TestPredicateOperators:
    """A predicate composes with the bitwise operators."""

    def test_raises_typeerror_when_a_predicate_is_truth_tested(self):
        """Truth-testing a predicate is refused, directing the caller to ``&``."""
        with pytest.raises(TypeError, match="Use &"):
            bool(Where(column=Column(field="a"), value=1))


class TestColumnClauseConfiguration:
    """A clause takes its column nested or flattened beside its own fields."""

    def test_flattened_fields_configure_the_column(self):
        """Field inputs given beside the clause's keys reach the column."""
        assert Where(field="gene", table_key="var", value=1).column == Column(
            field="gene", table_key="var"
        )

    def test_a_string_column_names_the_field(self):
        """A column given as a bare string is read as its field name."""
        assert Where(column="gene", value=1).column == Column(field="gene")

    def test_a_prebuilt_reduction_can_be_used_as_the_column(self):
        """``agg`` given as a built node becomes the clause's left side."""
        reduction = Agg(column=Column(field="a"), operator=AggregateOperator.MEAN)
        assert Where(column=reduction, value=1).column == reduction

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
        """A field input supplied both inside ``column`` and beside it is ambiguous."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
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
            pytest.param("CD8", "in", Operator.IN, ["CD8"], id="scalar-with-in-wraps"),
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

    def test_a_list_grouping_with_a_condition_raises_the_clause_error(self):
        """Lists get the same clause processing as tuples."""
        condition = Where(column=Column(field="g"), value=1)
        with pytest.raises(ValidationError, match="cannot be used as a 'groupby'"):
            Select(groupby=[condition])

    def test_a_list_column_condition_moves_into_the_filter(self):
        """A one-element list splits exactly like a one-element tuple."""
        condition = Where(column=Column(field="a"), value=1)
        plan = Select(column=[condition])
        assert plan.column == (Column(field="a"),)
        assert plan.where == condition

    @pytest.mark.parametrize(
        ("value", "operator", "expected"),
        [
            pytest.param("CD8", "not", "Invalid Operator 'not'", id="unknown-operator"),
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


class TestWhereExpressionOperands:
    """Comparison right sides accept expressions; the arity rules stay for literals."""

    @pytest.mark.parametrize(
        ("build_right", "expected_type"),
        [
            pytest.param(lambda: Column(field="b"), Column),
            pytest.param(lambda: Agg(field="b", operator="mean"), Agg),
            pytest.param(lambda: Where(field="b", value=1), Where),
            pytest.param(
                lambda: Join(operands=(Where(field="b", value=1), Where(field="c", value=2))),
                Join,
            ),
        ],
        ids=["column", "agg", "where", "join"],
    )
    def test_the_right_side_keeps_its_concrete_type(self, build_right, expected_type):
        """A node value is stored as that node for comparison operators."""
        clause = Where(field="left", value=build_right(), operator="gt")
        assert isinstance(clause.value, expected_type)

    @pytest.mark.parametrize(
        ("literal", "operator"),
        [
            pytest.param(1, "eq"),
            pytest.param("CR", "eq"),
            pytest.param(["tumor", "stroma"], None),
            pytest.param({"a": 1}, "eq"),
            pytest.param({"kind": "bogus", "value": 1}, "eq"),
        ],
        ids=["int", "str", "list", "plain-dict", "unrecognized-kind-dict"],
    )
    def test_literals_stay_literal(self, literal, operator):
        """Values that are not serialized nodes are carried verbatim."""
        clause = Where(field="left", value=literal, operator=operator)
        assert clause.value == literal
        assert not isinstance(clause.value, Expr)

    @pytest.mark.parametrize(
        ("operator", "value"),
        [
            pytest.param("in", "expr"),
            pytest.param("not_in", "expr"),
            pytest.param("between", "pair-with-expr"),
            pytest.param("eq", "alias"),
            pytest.param("in", "list-with-expr"),
            pytest.param("in", "kind-dict"),
            pytest.param("eq", "select-value"),
        ],
        ids=[
            "isin-expr",
            "not-in-expr",
            "between-expr-bound",
            "alias-value",
            "isin-list-with-expr",
            "isin-kind-dict",
            "select-value",
        ],
    )
    def test_unsupported_expression_values_are_rejected(self, operator, value):
        """Membership and between take literals; an alias labels nothing here."""
        values = {
            "expr": Column(field="b"),
            "pair-with-expr": [1, Column(field="b")],
            "alias": Alias(expression=Column(field="b"), label="x"),
            "list-with-expr": ["CD8", Column(field="b")],
            "kind-dict": {"kind": "column", "field": "b"},
            "select-value": Select(column=(Column(field="b"),)),
        }
        with pytest.raises(ValidationError, match="value"):
            Where(field="left", value=values[value], operator=operator)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    def test_aggregator_normalizes_and_composes_as_a_predicate(self):
        """The operator normalizes, the column stays a full expression, and ``&`` joins."""
        reduction = Agg(column=Column(field="score").alias("s"), operator="mean")
        assert reduction.operator == AggregateOperator("mean")
        assert reduction.column == Alias(expression=Column(field="score"), label="s")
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
        ("operator", "operand_count", "expected"),
        [
            pytest.param(None, 2, LogicalOperator.AND, id="none-reads-as-and"),
            pytest.param("and", 2, LogicalOperator.AND, id="and"),
            pytest.param("or", 2, LogicalOperator.OR, id="or"),
            pytest.param("not", 1, LogicalOperator.NOT, id="not"),
        ],
    )
    def test_builds_a_join_for_each_operator(self, operator, operand_count, expected):
        """A join keeps the operator it was given and its operands in order."""
        operands = [Where(value=index) for index in range(operand_count)]
        built = Join(operator=operator, operands=operands)
        assert built.operator == expected
        assert built.operands == tuple(operands)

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

    @pytest.mark.parametrize("operator", ["and", "or"])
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
        assert not Select(column=column).column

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

    def test_an_aliased_noop_condition_keeps_only_the_labeled_column(self):
        """A no-op condition adds no filter; the labeled column survives."""
        aliased = Alias(expression=Where(column=Column(field="score")), label="s")
        plan = Select(column=(aliased,))
        assert plan.column == (Alias(expression=Column(field="score"), label="s"),)
        assert plan.where is None

    def test_an_aliased_condition_in_the_column_clause_splits(self):
        """The alias keeps the column under its label; the condition moves to where."""
        condition = where("score", value=1, operator="gt")
        plan = Select(column=(alias(condition, "hits"),))
        assert plan.column == (Alias(expression=col("score"), label="hits"),)
        assert plan.where == condition

    def test_an_unconstrained_grouping_keeps_its_column(self):
        """A grouping given as a bare comparison reduces to the column it names."""
        plan = Select(groupby=(Where(column=Column(field="g")),))
        assert plan.groupby == (Column(field="g"),)

    def test_raises_when_a_grouping_carries_a_condition(self):
        """A grouping has nowhere to carry a constraint, so it raises.

        ``SidusValueError`` derives from ``ValueError``, so it propagates as
        a ``ValidationError`` by ``pydantic``.
        """
        with pytest.raises(
            ValidationError, match="'where' expression cannot be used as a 'groupby'"
        ):
            Select(groupby=(Where(column=Column(field="g"), value=1),))


class TestValidatorPassThroughGuards:
    """Bad-typed input passes through the before-validators to pydantic's own error."""

    @pytest.mark.parametrize(
        ("model", "bad_input"),
        [pytest.param(Column, 1), pytest.param(Select, "x")],
        ids=["column-int", "select-str"],
    )
    def test_non_mapping_input_raises_a_clean_validation_error(self, model, bad_input):
        """A non-mapping is handed through untouched so pydantic raises its own error."""
        with pytest.raises(ValidationError):
            model.model_validate(bad_input)

    def test_the_undefined_sentinel_builds_an_empty_plan(self):
        """Pydantic's undefined sentinel is read as an empty plan, not an error."""
        assert Select.model_validate(PydanticUndefined) == Select()


class TestNodeSerialization:
    """A plan survives a round trip through JSON."""

    def test_json_round_trip_preserves_each_node_and_its_discriminator(self):
        """Each node dumps its ``kind`` and reconstructs as its own class."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        nodes = {
            "column": Column(field="a", table_key="obs"),
            "alias": Alias(expression=Column(field="a"), label="s"),
            "where": left,
            "agg": Agg(column=Column(field="a"), operator=AggregateOperator.MEAN),
            "join": Join(operator="or", operands=(left, right)),
            "select": Select(column=(Column(field="a"),), where=left),
        }
        for kind, node in nodes.items():
            assert node.model_dump()["kind"] == kind
            assert type(node).model_validate_json(node.model_dump_json()) == node
