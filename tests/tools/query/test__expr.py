"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Covers node construction and validation. Nodes are built directly, so these
tests exercise the IR alone. Raw grammar input shapes are covered in
``test__parser.py``, tree traversal in ``test__utils.py``, compiler dispatch in
``test__compiler.py``, and evaluation in ``backends/test__anndata.py``.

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
    Logical,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._types import AggregateOperator, JoinType, LogicalOperator, Operator


class TestExprAlias:
    """Any node can be bound to an output name."""

    def test_the_expression_binds_to_the_output_name_when_alias_is_called(self):
        """``alias`` wraps the expression it was called on under a name."""
        column = Column(field="score")
        assert column.alias("s") == Alias(expression=column, label="s")

    def test_the_predicate_is_nameable_when_alias_is_called_on_it(self):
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
            ("gene", None, {"table_key": "obs"}, "column"),
            ("column", None, {}, "column"),
            ("gene", None, {"agg": "mean", "table_key": "obs"}, "agg"),
            ("column", "mean", {}, "agg"),
            ("agg", None, {}, "agg"),
            ("column", None, {"table_key": "obs"}, "Cannot combine"),
            ("agg", "mean", {}, "Cannot combine"),
            ("agg", None, {"table_key": "obs"}, "Cannot combine"),
            ({"field": "a"}, None, {"table_key": "obs"}, "Cannot combine"),
        ],
        ids=[
            "name-and-key",
            "prebuilt-column",
            "agg-keyword",
            "prebuilt-plus-reduction",
            "prebuilt-agg",
            "column-plus-field",
            "agg-plus-reduction",
            "agg-plus-field",
            "mapping-input",
        ],
    )
    def test_projection_builds_or_raises_when_given_valid_or_invalid_shape(
        self, column, reduction, fields, expected
    ):
        """Each accepted shape builds a projection; competing keys or a mapping raise instead."""
        built_column = Column(field="gene", table_key="obs")
        built_agg = Agg(column=built_column, operator="mean")
        #
        if column in ("column", "agg"):
            column = built_column if column == "column" else built_agg
        #
        if expected in ("column", "agg"):
            expcted = built_column if expected == "column" else built_agg
            assert ValueExpression.as_projection(column, reduction, **fields) == expcted
        else:
            with pytest.raises(SidusValueError, match=expected):
                ValueExpression.as_projection(column, reduction, **fields)


class TestColumnConstruction:
    """A column names a field and the field inputs that locate it."""

    def test_name_resolves_to_field_when_it_agrees_and_raises_when_it_does_not(self):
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
    def test_column_key_resolves_the_lookup_when_field_inputs_are_derived(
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

    def test_column_key_names_the_field_inputs_when_the_lookup_is_malformed(self):
        """Field inputs that address nothing name themselves in the error."""
        column = Column(id_column=None, table_key="A.obs")
        with pytest.raises(ValueError, match="Malformed lookup"):
            _ = column.column_key

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({"field": "ENSG1", "var_column": "gene_id"}, "gene_id"),
            ({"field": "Y", "obs_column": "shared"}, "shared"),
            ({"var_column": "g", "obs_column": "g"}, "g"),
            ({"field": "x", "var_column": "a", "obs_column": "b"}, None),
            ({"id_column": "a", "obs_column": "b"}, None),
        ],
        ids=[
            "var-column-folds",
            "obs-column-folds",
            "agreeing-aliases-collapse",
            "disagreeing-aliases-raise",
            "id-column-with-a-disagreeing-alias-raises",
        ],
    )
    def test_identifier_aliases_fold_into_id_column_when_they_agree_and_raise_otherwise(
        self, config, expected
    ):
        """Agreeing identifier spellings collapse into ``id_column``; disagreement raises."""
        if expected is None:
            with pytest.raises(ValidationError, match="non-matching assignment"):
                Column.model_validate(config)
            return
        built = Column.model_validate(config)
        assert built.id_column == expected
        assert Column.model_validate(built.model_dump()) == built

    def test_region_key_survives_the_dump_when_set_at_construction(self):
        """``region_key`` constructs directly and appears in ``model_dump()``."""
        column = Column(field="cell_id", region_key="regions")
        assert column.model_dump()["region_key"] == "regions"


class TestColumnClauseConfiguration:
    """A clause takes its column nested or flattened beside its own fields."""

    def test_the_column_is_configured_when_field_inputs_are_flattened(self):
        """Field inputs given beside the clause's keys reach the column."""
        assert Where(field="gene", table_key="var", value=1).column == Column(
            field="gene", table_key="var"
        )

    def test_the_column_names_the_field_when_given_a_string_and_is_empty_when_absent(self):
        """A bare string names the field; a clause given no column holds an empty one."""
        assert Where(column="gene", value=1).column == Column(field="gene")
        assert Where(value=1).column == Column()

    def test_the_reduction_becomes_the_left_side_when_given_as_a_built_column(self):
        """``agg`` given as a built node becomes the clause's left side."""
        reduction = Agg(column=Column(field="a"), operator=AggregateOperator.MEAN)
        assert Where(column=reduction, value=1).column == reduction

    def test_the_key_reaches_the_column_and_is_judged_there_when_unrecognized(self):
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
    def test_the_operator_and_value_are_canonicalized_when_given_implicitly(
        self, value, operator, expected_operator, expected_value
    ):
        """Operator and value are coerced when they are given implicitly."""
        clause = Where(value=value, operator=operator)
        assert clause.operator == expected_operator
        assert clause.value == expected_value

    @pytest.mark.parametrize(
        ("value", "operator", "expected"),
        [
            pytest.param(None, None, True, id="none"),
            pytest.param("*", None, True, id="wildcard"),
            pytest.param(None, "in", True, id="none-through-a-wrapping-operator"),
            pytest.param("*", "in", True, id="wildcard-through-a-wrapping-operator"),
            pytest.param(0, None, False, id="a-falsy-value-constrains"),
            pytest.param([[np.array([1, 2])]], None, False, id="a-nested-array-constrains"),
        ],
    )
    def test_is_noop_is_true_when_the_value_is_unconstrained(self, value, operator, expected):
        """No-ops carry their value through even a wrapping ``in``; other values constrain.

        The nested-array case is why the wildcard test is a string comparison:
        an array operand compares element-wise and has no truth value.
        """
        clause = Where(value=value, operator=operator)
        assert clause.is_noop() is expected
        if expected:
            assert clause.value == value

    def test_the_where_is_rejected_when_an_expression_value_has_an_invalid_shape(self):
        """Unsupported-expression values are rejected."""
        with pytest.raises(ValidationError, match="value"):
            Where(value=Column(field="b"), operator="in")
        #
        with pytest.raises(ValidationError, match="value"):
            Where(value=Column(field="b"), operator="not_in")
        #
        with pytest.raises(ValidationError, match="value"):
            Where(value=[1, Column(field="b")], operator="between")
        #
        with pytest.raises(ValidationError, match="value"):
            Where(value=Alias(expression=Column(field="b"), label="x"), operator="eq")
        #
        with pytest.raises(ValidationError, match="value"):
            Where(value=["CD8", Column(field="b")], operator="in")
        #
        with pytest.raises(ValidationError, match="value"):
            Where(value={"kind": "column", "field": "b"}, operator="in")
        #
        with pytest.raises(ValidationError, match="value"):
            Where(value=Select(column=(Column(field="b"),)), operator="eq")

    @pytest.mark.parametrize(
        ("value", "operator", "expected"),
        [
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
    def test_the_where_is_rejected_when_the_value_shape_does_not_fit_the_operator(
        self, value, operator, expected
    ):
        """Mis-shaped values are rejected."""
        with pytest.raises(ValidationError, match=expected):
            Where(value=value, operator=operator)

    def test_raises_typeerror_when_a_predicate_is_truth_tested(self):
        """Truth-testing a predicate is refused, directing the caller to ``&``."""
        with pytest.raises(TypeError, match="Use &"):
            bool(Where(column=Column(field="a"), value=1))


class TestWhereExpressionOperands:
    """Comparison right sides accept expressions; the arity rules stay for literals."""

    @pytest.mark.parametrize(
        ("right", "expected_type"),
        [
            ({"field": "b"}, Column),
            ({"field": "b", "operator": "mean"}, Agg),
            ({"field": "b", "value": 1}, Where),
        ],
        ids=["column", "agg", "where"],
    )
    def test_the_right_side_keeps_its_concrete_type_when_it_is_a_node(
        self, right, expected_type
    ):
        """A node value is stored as that node for comparison operators."""
        clause = Where(field="left", value=expected_type(**right), operator="gt")
        assert isinstance(clause.value, expected_type)

    def test_the_right_side_keeps_its_concrete_type_when_it_is_a_logical(self):
        """A node value is stored as that node for comparison operators."""
        right = Logical(operands=(Where(field="b", value=1), Where(field="c", value=2)))
        clause = Where(field="left", value=right, operator="gt")
        assert isinstance(clause.value, Logical)

    @pytest.mark.parametrize(
        ("literal", "operator"),
        [
            (1, "eq"),
            ("CR", "eq"),
            (["tumor", "stroma"], None),
            ({"a": 1}, "eq"),
            ({"kind": "bogus", "value": 1}, "eq"),
        ],
        ids=["int", "str", "list", "plain-dict", "unrecognized-kind-dict"],
    )
    def test_the_value_stays_literal_when_it_is_not_a_node(self, literal, operator):
        """Values that are not serialized nodes are carried verbatim."""
        clause = Where(field="left", value=literal, operator=operator)
        assert clause.value == literal
        assert not isinstance(clause.value, Expr)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    def test_the_reduction_composes_into_a_filter_when_joined_with_an_ampersand(self):
        """The column stays a full expression, and ``&`` joins the reduction into a filter."""
        reduction = Agg(column=Column(field="score").alias("s"), operator="mean")
        assert reduction.column == Alias(expression=Column(field="score"), label="s")
        combined = reduction & Where(column=Column(field="score"), value=1)
        assert isinstance(combined, Logical)
        assert Select(where=combined).where == combined

    def test_the_reduction_takes_its_column_when_the_fields_are_flattened_beside_it(self):
        """A reduction takes its column flattened beside it, like a comparison."""
        reduction = Agg(field="score", table_key="obs", operator="mean")
        assert reduction.column == Column(field="score", table_key="obs")


class TestLogicalConstruction:
    """Predicates combine into logical nodes, whose arity the operator decides."""

    @pytest.mark.parametrize(
        ("operator", "operand_count", "expected"),
        [
            pytest.param(None, 2, "and", id="none-reads-as-and"),
            pytest.param("and", 2, "and", id="and"),
            pytest.param("or", 2, "or", id="or"),
            pytest.param("not", 1, "not", id="not"),
            pytest.param("not", 2, "requires exactly one operand", id="not-wants-one"),
            pytest.param("and", 1, "requires at least two operands", id="and-wants-two"),
            pytest.param("or", 1, "requires at least two operands", id="or-wants-two"),
        ],
    )
    def test_a_logical_is_built_or_rejected_when_the_operators_arity_is_met(
        self, operator, operand_count, expected
    ):
        """A logical node keeps its operator and ordered operands; a wrong arity raises."""
        operands = [Where(value=index) for index in range(operand_count)]
        if "operand" in expected:
            with pytest.raises(ValidationError, match=expected):
                Logical(operator=operator, operands=operands)
            return
        built = Logical(operator=operator, operands=operands)
        assert built.operator == LogicalOperator(expected)
        assert built.operands == tuple(operands)


class TestSafeJoin:
    """``safe_join`` absorbs the degenerate arities."""

    @pytest.mark.parametrize("operands", [(()), ((None, None))], ids=["empty", "all-none"])
    def test_returns_none_when_there_is_nothing_to_join(self, operands):
        """An empty set of operands resolves to ``None``."""
        assert Logical.safe_join(operands) is None

    @pytest.mark.parametrize("operator", ["and", "or"])
    def test_returns_the_operand_itself_when_only_one_survives(self, operator):
        """A single operand is returned as itself, given bare or in a tuple."""
        only = Where(column=Column(field="a"), value=1)
        assert Logical.safe_join((only,), operator) is only
        assert Logical.safe_join(only, operator) is only

    def test_builds_a_logical_when_the_operator_is_not(self):
        """``not`` is unary, so a single operand still yields a logical node."""
        only = Where(column=Column(field="a"), value=1)
        built = Logical.safe_join((only,), "not")
        assert isinstance(built, Logical)
        assert built.operator is LogicalOperator.NOT
        assert built.operands == (only,)

    def test_none_entries_are_dropped_when_the_operands_are_joined(self):
        """``None`` entries are dropped before the operands are joined."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        joined = Logical.safe_join((left, None, right), "or")
        assert joined == Logical(operator="or", operands=(left, right))


class TestJoinConstruction:
    """A join carries an evaluation slot and a binding key per side under a policy."""

    def test_the_join_is_unresolved_and_inner_when_nothing_is_given(self):
        """No slots and no policy given, a join is unresolved and defaults to ``inner``."""
        join = Join()
        assert join.is_resolved is False
        assert join.how == JoinType.INNER

    def test_the_join_carries_the_policy_when_how_is_given_alone(self):
        """``how`` is accepted independently of whether any slot is given."""
        join = Join(how="left")
        assert join.is_resolved is False
        assert join.how == JoinType.LEFT

    def test_all_five_fields_are_carried_when_the_join_is_explicit(self):
        """The evaluation slots, the binding keys, and the policy land as given."""
        left = Column(field="cell_id")
        right = Column(field="obs_id", table_name="annotations")
        join = Join(left=left, left_on="cell_id", right=right, right_on="obs_id", how="left")
        assert (join.left, join.left_on) == (left, "cell_id")
        assert (join.right, join.right_on) == (right, "obs_id")
        assert join.how == JoinType.LEFT

    @pytest.mark.parametrize(
        "slots",
        [
            pytest.param({}, id="no-clause"),
            pytest.param({"how": "left"}, id="policy-only"),
            pytest.param({"left_on": "cell_id"}, id="one-binding-key"),
            pytest.param({"left_on": "cell_id", "right_on": "obs_id"}, id="binding-only"),
            pytest.param({"left_on": ("r", "id"), "right_on": ("r", "id")}, id="compound"),
            pytest.param({"right": {"field": "obs_id", "table_name": "t"}}, id="one-side"),
        ],
    )
    def test_a_partial_join_constructs_when_only_some_slots_are_given(self, slots):
        """Validators check consistency between present parts, never presence."""
        assert Join(**slots).is_resolved is False

    def test_the_join_raises_when_the_binding_keys_differ_in_arity(self):
        """A single name on one side and a compound pair on the other cannot align."""
        with pytest.raises(ValidationError, match="arity"):
            Join(left_on="cell_id", right_on=("regions", "cell_id"))

    @pytest.mark.parametrize(
        ("wrap", "field", "on"),
        [
            pytest.param("column", "cell_id", "cell_id", id="column-key-matches"),
            pytest.param("alias", "score", "label", id="alias-label-matches"),
            pytest.param("agg", "score", "cell_id", id="agg-accepted-as-declared"),
            pytest.param("column", "cell_id", ("regions", "cell_id"), id="column-in-compound"),
        ],
    )
    def test_a_side_is_accepted_when_its_name_agrees_with_its_binding_key(
        self, wrap, field, on
    ):
        """A bare column or an alias must name its binding key; a reduction is taken as is."""
        column = Column(field=field, table_name="t")
        right = {
            "column": column,
            "alias": Alias(expression=column, label="label"),
            "agg": Agg(column=column, operator="any"),
        }[wrap]
        assert Join(right=right, right_on=on).right_on == on

    @pytest.mark.parametrize(
        ("wrap", "on", "match"),
        [
            pytest.param("column", "cell_id", "named 'score' but", id="column-key-differs"),
            pytest.param("alias", "cell_id", "named 'label' but", id="alias-label-differs"),
            pytest.param("column", ("r", "cell_id"), "named 'score' but", id="off-compound"),
        ],
    )
    def test_the_join_raises_when_a_side_disagrees_with_its_binding_key(self, wrap, on, match):
        """The name a side evaluates and the key it binds on must be the same column."""
        column = Column(field="score")
        left = {"column": column, "alias": Alias(expression=column, label="label")}[wrap]
        with pytest.raises(ValidationError, match=match):
            Join(left=left, left_on=on)

    def test_the_column_key_is_compared_when_the_column_is_identified_by_another_field(self):
        """A column addressed through ``id_column`` is named by that key, not by ``field``."""
        left = Column(field="ENSG1", var_column="gene_id")
        assert Join(left=left, left_on="gene_id").left_on == "gene_id"

    @pytest.mark.parametrize(
        ("wrap", "table_name", "expected"),
        [
            pytest.param("column", "annotations", True, id="pinned-column"),
            pytest.param("column", None, False, id="unpinned-column"),
            pytest.param("alias", "annotations", True, id="pinned-through-alias"),
            pytest.param("agg", "annotations", True, id="pinned-through-agg"),
        ],
    )
    def test_is_resolved_turns_on_the_table_pin_when_every_slot_is_present(
        self, wrap, table_name, expected
    ):
        """With every slot present, resolution turns on the right column's table pin."""
        column = Column(field="cell_id", table_name=table_name)
        right = {
            "column": column,
            "alias": Alias(expression=column, label="cell_id"),
            "agg": Agg(column=column, operator="any"),
        }[wrap]
        left = Column(field="cell_id")
        join = Join(left=left, left_on="cell_id", right=right, right_on="cell_id")
        assert join.is_resolved is expected

    @pytest.mark.parametrize("missing", ["left", "left_on", "right", "right_on"])
    def test_is_resolved_is_false_when_any_slot_is_missing(self, missing):
        """A pinned right side is not enough; every slot must be present."""
        slots = {
            "left": Column(field="cell_id"),
            "left_on": "cell_id",
            "right": Column(field="cell_id", table_name="annotations"),
            "right_on": "cell_id",
        }
        slots.pop(missing)
        assert Join(**slots).is_resolved is False

    def test_a_mapping_side_is_column_grammar_unless_it_carries_a_kind(self):
        """A kind-less mapping validates as a column; a tagged one as the node it names."""
        pinned = {"kind": "column", "field": "cell_id", "table_name": "t"}
        join = Join(
            left={"field": "cell_id", "region_key": "regions"},
            right={"kind": "alias", "expression": pinned, "label": "cell_id"},
        )
        assert join.left == Column(field="cell_id", region_key="regions")
        assert join.right == Alias(
            expression=Column(field="cell_id", table_name="t"), label="cell_id"
        )

    def test_the_join_raises_when_how_is_not_in_the_vocabulary(self):
        """An unrecognized join policy raises through the enum's own vocabulary error."""
        with pytest.raises(ValidationError, match="bogus"):
            Join(how="bogus")


class TestSelectProjection:
    """A projection names the columns to select."""

    @pytest.mark.parametrize("column", [(None), ([]), ({})], ids=["none", "list", "mapping"])
    def test_projection_is_empty_when_no_column_is_given(self, column):
        """An absent projection resolves to an empty tuple."""
        assert not Select(column=column).column

    def test_the_column_is_preserved_when_given_as_a_built_node(self):
        """Columns are each preserved as given."""
        column = Column(field="a")
        assert Select(column=column).column == (column,)

    def test_the_aggregation_is_preserved_when_given_as_a_built_node(self):
        """Aggregations are each preserved as given."""
        agg = Agg(column=Column(field="a"), operator="mean")
        assert Select(column=agg).column == (agg,)

    def test_the_alias_is_preserved_when_given_as_a_built_node(self):
        """Aliases are each preserved as given."""
        aliased_agg = Agg(column=Column(field="a"), operator="mean").alias("s")
        assert Select(column=aliased_agg).column == (aliased_agg,)


class TestSelectClauseSplit:
    """One entry may name a column and constrain it; the plan separates the two."""

    @pytest.mark.parametrize(
        ("aliased", "value", "operator", "filtered"),
        [
            pytest.param(False, 3, "eq", True, id="plain-constrained"),
            pytest.param(False, None, "eq", False, id="plain-noop"),
            pytest.param(True, None, "eq", False, id="aliased-noop"),
            pytest.param(True, 1, "gt", True, id="aliased-constrained"),
        ],
    )
    def test_the_condition_splits_into_column_and_filter_when_it_is_not_a_noop(
        self, aliased, value, operator, filtered
    ):
        """A plain or aliased column condition splits the same way; a no-op adds no filter."""
        condition = Where(column=Column(field="c"), value=value, operator=operator)
        entry = condition.alias("hits") if aliased else condition
        plan = Select(column=(entry,))
        expected_column = Column(field="c").alias("hits") if aliased else Column(field="c")
        assert plan.column == (expected_column,)
        assert plan.where == (condition if filtered else None)

    def test_the_lifted_constraint_joins_after_the_filter_when_one_already_exists(self):
        """A lifted constraint joins the filter already there, after it."""
        existing = Where(column=Column(field="w"), value=1)
        clause = Where(column=Column(field="c"), value=3)
        plan = Select(column=(clause,), where=existing)
        assert plan.where == Logical(operator="and", operands=(existing, clause))

    def test_the_container_is_processed_like_a_tuple_when_given_as_a_list(self):
        """A list gets the same clause split and grouping refusal as a tuple."""
        condition = Where(column=Column(field="c"), value=1)
        plan = Select(column=[condition])
        assert plan.column == (Column(field="c"),)
        assert plan.where == condition
        with pytest.raises(ValidationError, match="cannot be used as a 'groupby'"):
            Select(groupby=[condition])

    def test_the_grouping_reduces_to_its_column_when_the_comparison_is_bare(self):
        """A grouping given as a bare comparison reduces to the column it names."""
        plan = Select(groupby=(Where(column=Column(field="g")),))
        assert plan.groupby == (Column(field="g"),)

    def test_raises_when_a_grouping_carries_a_condition(self):
        """A grouping has nowhere to carry a constraint, so it raises."""
        condition = "'where' expression cannot be used as a 'groupby'"
        with pytest.raises(ValidationError, match=condition):
            Select(groupby=(Where(column=Column(field="g"), value=1),))


class TestValidatorPassThroughGuards:
    """Bad-typed input passes through the before-validators to pydantic's own error."""

    @pytest.mark.parametrize(
        ("model", "bad_input"),
        [
            pytest.param(Column, 1, id="column-int"),
            pytest.param(Select, "x", id="select-str"),
        ],
    )
    def test_pydantic_raises_its_own_error_when_the_input_is_not_a_mapping(
        self, model, bad_input
    ):
        """A non-mapping is handed through untouched so pydantic raises its own error."""
        with pytest.raises(ValidationError):
            model.model_validate(bad_input)

    def test_an_empty_plan_is_built_when_the_input_is_the_undefined_sentinel(self):
        """Pydantic's undefined sentinel is read as an empty plan, not an error."""
        assert Select.model_validate(PydanticUndefined) == Select()


class TestNodeSerialization:
    """A plan survives a round trip through JSON."""

    @pytest.mark.parametrize(
        "kind", ["column", "alias", "where", "agg", "logical", "join", "select"]
    )
    def test_the_node_and_its_discriminator_survive_when_round_tripped_as_json(self, kind):
        """Each node dumps its ``kind`` and reconstructs as its own class."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        node = {
            "column": Column(field="a", table_key="obs"),
            "alias": Alias(expression=Column(field="a"), label="s"),
            "where": left,
            "agg": Agg(column=Column(field="a"), operator=AggregateOperator.MEAN),
            "logical": Logical(operator="or", operands=(left, right)),
            "join": Join(
                how="left",
                left=Column(field="cell_id"),
                left_on="cell_id",
                right=Column(field="cell_id", table_name="t"),
                right_on="cell_id",
            ),
            "select": Select(column=(Column(field="a"),), where=left),
        }[kind]
        assert node.model_dump()["kind"] == kind
        assert type(node).model_validate_json(node.model_dump_json()) == node

    def test_every_join_slot_and_its_node_type_survive_when_the_join_round_trips(self):
        """A join dumps all five fields and rebuilds each side as its own node class."""
        pinned = Column(field="cell_id", table_name="t")
        join = Join(
            left=Agg(column=Column(field="cell_id"), operator="any"),
            left_on=("regions", "cell_id"),
            right=Alias(expression=pinned, label="cell_id"),
            right_on=("regions", "cell_id"),
            how="left",
        )
        restored = Join.model_validate_json(join.model_dump_json())
        assert restored == join
        assert (type(restored.left), type(restored.right)) == (Agg, Alias)
        assert restored.is_resolved is True

    def test_the_join_stays_a_join_node_when_a_select_round_trips(self):
        """A join nested in a select survives the round trip as a ``Join``, not a plain dict."""
        join = Join(
            how="left",
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="t"),
            right_on="cell_id",
        )
        plan = Select(join=join)
        restored = Select.model_validate(plan.model_dump())
        assert restored == plan
        assert isinstance(restored.join, Join)
