"""Tests for the query expression IR in ``sidus.tools._query._expr``.

Covers node construction and validation. Nodes are built directly, so these
tests exercise the IR alone. Raw grammar input shapes are covered in
``test__parser.py``, tree traversal in ``test__utils.py``, compiler dispatch in
``test__compiler.py``, and evaluation in ``backends/test__anndata_evaluators.py``.

Test classes follow the source order of ``_expr.py``.
"""

import numpy as np
import pytest
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from sidus.logging.exceptions import QueryPlanShapeError, SidusValueError
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    Join,
    Logical,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator


class TestExprAlias:
    """Any node can be bound to an output name."""

    def test_the_expression_binds_to_the_output_name_when_alias_is_called(self):
        """``alias`` is defined on the base, so a value and a predicate are nameable alike."""
        column = Column(field="score")
        predicate = Where(column=Column(field="a"), value=1)
        assert column.alias("s") == Alias(expression=column, label="s")
        assert predicate.alias("x") == Alias(expression=predicate, label="x")


class TestExprOutput:
    """Every node names what it is read under and the column it reads."""

    def test_label_and_base_column_reach_the_column_when_wrapped(self):
        """An alias labels, a column returns its key, wrappers delegate, logical has none."""
        score, layer = Column(field="score"), Column(layer_name="raw", table_key="layers")
        hits = Where(column=score, value=1)
        nested = Agg(column=hits, operator="any").alias("h")
        wrapped = (score, score.alias("s"), Agg(column=score, operator="mean"), hits, nested)
        assert [node.output_label for node in wrapped] == ["score", "s", "score", "score", "h"]
        assert [node.base_column for node in wrapped] == [score] * 5
        assert (layer.output_label, layer.base_column) == ("raw", layer)
        assert ((~hits).output_label, (~hits).base_column) == (None, None)

    def test_bare_strips_every_alias_when_nested_and_is_the_node_otherwise(self):
        """``bare`` stops at the first non-alias node, keeping a reduction whole."""
        score = Column(field="score")
        reduction = Agg(column=score, operator="mean")
        assert score.bare is score
        assert score.alias("a").alias("b").bare is score
        assert reduction.alias("h").bare == reduction


class TestAsProjection:
    """``as_projection`` builds the projection a raw or prebuilt shape describes."""

    def test_a_column_is_built_when_given_a_name_and_field_inputs(self):
        """A bare name builds a column, and field inputs beside it reach that column."""
        assert ValueExpression.as_projection("gene") == Column(field="gene")
        assert ValueExpression.as_projection("gene", table_key="obs") == Column(
            field="gene", table_key="obs"
        )

    def test_a_reduction_wraps_the_column_when_given_as_an_argument_or_the_agg_keyword(self):
        """``reduction`` and the raw grammar's ``agg`` keyword both wrap the column."""
        column = Column(field="gene", table_key="obs")
        expected = Agg(column=column, operator="mean")
        assert ValueExpression.as_projection("gene", "mean", table_key="obs") == expected
        assert ValueExpression.as_projection("gene", agg="mean", table_key="obs") == expected
        assert ValueExpression.as_projection(column, "mean") == expected

    def test_a_prebuilt_projection_passes_through_when_nothing_competes_with_it(self):
        """A built column or reduction given alone is returned as itself."""
        column = Column(field="gene", table_key="obs")
        reduction = Agg(column=column, operator="mean")
        assert ValueExpression.as_projection(column) is column
        assert ValueExpression.as_projection(reduction) is reduction

    @pytest.mark.parametrize(
        ("column", "reduction", "fields"),
        [
            pytest.param("column", None, {"table_key": "obs"}, id="column-plus-field"),
            pytest.param("agg", "mean", {}, id="agg-plus-reduction"),
            pytest.param("agg", None, {"table_key": "obs"}, id="agg-plus-field"),
            pytest.param("mapping", None, {"table_key": "obs"}, id="mapping-input"),
        ],
    )
    def test_raises_when_field_inputs_or_a_reduction_compete_with_a_prebuilt_projection(
        self, column, reduction, fields
    ):
        """Competing keys, or a mapping in place of a node, are refused rather than merged."""
        built_column = Column(field="gene", table_key="obs")
        prebuilt = {
            "column": built_column,
            "agg": Agg(column=built_column, operator="mean"),
            "mapping": {"field": "a"},
        }
        with pytest.raises(SidusValueError, match="Cannot combine"):
            ValueExpression.as_projection(prebuilt[column], reduction, **fields)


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
        """The key identifying a column is derived from its field inputs."""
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
        ],
        ids=["var-column-folds", "obs-column-folds", "agreeing-aliases-collapse"],
    )
    def test_identifier_aliases_fold_into_id_column_when_they_agree(self, config, expected):
        """Agreeing identifier spellings collapse into ``id_column`` and survive a dump."""
        built = Column.model_validate(config)
        assert built.id_column == expected
        assert Column.model_validate(built.model_dump()) == built

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param({"field": "x", "var_column": "a", "obs_column": "b"}, id="aliases"),
            pytest.param({"id_column": "a", "obs_column": "b"}, id="id-column-with-an-alias"),
        ],
    )
    def test_raises_when_identifier_aliases_disagree(self, config):
        """``id_column`` and its aliases must agree when more than one is given."""
        with pytest.raises(ValidationError, match="non-matching assignment"):
            Column.model_validate(config)


class TestColumnClauseConfiguration:
    """A clause takes its column nested or flattened beside its own fields."""

    def test_the_column_is_built_when_given_flattened_as_a_name_as_a_node_or_not_at_all(self):
        """Flattened inputs and a bare string reach the column; a node is kept; none is empty."""
        reduction = Agg(column=Column(field="a"), operator=AggregateOperator.MEAN)
        assert Where(field="gene", table_key="var", value=1).column == Column(
            field="gene", table_key="var"
        )
        assert Where(column="gene", value=1).column == Column(field="gene")
        assert Where(column=reduction, value=1).column == reduction
        assert Where(value=1).column == Column()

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
        ("value", "operator"),
        [
            pytest.param(None, None, id="none"),
            pytest.param("*", None, id="wildcard"),
            pytest.param(None, "in", id="none-through-a-wrapping-operator"),
            pytest.param("*", "in", id="wildcard-through-a-wrapping-operator"),
        ],
    )
    def test_is_noop_is_true_and_the_value_is_kept_when_the_value_is_unconstrained(
        self, value, operator
    ):
        """No-ops carry their value through even a wrapping ``in``."""
        clause = Where(value=value, operator=operator)
        assert clause.is_noop() is True
        assert clause.value == value

    def test_is_noop_is_false_when_the_value_constrains(self):
        """A falsy value constrains, and so does a nested array, which has no truth value."""
        assert Where(value=0).is_noop() is False
        assert Where(value=[[np.array([1, 2])]]).is_noop() is False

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

    def test_the_column_is_kept_nested_or_folded_in_when_a_reduction_composes_as_a_predicate(
        self,
    ):
        """The column may be an alias or flattened fields, and ``&`` joins the reduction in."""
        reduction = Agg(column=Column(field="score").alias("s"), operator="mean")
        assert reduction.column == Alias(expression=Column(field="score"), label="s")
        assert Agg(field="score", table_key="obs", operator="mean").column == Column(
            field="score", table_key="obs"
        )
        comparison = Where(column=Column(field="score"), value=1)
        assert reduction & comparison == Logical(
            operator="and", operands=(reduction, comparison)
        )


class TestLogicalConstruction:
    """Predicates combine into logical nodes, whose arity the operator decides."""

    @pytest.mark.parametrize(
        ("operator", "operand_count", "expected"),
        [
            pytest.param(None, 2, "and", id="none-reads-as-and"),
            pytest.param("and", 2, "and", id="and"),
            pytest.param("or", 2, "or", id="or"),
            pytest.param("not", 1, "not", id="not"),
        ],
    )
    def test_a_logical_keeps_its_operator_and_ordered_operands_when_the_arity_is_met(
        self, operator, operand_count, expected
    ):
        """A logical node keeps its operator and ordered operands."""
        operands = [Where(value=index) for index in range(operand_count)]
        built = Logical(operator=operator, operands=operands)
        assert built.operator == LogicalOperator(expected)
        assert built.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "operand_count", "match"),
        [
            pytest.param("not", 2, "requires exactly one operand", id="not-wants-one"),
            pytest.param("and", 1, "requires at least two operands", id="and-wants-two"),
            pytest.param("or", 1, "requires at least two operands", id="or-wants-two"),
        ],
    )
    def test_raises_when_the_arity_does_not_fit_the_operator(
        self, operator, operand_count, match
    ):
        """``not`` takes exactly one operand; ``and`` and ``or`` take at least two."""
        operands = [Where(value=index) for index in range(operand_count)]
        with pytest.raises(ValidationError, match=match):
            Logical(operator=operator, operands=operands)


class TestSafeJoin:
    """``safe_join`` absorbs the degenerate arities."""

    def test_safe_join_collapses_the_degenerate_arities_when_operands_drop_out(self):
        """Nothing is ``None``, one survivor is itself, ``None`` drops, and ``not`` always wraps."""
        only = Where(column=Column(field="a"), value=1)
        other = Where(column=Column(field="b"), value=2)
        assert Logical.safe_join(()) is None
        assert Logical.safe_join((None, None)) is None
        assert Logical.safe_join((only,), "and") is only
        assert Logical.safe_join(only, "or") is only
        assert Logical.safe_join((only, None, other), "or") == Logical(
            operator="or", operands=(only, other)
        )
        assert Logical.safe_join((only,), "not") == Logical(operator="not", operands=(only,))


class TestJoinConstruction:
    """A join carries an evaluation slot and a binding key per side under a policy."""

    def test_the_policy_defaults_to_inner_and_is_carried_when_how_is_given_alone(self):
        """``how`` is accepted independently of any slot, and defaults to ``inner``."""
        assert Join().how == JoinType.INNER
        assert Join(how="left").how == JoinType.LEFT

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
        ("wrap", "field", "id_column", "on"),
        [
            pytest.param("column", "cell_id", None, "cell_id", id="column-key-matches"),
            pytest.param("alias", "score", None, "label", id="alias-label-matches"),
            pytest.param("agg", "score", None, "cell_id", id="agg-accepted-as-declared"),
            pytest.param("column", "cell_id", None, ("regions", "cell_id"), id="in-compound"),
            pytest.param("column", "ENSG1", "gene_id", "gene_id", id="key-through-id-column"),
        ],
    )
    def test_a_side_is_accepted_when_its_name_agrees_with_its_binding_key(
        self, wrap, field, id_column, on
    ):
        """A bare column or an alias must name its binding key; a reduction is taken as is.

        A column addressed through ``id_column`` is named by that key, not by ``field``.
        """
        column = Column(field=field, id_column=id_column, table_name="t")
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


class TestGroupByKeys:
    """The grouping holds columns as keys, never filters, and lists values per key."""

    def test_keys_reduce_to_columns_when_unconstrained_and_are_refused_otherwise(self):
        """A bare key or a no-op comparison is its column, an alias keeps it; filter is refused."""
        key = Column(field="g")
        assert GroupBy(keys=key).keys == (key,)
        assert GroupBy(keys=[Where(column=key), key.alias("k")]).keys == (key, key.alias("k"))
        assert GroupBy(keys=Where(column=key).alias("k")).keys == (key.alias("k"),)
        with pytest.raises(ValidationError, match="cannot be used as a 'groupby'"):
            GroupBy(keys=(Where(column=key, value=1).alias("k"),))

    @pytest.mark.parametrize(
        ("fields", "groups", "expected"),
        [
            (("g",), None, None),
            (("g",), "a", (("a",),)),
            (("g",), b"a", ((b"a",),)),
            (("g",), 1, ((1,),)),
            (("g",), ["a", "b"], (("a", "b"),)),
            (("g",), [("a", "b")], (("a", "b"),)),
            (("g",), [], ((),)),
            (("g", "h"), ("a", "b"), (("a",), ("b",))),
            (("g", "h"), [["a", "b"], ("c",)], (("a", "b"), ("c",))),
            (("g", "h"), ["a", ["c", "d"]], (("a",), ("c", "d"))),
        ],
        ids=[
            *["none", "lone-str", "lone-bytes", "lone-int", "flat", "nested", "empty"],
            *["flat-per-key", "nested-per-key", "mixed-per-key"],
        ],
    )
    def test_groups_hold_one_tuple_per_key_when_listed(self, fields, groups, expected):
        """A lone value or flat values fill one key, or give one value to each of several."""
        keys = tuple(Column(field=field) for field in fields)
        assert GroupBy(keys=keys, groups=groups).groups == expected

    @pytest.mark.parametrize(
        ("fields", "groups", "pairing"),
        [
            (("g", "h"), [("a", 1, 2)], "grid"),
            (("g", "h"), "a", "grid"),
            (("g",), [["a"], ["b"]], "grid"),
            (("g", "h"), [["a", "b"], ["c"]], "zip"),
        ],
        ids=["one-for-two-keys", "lone-for-two-keys", "two-for-one-key", "zip-unequal"],
    )
    def test_groups_are_refused_when_not_one_sequence_per_key(self, fields, groups, pairing):
        """Each key takes one sequence of values, equal in length when paired by ``zip``."""
        keys = tuple(Column(field=field) for field in fields)
        with pytest.raises(ValidationError, match="one sequence of values per key") as raised:
            GroupBy(keys=keys, groups=groups, pairing=pairing)
        assert isinstance(raised.value.errors()[0]["ctx"]["error"], QueryPlanShapeError)

    def test_groups_are_refused_when_given_as_a_mapping(self):
        """A mapping of keys to values is refused as the listed values."""
        with pytest.raises(ValidationError, match="valid tuple"):
            GroupBy(keys=Column(field="g"), groups={"g": ["a"]})

    @pytest.mark.parametrize(
        ("fields", "groups", "named"),
        [(("g",), ["0", None], "g"), (("g", "h"), [["0"], [None]], "h")],
        ids=["single-key", "composite-key"],
    )
    def test_listed_group_is_refused_when_it_holds_none(self, fields, groups, named):
        """A missing key names no group, so listing one is a plan-shape error naming it."""
        keys = tuple(Column(field=field) for field in fields)
        match = f"holds None for the grouping key \\['{named}'\\]"
        with pytest.raises(ValidationError, match=match) as raised:
            GroupBy(keys=keys, groups=groups)
        assert isinstance(raised.value.errors()[0]["ctx"]["error"], QueryPlanShapeError)


class TestSelectProjection:
    """A projection names the columns to select."""

    @pytest.mark.parametrize("column", [(None), ([]), ({})], ids=["none", "list", "mapping"])
    def test_projection_is_empty_when_no_column_is_given(self, column):
        """An absent projection resolves to an empty tuple."""
        assert not Select(column=column).column

    def test_built_projections_are_preserved_when_given_as_nodes(self):
        """A column, a reduction, and an aliased reduction are each kept as given."""
        column = Column(field="a")
        reduction = Agg(column=column, operator="mean")
        assert Select(column=column).column == (column,)
        assert Select(column=reduction).column == (reduction,)
        assert Select(column=reduction.alias("s")).column == (reduction.alias("s"),)

    def test_the_plan_is_refused_when_a_projected_column_addresses_nothing(self):
        """A column whose field inputs resolve no key has no label, so the plan is refused."""
        with pytest.raises(ValidationError, match="Malformed lookup"):
            Select(column=Column(table_key="A.obs"))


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
        """A list gets the same clause split as a tuple."""
        condition = Where(column=Column(field="c"), value=1)
        plan = Select(column=[condition])
        assert plan.column == (Column(field="c"),)
        assert plan.where == condition


class TestSelectGrouping:
    """The plan node refuses, as it is built, a shape with no well-defined output."""

    def test_the_plan_is_refused_when_its_shape_has_no_output(self):
        """Each refusal names the column by its output label and is a plan-shape error.

        A non-key column, bare, aliased, or a predicate, and a reduced key are no grouped
        projection; a label taken twice, by a key projected or not, has no single column.
        """
        key, score = Column(field="g"), Column(field="score")
        mean, by_key = Agg(column=score, operator="mean"), GroupBy(keys=key)
        refused = [
            ((score,), by_key, "projections score must"),
            ((score.alias("s"),), by_key, "projections s must"),
            (((~Where(field="s", value=1)).alias("hit"),), by_key, "projections hit must"),
            ((Agg(column=key, operator="count"),), by_key, "projections g must"),
            ((mean, Agg(column=score, operator="max")), by_key, "'score' is projected more"),
            ((key.alias("m"), mean.alias("m")), by_key, "'m' is projected more"),
            ((key, mean.alias("g")), by_key, "'g' is projected more"),
            ((mean.alias("g"),), by_key, "'g' is projected more"),
            ((score, mean), None, "'score' is projected more"),
        ]
        for columns, grouping, fragment in refused:
            with pytest.raises(ValidationError, match=fragment) as raised:
                Select(column=columns, groupby=grouping)
            assert isinstance(raised.value.errors()[0]["ctx"]["error"], QueryPlanShapeError)

    def test_keys_and_reductions_are_kept_when_the_plan_groups(self):
        """A projected key relabels its grouping key, freeing its field; reductions pass."""
        key, score = Column(field="g"), Column(field="score")
        hits = Agg(column=Where(column=score, value=1, operator="gt"), operator="any")
        plan = Select(
            column=(
                key.alias("cluster"),
                Agg(column=score, operator="mean"),
                Agg(column=score, operator="max").alias("g"),
                hits.alias("h"),
            ),
            where=Where(column=score, value=1, operator="gt"),
            groupby=GroupBy(keys=(key,)),
        )
        assert plan.groupby == GroupBy(
            keys=(key.alias("cluster"),), groups=None, order="sorted"
        )

    def test_a_projected_key_and_its_grouping_key_settle_on_one_label_or_are_refused(self):
        """The grouping takes the projection's alias and keeps its own for an unprojected key.

        A projected key labeled differently in the grouping is refused, as is a label the
        grouping's alias repeats; the bound plan survives a round trip.
        """
        key, score = Column(field="g"), Column(field="score")
        mean = Agg(column=score, operator="mean")
        aliased = GroupBy(keys=(key.alias("grp"),))
        bound = Select(column=(key.alias("grp"), mean), groupby=GroupBy(keys=(key,)))
        assert bound.groupby == aliased
        assert Select(column=(key.alias("grp"), mean), groupby=aliased).groupby == aliased
        assert Select(column=(mean,), groupby=aliased).groupby == aliased
        assert Select.model_validate_json(bound.model_dump_json()) == bound
        for projected in (key, key.alias("other")):
            with pytest.raises(ValidationError, match="is labeled 'grp' in the grouping"):
                Select(column=(projected, mean), groupby=aliased)
        with pytest.raises(ValidationError, match="'grp' is projected more than once"):
            Select(column=(mean.alias("grp"),), groupby=aliased)

    def test_grouping_is_refused_when_given_as_keys_instead_of_a_node(self):
        """A bare key, a tuple of keys, or none is raw grammar for the parser, no grouping."""
        key = Column(field="g")
        for keys in (key, (key,), ()):
            with pytest.raises(ValidationError, match="groupby"):
                Select(groupby=keys)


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
        "kind", ["column", "alias", "where", "agg", "logical", "join", "groupby", "select"]
    )
    def test_the_node_and_its_discriminator_survive_when_round_tripped_as_json(self, kind):
        """Each node dumps its ``kind`` and reconstructs as its own class, nested joins too."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        join = Join(
            how="left",
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="t"),
            right_on="cell_id",
        )
        node = {
            "column": Column(field="a", table_key="obs", region_key="regions"),
            "alias": Alias(expression=Column(field="a"), label="s"),
            "where": left,
            "agg": Agg(column=Column(field="a"), operator=AggregateOperator.MEAN),
            "logical": Logical(operator="or", operands=(left, right)),
            "join": join,
            "groupby": GroupBy(
                keys=(Column(field="a"), Column(field="b")),
                groups=[["0"], [1]],
                order="first_seen",
                pairing="zip",
            ),
            "select": Select(column=(Column(field="a"),), where=left, join=join),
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
