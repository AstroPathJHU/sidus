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
    GroupBy,
    IndexedBy,
    Join,
    Logical,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator


class TestExprOutput:
    """Every node names what it is read under and the column it reads."""

    def test_label_base_and_bare_reach_the_column_when_wrapped(self):
        """Aliases label and strip off, a column labels by its key, a logical has neither."""
        score, layer = Column(field="score"), Column(layer_name="raw", table_key="layers")
        hits, mean = Where(column=score, value=1), Agg(column=score, operator="mean")
        nested = Agg(column=hits, operator="any").alias("h")
        wrapped = (score, score.alias("s"), mean, hits, nested)
        assert score.alias("s") == Alias(expression=score, label="s")
        assert [node.output_label for node in wrapped] == ["score", "s", "score", "score", "h"]
        assert [node.base_column for node in wrapped] == [score] * 5
        assert (layer.output_label, layer.base_column) == ("raw", layer)
        assert ((~hits).output_label, (~hits).base_column) == (None, None)
        assert score.bare is score
        assert score.alias("a").alias("b").bare is score
        assert mean.alias("h").bare == mean

    @pytest.mark.parametrize(
        ("node", "expected"),
        [
            pytest.param(
                Column(field="airr:locus", indexed_by="ci:VJ"), "airr:locus[ci:VJ]", id="one"
            ),
            pytest.param(
                Column(field="airr:locus", indexed_by=("ci:VJ", "ci:VDJ")),
                "airr:locus[ci:VJ,ci:VDJ]",
                id="several",
            ),
            pytest.param(
                Column(field="airr:locus", indexed_by="ci:VJ", slots=slice(0, 2)),
                "airr:locus[ci:VJ]",
                id="slots-ignored",
            ),
            pytest.param(
                Column(field="airr:locus", indexed_by="ci:VJ").alias("chain"),
                "chain",
                id="alias",
            ),
            pytest.param(
                Agg(column=Column(field="airr:umi", indexed_by="ci:VJ"), operator="sum"),
                "airr:umi[ci:VJ]",
                id="reduction",
            ),
            pytest.param(
                Column(layer_name="raw", table_key="layers", indexed_by="ci:VJ"),
                "raw[ci:VJ]",
                id="column-key",
            ),
            pytest.param(
                Column(layer_name="X", table_key="layers", indexed_by="ci:VJ"),
                None,
                id="no-label",
            ),
        ],
    )
    def test_label_carries_the_index_fields_when_read_through_them(self, node, expected):
        """An indexed read labels as its column's label and index fields; an alias overrides."""
        assert node.output_label == expected


class TestAsProjection:
    """``as_projection`` builds the projection a raw or prebuilt shape describes."""

    def test_projection_is_built_or_passed_through_when_raw_or_prebuilt(self):
        """A name and inputs build a column, a reduction wraps it, a built node passes."""
        column = Column(field="gene", table_key="obs")
        reduction = Agg(column=column, operator="mean")
        assert ValueExpression.as_projection("gene") == Column(field="gene")
        assert ValueExpression.as_projection("gene", table_key="obs") == column
        assert ValueExpression.as_projection("gene", "mean", table_key="obs") == reduction
        assert ValueExpression.as_projection("gene", agg="mean", table_key="obs") == reduction
        assert ValueExpression.as_projection(column, "mean") == reduction
        assert ValueExpression.as_projection(column) is column
        assert ValueExpression.as_projection(reduction) is reduction

    def test_raises_when_inputs_compete_with_a_prebuilt_projection(self):
        """Inputs beside a built node, or a mapping in its place, are refused, not merged."""
        column = Column(field="gene", table_key="obs")
        with pytest.raises(SidusValueError, match="Cannot combine"):
            ValueExpression.as_projection(column, table_key="obs")
        with pytest.raises(SidusValueError, match="Cannot combine"):
            ValueExpression.as_projection(Agg(column=column, operator="mean"), "mean")
        with pytest.raises(SidusValueError, match="Cannot combine"):
            ValueExpression.as_projection({"field": "a"}, table_key="obs")


class TestColumnConstruction:
    """A column names a field and the field inputs that locate it."""

    def test_aliases_fold_into_their_field_when_they_agree_and_raise_otherwise(self):
        """``name`` folds into ``field``, the identifier aliases into ``id_column``."""
        assert Column(name="gene") == Column(field="gene")
        assert Column(field="ENSG1", var_column="gene_id").id_column == "gene_id"
        assert Column(field="Y", obs_column="shared").id_column == "shared"
        assert Column(var_column="g", obs_column="g").id_column == "g"
        with pytest.raises(ValidationError, match="non-matching assignment"):
            Column(name="a", field="b")
        with pytest.raises(ValidationError, match="non-matching assignment"):
            Column(id_column="a", obs_column="b")

    @pytest.mark.parametrize(
        ("field", "id_col", "layer", "key", "expected"),
        [
            pytest.param("ENSG1", "gene_id", None, None, "gene_id", id="var-column-override"),
            pytest.param("score", None, None, "obs", "score", id="plain-field"),
            pytest.param(None, None, "X", "layers", None, id="primary-layer"),
            pytest.param(None, None, "raw", "layers", "raw", id="named-layer"),
            pytest.param(None, None, "raw", "X", "raw", id="layer-under-another-key"),
            pytest.param("score", "g", None, "obs", "g", id="id-column-pinned-on-obs"),
        ],
    )
    def test_column_key_is_derived_when_built(self, field, id_col, layer, key, expected):
        """The key identifying a column is derived from its field inputs."""
        column = Column(field=field, id_column=id_col, layer_name=layer, table_key=key)
        assert column.column_key == expected

    def test_column_key_raises_when_the_lookup_is_malformed(self):
        """Field inputs that address nothing raise a malformed-lookup error."""
        column = Column(id_column=None, table_key="A.obs")
        with pytest.raises(SidusValueError, match="Malformed lookup"):
            _ = column.column_key

    def test_index_fields_and_slots_are_held_when_they_count_forward(self):
        """One index field becomes a tuple of one; an int, slice, or sequence slot is kept."""
        assert Column(field="a:b", indexed_by="c:d").indexed_by == ("c:d",)
        assert Column(field="a:b", indexed_by=["c:d", "c:e"]).indexed_by == ("c:d", "c:e")
        assert Column(field="a:b", indexed_by="c:d", slots=0).slots == 0
        stepped = Column(field="a:b", indexed_by="c:d", slots=slice(0, 4, 2))
        assert stepped.slots == slice(0, 4, 2)
        assert Column(field="a:b", indexed_by="c:d", slots=[2, 0]).slots == (2, 0)

    @pytest.mark.parametrize(
        ("slots", "match"),
        [
            (-1, "count from"),
            ((0, -1), "count from"),
            ({"start": -1, "stop": None, "step": None}, "count from"),
            ({"start": None, "stop": -1, "step": None}, "count from"),
            ({"start": 0, "stop": None, "step": -1}, "count from"),
            ({"start": 0, "stop": None, "step": 0}, "count from"),
            ({"start": 0, "end": 2}, "mapping of start"),
        ],
        ids=["int", "sequence-entry", "start", "stop", "step", "zero-step", "keys"],
    )
    def test_slots_are_refused_when_malformed(self, slots, match):
        """Slots must count forward and be a start-stop-step mapping."""
        with pytest.raises(ValidationError, match=match):
            Column(field="a:b", indexed_by="c:d", slots=slots)

    def test_slots_are_refused_when_unanchored(self):
        """Slots need ``indexed_by``."""
        with pytest.raises(ValidationError, match="without indexed_by"):
            Column(field="a:b", slots=0)


class TestPredicateExpression:
    """Predicates compose into logical nodes and refuse a truth test."""

    def test_predicate_composes_when_combined_and_raises_when_truth_tested(self):
        """``|`` and ``~`` build logical nodes; a truth test is refused, pointing to ``&``."""
        left, right = Where(field="a", value=1), Where(field="b", value=2)
        assert left | right == Logical(operator="or", operands=(left, right))
        assert ~left == Logical(operator="not", operands=(left,))
        with pytest.raises(TypeError, match="Use &"):
            bool(left)


class TestColumnClauseConfiguration:
    """A clause takes its column nested or flattened beside its own fields."""

    def test_column_is_built_when_given_flattened_nested_or_not_at_all(self):
        """Flattened inputs reach the column, a node is kept, and no column is an empty one."""
        reduction = Agg(column=Column(field="a"), operator=AggregateOperator.MEAN)
        expected = Column(field="gene", table_key="var")
        assert Where(field="gene", table_key="var", value=1).column == expected
        assert Where(column=reduction, value=1).column == reduction
        assert Where(value=1).column == Column()

    @pytest.mark.parametrize(
        ("clause", "build"),
        [
            (Where, {"column": {"field": "a"}, "field": "b", "value": 1}),
            (Agg, {"column": {"field": "a"}, "field": "b", "operator": "mean"}),
            (Where, {"value": "CD8", "unknown": True}),
        ],
        ids=["where", "agg", "unknown-key"],
    )
    def test_raises_when_a_field_is_ambiguous_or_unknown(self, clause, build):
        """A field given both nested and flattened, or a key no column knows, is refused."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            clause(**build)


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    @pytest.mark.parametrize(
        ("value", "op", "expected_op", "expected"),
        [
            pytest.param(["CD8"], None, Operator.IN, ["CD8"], id="bare-sequence-implies-in"),
            pytest.param(["CD8"], "eq", Operator.EQ, "CD8", id="eq-unwraps-one-item"),
            pytest.param("CD8", "in", Operator.IN, ["CD8"], id="scalar-with-in-wraps"),
            pytest.param(2, None, Operator.EQ, 2, id="scalar-implies-eq"),
            pytest.param(0, "in", Operator.IN, [0], id="falsy-value-is-a-constraint"),
        ],
    )
    def test_where_canonicalizes_when_given_implicitly(self, value, op, expected_op, expected):
        """Operator and value are coerced when they are given implicitly."""
        clause = Where(value=value, operator=op)
        assert clause.operator == expected_op
        assert clause.value == expected

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_noop_keeps_its_value_when_the_operator_wraps(self, value):
        """``None`` and ``*`` are no-ops whose value survives even a wrapping ``in``."""
        clause = Where(value=value, operator="in")
        assert clause.is_noop() is True
        assert clause.value == value

    def test_is_noop_is_false_when_the_value_constrains(self):
        """A falsy value constrains, and so does a nested array, which has no truth value."""
        assert Where(value=0).is_noop() is False
        assert Where(value=[[np.array([1, 2])]]).is_noop() is False

    def test_where_is_refused_when_an_expression_value_misfits_the_operator(self):
        """An expression value is refused where the operator takes only literals."""
        with pytest.raises(ValidationError, match="Invalid input type"):
            Where(value=Column(field="b"), operator="in")
        with pytest.raises(ValidationError, match="Invalid input type"):
            Where(value=Alias(expression=Column(field="b"), label="x"), operator="eq")
        with pytest.raises(ValidationError, match="Invalid input type"):
            Where(value=["CD8", Column(field="b")], operator="in")
        with pytest.raises(ValidationError, match="Invalid input type"):
            Where(value={"kind": "column", "field": "b"}, operator="in")
        with pytest.raises(ValidationError, match="Invalid input type"):
            Where(value=Select(column=(Column(field="b"),)), operator="eq")

    @pytest.mark.parametrize(
        ("value", "operator", "expected"),
        [
            pytest.param(["CD8", "CD4"], "eq", "single scalar value", id="eq-wants-a-scalar"),
            pytest.param("high", "gt", "single numeric value", id="gt-wants-a-number"),
            pytest.param("high", "bitwise_and", "single numeric", id="bitwise-wants-a-number"),
            pytest.param("1,2", "between", "sequence of two", id="between-wants-a-sequence"),
            pytest.param([1, 2, 3], "between", "sequence of two", id="between-wants-just-two"),
            pytest.param(["a", "b"], "between", "sequence of two", id="between-wants-numbers"),
        ],
    )
    def test_value_is_refused_when_its_shape_misfits_operator(self, value, operator, expected):
        """A literal value whose shape the operator does not take is refused."""
        with pytest.raises(ValidationError, match=expected):
            Where(value=value, operator=operator)


class TestWhereExpressionOperands:
    """Comparison right sides accept expressions; the arity rules stay for literals."""

    @pytest.mark.parametrize(
        ("value", "operator", "cls"),
        [({"kind": "column", "field": "b"}, "gt", Column), ({"kind": "bogus"}, "eq", dict)],
        ids=["tagged-node", "unrecognized-kind"],
    )
    def test_value_is_node_when_tagged_and_literal_otherwise(self, value, operator, cls):
        """A mapping tagged with a node's ``kind`` becomes that node; others stay literal."""
        clause = Where(field="left", value=value, operator=operator)
        assert isinstance(clause.value, cls)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    def test_reduction_keeps_or_folds_its_column_when_nested_or_flattened(self):
        """The column may be an alias or flattened fields, and ``&`` joins the reduction in."""
        reduction = Agg(column=Column(field="score").alias("s"), operator="mean")
        assert reduction.column == Alias(expression=Column(field="score"), label="s")
        flattened = Agg(field="score", table_key="obs", operator="mean")
        assert flattened.column == Column(field="score", table_key="obs")
        comparison = Where(column=Column(field="score"), value=1)
        expected = Logical(operator="and", operands=(reduction, comparison))
        assert reduction & comparison == expected

    def test_reduction_keeps_filter_when_predicate_and_refuses_column(self):
        """A reduction's filter is its own field, a predicate, and never a column input."""
        kept = Where(field="locus", value="TRB")
        filtered = Agg(field="umi", table_key="obsm", operator="sum", where=kept)
        umi = Column(field="umi", table_key="obsm")
        assert (filtered.column, filtered.where) == (umi, kept)
        with pytest.raises(ValidationError, match="expected tags"):
            Agg(field="umi", operator="sum", where=Column(field="locus"))


class TestLogicalConstruction:
    """Predicates combine into logical nodes, whose arity the operator decides."""

    @pytest.mark.parametrize(
        ("operator", "count", "expected"),
        [(None, 2, "and"), ("not", 1, "not")],
        ids=["none-reads-as-and", "not"],
    )
    def test_logical_keeps_operator_and_order_when_arity_met(self, operator, count, expected):
        """A logical node keeps its operator and ordered operands."""
        operands = [Where(value=index) for index in range(count)]
        built = Logical(operator=operator, operands=operands)
        assert built.operator == LogicalOperator(expected)
        assert built.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "count", "match"),
        [
            pytest.param("not", 2, "requires exactly one operand", id="not-wants-one"),
            pytest.param("and", 1, "requires at least two operands", id="and-wants-two"),
            pytest.param("or", 1, "requires at least two operands", id="or-wants-two"),
        ],
    )
    def test_raises_when_the_arity_does_not_fit_the_operator(self, operator, count, match):
        """``not`` takes exactly one operand; ``and`` and ``or`` take at least two."""
        operands = [Where(value=index) for index in range(count)]
        with pytest.raises(ValidationError, match=match):
            Logical(operator=operator, operands=operands)


class TestSafeJoin:
    """``safe_join`` absorbs the degenerate arities."""

    def test_safe_join_collapses_the_degenerate_arities_when_operands_drop_out(self):
        """No operand is ``None``, one is itself, ``None`` drops, and ``not`` always wraps."""
        only = Where(column=Column(field="a"), value=1)
        other = Where(column=Column(field="b"), value=2)
        assert Logical.safe_join((None, None)) is None
        assert Logical.safe_join((only,), "and") is only
        assert Logical.safe_join(only, "or") is only
        expected = Logical(operator="or", operands=(only, other))
        assert Logical.safe_join((only, None, other), "or") == expected
        assert Logical.safe_join((only,), "not") == Logical(operator="not", operands=(only,))


class TestIndexedByConstruction:
    """An index mark names its store by an unindexed column and takes a column's slots."""

    def test_mark_holds_index_fields_when_its_slots_count_forward(self):
        """A name, flat fields, or a column build one mark holding its fields and slots."""
        store = Column(field="a:b")
        mark = IndexedBy(column=store, indexed_by="c:d", slots=0)
        assert (mark.indexed_by, mark.slots, mark.base_column) == (("c:d",), 0, store)
        assert IndexedBy(column="a:b", indexed_by="c:d", slots=0) == mark
        assert IndexedBy(field="a:b", indexed_by="c:d", slots=0) == mark

    def test_mark_is_refused_when_its_column_is_indexed(self):
        """A column read through index fields names no store's records."""
        indexed = Column(field="a:b", indexed_by="c:d")
        with pytest.raises(ValidationError, match="marks the records of"):
            IndexedBy(column=indexed, indexed_by="c:d")


class TestJoinConstruction:
    """A join carries an evaluation slot and a binding key per side under a policy."""

    def test_policy_defaults_to_inner_when_how_is_absent(self):
        """``how`` is accepted independently of any slot, and defaults to ``inner``."""
        assert Join().how == JoinType.INNER
        assert Join(how="left").how == JoinType.LEFT

    def test_join_raises_when_binding_keys_differ_in_arity(self):
        """A single name on one side and a compound pair on the other cannot align."""
        with pytest.raises(ValidationError, match="arity"):
            Join(left_on="cell_id", right_on=("regions", "cell_id"))

    def test_side_is_accepted_when_its_name_agrees_with_its_key(self):
        """A column or alias names its key, by ``id_column`` when set; a reduction passes."""
        score, cell = Column(field="score"), Column(field="cell_id", table_name="t")
        gene = Column(field="ENSG1", id_column="gene_id", table_name="t")
        reduction, compound = Agg(column=score, operator="any"), ("regions", "cell_id")
        assert Join(right=score.alias("label"), right_on="label").right_on == "label"
        assert Join(right=reduction, right_on="cell_id").right_on == "cell_id"
        assert Join(right=cell, right_on=compound).right_on == compound
        assert Join(right=gene, right_on="gene_id").right_on == "gene_id"

    def test_join_raises_when_a_side_disagrees_with_its_key(self):
        """The name a side evaluates and the key it binds on must be the same column."""
        score = Column(field="score")
        with pytest.raises(ValidationError, match="named 'score' but"):
            Join(left=score, left_on="cell_id")
        with pytest.raises(ValidationError, match="named 'label' but"):
            Join(left=score.alias("label"), left_on="cell_id")
        with pytest.raises(ValidationError, match="named 'score' but"):
            Join(left=score, left_on=("r", "cell_id"))

    @pytest.mark.parametrize(
        ("missing", "table", "expected"),
        [
            (None, "annotations", True),
            (None, None, False),
            ("left", "annotations", False),
            ("left_on", "annotations", False),
            ("right", "annotations", False),
            ("right_on", "annotations", False),
        ],
        ids=["pinned", "unpinned", "no-left", "no-left-on", "no-right", "no-right-on"],
    )
    def test_join_resolves_when_complete_and_pinned(self, missing, table, expected):
        """A partial join builds unresolved; a complete one resolves on the right side's pin."""
        slots = {"left": Column(field="cell_id"), "left_on": "cell_id", "right_on": "cell_id"}
        slots["right"] = Column(field="cell_id", table_name=table).alias("cell_id")
        slots.pop(missing, None)
        assert Join(**slots).is_resolved is expected

    def test_mapping_side_is_a_column_when_untagged_and_its_node_otherwise(self):
        """A kind-less mapping validates as a column; a tagged one as the node it names."""
        pinned = {"kind": "column", "field": "cell_id", "table_name": "t"}
        tagged = {"kind": "alias", "expression": pinned, "label": "cell_id"}
        join = Join(left={"field": "cell_id", "region_key": "regions"}, right=tagged)
        assert join.left == Column(field="cell_id", region_key="regions")
        expected = Alias(expression=Column(field="cell_id", table_name="t"), label="cell_id")
        assert join.right == expected


class TestGroupByKeys:
    """The grouping holds columns as keys, never filters, and lists values per key."""

    def test_keys_are_refused_when_not_plain_columns(self):
        """A key is a plain column; a label or a comparison is refused."""
        for key in (Column(field="g").alias("k"), Where(column=Column(field="g"))):
            with pytest.raises(ValidationError, match="instance of Column"):
                GroupBy(keys=(Column(field="h"), key))

    def test_keys_are_refused_naming_each_when_repeated(self):
        """One refusal names every key given more than once; distinct locators are distinct."""
        g, h = Column(field="g"), Column(field="h")
        with pytest.raises(ValidationError, match="given more than once") as raised:
            GroupBy(keys=(g, h, g, Column(field="i"), h))
        error = raised.value.errors()[0]["ctx"]["error"]
        assert isinstance(error, QueryPlanShapeError)
        assert not [name for name in ("'g'", "'h'") if name not in str(error)]
        assert "'i'" not in str(error)
        obs_g = Column(field="g", table_key="obs")
        assert GroupBy(keys=(g, obs_g)).keys == (g, obs_g)

    @pytest.mark.parametrize(
        ("fields", "groups", "expected"),
        [
            (("g",), None, None),
            (("g",), "a", (("a",),)),
            (("g",), b"a", ((b"a",),)),
            (("g",), 1, ((1,),)),
            (("g",), ["a", "b"], (("a", "b"),)),
            (("g",), [("a", "b")], (("a", "b"),)),
            (("g", "h"), ("a", "b"), (("a",), ("b",))),
            (("g", "h"), ["a", ["c", "d"]], (("a",), ("c", "d"))),
        ],
        ids=[
            *["none", "lone-str", "lone-bytes", "lone-int", "flat", "nested"],
            *["flat-per-key", "mixed-per-key"],
        ],
    )
    def test_groups_hold_one_tuple_per_key_when_listed(self, fields, groups, expected):
        """A lone value or flat values fill one key, or give one value to each of several."""
        keys = tuple(Column(field=field) for field in fields)
        assert GroupBy(keys=keys, groups=groups).groups == expected

    @pytest.mark.parametrize(
        ("fields", "groups", "pairing", "match"),
        [
            (("g", "h"), [("a", 1, 2)], "grid", "one sequence of values per key"),
            (("g", "h"), [["a", "b"], ["c"]], "zip", "one sequence of values per key"),
            (("g",), ["0", None], "grid", "holds None"),
            (("g", "h"), [["0"], [None]], "grid", "holds None"),
        ],
        ids=["one-for-two-keys", "zip-unequal", "none-single-key", "none-composite-key"],
    )
    def test_groups_are_refused_when_ill_formed(self, fields, groups, pairing, match):
        """Each key takes one sequence free of ``None``, equal in length under ``zip``."""
        keys = tuple(Column(field=field) for field in fields)
        with pytest.raises(ValidationError, match=match) as raised:
            GroupBy(keys=keys, groups=groups, pairing=pairing)
        assert isinstance(raised.value.errors()[0]["ctx"]["error"], QueryPlanShapeError)

    def test_groups_are_refused_when_given_as_a_mapping(self):
        """A mapping of keys to values is refused as the listed values."""
        with pytest.raises(ValidationError, match="valid tuple"):
            GroupBy(keys=(Column(field="g"),), groups={"g": ["a"]})


class TestSelectProjection:
    """A projection names the columns to select."""

    def test_projection_is_a_tuple_when_absent_or_a_lone_node(self):
        """An absent projection is empty, and a lone node becomes a one-item tuple."""
        column = Column(field="a")
        assert not Select(column=None).column
        assert not Select(column={}).column
        assert Select(column=column).column == (column,)


class TestSelectClauseSplit:
    """One entry may name a column and constrain it; the plan separates the two."""

    def test_condition_splits_into_column_and_filter_when_not_a_noop(self):
        """A plain or aliased condition keeps its column; a constraint becomes the filter."""
        column = Column(field="c")
        constrained, noop = Where(column=column, value=3), Where(column=column, value=None)
        plan = Select(column=(constrained,))
        assert (plan.column, plan.where) == ((column,), constrained)
        plan = Select(column=(constrained.alias("hits"),))
        assert (plan.column, plan.where) == ((column.alias("hits"),), constrained)
        plan = Select(column=(noop,))
        assert (plan.column, plan.where) == ((column,), None)
        plan = Select(column=(noop.alias("hits"),))
        assert (plan.column, plan.where) == ((column.alias("hits"),), None)

    def test_lifted_constraint_joins_after_the_filter_when_one_exists(self):
        """A lifted constraint joins the filter already there, after it."""
        existing = Where(column=Column(field="w"), value=1)
        clause = Where(column=Column(field="c"), value=3)
        plan = Select(column=(clause,), where=existing)
        assert plan.where == Logical(operator="and", operands=(existing, clause))


class TestSelectGrouping:
    """The plan node refuses, as it is built, a shape with no well-defined output."""

    def test_plan_is_refused_when_its_shape_has_no_output(self):
        """One plan-shape error names every non-key projection, repeated label, or clash."""
        leiden, score, sample = (Column(field=f) for f in ("leiden", "score", "sample"))
        mean, top = Agg(field="score", operator="mean"), Agg(field="score", operator="max")
        aliased = (mean.alias("leiden"), top.alias("sample"))
        hits = (~Where(field="s", value=1)).alias("hits")
        cells = Agg(field="leiden", operator="count").alias("cells")
        by_leiden, by_both = GroupBy(keys=[leiden]), GroupBy(keys=[leiden, sample])
        nonkey, twice = "must each be a grouping key", "projected more than once"
        cases = (
            ((score, hits, cells), by_leiden, nonkey, ["score", "hits", "cells"]),
            ((leiden, leiden, mean, top), by_leiden, twice, ["leiden", "score"]),
            ((score, mean, sample, sample), None, twice, ["score", "sample"]),
            (aliased, by_both, "omits", ["leiden", "sample"]),
        )
        for column, grouping, match, named in cases:
            with pytest.raises(ValidationError, match=match) as raised:
                Select(column=column, groupby=grouping)
            error = raised.value.errors()[0]["ctx"]["error"]
            assert isinstance(error, QueryPlanShapeError)
            assert not [name for name in named if name not in str(error)]

    def test_reads_label_apart_when_index_fields_differ(self):
        """VJ and VDJ reads of one field project and group together; two VJ slots repeat."""
        vj, vdj = (Column(field="airr:locus", indexed_by=f"ci:{arm}") for arm in ("VJ", "VDJ"))
        total = Agg(field="airr:umi", operator="sum")
        Select(column=(vj, vdj, total), groupby=GroupBy(keys=(vj, vdj)))
        Select(column=(vj, total), groupby=GroupBy(keys=(vj, vdj)))
        first, second = (
            Column(field="airr:locus", indexed_by="ci:VJ", slots=s) for s in (0, 1)
        )
        with pytest.raises(ValidationError, match="projected more than once") as raised:
            Select(column=(first, second))
        assert "'airr:locus[ci:VJ]'" in str(raised.value)

    def test_sources_map_to_keys_when_grouped(self):
        """A key entry, under any label or none, reads its key; a reduction reads itself."""
        g, h, mean = Column(field="g"), Column(field="h"), Agg(field="score", operator="mean")
        top = Agg(field="score", operator="max")
        columns = (h, mean.alias("m"), g.alias("grp"), top, g.alias("again"))
        plan = Select(column=columns, groupby=GroupBy(keys=(g, h)))
        #
        assert plan.grouped_sources() == (h, mean.alias("m"), g, top, g)

    def test_grouping_is_refused_when_given_as_keys_instead_of_a_node(self):
        """A bare key is raw grammar for the parser, not a grouping."""
        with pytest.raises(ValidationError, match="instance of GroupBy"):
            Select(groupby=Column(field="g"))


class TestValidatorPassThroughGuards:
    """Bad-typed input passes through the before-validators to pydantic's own error."""

    def test_input_reaches_pydantic_when_it_is_not_a_mapping(self):
        """A non-mapping meets pydantic's error; the undefined sentinel is an empty plan."""
        with pytest.raises(ValidationError, match="valid dictionary or instance"):
            Column.model_validate(1)
        with pytest.raises(ValidationError, match="valid dictionary or instance"):
            Select.model_validate("x")
        assert Select.model_validate(PydanticUndefined) == Select()


class TestNodeSerialization:
    """A plan survives a round trip through JSON."""

    def test_nodes_and_kinds_survive_when_round_tripped_as_json(self):
        """Each node dumps its ``kind`` and rebuilds as its own class, nested nodes too."""
        left, right = Where(field="a", value=1), Where(field="b", value=2)
        side = Alias(expression=Column(field="cell_id", table_name="t"), label="cell_id")
        reduced, compound = Agg(field="cell_id", operator="any"), ("regions", "cell_id")
        join = Join(left=reduced, left_on=compound, right=side, right_on=compound, how="left")
        keys, either = (Column(field="a"), Column(field="b")), left | right
        mark = IndexedBy(column=Column(field="a:b"), indexed_by=("c:d", "c:e"), slots=(1, 0))
        nodes = [
            Column(field="a", table_key="obs", region_key="regions"),
            Alias(expression=Column(field="a"), label="s"),
            left,
            Agg(column=Column(field="a"), operator=AggregateOperator.MEAN),
            Agg(field="a", operator="sum", where=either),
            Logical(operator="or", operands=(left, right)),
            mark,
            join,
            GroupBy(keys=keys, groups=[["0"], [1]], order="first_seen", pairing="zip"),
            Select(column=(Column(field="a"),), where=left & mark, join=join),
        ]
        kinds = ["column", "alias", "where", "agg", "agg", "logical", "indexed_by", "join"]
        assert [node.model_dump()["kind"] for node in nodes] == [*kinds, "groupby", "select"]
        assert [type(n).model_validate_json(n.model_dump_json()) for n in nodes] == nodes

    def test_plan_validates_as_unfiltered_when_dump_omits_reduction_filter(self):
        """A reduction dumped without a ``where`` field validates as an unfiltered one."""
        plan = Select(column=(Agg(field="a", operator="sum"),))
        dumped = plan.model_dump()
        del dumped["column"][0]["where"]
        assert Select.model_validate(dumped) == plan

    @pytest.mark.parametrize(
        "slots",
        [None, 0, {"start": 1, "stop": None, "step": 2}, (2, 0)],
        ids=["none", "int", "slice", "sequence"],
    )
    def test_indexed_column_survives_when_round_tripped_as_json(self, slots):
        """Index fields and slots rebuild equal, a slice and a sequence included."""
        column = Column(field="a:b", indexed_by=("c:d", "c:e"), slots=slots)
        assert Column.model_validate_json(column.model_dump_json()) == column
        assert Column.model_validate(column.model_dump()) == column
