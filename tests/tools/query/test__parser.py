"""Tests for raw-grammar parsing in ``sidus.tools.query._parser``.

Exercises :meth:`~._ParseQueryInput.parse_inputs` through the ``select``
factory in :mod:`~.dsl`, which is a thin wrapper around it -- bare strings,
mappings, sequences, logical groupings, and already-built nodes all reach the
parser this way. The other factories (``where``, ``col``, ``agg``, ``and_``)
build the inputs and expected values; they do not parse grammar themselves.
Node construction and validation are covered in ``test__expr.py``; the dsl
factories' own behavior in ``test_dsl.py``.

Test classes follow the source order of ``_parser.py``, ending with
``TestParseInputs`` for :meth:`~._ParseQueryInput.parse_inputs` itself.
"""

import pytest
from pydantic import ValidationError

from sidus.logging.exceptions import SidusValueError
from sidus.tools.query._expr import Agg, Column, Join, Logical
from sidus.tools.query._parser import _ParseQueryInput
from sidus.tools.query._types import AggregateOperator, JoinType, LogicalOperator, Operator
from sidus.tools.query.dsl import agg, and_, col, select, where


class TestParseSelectWhere:
    """Single-entry inputs."""

    def test_the_where_passes_through_untouched_when_it_is_already_built(self):
        """Already-built where is returned as-is."""
        where_out = where(field="a", value=1)
        assert select(where=where_out).where is where_out

    def test_the_agg_passes_through_untouched_when_it_is_already_built(self):
        """Already-built agg is returned as-is."""
        agg_out = agg("score", "any")
        assert select(where=agg_out).where is agg_out

    def test_the_where_passes_through_untouched_when_its_right_side_is_an_agg(self):
        """Already-built where with agg right is returned as-is."""
        where_agg_right = where("score", agg("a", "any"))
        assert select(where=where_agg_right).where is where_agg_right

    def test_the_predicate_lands_as_the_where_value_when_it_is_a_mapping_value(self):
        """A joined predicate lands as the ``value`` of a ``Where``."""
        where_joined = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(where={"score:": where_joined}).where.value is where_joined

    def test_validation_rejects_the_plan_when_a_bare_value_expression_is_the_filter(self):
        """Built non-predicate nodes are judged by Select's unions, not boxed."""
        with pytest.raises(ValidationError, match="does not match"):
            select(where=col("a"))

    @pytest.mark.parametrize(
        ("raw", "operator", "value", "expected_column"),
        [
            ({"phenotype": ["CD8", "Treg"]}, Operator.IN, ["CD8", "Treg"], "phenotype"),
            ({"phenotype": "CD8"}, Operator.EQ, "CD8", "phenotype"),
            ({"phenotype": None}, Operator.EQ, None, "phenotype"),
            ({"score": {"value": 2, "operator": "gt"}}, Operator.GT, 2, "score"),
            ({"score": {"field": "score", "value": 2}}, Operator.EQ, 2, "score"),
            ({"score": 2}, Operator.EQ, 2, "score"),
            ("phenotype", Operator.EQ, None, "phenotype"),
        ],
        ids=[
            "sequence-implies-in",
            "scalar-implies-eq",
            "none-is-unconstrained",
            "nested-config",
            "nested-config-restating-its-field",
            "numeric-scalar-implies-eq",
            "bare-string-is-unconstrained",
        ],
    )
    def test_one_comparison_is_built_when_the_entry_names_a_single_field(
        self, raw, operator, value, expected_column
    ):
        """Each single-field shape names its column and infers its comparison.

        Column-addressing keys reach the column, not the comparison, whichever
        of the two ways the field is named.
        """
        out = select(where=raw).where
        assert out.column == col(expected_column)
        assert out.operator == operator
        assert out.value == value

    def test_the_entry_is_rejected_when_its_type_is_unsupported(self):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(TypeError, match="Expected a string, mapping"):
            select(column=123)


class TestParseWhereLogicalGroups:
    """Explicit ``and``/``or``/``not`` groupings."""

    @pytest.mark.parametrize(
        ("raws", "expected", "operand_operators"),
        [
            ({"and": [{"a": 1}, {"b": 2}]}, "and", (None, None)),
            ({"or": [{"a": 1}, {"b": 2}]}, "or", (None, None)),
            (
                {"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]},
                "and",
                (None, LogicalOperator.OR),
            ),
            ({"immune": True, "phenotype": "CD8"}, "and", (None, None)),
            (["a", {"b": 2}, where(field="c", value=3)], "or", (None, None, None)),
        ],
        ids=[
            "and",
            "or",
            "groupings-nest-to-any-depth",
            "sibling-keys-imply-and",
            "sequence-of-mixed-shapes-becomes-or",
        ],
    )
    def test_the_operands_combine_when_a_logical_key_or_a_bare_sequence_groups_them(
        self, raws, expected, operand_operators
    ):
        """A logical key groups its contents; a bare sequence is an alternative.

        Input shapes may be mixed within one sequence -- a bare name, a mapping
        and an already-built predicate all normalize before combining. Sibling
        field keys with no logical key of their own imply an ``and``.
        """
        out = select(where=raws).where
        assert out.operator == LogicalOperator(expected)
        assert (
            tuple(
                (operand.operator if isinstance(operand, Logical) else None)
                for operand in out.operands
            )
            == operand_operators
        )

    def test_the_parser_reads_not_and_drops_none_when_given_raw_grammar(self):
        """The parser recognizes ``not`` from raw grammar and tolerates None entries."""
        # ``not`` inverts a single predicate.
        out = select(where={"not": {"a": 1}}).where
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1
        # none entries are dropped from raw input.
        selected = select(where=[{"a": 1}, None])
        out = selected.where
        assert not isinstance(out, Logical)
        assert out.column == col("a")

    def test_the_flat_form_addresses_the_column_when_its_name_is_an_operator(self):
        """A single logical key is always read as a grouping.

        Documented consequence: a column literally named ``and`` must be
        addressed through the flat ``{"field": "and"}`` form.
        """
        assert select(where={"field": "and", "value": 1}).where.column == col("and")


class TestParseColumn:
    """Projection lists name what to select, not what to filter."""

    def test_a_column_tuple_is_built_when_the_projection_is_a_name_or_sequence(self):
        """Names, sequences and empty inputs all resolve to a column tuple."""
        assert select(column="phenotype").column == (col("phenotype"),)
        assert select(column=["a", "b"]).column == (col("a"), col("b"))
        # A non-mapping value of None is ignored; the key is the column.
        assert select(column={"score": None}).column == (col("score"),)

    def test_the_projection_passes_through_when_it_is_a_built_agg_or_alias(self):
        """Columns, aggregations and aliases are all valid projections."""
        built = agg("a")
        assert select(column=built).column == (built,)
        built = agg("a", AggregateOperator.MEAN)
        assert select(column=built).column == (built,)
        built = agg("a", AggregateOperator.MEAN).alias("s")
        assert select(column=built).column == (built,)

    def test_the_column_is_configured_and_filtered_when_its_value_is_a_mapping(self):
        """A mapping value configures the column instead of comparing against it.

        The same input in the filter position would become a comparison with no column;
        this is the one place the two positions read an identical shape differently.
        """
        built = select(column={"score": {"table_key": "var", "value": [1, 2]}})
        assert built.column == (col("score", table_key="var"),)
        assert built.where == where(field="score", table_key="var", value=[1, 2])

    def test_a_reduction_is_projected_when_an_agg_key_wraps_the_column(self):
        """``agg`` in a column config projects a reduction.

        The flat form below is the other spelling: a column addressed through a
        ``field`` key rather than through the mapping key.
        """
        projection = select(column={"score": {"agg": "mean"}}).column[0]
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN
        assert projection.column == col("score")
        #
        assert select(column={"field": "gene", "table_key": "var"}).column == (
            col("gene", table_key="var"),
        )

    def test_the_column_is_rejected_when_it_nests_a_sequence_of_sequences(self):
        """A sequence of sequences in a column is not allowed."""
        with pytest.raises(SidusValueError, match="nested sequence is not allowed in a"):
            select(column=[["a"], ["b", "c"]])


class TestFlatConfigDisambiguation:
    """Telling a column *configuration* from a mapping that *names* column.

    ``{"layer_name": "raw"}`` addresses one column; ``{"phenotype": "CD8"}``
    names one and gives it a value. They are distinguished by whether every key
    is a recognized addressing key, which is unambiguous only when the mapping
    is entirely one or entirely the other.
    """

    @pytest.mark.parametrize(
        ("raw", "column_fields", "expected_value", "expected_operator"),
        [
            ({"layer_name": "raw"}, {"layer_name": "raw"}, None, Operator.EQ),
            (
                {"layer_name": "raw", "value": 1, "operator": "gt"},
                {"layer_name": "raw"},
                1,
                Operator.GT,
            ),
            (
                {"field": "gene", "value": "A", "table_key": "var", "layer_name": "raw"},
                {"field": "gene", "table_key": "var", "layer_name": "raw"},
                "A",
                Operator.EQ,
            ),
        ],
        ids=[
            "addressing-only",
            "addressing-plus-comparison",
            "field-plus-other-addressing-keys",
        ],
    )
    def test_one_column_is_described_when_the_mapping_holds_only_addressing_keys(
        self, raw, column_fields, expected_value, expected_operator
    ):
        """A mapping of only addressing keys describes one column, whichever keys it uses.

        Value and operator are addressing keys too, not field names, so a
        comparison may ride along without turning any key into a column name.
        """
        out = select(where=raw).where
        assert out.column == Column(**column_fields)
        assert (out.value, out.operator) == (expected_value, expected_operator)

    def test_the_same_rules_apply_when_the_mapping_is_in_the_projection_position(self):
        """The projection position disambiguates and shares context identically."""
        configured = select(column={"layer_name": "raw"}).column[0]
        named = select(column={"phenotype": {}}).column[0]
        assert (configured.field, configured.layer_name) == (None, "raw")
        assert named.field == "phenotype"
        #
        out = select(column={"gene_id": {"table_key": "var"}}).column[0]
        assert (out.field, out.table_key) == ("gene_id", "var")


class TestParseInputs:
    """:meth:`~._ParseQueryInput.parse_inputs` assembles a whole plan from raw input."""

    def test_each_clause_is_built_separately_when_column_and_where_are_given(self):
        """``column`` and ``where`` are each walked into their own clause."""
        plan = _ParseQueryInput.parse_inputs(column="phenotype", where={"a": 1})
        assert plan.column[0].field == "phenotype"
        assert plan.where == where(field="a", value=1)

    def test_the_groupby_clause_is_built_when_a_raw_entry_is_given(self):
        """A raw ``groupby`` entry is walked into a column like any other clause."""
        plan = _ParseQueryInput.parse_inputs(groupby="phenotype")
        assert plan.groupby == (col("phenotype"),)

    def test_the_extra_column_appends_in_order_when_column_fields_are_given(self):
        """A flattened extra column joins the explicit ``column`` tuple, in order."""
        plan = _ParseQueryInput.parse_inputs(column="a", column_fields={"field": "b"})
        assert plan.column == (col("a"), col("b"))


class TestParseJoin:
    """:meth:`~._ParseQueryInput._parse_join` normalizes the relational-join inputs."""

    def test_a_policy_only_join_is_built_when_how_is_given_alone(self):
        """``how`` alone builds a join with no keys yet, ready for the resolver."""
        plan = _ParseQueryInput.parse_inputs(how="left")
        assert plan.join == Join(how=JoinType.LEFT)
        assert (plan.join.left, plan.join.right) == (None, None)

    def test_a_column_is_built_on_each_side_when_raw_join_grammar_is_given(self):
        """Raw join grammar validates into a join with a Column on each side."""
        raw_join = {
            "left": {"field": "alternative"},
            "right": {"field": "cell_id", "region_key": "regions"},
            "how": "left",
        }
        plan = _ParseQueryInput.parse_inputs(join=raw_join)
        assert plan.join.left == Column(field="alternative")
        assert plan.join.right == Column(field="cell_id", region_key="regions")

    def test_the_join_passes_through_untouched_when_it_is_already_built(self):
        """An already-built join is not revalidated or rebuilt."""
        built = Join(how="left")
        plan = _ParseQueryInput.parse_inputs(join=built)
        assert plan.join is built

    def test_the_policy_is_rejected_when_how_and_join_are_both_given(self):
        """Supplying both spellings of the join policy is rejected."""
        with pytest.raises(SidusValueError, match="once"):
            _ParseQueryInput.parse_inputs(join=Join(how="left"), how="left")

    def test_the_plan_carries_no_join_when_neither_join_nor_how_is_given(self):
        """A plan built without join input carries no relational join."""
        plan = _ParseQueryInput.parse_inputs(column="a")
        assert plan.join is None
