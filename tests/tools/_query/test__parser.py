"""Tests for raw-grammar parsing in ``sidus.tools._query._parser``.

Exercises :meth:`~._ParseQueryInput.parse_inputs` through the ``select``
factory in :mod:`~sidus.tools._query._dsl`, which is a thin wrapper around it -- bare strings,
mappings, sequences, logical groupings, and already-built nodes all reach the
parser this way. The other factories (``where``, ``col``, ``agg``, ``and_``)
build the inputs and expected values; they do not parse grammar themselves.
Node construction and validation are covered in ``test__expr.py``; the dsl
factories' own behavior in ``test__dsl.py``.

Test classes follow the source order of ``_parser.py``, ending with
``TestParseInputs`` for :meth:`~._ParseQueryInput.parse_inputs` itself and
``TestMerge`` for :meth:`~._ParseQueryInput.merge`.
"""

import pytest
from pydantic import ValidationError

from sidus.logging.exceptions import QueryPlanShapeError, SidusValueError
from sidus.tools._query import agg, and_, col, groupby, select, where
from sidus.tools._query._expr import Agg, Column, GroupBy, Join, Logical, Select, Where
from sidus.tools._query._parser import _ParseQueryInput
from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator


class TestParseSelectWhere:
    """Single-entry inputs."""

    def test_a_built_predicate_passes_through_untouched_when_it_is_the_filter(self):
        """An already-built comparison or reduction is the filter itself, never rebuilt."""
        comparison = where(field="a", value=1)
        reduction = agg("score", "any")
        compared = where("score", agg("a", "any"))
        assert select(where=comparison).where is comparison
        assert select(where=reduction).where is reduction
        assert select(where=compared).where is compared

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


class TestParseGroupby:
    """The groupby position reads keys only, and a built grouping passes through whole."""

    def test_the_raw_keys_build_the_node_with_the_defaults_when_given_at_the_position(self):
        """A name, mapping, or compared key and a list of those become keys; an alias is kept."""
        keys = (col("leiden"), col("sampleid", table_key="obs"))
        raw = ["leiden", {"sampleid": {"table_key": "obs"}}]
        built = [keys[0].alias("cluster"), where(keys[1])]
        assert select(groupby="leiden").groupby == GroupBy(keys=keys[:1])
        assert select(groupby=raw).groupby == GroupBy(keys=keys, groups=None, order="sorted")
        assert select(groupby=built).groupby == GroupBy(
            keys=(keys[0].alias("cluster"), keys[1])
        )

    def test_the_built_grouping_passes_through_when_given_at_the_position(self):
        """The factory's node reaches the plan with its sequence and order intact."""
        built = groupby("leiden", groups=["0", "1"], order="first_seen")
        assert _ParseQueryInput.parse_inputs(groupby=built).groupby == built

    def test_the_raw_key_is_refused_when_it_pairs_a_field_with_values(self):
        """A mapping with values at the position stays a refused constrained key."""
        with pytest.raises(ValidationError, match="cannot be used as a 'groupby'"):
            select(groupby={"leiden": ["0", "1"]})

    @pytest.mark.parametrize(
        ("config", "fragment"),
        [
            pytest.param(
                {"column": "score", "groupby": "leiden"},
                "a grouping key or an aggregation over a non-key column",
                id="unreduced",
            ),
            pytest.param(
                {"column": ["score", {"score": {"agg": "mean"}}]},
                "label 'score' is projected more than once",
                id="duplicate-ungrouped",
            ),
        ],
    )
    def test_the_plan_shape_is_refused_when_spelled_in_raw_grammar(self, config, fragment):
        """Raw grammar builds the same plan node, so it meets the same plan-shape check."""
        with pytest.raises(ValidationError, match=fragment) as raised:
            _ParseQueryInput.parse_inputs(**config)
        assert isinstance(raised.value.errors()[0]["ctx"]["error"], QueryPlanShapeError)


class TestParseInputs:
    """:meth:`~._ParseQueryInput.parse_inputs` assembles a whole plan from raw input."""

    def test_each_clause_is_walked_into_its_own_slot_when_a_whole_plan_is_given(self):
        """Each clause fills its own slot, and a flattened extra column appends in order."""
        plan = _ParseQueryInput.parse_inputs(
            column="g",
            where={"w": 1},
            groupby="g",
            column_fields={"field": "b", "agg": "mean"},
        )
        assert plan.column == (col("g"), agg("b", "mean"))
        assert plan.where == where(field="w", value=1)
        assert plan.groupby == GroupBy(keys=(col("g"),))


class TestParseJoin:
    """:meth:`~._ParseQueryInput._parse_join` normalizes the relational-join inputs."""

    def test_the_join_is_filled_from_how_raw_grammar_or_a_built_join_and_empty_otherwise(
        self,
    ):
        """``how`` alone is policy-only, raw grammar builds a column per side, a node passes."""
        raw_join = {
            "left": {"field": "alternative"},
            "right": {"field": "cell_id", "region_key": "regions"},
            "how": "left",
        }
        built = Join(how="left")
        assert _ParseQueryInput.parse_inputs(how="left").join == Join(how=JoinType.LEFT)
        assert _ParseQueryInput.parse_inputs(join=raw_join).join == Join(
            left=Column(field="alternative"),
            right=Column(field="cell_id", region_key="regions"),
            how="left",
        )
        assert _ParseQueryInput.parse_inputs(join=built).join is built
        assert _ParseQueryInput.parse_inputs(column="a").join is None

    def test_the_policy_is_rejected_when_how_and_join_are_both_given(self):
        """Supplying both spellings of the join policy is rejected."""
        with pytest.raises(SidusValueError, match="once"):
            _ParseQueryInput.parse_inputs(join=Join(how="left"), how="left")


class TestMerge:
    """Two plans combine additively: projections append, filters AND, grouping appends."""

    def test_the_clauses_append_and_the_filters_join_when_two_plans_merge(self):
        """The left plan's clauses come first and the filters AND in that order."""
        left_where = Where(column=Column(field="a"), value=1)
        right_where = Where(column=Column(field="b"), value=2)
        left = Select(column=(Column(field="a"),), where=left_where)
        right = Select(column=(Column(field="b"),), where=right_where)
        merged = _ParseQueryInput.merge(left, right)
        assert merged.column == (Column(field="a"), Column(field="b"))
        assert merged.where == Logical(operator="and", operands=(left_where, right_where))

    @pytest.mark.parametrize("ordered_side", ["left", "right"])
    def test_keys_append_and_one_sides_order_is_kept_when_groupings_merge(self, ordered_side):
        """Keys append left first; the order set on either side is kept, and a list survives."""
        plain, ordered = groupby("g"), groupby("h", order="first_seen")
        sides = (plain, ordered) if ordered_side == "left" else (ordered, plain)
        merged = _ParseQueryInput.merge(*(Select(groupby=side) for side in sides)).groupby
        assert merged.keys == tuple(side.keys[0] for side in sides)
        assert (merged.groups, merged.order) == (None, "first_seen")
        listed = groupby("g", groups=["x"])
        assert _ParseQueryInput.merge(Select(groupby=listed), Select()).groupby == listed

    @pytest.mark.parametrize(
        ("left", "right"),
        [({"groups": ["x"]}, {}), ({"order": "first_seen"}, {"order": "first_seen"})],
        ids=["listed-groups", "two-orders"],
    )
    def test_merge_is_refused_when_groups_are_listed_or_both_set_order(self, left, right):
        """Listed groups cover no appended key, and two orders have no additive reading."""
        plans = (Select(groupby=groupby("g", **left)), Select(groupby=groupby("h", **right)))
        with pytest.raises(SidusValueError, match="cannot merge two groupings"):
            _ParseQueryInput.merge(*plans)

    def test_a_one_sided_clause_is_kept_when_the_other_plan_lacks_it(self):
        """A filter or join on one side only is carried as is; an empty plan changes nothing."""
        where_ = Where(column=Column(field="a"), value=1)
        plan = Select(column=(Column(field="a"),), where=where_, join=Join(how="left"))
        assert _ParseQueryInput.merge(plan, Select()) == plan
        assert _ParseQueryInput.merge(Select(), plan) == plan
        assert _ParseQueryInput.merge(Select(), Select(where=where_)).where == where_

    def test_the_merge_refuses_a_join_on_both_sides(self):
        """Two joins have no additive reading, so the merge raises."""
        with pytest.raises(SidusValueError, match="cannot merge two plans that both join"):
            _ParseQueryInput.merge(
                Select(join=Join(how="left")), Select(join=Join(how="inner"))
            )
