"""tests for tools.elements._request_parsers."""

import pytest

from sidus.logging.exceptions import (
    AnnotationTableLookupError,
    DirectTableDtypeMismatchError,
    InvalidTableNameConsistencyError,
    JoinResolutionError,
    SidusValueError,
    TableAnalysisSelectionError,
)
from sidus.testing import (
    AnnDataConfig,
    LabelsConfig,
    SpatialDataConfig,
    create_anndata,
    create_labels,
    create_sdata,
)
from sidus.tools._query import agg, and_, col, or_, select, where
from sidus.tools._query._expr import Column, Join
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import (
    ElementRequest,
    ImagesElement,
    ShapesElement,
    TablesElement,
)
from sidus.tools.elements._request_parsers import (
    _AnnotationParser,
    _ElementParser,
    _ElementSelector,
    _validate_table_name_consistency,
)
from sidus.tools.elements._request_set import ElementCandidate
from sidus.tools.elements._types import ConfigurationSource, DataElementType


class TestValidateTableNameConsistency:
    """A query's columns name at most one table."""

    @pytest.mark.parametrize(
        ("configs", "expected"),
        [
            ([("phenotype", None)], None),
            ([("phenotype", "cells"), ("response", "cells"), ("score", None)], "cells"),
        ],
        ids=["no-table-name", "one-table-name"],
    )
    def test_returns_the_shared_table_name_when_columns_agree(self, configs, expected):
        """A single table name, beside unpinned columns, is returned; none gives ``None``."""
        query = Query(column={field: {"table_name": table} for field, table in configs})

        assert _validate_table_name_consistency(query) == expected

    def test_returns_the_table_when_each_expression_reads_one_source(self):
        """A top-level ``and`` across sources and a same-table reduction filter are valid."""
        counted = agg(
            col("a", table_name="t"), "count", where=where(col("b", table_name="t"), 1)
        )
        both = and_(where(col("phenotype"), "CD8"), where(col("c", table_name="t"), "x"))
        query = Query(select(column=counted, where=both))

        assert _validate_table_name_consistency(query) == "t"

    def test_raises_when_columns_name_several_tables(self):
        """Columns pinned to two different tables are inconsistent."""
        query = Query(column={"a": {"table_name": "t1"}, "b": {"table_name": "t2"}})
        with pytest.raises(InvalidTableNameConsistencyError, match="must resolve against one"):
            _validate_table_name_consistency(query)

    def test_raises_when_a_predicate_reads_the_element_and_the_table(self):
        """An ``or`` over an element column and a table column reads two sources."""
        spanning = or_(where(col("phenotype"), "CD8"), where(col("c", table_name="t"), "x"))
        query = Query(select(column=col("c", table_name="t"), where=spanning))
        with pytest.raises(InvalidTableNameConsistencyError, match="must resolve against one"):
            _validate_table_name_consistency(query)

    @pytest.mark.parametrize(
        ("operand_on", "kept_on"),
        [("t", None), (None, "t"), ("t1", "t2")],
        ids=["table-operand", "element-operand", "second-table"],
    )
    def test_raises_when_a_reduction_filter_reads_another_source(self, operand_on, kept_on):
        """A reduction and its own filter read different sources, or different tables."""
        kept = where(col("b", table_name=kept_on), 1)
        query = Query(select(column=agg(col("a", table_name=operand_on), "count", where=kept)))
        with pytest.raises(InvalidTableNameConsistencyError, match="must resolve against one"):
            _validate_table_name_consistency(query)


class TestElementSelector:
    """Requests resolve to the element keys their selector matches."""

    @pytest.mark.parametrize(
        ("etype", "eid", "sid", "labels", "expected"),
        [
            ("images", "hires_image", "test", (), ["test_hires_image"]),
            ("images", None, "test", (), ["test_hires_image", "test_lowres_image"]),
            ("tables", None, None, (), ["test_rna", "dummy"]),
            ("labels", None, "test", (), []),
            ("points", None, "test", (), ["test_points"]),
            (
                "labels",
                None,
                "1",
                ("1_cells", "1_nucleus", "2_cells"),
                ["sampleid_1_cells_labels", "sampleid_1_nucleus_labels"],
            ),
            (
                "labels",
                "nucleus_labels",
                "1",
                ("1_cells", "1_nucleus", "2_cells"),
                ["sampleid_1_nucleus_labels"],
            ),
        ],
        ids=[
            "explicit-id",
            "default-label",
            "all-keys",
            "missing-type",
            "no-default-label",
            "sample-labels",
            "named-label",
        ],
    )
    def test_keys_follow_selector_when_looked_up(
        self, sdata_image, etype, eid, sid, labels, expected
    ):
        """An explicit id, a default label, or no selector picks the matching keys.

        A sample alone picks every label image of the sample; a named label picks one.
        """
        for name in labels:
            sdata_image.labels[f"sampleid_{name}_labels"] = create_labels(LabelsConfig())
        selector = _ElementSelector(sdata_image, element_type=etype)
        request = ElementRequest(element_type=etype, element_id=eid, sampleid=sid)

        assert selector.safe_lookup_element(request) == expected

    def test_lookup_spans_every_type_when_request_is_untyped(self, sdata_image):
        """An untyped request collects the sample's keys across every element type."""
        names = ["hires_image", "lowres_image", "shapes", "points", "rna"]
        request = ElementRequest(sampleid="test")

        out = _ElementSelector(sdata_image, element_type=None).safe_lookup_element(request)

        assert out == [f"test_{name}" for name in names]

    @pytest.mark.parametrize(
        ("active", "etype", "sid"),
        [("shapes", "shapes", None), ("tables", "images", "test")],
        ids=["no-selector", "inactive-type"],
    )
    def test_strict_lookup_empty_when_unselected_or_inactive(self, sdata, active, etype, sid):
        """Strict lookup returns nothing without a selector or for an inactive element type."""
        selector = _ElementSelector(sdata, element_type=active, strict=True)
        request = ElementRequest(element_type=etype, sampleid=sid)

        assert not selector.safe_lookup_element(request)

    def test_strict_lookup_raises_when_type_is_missing(self, sdata):
        """Strict lookup of an active type absent from the data raises."""
        selector = _ElementSelector(sdata, element_type="labels", strict=True)
        with pytest.raises(SidusValueError, match="Could not find any 'labels' elements"):
            selector.safe_lookup_element(ElementRequest(element_type="labels"))


class TestElementParser:
    """A resolved key becomes a typed element carrying the configuration that applies."""

    @pytest.mark.parametrize(
        ("base_config", "expected"),
        [
            ({"column": "total_counts"}, {"query": {"column": "total_counts"}}),
            ({"column": "total_counts", "how": "left"}, {"query": {"column": "total_counts"}}),
            ({"column": "missing"}, {}),
            ({"dtype": "rna"}, {"dtype": "rna"}),
        ],
        ids=["column", "join-policy-dropped", "query-miss", "dtype-match"],
    )
    def test_table_carries_query_and_dtype_when_they_apply(self, sdata, base_config, expected):
        """A table takes a query it holds, without its join, and a matching ``dtype``."""
        table = sdata["test_rna"]
        request = ElementRequest(element_id="test_rna", element_type="tables")
        candidate = ElementCandidate(request=request, base_config=base_config)
        parse = _ElementParser(sdata).parse_resolved_requests

        out = parse("test_rna", candidate, DataElementType.TABLES, table)

        assert out == TablesElement(element_id="test_rna", **expected)

    def test_table_is_dropped_when_dtype_misses(self, sdata):
        """A selected table whose datatype misses the ``dtype`` filter is dropped."""
        table = sdata["test_rna"]
        request = ElementRequest(element_id="test_rna", element_type="tables")
        candidate = ElementCandidate(request=request, base_config={"dtype": "x"})
        parse = _ElementParser(sdata).parse_resolved_requests

        out = parse("test_rna", candidate, DataElementType.TABLES, table)

        assert out is None

    def test_direct_table_raises_when_its_datatype_conflicts(self, sdata):
        """A direct table whose datatype misses the ``dtype`` filter raises."""
        table = sdata["test_rna"]
        request = ElementRequest(element_id="test_rna", element_type="tables", direct=True)
        candidate = ElementCandidate(request=request, base_config={"dtype": "x"})
        parse = _ElementParser(sdata).parse_resolved_requests
        with pytest.raises(DirectTableDtypeMismatchError, match="test_rna"):
            parse("test_rna", candidate, DataElementType.TABLES, table)

    def test_table_query_raises_when_table_queries_are_off(self, sdata):
        """With ``allow_table_queries`` off, a table its query applies to is refused."""
        table = sdata["test_rna"]
        request = ElementRequest(element_id="test_rna", element_type="tables")
        base_config = {"column": "total_counts"}
        candidate = ElementCandidate(request=request, base_config=base_config)
        parse = _ElementParser(sdata, allow_table_queries=False).parse_resolved_requests
        with pytest.raises(TableAnalysisSelectionError, match="selected with a query"):
            parse("test_rna", candidate, DataElementType.TABLES, table)

    def test_join_policy_alone_keeps_the_table_when_table_queries_are_off(self, sdata):
        """A join policy alone is no table query, so the table resolves whole."""
        table = sdata["test_rna"]
        request = ElementRequest(element_id="test_rna", element_type="tables")
        candidate = ElementCandidate(request=request, base_config={"how": "left"})
        parse = _ElementParser(sdata, allow_table_queries=False).parse_resolved_requests

        out = parse("test_rna", candidate, DataElementType.TABLES, table)

        assert out == TablesElement(element_id="test_rna")

    def test_spatial_element_merges_config_when_not_a_table(self, sdata_image):
        """A non-table element takes the request's identity and the merged configuration."""
        image = sdata_image["test_hires_image"]
        request = ElementRequest(
            name="image", element_id="hires_image", element_type="images", sampleid="test"
        )
        sample = ElementRequest(sampleid="test", kwargs={"channels": "FITC"})
        config = {"sample_base": {"scale": 1}, "base_config": {"channels": "DAPI"}}
        candidate = ElementCandidate(request=request, sample=sample, **config)
        parse = _ElementParser(sdata_image).parse_resolved_requests

        out = parse("test_hires_image", candidate, DataElementType.IMAGES, image)

        assert out == ImagesElement.from_inputs(
            name="image",
            element_id="test_hires_image",
            element_type="images",
            sampleid="test",
            channels="FITC",
            scale=1,
        )

    def test_shapes_element_carries_no_scale_when_scale_is_global(self, sdata):
        """A global ``scale`` skips a shapes element, which keeps the properties it owns."""
        shapes = sdata["test_shapes"]
        request = ElementRequest(element_id="test_shapes", element_type="shapes")
        base_config = {"scale": 0, "bbox": (0, 1, 0, 1)}
        candidate = ElementCandidate(request=request, base_config=base_config)
        parse = _ElementParser(sdata).parse_resolved_requests

        out = parse("test_shapes", candidate, DataElementType.SHAPES, shapes)

        assert out == ShapesElement(element_id="test_shapes", bbox=(0, 1, 0, 1))


class TestAnnotatedParser:
    """Columns bind to the element or to the table that annotates it."""

    @pytest.mark.parametrize(
        "pairs",
        [
            [("phenotype", None), ("total_counts", "test_rna")],
            [("total_counts", "dummy"), ("another_column", "dummy")],
        ],
        ids=["own-and-table-columns", "table-holding-every-column"],
    )
    def test_columns_bind_to_their_holder_when_the_query_attaches(self, sdata, pairs):
        """Own columns stay unbound and table columns bind to the ranked table holding them."""
        cols = {field: {} for field, _ in pairs}
        request = ElementRequest(element_type="shapes", element_id="test_shapes", column=cols)
        candidate = ElementCandidate(request=request, sample=request)
        element = _ElementParser(sdata, element_type="shapes").parse_candidate(candidate)[0]

        out = _AnnotationParser(sdata=sdata).parse_annotations(element, candidate)

        token = candidate.get_query_config_with_source()[0].source_token
        assert [(c.field, c.table_name) for c in out.query.map.column] == pairs
        assert (ConfigurationSource.SAMPLE_ELEMENT, token) in candidate.attached_query_index
        assert out.query.source_token == token

    @pytest.mark.parametrize(
        "fields", [["phenotype", "missing"], [None]], ids=["unresolvable-column", "no-field"]
    )
    def test_nothing_attaches_when_a_column_cannot_resolve(self, sdata, fields):
        """A column nothing holds, or a query naming no field, attaches no query."""
        cols = {field: {} for field in fields}
        request = ElementRequest(element_type="shapes", element_id="test_shapes", column=cols)
        candidate = ElementCandidate(request=request, sample=request)
        element = _ElementParser(sdata, element_type="shapes").parse_candidate(candidate)[0]

        out = _AnnotationParser(sdata=sdata).parse_annotations(element, candidate)

        assert not list(out.query.fields)
        assert not candidate.attached_query_index


class TestAnnotatedParserMisaligned:
    """Table discovery and explicit joins over a second sample whose table shares no keys."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Add sample ``test_2``, whose table annotates ``test_2_shapes`` by ``spot_id``."""
        sdata = create_sdata(SpatialDataConfig(count=50))
        #
        test_2_table = create_anndata(
            AnnDataConfig(
                sampleid="test_2",
                count=50,
                with_attrs=True,
                instance_prefix="test_2_spot_",
                instance_key="spot_id",
                regions="test_2_shapes",
            ),
        )
        #
        test_2_shapes = sdata["test_shapes"].copy()
        test_2_shapes["spot_id"] = test_2_table.obs["spot_id"]
        test_2_shapes = test_2_shapes.set_index("spot_id")
        #
        sdata["test_2_rna"] = test_2_table
        sdata["test_2_shapes"] = test_2_shapes
        # pylint: disable=attribute-defined-outside-init
        self.sdata = sdata

    def test_column_stays_unbound_when_the_sample_table_has_no_relationship(self):
        """Table discovery is scoped to the sample, whose table cannot annotate the element."""
        column = {"total_counts": {"table_name": None}}
        request = ElementRequest(
            element_type="shapes", element_id="test_shapes", sampleid="test_2", column=column
        )
        candidate = ElementCandidate(request=request, sample=request)
        parser = _ElementParser(self.sdata, element_type="shapes")
        element = parser.parse_candidate(candidate)[0]

        out = _AnnotationParser(sdata=self.sdata).parse_annotations(element, candidate)

        assert not list(out.query.fields)
        assert not candidate.attached_query_index

    def test_explicit_join_qualifies_a_table_when_it_has_no_other_relationship(self, resolve):
        """A join naming an obs column qualifies a table with no other relationship."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_2_rna"}},
            join={"left_on": "cell_id", "right_on": "spot_id"},
        )
        out = resolve(self.sdata, request)
        assert out.query.join == Join(
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="spot_id", table_name="test_2_rna"),
            right_on="spot_id",
        )

    @pytest.mark.parametrize(
        ("table", "keys"),
        [("test_rna", ("cell_id", "sampleid")), ("test_2_rna", ("sampleid", "sampleid"))],
        ids=["filled-from-match", "mirrored-when-explicit"],
    )
    def test_key_fills_from_match_when_found_and_mirrors_otherwise(self, resolve, table, keys):
        """A one-sided key takes the match's derived key, or binds both sides when explicit."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": table}},
            join={"right_on": "sampleid"},
        )
        out = resolve(self.sdata, request)
        assert (out.query.join.left_on, out.query.join.right_on) == keys

    def test_explicit_join_does_not_qualify_a_table_when_right_on_is_not_in_obs(self, resolve):
        """A join naming no obs column of the table leaves the column unbound."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_2_rna"}},
            join={"left_on": "cell_id", "right_on": "nope"},
        )
        assert resolve(self.sdata, request).query.join is None

    def test_equal_explicit_tables_raise_when_none_ranks_higher(self, resolve):
        """Two tables qualified only by the explicit join are ambiguous."""
        del self.sdata["test_rna"]
        del self.sdata["dummy"]
        self.sdata["test_3_rna"] = self.sdata["test_2_rna"].copy()
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column="total_counts",
            join={"left_on": "cell_id", "right_on": "spot_id"},
        )
        with pytest.raises(AnnotationTableLookupError, match="annotate the element equally"):
            resolve(self.sdata, request)

    def test_winning_table_failure_raises_when_a_lower_ranked_table_would_pass(self, resolve):
        """A synthesis failure on the winning table never falls through to the next table."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column="total_counts",
            join={"right_on": "another_column"},
        )
        with pytest.raises(JoinResolutionError, match="`right_on` key 'another_column'"):
            resolve(self.sdata, request)


class TestAnnotatedParserJoin:
    """The resolver completes the join for every match class and converges explicit joins."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Build SpatialData with shapes, points, and three annotating tables."""
        # pylint: disable=attribute-defined-outside-init
        self.sdata = create_sdata(SpatialDataConfig(count=50, points_table=True))

    @pytest.mark.parametrize(
        ("etype", "table", "key", "expected"),
        [
            ("shapes", "test_rna", "cell_id", "cell_id"),
            ("points", "test_points_table", "instance_id", "instance_id"),
            ("shapes", "dummy", "sampleid", "sampleid"),
            ("shapes", "dummy", "regions", "cell_id"),
        ],
        ids=["region", "region-data-index", "instance-data-index", "instance-table-keys"],
    )
    def test_join_binds_found_key_when_matched(self, resolve, etype, table, key, expected):
        """Each key derivation proposes a complete join on the key it found."""
        self.sdata[table].uns["spatialdata_attrs"]["instance_key"] = key
        column = {"total_counts": {"table_name": table}}
        request = ElementRequest(element_type=etype, element_id=f"test_{etype}", column=column)
        out = resolve(self.sdata, request, etype)
        assert out.query.join == Join(
            left=Column(field=expected),
            left_on=expected,
            right=Column(field=expected, table_name=table),
            right_on=expected,
        )
        assert out.query.map.column[0].table_name == table

    def test_join_is_bound_when_a_pinned_column_is_one_the_element_holds(self, resolve):
        """A column pinned to a table is read from it, though the element holds its field."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"sampleid": {"table_name": "test_rna"}},
        )
        out = resolve(self.sdata, request)
        assert out.query.join == Join(
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="test_rna"),
            right_on="cell_id",
        )

    def test_join_is_compound_when_the_shared_names_are_the_two_index_levels(self, resolve):
        """Shared names equal to the frame's two index levels bind as the pair."""
        levels = ["cell_id", "sampleid"]
        self.sdata["multi"] = self.sdata["test_shapes"].reset_index().set_index(levels)
        attrs = self.sdata["test_rna"].uns["spatialdata_attrs"]
        attrs.update(region=["multi"], instance_key="regions")
        self.sdata["test_rna"].obs["regions"] = "multi"
        request = ElementRequest(
            element_type="shapes", element_id="multi", column="total_counts"
        )
        out = resolve(self.sdata, request)
        assert out.query.join == Join(
            left=Column(field="cell_id"),
            left_on=("cell_id", "sampleid"),
            right=Column(field="cell_id", table_name="test_rna"),
            right_on=("cell_id", "sampleid"),
        )

    def test_error_names_the_shared_keys_when_they_are_ambiguous(self, resolve):
        """Two shared names that are not the frame's two index levels cannot be inferred."""
        levels = ["cell_id", "sampleid", "region"]
        self.sdata["multi"] = self.sdata["test_shapes"].reset_index().set_index(levels)
        attrs = self.sdata["test_rna"].uns["spatialdata_attrs"]
        attrs.update(region=["multi"], instance_key="regions")
        self.sdata["test_rna"].obs["regions"] = "multi"
        request = ElementRequest(
            element_type="shapes", element_id="multi", column="total_counts"
        )
        with pytest.raises(JoinResolutionError, match="share the keys cell_id, sampleid"):
            resolve(self.sdata, request)

    @pytest.mark.parametrize(
        ("join", "match"),
        [
            ({"left_on": "nope"}, "`left_on` key 'nope'"),
            ({"right_on": "nope"}, "`right_on` key 'nope'"),
            ({"left": {"field": "cell_id", "table_name": "test_rna"}}, "`left` is pinned"),
        ],
        ids=["left-key-missing", "right-key-missing", "left-on-table"],
    )
    def test_join_raises_when_a_key_contradicts_the_data(self, resolve, join, match):
        """A key absent from its side, or a ``left`` pinned to the table, raises."""
        column = {"total_counts": {"table_name": "test_rna"}}
        request = ElementRequest(
            element_type="shapes", element_id="test_shapes", column=column, join=join
        )
        with pytest.raises(JoinResolutionError, match=match):
            resolve(self.sdata, request)

    @pytest.mark.parametrize(
        "attrs",
        [{"instance_key": "cell_id", "region_key": "regions", "region": ["test_shapes"]}, {}],
        ids=["declared-keys", "no-declared-keys"],
    )
    def test_join_binds_the_right_instance_key_when_it_overrides_the_table(
        self, resolve, attrs
    ):
        """A join's right ``instance_key`` binds in place of whatever the table declares."""
        self.sdata["test_rna"].uns["spatialdata_attrs"] = attrs
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"right": {"field": "sampleid", "instance_key": "sampleid"}},
        )
        out = resolve(self.sdata, request)
        assert (out.query.join.left_on, out.query.join.right_on) == ("sampleid", "sampleid")
        assert out.query.join.right.instance_key == "sampleid"

    def test_join_binds_a_compound_key_when_the_right_instance_key_is_a_pair(self, resolve):
        """A pair ``instance_key`` on the join's right binds as a compound key on both sides."""
        pair = ("cell_id", "sampleid")
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"right": {"field": "cell_id", "instance_key": pair}},
        )
        out = resolve(self.sdata, request)
        assert (out.query.join.left_on, out.query.join.right_on) == (pair, pair)

    def test_right_region_key_ranks_the_table_when_its_values_name_the_element(self, resolve):
        """A join's right ``region_key`` reads the element from that obs column's values.

        The key is set on every bound column, so execution restricts the table by it.
        """
        self.sdata["test_rna"].uns["spatialdata_attrs"]["region"] = ["elsewhere"]
        self.sdata["test_rna"].obs["zone"] = "test_shapes"
        request = ElementRequest(
            element_type="shapes", element_id="test_shapes", column="total_counts"
        )
        with pytest.raises(AnnotationTableLookupError, match="annotate the element equally"):
            resolve(self.sdata, request)
        #
        zoned = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column="total_counts",
            join={"right": {"field": "cell_id", "region_key": "zone"}},
        )
        out = resolve(self.sdata, zoned)
        assert out.query.join.table_name == "test_rna"
        assert out.query.map.column[0].region_key == "zone"

    def test_user_values_win_when_the_join_is_explicit(self, resolve):
        """A user's keys, projection, and policy are kept; ``right`` is pinned to the table."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna"}},
            join={
                "left": {"field": "sampleid"},
                "left_on": "sampleid",
                "right": {"field": "sampleid"},
                "right_on": "sampleid",
                "how": "left",
            },
        )
        out = resolve(self.sdata, request)
        assert out.query.join == Join(
            left=Column(field="sampleid"),
            left_on="sampleid",
            right=Column(field="sampleid", table_name="test_rna"),
            right_on="sampleid",
            how="left",
        )

    def test_policy_only_join_is_completed_when_table_columns_are_requested(self, resolve):
        """A policy-only join keeps its policy and takes the derived binding."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna"}},
            how="left",
        )
        out = resolve(self.sdata, request)
        assert out.query.join == Join(
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="test_rna"),
            right_on="cell_id",
            how="left",
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"how": "left"},
            {"join": {"right": {"field": "total_counts"}, "right_on": "total_counts"}},
        ],
        ids=["policy-only", "join-right-column"],
    )
    def test_join_is_dropped_when_no_column_is_table_side(self, resolve, kwargs):
        """With no table-side column, join columns included, the join is dropped."""
        request = ElementRequest(
            element_type="shapes", element_id="test_shapes", column="phenotype", **kwargs
        )
        out = resolve(self.sdata, request)
        assert out.query.join is None
        assert out.query.map.column[0].table_name is None

    def test_table_name_is_inconsistent_when_the_join_pins_another_table(self, resolve):
        """The join's right column participates in table-name consistency."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"right": {"field": "cell_id", "table_name": "dummy"}},
        )
        with pytest.raises(InvalidTableNameConsistencyError, match="must resolve against one"):
            resolve(self.sdata, request)

    def test_reduction_filter_binds_to_the_table_when_the_element_lacks_its_field(
        self, resolve
    ):
        """A field read only by a reduction's own filter binds like any other column."""
        counted = agg(col("total_counts"), "count", where=where(col("regions"), "x"))
        request = ElementRequest(
            element_type="shapes", element_id="test_shapes", column=counted
        )
        out = resolve(self.sdata, request)
        assert out.query.map.column[0].where.column.table_name == "test_rna"

    def test_raises_when_a_bound_predicate_reads_the_element_and_the_table(self, resolve):
        """Binding places an unpinned ``or`` across the element and its table, refused."""
        spanning = or_(where(col("phenotype"), "CD8"), where(col("total_counts"), 1))
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column="total_counts",
            where=spanning,
        )
        with pytest.raises(InvalidTableNameConsistencyError, match="must resolve against one"):
            resolve(self.sdata, request)
