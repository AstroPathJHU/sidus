"""tests for tools.elements._request_parsers."""

import pytest
from spatialdata import SpatialData

from sidus.logging.exceptions import (
    AnnotationTableLookupError,
    DirectTableDtypeMismatchError,
    InvalidTableNameConsistencyError,
    JoinResolutionError,
    TableAnalysisSelectionError,
)
from sidus.shared._constants import SIDUSCONST
from sidus.testing import (
    AnnDataConfig,
    SpatialDataConfig,
    copy_and_update_anndata,
    create_sdata,
)
from sidus.tools._query._expr import Column, Join
from sidus.tools._query._query import Query, QueryNormalizer
from sidus.tools.elements._elements import (
    ElementRequest,
    ImagesElement,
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
    """Tests for table-name consistency validation."""

    @pytest.mark.parametrize(
        ("configs", "expected"),
        [
            ([("phenotype", "cells"), ("response", "cells")], "cells"),
            ([("phenotype", None)], None),
            ([("phenotype", "cells"), ("response", None)], "cells"),
            ([("phenotype", "other"), ("response", "cells")], ValueError),
        ],
        ids=[
            "when all configs match -> single table name",
            "no table names are specified -> None",
            "table name or None -> specified table name",
            "multiple table names -> ValueError",
        ],
    )
    def test_validate_table_name_consistency_returns_single_table(self, configs, expected):
        """A shared table_name is returned from all target configs.

        The targets are one query rather than several: ``table_name`` is
        addressed per column, so a single plan carries all of them.
        """
        query = Query(column={field: {"table_name": table} for field, table in configs})
        #
        if expected is ValueError:
            with pytest.raises(ValueError, match="multiple table names"):
                _validate_table_name_consistency(query)
        else:
            assert _validate_table_name_consistency(query) == expected


class TestElementSelector:
    """Tests for `_ElementSelector` element lookup behavior."""

    @pytest.mark.parametrize(
        ("global_element_type", "element_type"),
        [
            (DataElementType.IMAGES, DataElementType.IMAGES),
            (None, DataElementType.IMAGES),
        ],
        ids=[
            "element_types match -> populated keys",
            "None global element type -> populated image keys",
        ],
    )
    def test_valid_element_keys_behavior(self, sdata_image, global_element_type, element_type):
        """valid_element_keys returns keys for populated element mappings."""
        selector = _ElementSelector(sdata_image, element_type=global_element_type)
        # pylint: disable=protected-access
        assert selector._valid_element_keys(element_type, strict=False) == [
            "test_hires_image",
            "test_lowres_image",
        ]

    @pytest.mark.parametrize(
        ("element_type", "element_id", "sampleid", "expected"),
        [
            ("images", "hires_image", "test", ["test_hires_image"]),
            ("images", None, "test", ["test_hires_image", "test_lowres_image"]),
            ("images", "lowres_image", None, ["test_lowres_image"]),
            ("images", None, None, ["test_hires_image", "test_lowres_image"]),
            ("tables", None, None, ["test_rna", "dummy"]),
            ("labels", None, "test", []),
            ("points", None, "test", ["test_points"]),
            ("points", "points", None, ["test_points"]),
            (
                None,
                None,
                "test",
                [
                    "test_hires_image",
                    "test_lowres_image",
                    "test_shapes",
                    "test_points",
                    "test_rna",
                ],
            ),
        ],
        ids=[
            "element and sampleid -> selected",
            "sampleid only -> all for sample",
            "element w/o sampleid -> selected",
            "both None -> all for images",
            "both None -> for all samples",
            "labels not in data -> empty",
            "points: sampleid only -> selected",
            "points: suffix label -> selected",
            "sampleid and element_type None -> all for sample",
        ],
    )
    def test_safe_lookup_element_uses_explicit_id(
        self, sdata_image, element_type, element_id, sampleid, expected
    ):
        """Explicit element ids are looked up exclusively with expected one."""
        selector = _ElementSelector(sdata_image, element_type=element_type)
        request = ElementRequest(
            element_type=element_type, element_id=element_id, sampleid=sampleid
        )
        #
        if expected is ValueError:
            with pytest.raises(
                ValueError, match="Could not find any matching elements for 'label'"
            ):
                selector.safe_lookup_element(request)
        else:
            assert selector.safe_lookup_element(request) == expected

    @pytest.mark.parametrize(
        ("global_element_type", "element_type", "sampleid"),
        [("shapes", "shapes", None), ("tables", "images", "test")],
        ids=[
            "strict mode without sample or element id",
            "skips inactive element type",
        ],
    )
    def test_safe_lookup_element_no_return_cases(
        self, sdata, global_element_type, element_type, sampleid
    ):
        """Element types without default labels can return all when not strict."""
        selector = _ElementSelector(sdata, element_type=global_element_type, strict=True)
        assert not selector.safe_lookup_element(
            ElementRequest(element_type=element_type, sampleid=sampleid)
        )

    @pytest.mark.parametrize(
        "strict",
        [False, True],
        ids=["not strict -> empty", "strict -> raises"],
    )
    def test_valid_element_keys_missing_type(self, sdata, strict):
        """A requested type absent from the data is empty unless strict.

        ``sdata`` has no labels. With ``strict=False`` the missing type
        is reported as an empty list; with ``strict=True`` it raises with a
        message naming the missing type.
        """
        selector = _ElementSelector(sdata, element_type="labels", strict=strict)

        if strict:
            with pytest.raises(ValueError, match="Could not find any 'labels' elements"):
                selector.safe_lookup_element(ElementRequest(element_type="labels"))
        else:
            assert selector.safe_lookup_element(ElementRequest(element_type="labels")) == []


class TestElementParser:
    """Tests for `_ElementParser` element request parsing behavior."""

    @staticmethod
    def _element_candidate(
        sample: dict | None = None,
        element: dict | None = None,
        sample_base: dict | None = None,
        base_config: dict | None = None,
        request: dict | None = None,
    ):
        """Build a normalized table candidate for the mock RNA table."""
        sample = ElementRequest(**(sample or {}))
        element = ElementRequest(**(element or {}))
        request = sample if request is None else ElementRequest(**request)
        #
        return ElementCandidate(
            request=request,
            sample=sample,
            element=element,
            sample_base=QueryNormalizer(**(sample_base or {})),
            base_config=QueryNormalizer(**(base_config or {})),
        )

    @staticmethod
    def _parse_element_candidate(
        sdata: SpatialData, element_id: str, candidate: ElementCandidate, **kwargs
    ):
        """Parse a table candidate into a resolved element or None."""
        element = sdata[element_id]
        return _ElementParser(sdata, **kwargs).parse_resolved_requests(
            element_id, candidate, DataElementType.from_data(element), element
        )

    @pytest.mark.parametrize(
        ("base_config", "direct", "expected"),
        [
            (
                {"column": "total_counts"},
                False,
                {"element_id": "test_rna", "query": Query(column="total_counts")},
            ),
            (
                {"where": "total_counts"},
                False,
                {"element_id": "test_rna", "query": Query(where="total_counts")},
            ),
            (
                {"column": "total_counts", "how": "left"},
                False,
                {"element_id": "test_rna", "query": Query(column="total_counts")},
            ),
            ({"column": ["total_counts", "missing"]}, False, {"element_id": "test_rna"}),
            ({"dtype": "rna"}, False, {"element_id": "test_rna", "dtype": "rna"}),
            ({"dtype": "protein"}, False, None),
            (
                {"dtype": "rna"},
                True,
                {"element_id": "test_rna", "dtype": "rna"},
            ),
            ({"dtype": "protein"}, True, DirectTableDtypeMismatchError),
        ],
        ids=[
            "column present in table -> table element with query",
            "groups present in table -> table element with query",
            "join policy beside a column -> table element with query, join dropped",
            "one column missing -> whole query does not attach",
            "dtype present in table -> table element with dtype",
            "dtype is not of table type -> None",
            "direct table with matching dtype -> table element with dtype",
            "direct table with conflicting dtype -> raises",
        ],
    )
    def test_parse_resolved_element_requests(self, sdata, base_config, direct, expected):
        """Resolved table configs resolve to a TablesElement, None, or raise.

        Non-direct tables that miss a requested ``dtype`` are silently
        dropped (``None``). Direct tables raise
        :class:`~.DirectTableDtypeMismatchError` instead, since silently
        discarding a user-supplied table is degenerate.
        """
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables", "direct": direct},
            base_config=base_config,
        )
        #
        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected, match="test_rna"):
                self._parse_element_candidate(sdata, "test_rna", candidate)
            return
        #
        out = self._parse_element_candidate(sdata, "test_rna", candidate)
        #
        if expected is None:
            assert out is None
        else:
            assert out == TablesElement(**expected)
            assert "coordinate_system" not in out.kwargs
            assert "bbox" not in out.kwargs

    def test_direct_table_without_datatype_raises_for_a_dtype_filter(self, sdata):
        """A direct table missing a datatype fails a set ``dtype`` filter."""
        table_attrs = sdata["test_rna"].uns[SIDUSCONST.ATTRS_KEY]
        table_attrs[SIDUSCONST.DATATYPE_KEY] = "invalid"
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables", "direct": True},
            base_config={"dtype": "rna"},
        )
        with pytest.raises(DirectTableDtypeMismatchError, match="test_rna"):
            self._parse_element_candidate(sdata, "test_rna", candidate)

    def test_parse_table_keeps_selected_table_when_column_does_not_apply(self, sdata):
        """A query miss leaves a selector-matched output table selected."""
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables"},
            base_config={"column": "missing"},
        )
        out = self._parse_element_candidate(sdata, "test_rna", candidate)
        assert out == TablesElement(element_id="test_rna")

    @pytest.mark.parametrize(
        "base_config",
        [
            {"column": "total_counts"},
            {"where": {"total_counts": [10, 15]}},
            {"groupby": "regions"},
            {"layer_name": "normalized"},
        ],
        ids=["column", "where", "groupby", "layer-name"],
    )
    def test_table_query_raises_when_table_queries_are_off(self, sdata, base_config):
        """With ``allow_table_queries`` off, a table its query applies to is refused."""
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables"},
            base_config=base_config,
        )
        with pytest.raises(TableAnalysisSelectionError, match="selected with a query"):
            self._parse_element_candidate(
                sdata, "test_rna", candidate, allow_table_queries=False
            )

    def test_join_policy_alone_keeps_the_table_when_table_queries_are_off(self, sdata):
        """A join policy alone is no table query, so the table resolves whole."""
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables"},
            base_config={"how": "left"},
        )
        out = self._parse_element_candidate(
            sdata, "test_rna", candidate, allow_table_queries=False
        )
        assert out == TablesElement(element_id="test_rna")

    def test_parse_resolved_element_requests_builds_spatial_element(self, sdata_image):
        """Resolved non-table requests include merged kwargs."""
        candidate = self._element_candidate(
            sample={"sampleid": "test", "kwargs": {"channels": "FITC"}},
            sample_base={"scale": 1},
            base_config={"channels": "DAPI"},
            request={
                "name": "image",
                "element_id": "hires_image",
                "element_type": "images",
                "sampleid": "test",
            },
        )
        #
        out = self._parse_element_candidate(sdata_image, "test_hires_image", candidate)
        assert out == ImagesElement.from_inputs(
            name="image",
            element_id="test_hires_image",
            element_type="images",
            sampleid="test",
            channels="FITC",
            scale=1,
        )

    def test_merge_configs_resolves_precedence_correctly(self, sdata_image):
        """Sample request configs override sample-base and element configs."""
        sample = {
            "sampleid": "test",
            "kwargs": {"channels": "sample", "use_autofluorescence": True},
        }
        candidate = self._element_candidate(
            sample=sample,
            element={"kwargs": {"channels": "element"}},
            sample_base={"channels": "sample_base", "scale": 1},
            base_config={"channels": "base", "scale": 0},
        )
        #
        out = self._parse_element_candidate(sdata_image, "test_hires_image", candidate)
        #
        assert out == ImagesElement.from_inputs(
            element_id="test_hires_image",
            sampleid="test",
            channels="sample",
            use_autofluorescence=True,
            scale=1,
        )


def _annotated_parser_assertions(
    data, request, expected_column, expected_table, element_type="shapes"
):
    """Run assertions on the parsed annotation output."""
    __tracebackhide__ = True  # pylint: disable=unused-variable
    #
    candidate = ElementCandidate(request=request, sample=request)
    element = _ElementParser(data, element_type=element_type).parse_candidate(candidate)[0]
    out = _AnnotationParser(sdata=data).parse_annotations(element, candidate)

    assert list(out.query.fields) == expected_column
    #
    if not expected_column:
        assert not candidate.attached_query_index
        return
    #
    # ``table_name`` is addressed per column, so a field the element holds
    # keeps ``None`` while a field from the table carries its name.
    columns = out.query.map.column
    for i, expected in enumerate(expected_table):
        assert columns[i].table_name == expected
        assert columns[i].field == expected_column[i]
    #
    query, _ = candidate.get_query_config_with_source()
    assert (ConfigurationSource.SAMPLE_ELEMENT, query.source_token) in (
        candidate.attached_query_index
    )
    assert out.query.source_token == query.source_token


class TestAnnotatedParser:
    """Tests for annotated resolver filter-target assignment behavior."""

    @pytest.mark.parametrize(
        ("queries", "expected_table", "expected_column"),
        [
            (["phenotype", "total_counts"], [None, "test_rna"], ["phenotype", "total_counts"]),
            (["phenotype", "missing"], [None, None], []),
            (
                ["total_counts", "another_column"],
                ["dummy"] * 2,
                ["total_counts", "another_column"],
            ),
            (["phenotype", "region"], [None, None], ["phenotype", "region"]),
        ],
        ids=[
            "two columns; one matching table and one in element -> set table on one and keep both",
            "two columns; one matching element and one not in anything -> no columns",
            "two columns; both in table -> set table on both",
            "both in element --> keep both with no table",
        ],
    )
    def test_multiple_columns_inputs(self, sdata, queries, expected_table, expected_column):
        """Columns in the shape should be used without table indirection."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={query: {} for query in queries},
        )
        _annotated_parser_assertions(sdata, request, expected_column, expected_table)

    @pytest.mark.parametrize(
        ("element_type", "element_id", "own_column"),
        [("shapes", "test_shapes", "phenotype"), ("points", "test_points", "genes")],
        ids=["shapes: own column binds directly", "points: own column binds directly"],
    )
    def test_own_column_binds_directly_across_element_types(
        self, sdata, element_type, element_id, own_column
    ):
        """A column the element already holds binds without an annotating table."""
        request = ElementRequest(
            element_type=element_type, element_id=element_id, column=own_column
        )
        _annotated_parser_assertions(
            sdata, request, [own_column], [None], element_type=element_type
        )

    def test_points_column_binds_to_annotating_table(self):
        """A table that region-annotates points via its instance key binds the column.

        ``test_points_table`` has ``regions=["test_points"]`` and
        ``instance_key="instance_id"``, and ``instance_id`` is itself a column
        on ``test_points`` -- a ``REGION_DATA_INDEX`` match.
        """
        request = ElementRequest(
            element_type="points", element_id="test_points", column="total_counts"
        )
        _annotated_parser_assertions(
            create_sdata(SpatialDataConfig(points_table=True)),
            request,
            ["total_counts"],
            ["test_points_table"],
            element_type="points",
        )

    def test_points_column_without_annotating_table_stays_unbound(self, sdata):
        """A table-only column does not bind to points when no table annotates them.

        Plain ``sdata`` has no table whose region or instance key relates
        to ``test_points``, so ``total_counts`` cannot bind anywhere.
        """
        request = ElementRequest(
            element_type="points", element_id="test_points", column="total_counts"
        )
        _annotated_parser_assertions(sdata, request, [], [], element_type="points")


class TestAnnotatedParserMisaligned:
    """Create a mock SpatialData whose table and shapes do not line up."""

    @pytest.fixture(autouse=True)
    def sdata_misaligned(self) -> SpatialData:
        """Create a mock SpatialData whose table and shapes do not line up."""
        sdata = create_sdata(SpatialDataConfig(count=50))
        #
        test_2_table = copy_and_update_anndata(
            sdata["test_rna"],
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

    @pytest.mark.parametrize(
        ("queries", "table", "sample", "expected_table", "expected_column"),
        [
            (["phenotype"], None, None, [None], ["phenotype"]),
            (["total_counts"], "test_rna", None, ["test_rna"], ["total_counts"]),
            (["total_counts"], None, "test", ["test_rna"], ["total_counts"]),
            (["total_counts"], None, None, ["test_rna"], ["total_counts"]),
            (["total_counts"], "dummy", "test", ["dummy"], ["total_counts"]),
            (["total_counts"], "test_2_rna", "dummy", [None], []),
            (["total_counts"], None, "test_2", [None], []),
            (["sampleid"], "test_2_rna", None, [None], []),
            (["another_column"], None, "test", [None], []),
            ([None], None, None, [], []),
        ],
        ids=[
            "column is in shapes -> sets column key from shape",
            "column in table and table_name is set -> sets column key from table (0)",
            "table_name is missing with sampleid -> match by spatial keys (0)",
            "column only with instance / region matches -> match by spatial keys (0)",
            "column in table and only instance key matches -> match by instance key (3)",
            "different sampleid, table_name is region key match only -> no column key",
            "sampleid from table with region key match only -> no column",
            "column in shapes, pinned to a table that cannot bind them -> no column",
            "column not in table with sampleid -> no column",
            "no column or table_name -> no column",
        ],
    )
    def test_table_name_resolution_conditions(
        self, queries, table, sample, expected_table, expected_column
    ):
        """Columns in the shape should be used without table indirection."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            sampleid=sample,
            column={query: {"table_name": table} for query in queries},
        )
        _annotated_parser_assertions(self.sdata, request, expected_column, expected_table)

    def test_join_binds_on_the_shared_key_when_only_the_index_key_matches(self, resolve):
        """A table sharing only the element's index name is bound on that shared key."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_2_rna"}},
        )
        self.sdata["test_2_rna"].obs["cell_id"] = self.sdata["test_rna"].obs.loc[:, "cell_id"]
        #
        _annotated_parser_assertions(self.sdata, request, ["total_counts"], ["test_2_rna"])
        out = resolve(self.sdata, request)
        assert out.query.join == Join(
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="test_2_rna"),
            right_on="cell_id",
        )

    def test_explicit_join_qualifies_a_table_when_it_has_no_other_relationship(self, resolve):
        """A join naming an obs column qualifies a table that neither annotates nor shares keys."""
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

    def test_explicit_key_is_mirrored_when_only_right_on_is_given(self, resolve):
        """An explicit match has no derived key, so its one given side binds both."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_2_rna"}},
            join={"right_on": "sampleid"},
        )
        out = resolve(self.sdata, request)
        assert (out.query.join.left_on, out.query.join.right_on) == ("sampleid", "sampleid")

    def test_explicit_join_does_not_qualify_a_table_when_right_on_is_not_in_obs(self, resolve):
        """A join naming no obs column of the table leaves the column unbound."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_2_rna"}},
            join={"left_on": "cell_id", "right_on": "nope"},
        )
        assert resolve(self.sdata, request).query.join is None

    def test_several_explicit_tables_raise_the_ambiguity_error_when_none_ranks_higher(
        self, resolve
    ):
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

    def set_instance_key(self, table, instance_key):
        """Re-declare a table's instance key."""
        self.sdata[table].uns["spatialdata_attrs"]["instance_key"] = instance_key

    def add_multi_index_shapes(self, levels):
        """Add shapes indexed by ``levels``, annotated by ``test_rna`` through ``regions``."""
        self.sdata["multi"] = self.sdata["test_shapes"].reset_index().set_index(list(levels))
        self.sdata["test_rna"].uns["spatialdata_attrs"]["region"] = ["multi"]
        self.sdata["test_rna"].obs["regions"] = "multi"
        self.set_instance_key("test_rna", "regions")

    @pytest.mark.parametrize(
        ("element_type", "element_id", "table", "instance_key", "expected_key"),
        [
            ("shapes", "test_shapes", "test_rna", "cell_id", "cell_id"),
            ("points", "test_points", "test_points_table", "instance_id", "instance_id"),
            ("shapes", "test_shapes", "dummy", "cell_id", "cell_id"),
            ("shapes", "test_shapes", "dummy", "sampleid", "sampleid"),
            ("shapes", "test_shapes", "test_rna", "regions", "cell_id"),
            ("shapes", "test_shapes", "dummy", "regions", "cell_id"),
        ],
        ids=[
            "region",
            "region-data-index",
            "instance",
            "instance-data-index",
            "region-table-keys",
            "instance-table-keys",
        ],
    )
    def test_join_is_bound_on_the_found_key_when_the_table_matches(
        self, resolve, element_type, element_id, table, instance_key, expected_key
    ):
        """Each match class proposes a complete join on the key it found."""
        self.set_instance_key(table, instance_key)
        request = ElementRequest(
            element_type=element_type,
            element_id=element_id,
            column={"total_counts": {"table_name": table}},
        )
        out = resolve(self.sdata, request, element_type)
        assert out.query.join == Join(
            left=Column(field=expected_key),
            left_on=expected_key,
            right=Column(field=expected_key, table_name=table),
            right_on=expected_key,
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
        self.add_multi_index_shapes(("cell_id", "sampleid"))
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

    def test_error_names_element_table_frame_and_remedy_when_shared_keys_are_ambiguous(
        self, resolve
    ):
        """Two shared names that are not the frame's two index levels cannot be inferred."""
        self.add_multi_index_shapes(("cell_id", "sampleid", "region"))
        request = ElementRequest(
            element_type="shapes", element_id="multi", column="total_counts"
        )
        message = (
            r"Element 'multi' annotated by table 'test_rna' \(instance key 'regions'\); "
            r"the element's index is \['cell_id', 'sampleid', 'region'\] and its columns are "
            r"\['geometry', 'phenotype', 'immune', 'score'\]\. The table and element share "
            r"the keys cell_id, sampleid.*join=\{'left_on': \.\.\., 'right_on': \.\.\.\}"
        )
        with pytest.raises(JoinResolutionError, match=message):
            resolve(self.sdata, request)

    @pytest.mark.parametrize(
        ("column", "where", "join", "expected_message"),
        [
            (
                {},
                None,
                {"left_on": "nope"},
                "`left_on` key 'nope' is not an index level or column",
            ),
            (
                {},
                None,
                {"right_on": "nope"},
                "`right_on` key 'nope' is not an index level or column",
            ),
            (
                {},
                None,
                {"left": {"field": "cell_id", "table_name": "test_rna"}},
                "`left` is pinned to the table",
            ),
            ({"instance_key": "sampleid"}, None, None, "asserts the instance key 'sampleid'"),
            (
                {},
                {
                    "regions": {
                        "table_name": "test_rna",
                        "instance_key": "sampleid",
                        "value": "a",
                    }
                },
                None,
                "asserts the instance key 'sampleid'",
            ),
            (
                {},
                None,
                {"right": {"field": "cell_id", "instance_key": "sampleid"}},
                "asserts the instance key 'sampleid'",
            ),
        ],
        ids=[
            "left-key-missing",
            "right-key-missing",
            "left-on-table",
            "instance-key-mismatch",
            "instance-key-mismatch-in-filter",
            "instance-key-mismatch-in-join-right",
        ],
    )
    def test_join_raises_when_a_key_or_grain_assertion_contradicts_the_data(
        self, resolve, column, where, join, expected_message
    ):
        """A bad key, a ``left`` on a table, or a contradicted grain assertion raises."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna", **column}},
            where=where,
            join=join,
        )
        with pytest.raises(JoinResolutionError, match=expected_message):
            resolve(self.sdata, request)

    @pytest.mark.parametrize(
        "instance_key",
        ["cell_id", ("regions", "cell_id")],
        ids=["instance-key", "region-and-instance-key-pair"],
    )
    def test_instance_key_assertion_is_kept_when_it_is_the_declared_grain(
        self, resolve, instance_key
    ):
        """A grain assertion equal to the declared key, or key pair, is read and never written."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna", "instance_key": instance_key}},
        )
        out = resolve(self.sdata, request)
        assert out.query.map.column[0].instance_key == instance_key
        assert out.query.join.right.instance_key is None

    def test_user_values_win_when_the_join_is_explicit(self, resolve):
        """A user key, projection, and policy are kept; the right side is pinned to the table."""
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

    def test_missing_side_is_filled_from_the_match_when_one_key_is_given(self, resolve):
        """A key given on one side keeps its value; the other side takes the derived key."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"right_on": "sampleid"},
        )
        out = resolve(self.sdata, request)
        assert (out.query.join.left_on, out.query.join.right_on) == ("cell_id", "sampleid")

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

    def test_join_is_dropped_when_no_column_is_table_side(self, resolve):
        """With no table-side column there is no annotation relation, whatever the policy."""
        request = ElementRequest(
            element_type="shapes", element_id="test_shapes", column="phenotype", how="left"
        )
        assert resolve(self.sdata, request).query.join is None

    def test_join_column_is_not_a_table_side_column_when_the_element_lacks_its_field(
        self, resolve
    ):
        """Join columns stay out of the projection split."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column="phenotype",
            join={"right": {"field": "total_counts"}, "right_on": "total_counts"},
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
        with pytest.raises(InvalidTableNameConsistencyError, match="multiple table names"):
            resolve(self.sdata, request)
