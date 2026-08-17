"""tests for tools.elements._request_parsers."""

import pytest
from spatialdata import SpatialData

from sidus.tools.elements._elements import (
    ElementRequest,
    ImagesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._request_parsers import (
    _AnnotationParser,
    _ElementParser,
    _ElementSelector,
    _parse_candidate_request,
    _validate_table_name_consistency,
)
from sidus.tools.elements._request_set import ElementCandidate
from sidus.tools.elements._types import ConfigurationSource, DataElementType
from sidus.tools.query._query import Query, QueryNormalizer

# pylint: disable=protected-access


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
    def test_valid_element_keys_behavior(
        self, mock_sdata_image, global_element_type, element_type
    ):
        """valid_element_keys returns keys for populated element mappings."""
        selector = _ElementSelector(mock_sdata_image, element_type=global_element_type)
        assert selector._valid_element_keys(element_type) == [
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
            ("labels", None, "test", ValueError),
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
            "sampleid and element_type None -> all for sample",
        ],
    )
    def test_safe_lookup_element_uses_explicit_id(
        self, mock_sdata_image, element_type, element_id, sampleid, expected
    ):
        """Explicit element ids are looked up exclusively with expected one."""
        selector = _ElementSelector(mock_sdata_image, element_type=element_type)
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
        self, mock_sdata, global_element_type, element_type, sampleid
    ):
        """Element types without default labels can return all when not strict."""
        selector = _ElementSelector(mock_sdata, element_type=global_element_type, strict=True)
        assert not selector.safe_lookup_element(
            ElementRequest(element_type=element_type, sampleid=sampleid)
        )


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
        #
        element = ElementRequest(**(element or {}))
        #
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
        sdata: SpatialData, element_id: str, candidate: ElementCandidate
    ):
        """Parse a table candidate into a resolved element or None."""
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        return _ElementParser(sdata, context=context).parse_resolved_requests(
            element_id, candidate
        )

    @pytest.mark.parametrize(
        ("base_config", "expected"),
        [
            (
                {"column": "total_counts"},
                {"element_id": "test_rna", "query": Query(column="total_counts")},
            ),
            (
                {"where": "total_counts"},
                {"element_id": "test_rna", "query": Query(where="total_counts")},
            ),
            ({"column": ["total_counts", "missing"]}, {"element_id": "test_rna"}),
            ({"dtype": "rna"}, {"element_id": "test_rna", "dtype": "rna"}),
            ({"dtype": "protein"}, None),
        ],
        ids=[
            "column present in table -> table element with query",
            "groups present in table -> table element with query",
            "one column missing -> whole query does not attach",
            "dtype present in table -> table element with dtype",
            "dtype is not of table type -> None",
        ],
    )
    def test_parse_resolved_element_requests(self, mock_sdata, base_config, expected):
        """Resolved table configs resolves to expected TablesElement or None."""
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables"},
            base_config=base_config,
        )
        out = self._parse_element_candidate(mock_sdata, "test_rna", candidate)
        #
        if expected is None:
            assert out is None
        else:
            assert out == TablesElement(**expected)
            # context should not be included in tables resolution
            assert "coordinate_system" not in out.kwargs
            assert "bbox" not in out.kwargs

    def test_parse_table_keeps_selected_table_when_column_does_not_apply(self, mock_sdata):
        """A query miss leaves a selector-matched output table selected."""
        candidate = self._element_candidate(
            sample={"element_id": "test_rna", "element_type": "tables"},
            base_config={"column": "missing"},
        )

        out = self._parse_element_candidate(mock_sdata, "test_rna", candidate)

        assert out == TablesElement(element_id="test_rna")

    def test_parse_resolved_element_requests_builds_spatial_element(self, mock_sdata_image):
        """Resolved non-table requests include context and merged kwargs."""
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
        out = self._parse_element_candidate(mock_sdata_image, "test_hires_image", candidate)
        assert out == ImagesElement.from_inputs(
            name="image",
            element_id="test_hires_image",
            element_type="images",
            sampleid="test",
            bbox=(0, 2, 0, 2),
            coordinate_system="global",
            channels="FITC",
            scale=1,
        )

    def test_merge_configs_resolves_precedence_correctly(self, mock_sdata_image):
        """Sample request configs override sample-base and element configs."""
        sample = {
            "sampleid": "sampleA",
            "kwargs": {"channels": "sample", "use_autofluorescence": True},
        }
        candidate = self._element_candidate(
            sample=sample,
            element={"kwargs": {"channels": "element"}},
            sample_base={"channels": "sample_base", "scale": 1},
            base_config={"channels": "base", "scale": 0},
        )
        #
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        parser = _ElementParser(mock_sdata_image, context=context)
        #
        out = parser._merge_configs(DataElementType.IMAGES, candidate)

        assert out["channels"] == "sample"
        assert out["scale"] == 1
        assert out["use_autofluorescence"] is True
        assert out["coordinate_system"] == "global"
        assert out["bbox"] == context.bbox


class TestAnnotatedParser:
    """Tests for annotated resolver filter-target assignment behavior."""

    def _annotated_parser_assertions(self, data, request, expected_column, expected_table):
        """Run assertions on the parsed annotation output."""
        __tracebackhide__ = True  # pylint: disable=unused-variable
        #
        candidate = ElementCandidate(request=request, sample=request)
        element = _parse_candidate_request(data, candidate, element_type="shapes")[0]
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
            "column not in table with sampleid -> no column",
            "no column or table_name -> no column",
        ],
    )
    def test_table_name_resolution_conditions(
        self, mock_sdata_misaligned, queries, table, sample, expected_table, expected_column
    ):
        """Columns in the shape should be used without table indirection."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            sampleid=sample,
            column={query: {"table_name": table} for query in queries},
        )
        self._annotated_parser_assertions(
            mock_sdata_misaligned, request, expected_column, expected_table
        )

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
    def test_multiple_columns_inputs(
        self, mock_sdata, queries, expected_table, expected_column
    ):
        """Columns in the shape should be used without table indirection."""
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={query: {} for query in queries},
        )
        self._annotated_parser_assertions(mock_sdata, request, expected_column, expected_table)

    def test_should_index_key_only_match_when_available(self, mock_sdata_misaligned):
        """Columns in the shape should be used without table indirection."""
        # new table with different instance key and region key, but with index (4)
        request = ElementRequest(
            element_type="shapes",
            element_id="test_shapes",
            column={"total_counts": {"table_name": "test_2_rna"}},
        )
        mock_sdata_misaligned["test_2_rna"].obs["cell_id"] = mock_sdata_misaligned[
            "test_rna"
        ].obs.loc[:, "cell_id"]
        #
        self._annotated_parser_assertions(
            mock_sdata_misaligned, request, ["total_counts"], ["test_2_rna"]
        )
