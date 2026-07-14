"""tests for tools.elements._request_parsers."""

import pytest
from spatialdata import SpatialData

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ImagesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
)
from sidus.tools.elements._request_parsers import (
    _AnnotationParser,
    _ElementParser,
    _ElementSelector,
    _parse_candidate_request,
    _validate_table_name_consistency,
)
from sidus.tools.elements._request_set import (
    ElementCandidate,
)

# pylint: disable=protected-access


class TestValidateTableNameConsistency:
    """Tests for table-name consistency validation."""

    def test_validate_table_name_consistency_returns_single_table(self):
        """A shared table_name is returned from all target configs."""
        out = _validate_table_name_consistency(
            [
                QueryConfig("phenotype", table_name="cells"),
                QueryConfig("response", table_name="cells"),
            ]
        )

        assert out == "cells"

    def test_validate_table_name_consistency_allows_unspecified_tables(self):
        """Missing table_name values do not force a table selection."""
        out = _validate_table_name_consistency([QueryConfig("phenotype")])

        assert out is None

    def test_validate_table_name_consistency_uses_specified_table(self):
        """A specified table_name is returned when other targets omit it."""
        out = _validate_table_name_consistency(
            [
                QueryConfig("phenotype", table_name="cells"),
                QueryConfig("response"),
            ]
        )

        assert out == "cells"

    def test_validate_table_name_consistency_rejects_multiple_tables(self):
        """Target configs must not reference multiple table names."""
        with pytest.raises(ValueError, match=r"multiple table names"):
            _validate_table_name_consistency(
                [
                    QueryConfig("phenotype", table_name="other"),
                    QueryConfig("response", table_name="cells"),
                ]
            )


class TestElementSelector:
    """Tests for `_ElementSelector` element lookup behavior."""

    @pytest.mark.parametrize(
        ("global_element_type", "element_type", "expected"),
        [
            pytest.param(
                DataElementType.IMAGES,
                DataElementType.IMAGES,
                ["test_hires_image", "test_lowres_image"],
                id="element_types match returns populated keys",
            ),
            pytest.param(
                "images",
                "images",
                ["test_hires_image", "test_lowres_image"],
                id="string element type returns populated keys",
            ),
            pytest.param(
                None,
                DataElementType.IMAGES,
                ["test_hires_image", "test_lowres_image"],
                id="None global element type returns populated image keys",
            ),
        ],
    )
    def test_valid_element_keys_behavior(
        self, mock_sdata_image, global_element_type, element_type, expected
    ):
        """valid_element_keys returns keys for populated element mappings."""
        selector = _ElementSelector(
            mock_sdata_image, element_type=global_element_type
        )

        assert selector.valid_element_keys(element_type) == expected

    def test_valid_element_keys_raises_for_requested_empty_type(
        self, mock_sdata
    ):
        """Requested element types must exist in the data."""
        selector = _ElementSelector(
            mock_sdata, element_type=DataElementType.IMAGES
        )

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys(DataElementType.IMAGES)

    @pytest.mark.parametrize(
        ("element_type", "element_id", "sampleid", "expected"),
        [
            pytest.param(
                DataElementType.IMAGES,
                "hires_image",
                "test",
                ["test_hires_image"],
                id="element and sampleid returns selected",
            ),
            pytest.param(
                DataElementType.IMAGES,
                None,
                "test",
                ["test_hires_image", "test_lowres_image"],
                id="sampleid only returns all for sample",
            ),
            pytest.param(
                DataElementType.IMAGES,
                "lowres_image",
                None,
                ["test_lowres_image"],
                id="element w/o sampleid returns selected",
            ),
            pytest.param(
                DataElementType.IMAGES,
                None,
                None,
                ["test_hires_image", "test_lowres_image"],
                id="both None returns all for images",
            ),
            pytest.param(
                DataElementType.TABLES,
                None,
                None,
                ["test_rna", "dummy"],
                id="both None returns for all samples",
            ),
            pytest.param(
                None,
                None,
                "test",
                [
                    "test_hires_image",
                    "test_lowres_image",
                    "test_shapes",
                    "test_rna",
                ],
                id="sampleid and element_type None returns all for sample",
            ),
        ],
    )
    def test_safe_lookup_element_uses_explicit_id(
        self, mock_sdata_image, element_type, element_id, sampleid, expected
    ):
        """Explicit element ids are looked up exclusively with expected one."""
        selector = _ElementSelector(mock_sdata_image, element_type=element_type)

        assert (
            selector.safe_lookup_element(
                ElementRequest(
                    element_type=element_type,
                    element_id=element_id,
                    sampleid=sampleid,
                )
            )
            == expected
        )

    def test_safe_lookup_element_returns_empty_when_strict(self, mock_sdata):
        """Element types without default labels can return no matches."""
        mock_sdata["a_shapes"] = mock_sdata["test_shapes"].copy()
        selector = _ElementSelector(
            mock_sdata, element_type=DataElementType.SHAPES, strict=True
        )

        assert (
            selector.safe_lookup_element(
                ElementRequest(element_type=DataElementType.SHAPES)
            )
            == []
        )

    def test_safe_lookup_element_skips_inactive_element_type(
        self, mock_sdata_image
    ):
        """Configured element-type filters prevent unrelated lookups."""
        selector = _ElementSelector(mock_sdata_image, element_type="tables")

        assert (
            selector.safe_lookup_element(
                ElementRequest(element_type="images", sampleid="test")
            )
            == []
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
            request,
            sample=sample,
            element=element,
            sample_base=QueryConfigNormalizer.normalize(sample_base or {}),
            base_config=QueryConfigNormalizer.normalize(base_config or {}),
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
            pytest.param(
                {"column": ["total_counts", "missing"]},
                TablesElement(element_id="test_rna", column="total_counts"),
                id="resolves correct column from list when present in table",
            ),
            pytest.param(
                {"groups": ["total_counts", "missing"]},
                TablesElement(element_id="test_rna", groups="total_counts"),
                id="resolves correct groups from list when present in table",
            ),
            pytest.param(
                {"column": "missing"},
                None,
                id="returns None when column not in table",
            ),
            pytest.param(
                {"dtype": "protein"},
                None,
                id="returns None when dtype is not of table type",
            ),
            pytest.param(
                {"dtype": "rna"},
                TablesElement(element_id="test_rna", dtype="rna"),
                id="resolves correct dtype when present in table",
            ),
        ],
    )
    def test_parse_resolved_element_requests(
        self, mock_sdata, base_config, expected
    ):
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
            assert out == expected
            # context should not be included in tables resolution
            assert "coordinate_system" not in out.kwargs
            assert "bbox" not in out.kwargs

    def test_parse_resolved_element_requests_builds_spatial_element(
        self, mock_sdata_image
    ):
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
        out = self._parse_element_candidate(
            mock_sdata_image, "test_hires_image", candidate
        )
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

    def test_merge_configs_resolves_precedence_correctly(
        self, mock_sdata_image
    ):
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

    @pytest.mark.parametrize(
        ("input_queries", "sampleid", "expected_table_name", "expected_column"),
        [
            pytest.param(
                "phenotype",
                None,
                None,
                ["phenotype"],
                id="sets column key when column is in table",
            ),
            pytest.param(
                {"total_counts": {"table_name": "test_rna"}},
                "test",
                "test_rna",
                ["total_counts"],
                id="match when column in table and table_name is set",
            ),
            pytest.param(
                {"total_counts": {"table_name": "test_rna"}},
                "test",
                "test_rna",
                ["total_counts"],
                id="match when column in table and sampleid is set",
            ),
            pytest.param(
                "phenotype",
                None,
                None,
                ["phenotype"],
                id="match by spatial keys when column in table only",
            ),
            pytest.param(
                {"total_counts": {"table_name": "test_2_rna"}},
                "test_2",
                "test_2_rna",
                ["total_counts"],
                id="match by instance key in shape when region key is missing",
            ),
            pytest.param(
                {"total_counts": {"table_name": "dummy"}},
                "test",
                "dummy",
                ["total_counts"],
                id="match by index in obs when region key is missing",
            ),
            pytest.param(
                {"total_counts": {"table_name": "test_2_rna"}},
                "dummy",
                None,
                ["cell_id"],
                id="sets column to index when no annotation relationship",
            ),
            pytest.param(
                {"another_column": {"table_name": "test_2_rna"}},
                "test",
                None,
                ["cell_id"],
                id="sets column to index when column not in table",
            ),
        ],
    )
    def test_should_columns_when_keys_exist(
        self,
        mock_sdata_misaligned,
        input_queries,
        sampleid,
        expected_table_name,
        expected_column,
    ):
        """Columns in the shape should be used without table indirection."""
        candidate = ElementCandidate.from_inputs("shapes", sampleid=sampleid)
        elements = _parse_candidate_request(
            mock_sdata_misaligned, candidate, element_type="shapes"
        )
        queries = QueryConfigNormalizer(column=input_queries)
        out = _AnnotationParser(sdata=mock_sdata_misaligned).parse_annotations(
            elements[0], queries
        )

        assert out.column.fields == expected_column
        assert out.column.queries[0].table_name == expected_table_name
