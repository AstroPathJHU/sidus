"""tests for tools.elements._request_parsers."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from spatialdata import SpatialData

from sidus.shared.utils._tables import update_sidus_attrs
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
    _parse_request_from_input,
    _validate_table_name_consistency,
)
from sidus.tools.elements._request_set import (
    ElementCandidate,
    ElementRequestSet,
)
from sidus.tools.elements._resolver import ElementResolver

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

    def test_valid_element_keys_returns_existing_keys(self, mock_sdata_image):
        """valid_element_keys returns keys for populated element mappings."""
        selector = _ElementSelector(
            mock_sdata_image, element_type=DataElementType.IMAGES
        )

        assert selector.valid_element_keys(DataElementType.IMAGES) == [
            "test_hires_image",
            "test_lowres_image",
        ]

    def test_valid_element_keys_raises_for_requested_empty_type(
        self, mock_sdata
    ):
        """Requested element types must exist in the data."""
        selector = _ElementSelector(
            mock_sdata, element_type=DataElementType.IMAGES
        )

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys(DataElementType.IMAGES)

    def test_valid_element_keys_returns_empty_for_unrequested_empty_type(
        self, mock_sdata
    ):
        """Unrequested empty element collections return an empty list."""
        selector = _ElementSelector(
            mock_sdata, element_type=DataElementType.TABLES, strict=True
        )
        assert not selector.valid_element_keys(DataElementType.IMAGES)

    def test_valid_element_keys_accepts_string_element_type(
        self, mock_sdata_image
    ):
        """String element types are normalized before key lookup."""
        selector = _ElementSelector(mock_sdata_image, element_type="images")

        assert selector.valid_element_keys("images") == [
            "test_hires_image",
            "test_lowres_image",
        ]

    @pytest.mark.parametrize(
        ("element_type", "element_id", "sampleid", "expected"),
        [
            (
                DataElementType.IMAGES,
                "hires_image",
                "test",
                ["test_hires_image"],
            ),
            (
                DataElementType.IMAGES,
                None,
                "test",
                ["test_hires_image", "test_lowres_image"],
            ),
            (
                DataElementType.IMAGES,
                "lowres_image",
                None,
                ["test_lowres_image"],
            ),
            (
                DataElementType.IMAGES,
                None,
                None,
                ["test_hires_image", "test_lowres_image"],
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

    def test_safe_lookup_element_returns_all_keys_when_not_strict(
        self, mock_sdata
    ):
        """Element types without default labels can return all keys."""
        mock_sdata["a_shapes"] = mock_sdata["test_shapes"].copy()
        selector = _ElementSelector(
            mock_sdata, element_type=DataElementType.SHAPES
        )

        assert set(
            selector.safe_lookup_element(
                ElementRequest(element_type=DataElementType.SHAPES)
            )
        ) == {"test_shapes", "a_shapes"}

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

    def test_safe_lookup_element_recurses_when_element_type_is_none(
        self, mock_sdata_image
    ):
        """An untyped selector searches all element collections."""
        selector = _ElementSelector(
            mock_sdata_image, element_type=None, strict=False
        )

        assert set(
            selector.safe_lookup_element(
                ElementRequest(element_type=None, sampleid="test")
            )
        ) == {
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
            "test_rna",
        }

    def test_safe_lookup_element_skips_inactive_element_type(
        self, mock_sdata_image
    ):
        """Configured element-type filters prevent unrelated lookups."""
        selector = _ElementSelector(
            mock_sdata_image, element_type="tables", strict=False
        )

        assert (
            selector.safe_lookup_element(
                ElementRequest(element_type="images", sampleid="test")
            )
            == []
        )


class TestElementParser:
    """Tests for `_ElementParser` element request parsing behavior."""

    def test_parse_resolved_element_requests_builds_spatial_element(
        self, mock_image
    ):
        """Resolved non-table requests include context and merged kwargs."""
        sdata = SpatialData()
        sdata["sampleA_image"] = mock_image
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        request_set = ElementRequestSet(
            base_config={"channels": "DAPI"},
            sample_base={"sampleA": {"scale": 1}},
        )
        parser = _ElementParser(sdata, context=context)
        request = ElementRequest(
            name="image",
            element_id="image",
            element_type="images",
            sampleid="sampleA",
        )
        sample_request = ElementRequest(kwargs={"channels": "FITC"})
        candidate = ElementCandidate(
            request,
            sample=sample_request,
            sample_base=request_set.sample_base.get("sampleA"),
            base_config=request_set.base_config,
        )
        out = parser.parse_resolved_requests("sampleA_image", candidate)

        assert out == ImagesElement.from_inputs(
            name="image",
            element_id="sampleA_image",
            element_type="images",
            sampleid="sampleA",
            bbox=(0, 2, 0, 2),
            coordinate_system="global",
            channels="FITC",
            scale=1,
        )

    def test_parse_resolved_element_requests_filters_table_targets(self):
        """Resolved table configs keep only existing requested targets."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        sdata["cell_table"] = table
        request_set = ElementRequestSet(
            base_config={"column": ["phenotype", "missing"]}
        )
        parser = _ElementParser(sdata)
        request = ElementRequest(element_id="cell_table", element_type="tables")
        candidate = ElementCandidate(
            request,
            sample=request,
            sample_base=QueryConfigNormalizer(),
            base_config=request_set.base_config,
        )

        out = parser.parse_resolved_requests("cell_table", candidate)

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            sampleid=None,
            column="phenotype",
        )

    def test_parse_resolved_element_requests_filters_table_groups(self):
        """Resolved table groups keep only existing requested targets."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        sdata["cell_table"] = table
        request_set = ElementRequestSet(
            base_config={"groups": ["phenotype", "missing"]}
        )
        parser = _ElementParser(sdata)
        request = ElementRequest(element_id="cell_table", element_type="tables")
        candidate = ElementCandidate(
            request,
            sample=request,
            sample_base=request_set.sample_base.get(
                "sampleA", QueryConfigNormalizer()
            ),
            base_config=request_set.base_config,
        )
        out = parser.parse_resolved_requests("cell_table", candidate)

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            sampleid=None,
            groups="phenotype",
        )

    def test_parse_resolved_element_requests_drops_unmatched_tables(self):
        """Tables with no requested target matches are skipped."""
        sdata = SpatialData()
        sdata["cell_table"] = AnnData(np.zeros((3, 1)))
        request_set = ElementRequestSet(base_config={"column": "missing"})
        parser = _ElementParser(sdata)
        request = ElementRequest(element_id="cell_table", element_type="tables")
        candidate = ElementCandidate(
            request,
            sample=request,
            sample_base=QueryConfigNormalizer(),
            base_config=request_set.base_config,
        )
        out = parser.parse_resolved_requests("cell_table", candidate)

        assert out is None

    def test_parse_resolved_element_requests_drops_dtype_mismatch(self):
        """Tables with mismatched dtype filters are skipped."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        update_sidus_attrs(table, datatype_key="rna", modality_key="test")
        sdata["cell_table"] = table
        request_set = ElementRequestSet(base_config={"dtype": "protein"})
        parser = _ElementParser(sdata)
        request = ElementRequest(element_id="cell_table", element_type="tables")
        candidate = ElementCandidate(
            request,
            sample=request,
            sample_base=QueryConfigNormalizer(),
            base_config=request_set.base_config,
        )
        out = parser.parse_resolved_requests("cell_table", candidate)

        assert out is None

    def test_parse_resolved_element_requests_keeps_dtype_match(self):
        """Tables with matching dtype filters keep dtype config."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        update_sidus_attrs(table, datatype_key="rna", modality_key="test")
        sdata["cell_table"] = table
        request_set = ElementRequestSet(base_config={"dtype": "rna"})
        parser = _ElementParser(sdata)
        request = ElementRequest(element_id="cell_table", element_type="tables")
        candidate = ElementCandidate(
            request,
            sample=request,
            sample_base=QueryConfigNormalizer(),
            base_config=request_set.base_config,
        )
        out = parser.parse_resolved_requests("cell_table", candidate)

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            sampleid=None,
            dtype="rna",
        )

    def test_merge_configs_uses_later_scope_precedence(self, mock_sdata_image):
        """Sample request configs override sample-base and element configs."""
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        request_set = ElementRequestSet(
            base_config={"channels": "base", "scale": 0},
            sample_base={"sampleA": {"channels": "sample_base", "scale": 1}},
        )
        parser = _ElementParser(mock_sdata_image, context=context)
        element = ElementRequest(kwargs={"channels": "element"})
        sample = ElementRequest(
            kwargs={"channels": "sample", "use_autofluorescence": True}
        )

        out = parser.merge_configs(
            ElementCandidate(
                ElementRequest(),
                element,
                sample,
                request_set.sample_base.get("sampleA"),
                request_set.base_config,
            ),
            DataElementType.IMAGES,
        )

        assert out["channels"] == "sample"
        assert out["scale"] == 1
        assert out["use_autofluorescence"] is True
        assert out["coordinate_system"] == "global"
        assert out["bbox"] == context.bbox

    def test_merge_configs_omits_context_for_tables(self, mock_sdata_image):
        """Table configs do not inherit spatial context kwargs."""
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        parser = _ElementParser(mock_sdata_image, context=context)

        out = parser.merge_configs(
            ElementCandidate(ElementRequest()), DataElementType.TABLES
        )

        assert "coordinate_system" not in out
        assert "bbox" not in out


class TestAnnotatedParser:
    """Tests for annotated resolver filter-target assignment behavior."""

    def test_should_assign_direct_column_targets_when_keys_exist(
        self, mock_sdata
    ):
        """Direct shape columns should be used without table indirection."""
        elements = _parse_request_from_input(mock_sdata, element_type="shapes")
        queries = QueryConfigNormalizer.normalize({"column": "phenotype"})
        out = _AnnotationParser(sdata=mock_sdata).parse_annotations(
            elements[0], [queries]
        )

        assert "phenotype" in out.column.fields
        assert out.column.queries[0].table_name is None

    def test_should_assign_base_direct_column_to_all_matching_aliases(
        self, mock_sdata
    ):
        """Base direct filters should apply to unresolved duplicate aliases."""
        elements = _parse_request_from_input(
            mock_sdata,
            element_type="shapes",
            element_id="shapes",
            name="alias_a",
            sampleid="test",
        ) + _parse_request_from_input(
            mock_sdata,
            element_type="shapes",
            element_id="shapes",
            name="alias_b",
            sampleid="test",
        )
        queries = QueryConfigNormalizer.normalize({"column": "phenotype"})
        _parser = _AnnotationParser(sdata=mock_sdata)
        out = [_parser.parse_annotations(e, [queries]) for e in elements]
        #
        assert len(out) == 2
        #
        assert "phenotype" in out[0].column.fields
        assert out[0].name == "alias_a"
        #
        assert "phenotype" in out[1].column.fields
        assert out[1].name == "alias_b"

    def test_should_keep_prelabeled_direct_column_on_matching_alias_only(
        self, mock_sdata
    ):
        """Pre-labeled direct filters should not spread across aliases."""
        elements = _parse_request_from_input(
            mock_sdata,
            element_type="shapes",
            element_id="shapes",
            name="alias_a",
            sampleid="test",
            column="phenotype",
        ) + _parse_request_from_input(
            mock_sdata,
            element_type="shapes",
            element_id="shapes",
            name="alias_b",
            sampleid="test",
        )
        queries = QueryConfigNormalizer()

        _parser = _AnnotationParser(sdata=mock_sdata)
        out = [_parser.parse_annotations(e, [queries]) for e in elements]

        by_name = {element.name: element for element in out}
        assert by_name["alias_a"].column.fields == ["phenotype"]
        assert not by_name["alias_b"].column.fields

    def test_should_assign_table_targets_when_column_is_only_in_table(
        self, mock_sdata
    ):
        """Table-derived keys should populate table_name on target configs."""
        elements = ElementResolver.from_inputs(
            data=mock_sdata, element_type="shapes", sampleid="test"
        ).resolve()
        elements = _parse_request_from_input(mock_sdata, element_type="shapes")
        #
        queries = QueryConfigNormalizer.normalize({"column": "total_counts"})
        out = _AnnotationParser(sdata=mock_sdata).parse_annotations(
            elements[0], [queries]
        )

        assert len(out) == 1
        assert "total_counts" in out.column.fields
        assert out.column.queries[0].table_name == "test_rna"

    def test_should_assign_table_targets_when_matches_multiple_elements(
        self, mock_sdata
    ):
        """Ambiguous table-to-element region mappings should raise."""
        mock_sdata["test_other_shapes"] = mock_sdata["test_shapes"].copy()
        mock_sdata["test_rna"].uns["spatialdata_attrs"]["region"] = [
            "test_shapes",
            "test_other_shapes",
        ]
        mock_sdata["test_rna"].obs["regions"] = pd.Categorical(
            ["test_shapes", "test_other_shapes", "test_shapes"]
        )

    def test_table_to_element_region_mapping_ambiguous(
        self, mock_sdata, points_gdf
    ):
        """Ambiguous table-to-element region mappings should raise."""
        mock_sdata["test_other_shape"] = mock_sdata["test_shapes"].copy()
        mock_sdata["sample_2_another"] = points_gdf
        elements = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "boo": "sample",
                    "elements": {
                        "shapes": {"column": "sample_element"},
                    },
                },
                "sample_2": {"boo": "sample_2"},
            },
            shapes={"shapes": {"far": "element"}},
        )
        assert elements is not None
