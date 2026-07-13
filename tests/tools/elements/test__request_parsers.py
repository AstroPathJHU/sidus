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

    def test_merge_configs_resolves_precedence_correctly(
        self, mock_sdata_image
    ):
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
        """Columns in the shape should be used without table indirection."""
        elements = _parse_request_from_input(mock_sdata, element_type="shapes")
        queries = QueryConfigNormalizer.normalize({"column": "phenotype"})
        out = _AnnotationParser(sdata=mock_sdata).parse_annotations(
            elements[0], [queries]
        )

        assert "phenotype" in out.column.fields
        assert out.column.queries[0].table_name is None

    def test_should_assign_table_targets_when_column_is_only_in_table(
        self, mock_sdata
    ):
        """Table-derived keys should populate table_name on target configs."""
        elements = _parse_request_from_input(
            mock_sdata, element_type="shapes", sampleid="test"
        )
        #
        queries = QueryConfigNormalizer.normalize({"column": "total_counts"})
        out = _AnnotationParser(sdata=mock_sdata).parse_annotations(
            elements[0], [queries]
        )

        assert "total_counts" in out.column.fields
        assert out.column.queries[0].table_name == "test_rna"

    def test_should_match_table_when_obs_contains_element_index_name(
        self, mock_sdata
    ):
        """Tables can annotate a region by storing the element index name."""
        mock_sdata["test_shapes"].index.name = "shape_row"
        adata = mock_sdata["test_rna"]
        adata.obs["shape_row"] = [0, 1, 2]
        adata.obs["missing_key"] = ["a", "b", "c"]
        adata.uns["spatialdata_attrs"]["instance_key"] = "missing_key"
        elements = _parse_request_from_input(
            mock_sdata, element_type="shapes", sampleid="test"
        )
        queries = QueryConfigNormalizer.normalize({"column": "total_counts"})

        out = _AnnotationParser(sdata=mock_sdata).parse_annotations(
            elements[0], [queries]
        )

        assert "total_counts" in out.column.fields
        assert out.column.queries[0].table_name == "test_rna"

    def test_should_ignore_tables_without_annotation_relationship(
        self, mock_sdata
    ):
        """A table with matching fields must also annotate the element."""
        unrelated = AnnData(np.zeros((3, 1)))
        unrelated.obs["unrelated_only"] = pd.Categorical(["A", "B", "C"])
        unrelated.obs["unrelated_id"] = ["a", "b", "c"]
        unrelated.obs["regions"] = pd.Categorical(["other_shapes"] * 3)
        unrelated.uns["spatialdata_attrs"] = {
            "instance_key": "unrelated_id",
            "region_key": "regions",
            "region": ["other_shapes"],
        }
        mock_sdata["test_unrelated"] = unrelated
        elements = _parse_request_from_input(
            mock_sdata, element_type="shapes", sampleid="test"
        )
        queries = QueryConfigNormalizer.normalize({"column": "unrelated_only"})

        out = _AnnotationParser(sdata=mock_sdata).parse_annotations(
            elements[0], [queries]
        )

        assert "unrelated_only" not in out.column.fields
