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
from sidus.tools.elements._query_config import QueryConfig
from sidus.tools.elements._request_parsers import (
    _ElementParser,
    _ElementSelector,
    _validate_table_name_consistency,
)
from sidus.tools.elements._request_set import ElementRequestSet

# pylint: disable=protected-access


class _FakeSpatialData:
    """Small object exposing SpatialData-like element collections."""

    def __init__(self):
        self.images = {}
        self.labels = {}
        self.shapes = {}
        self.points = {}
        self.tables = {}

    def __getitem__(self, key):
        """Return a fake element by key from any element collection."""
        for element_type in ("images", "labels", "shapes", "points", "tables"):
            elements = getattr(self, element_type)
            if key in elements:
                return elements[key]
        raise KeyError(key)


class TestElementSelector:
    """Tests for `_ElementSelector` element lookup behavior."""

    def _get_test_selector(
        self,
        element_type=DataElementType.IMAGES,
        *,
        strict=True,
        with_images=False,
    ):
        """Helper to create a selector with a fake SpatialData."""
        sdata = _FakeSpatialData()
        if with_images:
            sdata.images = {"sampleA_image": object()}
        return _ElementSelector(sdata, element_type=element_type, strict=strict)

    def test_valid_element_keys_returns_existing_keys(self):
        """valid_element_keys returns keys for populated element mappings."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(
            sdata, element_type=DataElementType.IMAGES, strict=True
        )

        assert selector.valid_element_keys(DataElementType.IMAGES) == [
            "sampleA_image"
        ]

    def test_valid_element_keys_raises_for_requested_empty_type(self):
        """Requested element types must exist in the data."""
        sdata = _FakeSpatialData()
        selector = _ElementSelector(sdata, element_type=DataElementType.IMAGES)

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys(DataElementType.IMAGES)

    def test_valid_element_keys_returns_empty_for_unrequested_empty_type(self):
        """Unrequested empty element collections return an empty list."""
        selector = self._get_test_selector(element_type=DataElementType.TABLES)
        assert not selector.valid_element_keys(DataElementType.IMAGES)

    def test_valid_element_keys_accepts_string_element_type(self):
        """String element types are normalized before key lookup."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(sdata, element_type="images")

        assert selector.valid_element_keys("images") == ["sampleA_image"]

    @pytest.mark.parametrize(
        ("element_type", "element_id", "sampleid"),
        [
            (DataElementType.IMAGES, "image", "sampleA"),
            (DataElementType.IMAGES, None, "sampleA"),
            (DataElementType.IMAGES, "image", None),
            (DataElementType.IMAGES, None, None),
        ],
    )
    def test_safe_lookup_element_uses_explicit_id(
        self, element_type, element_id, sampleid
    ):
        """Explicit element ids are looked up exclusively with expected one."""
        selector = self._get_test_selector(
            element_type=DataElementType.IMAGES, with_images=True
        )

        assert selector.safe_lookup_element(
            element_type, element_id, sampleid
        ) == ["sampleA_image"]

    def test_safe_lookup_element_returns_all_keys_when_not_strict(self):
        """Element types without default labels can return all keys."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object(), "b_shape": object()}
        selector = _ElementSelector(
            sdata, element_type=DataElementType.SHAPES, strict=False
        )

        assert selector.safe_lookup_element(
            DataElementType.SHAPES, None, None
        ) == [
            "a_shape",
            "b_shape",
        ]

    def test_safe_lookup_element_returns_empty_when_strict(self):
        """Element types without default labels can return no matches."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object()}
        selector = _ElementSelector(
            sdata, element_type=DataElementType.SHAPES, strict=True
        )

        assert (
            selector.safe_lookup_element(DataElementType.SHAPES, None, None)
            == []
        )

    def test_safe_lookup_element_recurses_when_element_type_is_none(self):
        """An untyped selector searches all element collections."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        sdata.labels = {"sampleA_labels": object()}
        sdata.shapes = {"sampleA_shapes": object()}
        selector = _ElementSelector(sdata, element_type=None, strict=False)

        assert selector.safe_lookup_element(None, None, "sampleA") == [
            "sampleA_image",
            "sampleA_labels",
            "sampleA_shapes",
        ]

    def test_safe_lookup_element_skips_inactive_element_type(self):
        """Configured element-type filters prevent unrelated lookups."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(sdata, element_type="tables", strict=False)

        assert selector.safe_lookup_element("images", None, None) == []


class TestElementParser:
    """Tests for `_ElementParser` element request parsing behavior."""

    def test_parse_resolved_element_requests_builds_spatial_element(
        self, image_cyx
    ):
        """Resolved non-table requests include context and merged kwargs."""
        sdata = SpatialData()
        image = image_cyx.copy()
        sdata["sampleA_image"] = image
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        request_set = ElementRequestSet(
            base_config={"channels": "DAPI"},
            sample_base={"sampleA": {"scale": 1}},
        )
        parser = _ElementParser(sdata, context=context, request_set=request_set)
        request = ElementRequest(
            name="image",
            element_id="image",
            element_type="images",
            sampleid="sampleA",
        )
        sample_request = ElementRequest(kwargs={"channels": "FITC"})

        out = parser.parse_resolved_requests(
            "sampleA_image", "sampleA", request, None, sample_request
        )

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
        parser = _ElementParser(sdata, request_set=request_set)
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            sampleid=None,
            column={"phenotype": QueryConfig(field="phenotype")},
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
        parser = _ElementParser(sdata, request_set=request_set)
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            sampleid=None,
            groups={"phenotype": QueryConfig(field="phenotype")},
        )

    def test_parse_resolved_element_requests_drops_unmatched_tables(self):
        """Tables with no requested target matches are skipped."""
        sdata = SpatialData()
        sdata["cell_table"] = AnnData(np.zeros((3, 1)))
        request_set = ElementRequestSet(base_config={"column": "missing"})
        parser = _ElementParser(sdata, request_set=request_set)
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out is None

    def test_parse_resolved_element_requests_drops_dtype_mismatch(self):
        """Tables with mismatched dtype filters are skipped."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        update_sidus_attrs(table, datatype_key="rna", modality_key="test")
        sdata["cell_table"] = table
        request_set = ElementRequestSet(base_config={"dtype": "protein"})
        parser = _ElementParser(sdata, request_set=request_set)
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out is None

    def test_parse_resolved_element_requests_keeps_dtype_match(self):
        """Tables with matching dtype filters keep dtype config."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        update_sidus_attrs(table, datatype_key="rna", modality_key="test")
        sdata["cell_table"] = table
        request_set = ElementRequestSet(base_config={"dtype": "rna"})
        parser = _ElementParser(sdata, request_set=request_set)
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            sampleid=None,
            dtype="rna",
        )

    def test_merge_configs_uses_later_scope_precedence(self):
        """Sample request configs override sample-base and element configs."""
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        request_set = ElementRequestSet(
            base_config={"channels": "base", "scale": 0},
            sample_base={"sampleA": {"channels": "sample_base", "scale": 1}},
        )
        parser = _ElementParser(
            _FakeSpatialData(), context=context, request_set=request_set
        )
        element = ElementRequest(kwargs={"channels": "element"})
        sample = ElementRequest(
            kwargs={"channels": "sample", "use_autofluorescence": True}
        )

        out = parser.merge_configs(
            "sampleA", DataElementType.IMAGES, element, sample
        )

        assert out.base_config["channels"] == "sample"
        assert out.base_config["scale"] == 1
        assert out.base_config["use_autofluorescence"] is True
        assert out.base_config["coordinate_system"] == "global"
        assert out.base_config["bbox"] == context.bbox

    def test_merge_configs_omits_context_for_tables(self):
        """Table configs do not inherit spatial context kwargs."""
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        parser = _ElementParser(
            _FakeSpatialData(), context=context, request_set=ElementRequestSet()
        )

        out = parser.merge_configs(
            "sampleA", DataElementType.TABLES, None, None
        )

        assert "coordinate_system" not in out.base_config
        assert "bbox" not in out.base_config


class TestValidateTableNameConsistency:
    """Tests for table-name consistency validation."""

    def test_validate_table_name_consistency_returns_single_table(self):
        """A shared table_name is returned from all target configs."""
        out = _validate_table_name_consistency(
            {
                "phenotype": QueryConfig("phenotype", table_name="cells"),
                "response": QueryConfig("response", table_name="cells"),
            }
        )

        assert out == "cells"

    def test_validate_table_name_consistency_allows_unspecified_tables(self):
        """Missing table_name values do not force a table selection."""
        out = _validate_table_name_consistency(
            {"phenotype": QueryConfig("phenotype")}
        )

        assert out is None

    def test_validate_table_name_consistency_uses_specified_table(self):
        """A specified table_name is returned when other targets omit it."""
        out = _validate_table_name_consistency(
            {
                "phenotype": QueryConfig("phenotype", table_name="cells"),
                "response": QueryConfig("response"),
            }
        )

        assert out == "cells"

    def test_validate_table_name_consistency_rejects_multiple_tables(self):
        """Target configs must not reference multiple table names."""
        with pytest.raises(ValueError, match=r"multiple table names") as err:
            _validate_table_name_consistency(
                {
                    "phenotype": QueryConfig("phenotype", table_name="other"),
                    "response": QueryConfig("response", table_name="cells"),
                }
            )

        assert "['cells', 'other']" in str(err.value)
        assert "['phenotype', 'response']" in str(err.value)
