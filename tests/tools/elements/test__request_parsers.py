"""tests for tools.elements._request_parsers."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from spatialdata import SpatialData

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ImagesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._request_parsers import (
    _ElementParser,
    _ElementSelector,
    _validate_table_name_consistency,
)
from sidus.tools.elements._target_config import TargetConfig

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

        assert (
            selector.valid_element_keys(DataElementType.IMAGES) == sdata.images
        )

    def test_valid_element_keys_raises_for_requested_empty_type(self):
        """Requested element types must exist in the data."""
        selector = self._get_test_selector()

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys(DataElementType.IMAGES)

    def test_valid_element_keys_returns_empty_for_unrequested_empty_type(self):
        """Unrequested empty element collections return an empty list."""
        selector = self._get_test_selector(element_type=DataElementType.TABLES)
        assert not selector.valid_element_keys(DataElementType.IMAGES)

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


class TestElementParser:
    """Tests for `_ElementParser` element request parsing behavior."""

    def _get_test_parser(self, *, with_images=False):
        """Helper to create a parser with a fake SpatialData."""
        sdata = _FakeSpatialData()
        if with_images:
            sdata.images = {"sampleA_image": object()}
        return _ElementParser(sdata)

    def test_parse_resolved_element_requests_builds_spatial_element(
        self, image_cyx
    ):
        """Resolved non-table requests include context and merged kwargs."""
        sdata = SpatialData()
        image = image_cyx.copy()
        sdata["sampleA_image"] = image
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        parser = _ElementParser(
            sdata,
            context=context,
            base_config={"channels": "DAPI"},
            samples_config={"sampleA": {"scale": 1}},
        )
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
        parser = _ElementParser(
            sdata, base_config={"column": ["phenotype", "missing"]}
        )
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            element_type="tables",
            sampleid=None,
            column={"phenotype": TargetConfig(key="phenotype")},
        )

    def test_parse_resolved_element_requests_drops_unmatched_tables(self):
        """Tables with no requested target matches are skipped."""
        sdata = SpatialData()
        sdata["cell_table"] = AnnData(np.zeros((3, 1)))
        parser = _ElementParser(sdata, base_config={"column": "missing"})
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out is None

    def test_to_typed_config_raises_for_unsupported_element_type(self):
        """Unsupported element types cannot be converted to typed configs."""
        parser = self._get_test_parser()

        with pytest.raises(ValueError, match=r"Unsupported element type"):
            parser.to_typed_element(
                "unknown", "unknown", ElementRequest(element_type="unknown")
            )


class TestValidateTableNameConsistency:
    """Tests for table-name consistency validation."""

    def test_validate_table_name_consistency_returns_single_table(self):
        """A shared table_name is returned from all target configs."""
        out = _validate_table_name_consistency(
            {
                "phenotype": TargetConfig("phenotype", table_name="cells"),
                "response": TargetConfig("response", table_name="cells"),
            }
        )

        assert out == "cells"

    def test_validate_table_name_consistency_allows_unspecified_tables(self):
        """Missing table_name values do not force a table selection."""
        out = _validate_table_name_consistency(
            {"phenotype": TargetConfig("phenotype")}
        )

        assert out is None

    def test_validate_table_name_consistency_rejects_multiple_tables(self):
        """Target configs must not reference multiple table names."""
        with pytest.raises(ValueError, match=r"multiple table names"):
            _validate_table_name_consistency(
                {
                    "phenotype": TargetConfig("phenotype", table_name="cells"),
                    "response": TargetConfig("response", table_name="other"),
                }
            )
