"""Tests for base elements in the resolver module."""

import dask.array as da
import numpy as np
import pytest
from anndata import AnnData
from spatialdata import SpatialData
from xarray import DataArray

from sidus import io
from sidus.shared.utils._spatial import BBox
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ElementRequest,
    ImagesElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
    element_request,
    images,
    labels,
    points,
    shapes,
    tables,
)
from sidus.tools.elements._query_config import QueryConfigNormalizer
from tests._helpers_tests import create_astropath_sample


class TestDataElementType:
    """Coverage for supported element type normalization helpers."""

    def test_spatial_returns_non_table_element_types(self):
        """Spatial element types should exclude table elements."""
        assert DataElementType.spatial() == (
            DataElementType.IMAGES,
            DataElementType.LABELS,
            DataElementType.SHAPES,
            DataElementType.POINTS,
        )

    @pytest.mark.parametrize(
        ("element_type", "expected"),
        [
            (None, None),
            ("images", [DataElementType.IMAGES]),
            (DataElementType.TABLES, [DataElementType.TABLES]),
            (
                ["labels", DataElementType.SHAPES],
                [DataElementType.LABELS, DataElementType.SHAPES],
            ),
        ],
    )
    def test_parse_accepts_supported_inputs(self, element_type, expected):
        """Element type filters parse to enum lists or None."""
        assert DataElementType.parse(element_type) == expected

    def test_parse_raises_when_input_is_invalid(self):
        """Unsupported element type filters raise TypeError."""
        with pytest.raises(TypeError, match="Invalid input type for 'element_type'"):
            DataElementType.parse(100)

    @pytest.mark.parametrize(
        ("element_type", "expected"),
        [
            ("images", DataElementType.IMAGES),
            (["images"], DataElementType.IMAGES),
            (["images", "tables"], None),
        ],
    )
    def test_parse_returns_scalar_when_as_list_is_false(self, element_type, expected):
        """Scalar parsing returns one enum or None for multiple inputs."""
        assert DataElementType.parse(element_type, as_list=False) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (AnnData(np.zeros((1, 1))), "tables"),
            (DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x")), "images"),
            (DataArray(da.zeros((2, 2), dtype=int), dims=("y", "x")), "labels"),
            ("cells", None),
            (123, None),
        ],
    )
    def test_is_data_element_type_identifies_supported_values(self, value, expected):
        """is_data_element_type detects direct elements by element type."""
        out = DataElementType.is_data_element_type(value, expected)

        assert out == (expected is not None)

    def test_is_data_element_type_rejects_conflicting_element_type(self):
        """Direct elements must match method-level type constraints."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        assert not DataElementType.is_data_element_type(image, "labels")


class TestElementRequestParser:
    """Coverage for non-direct ElementRequest parsing."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"element_type": None}, ElementRequest()),
            (
                {"element_type": "tables", "name": "cells"},
                ElementRequest(name="cells", element_id="cells", element_type="tables"),
            ),
            (
                {"element_type": "tables", "sampleid": "sampleA", "name": "cells"},
                ElementRequest(name="cells", element_type="tables", sampleid="sampleA"),
            ),
            (
                {"element_type": "tables", "element_id": "cells"},
                ElementRequest(element_id="cells", element_type="tables"),
            ),
            (
                {"element_type": "tables", "element_id": 1},
                ElementRequest(element_id="1", element_type="tables"),
            ),
            (
                {"element_type": "tables", "element_id": 1, "name": 0, "use_keys": False},
                ElementRequest(name="1", element_id="1", element_type="tables"),
            ),
            pytest.param(
                {"element_type": "tables", "element_id": {}, "name": "cells"},
                ElementRequest(name="cells", element_id="cells", element_type="tables"),
                id="name is used as element_id when element_id is missing",
            ),
        ],
    )
    def test_should_parse_basic_selector_shapes(self, kwargs, expected):
        """Basic scalar and missing selector shapes normalize consistently."""
        assert ElementRequest(**kwargs) == expected

    def test_should_parse_mapping_fields(self):
        """Mapping inputs preserve selector fields and normalize kwargs."""
        out = ElementRequest(
            element_id={
                "name": "alias",
                "element_id": "cells",
                "element_type": "tables",
                "sampleid": "sampleA",
                "column": "phenotype",
                "groups": "response",
            },
            name="fallback",
        )
        config = QueryConfigNormalizer.normalize(
            {
                "column": "phenotype",
                "groups": "response",
            }
        )
        assert out == ElementRequest(
            name="alias",
            element_id="cells",
            element_type="tables",
            sampleid="sampleA",
            kwargs=config,
        )

    def test_should_parse_existing_request_with_fallbacks(self):
        """Existing requests preserve set fields and receive missing scope."""
        request = ElementRequest(name="cells", element_id="cell_table")

        assert ElementRequest(
            element_type="tables", element_id=request, sampleid="sampleA"
        ) == ElementRequest(
            name="cells",
            element_id="cell_table",
            element_type="tables",
            sampleid="sampleA",
        )

    def test_should_round_trip_serialized_request(self):
        """Serialized requests reconstruct without derived or nested config drift."""
        request = ElementRequest(
            element_type="shapes",
            element_id="cells",
            sampleid="sampleA",
            column={"phenotype": "CD8"},
            groups="region",
            alpha=0.5,
        )

        serialized = request.model_dump()

        assert "resolution_key" not in serialized
        assert ElementRequest.model_validate(serialized) == request

    def test_should_raise_when_value_is_invalid(self):
        """Invalid values raise TypeError with element type and key context."""
        with pytest.raises(TypeError, match="Invalid input type for 'element'"):
            ElementRequest(element_type="tables", element_id=object(), name="cells")


class TestElementRequestDirectInput:
    """Coverage for direct ElementRequest parsing."""

    @pytest.mark.parametrize(
        ("element_type", "sampleid", "key", "expected"),
        [
            ("images", "sampleA", "0", "sampleA_0_images"),
            ("images", "sampleA", "0_images", "sampleA_0_images"),
            ("images", None, "0_images", "input_0_images"),
        ],
    )
    def test_direct_element_key_formats_keys(self, element_type, sampleid, key, expected):
        """Direct element keys depend on sampleid and registration mode."""
        sdata = SpatialData()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        out = ElementRequest(
            element_type=element_type,
            element_id=image,
            name=key,
            sampleid=sampleid,
            sdata=sdata,
        )
        assert out.element_id == expected

    @pytest.mark.parametrize("name", ["custom", "0"])
    def test_should_register_direct_in_sdata(self, name, mock_image):
        """Direct mapping values can register nested sample configs."""
        sdata = SpatialData()

        out = ElementRequest(
            element_type="images", element_id=mock_image, name=name, sdata=sdata
        )
        expected = ElementRequest(
            name=f"{name}_images",
            element_id=f"input_{name}_images",
            sampleid="input",
            element_type="images",
            direct=True,
        )
        assert out == expected
        #
        assert f"input_{name}_images" in sdata

    def test_should_infer_direct_element_key_type_when_type_is_omitted(self):
        """Direct element keys use the detected type when type is omitted."""
        sdata = SpatialData()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = ElementRequest(
            element_id=image, name="img", sampleid="sampleA", sdata=sdata
        )

        assert out == ElementRequest(
            name="img_images",
            element_id="sampleA_img_images",
            sampleid="sampleA",
            element_type="images",
            direct=True,
            coordinate_system=None,
        )
        assert "sampleA_img_images" in sdata

    def test_should_register_direct_shapes_in_sdata(self, polygon_small):
        """Direct GeoDataFrame inputs infer shapes and retain their registration."""
        sdata = SpatialData()

        out = ElementRequest(
            element_id=polygon_small,
            name="cells",
            sampleid="sampleA",
            sdata=sdata,
        )

        assert out == ElementRequest(
            name="cells_shapes",
            element_id="sampleA_cells_shapes",
            sampleid="sampleA",
            element_type="shapes",
            direct=True,
            coordinate_system=None,
        )
        assert sdata.shapes["sampleA_cells_shapes"] is polygon_small

    def test_should_register_direct_points_in_sdata(self, tmp_path):
        """Direct Dask points infer points and retain their registration."""
        sample_path = create_astropath_sample(
            tmp_path, "1", cells=True, dbload=True, mergeconfig=True
        )
        points_data = io.load_astropath(
            1, sample_path, cells_table=True, cells_boundaries=False
        )["sampleid_1_cells_positions"]
        sdata = SpatialData()

        out = ElementRequest(
            element_id=points_data,
            name="positions",
            sampleid="sampleA",
            sdata=sdata,
        )

        assert out == ElementRequest(
            name="positions_points",
            element_id="sampleA_positions_points",
            sampleid="sampleA",
            element_type="points",
            direct=True,
            coordinate_system=None,
        )
        assert sdata.points["sampleA_positions_points"] is points_data

    def test_should_raise_when_direct_element_key_already_exists(self):
        """Duplicate generated direct element keys raise ValueError."""
        sdata = SpatialData()

        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        _ = ElementRequest(
            element_type="images", element_id=image, sampleid="sampleA", sdata=sdata
        )

        with pytest.raises(ValueError, match="The key already exists in the SpatialData"):
            ElementRequest(
                element_type="images", element_id=image, sampleid="sampleA", sdata=sdata
            )

    def test_should_raise_when_type_is_invalid(self, mock_image):
        """Invalid values raise TypeError with element type and key context."""
        with pytest.raises(TypeError, match="Invalid input type for 'element_type'"):
            ElementRequest(element_type="tables", element_id=mock_image, name="cells")

    def test_should_not_register_direct_element_when_request_is_invalid(self, mock_image):
        """Direct registration occurs only after the whole request validates."""
        sdata = SpatialData()

        with pytest.raises(TypeError, match="`column` must be"):
            ElementRequest(
                element_type="images",
                element_id=mock_image,
                name="invalid",
                sdata=sdata,
                column=1.5,
            )

        assert "input_invalid_images" not in sdata


class TestLayerHelpers:
    """Coverage for helper constructors returning ElementRequest objects."""

    def test_should_build_generic_layer_request_with_kwargs(self):
        """Layer helper should preserve selector fields and kwargs."""
        req = element_request(
            element_type=DataElementType.IMAGES,
            element_id="sampleid_test_hires_image",
            sampleid="pt15",
            name="main",
            alpha=0.5,
        )
        assert req.element_type == DataElementType.IMAGES
        assert req.element_id == "sampleid_test_hires_image"
        assert req.sampleid == "pt15"
        assert req.name == "main"
        assert req.kwargs.base_config["alpha"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("helper", "expected_type"),
        [
            (images, DataElementType.IMAGES),
            (shapes, DataElementType.SHAPES),
            (points, DataElementType.POINTS),
            (labels, DataElementType.LABELS),
            (tables, DataElementType.TABLES),
        ],
    )
    def test_should_build_typed_layer_requests(self, helper, expected_type):
        """Typed helper wrappers should set the expected element type."""
        req: BaseElement = helper(element_id="x")
        assert req.element_type == expected_type


class TestBaseElement:
    """Coverage for resolved element config helper methods."""

    def test_from_inputs_should_dispatch_to_registered_element_class(self):
        """BaseElement.from_inputs creates the registered concrete class."""
        out = BaseElement.from_inputs(
            element_type="images",
            name="image",
            element_id="sample_image",
            channels="DAPI",
        )

        assert out == ImagesElement(
            name="image", element_id="sample_image", channels="DAPI"
        )

    def test_alias_should_prefer_name_and_fallback_to_element_id(self):
        """Alias uses the logical name when available."""
        assert BaseElement(name="logical", element_id="sample_shapes").alias == "logical"
        assert BaseElement(name=None, element_id="sample_shapes").alias == "sample_shapes"

    @pytest.mark.parametrize(
        "element_config",
        [
            BaseElement(element_id="sample_element"),
            ImagesElement(element_id="sample_image"),
            TablesElement(element_id="sample_table"),
        ],
    )
    def test_string_representation_should_not_require_spatial_context(
        self, element_config
    ):
        """Element representations should tolerate missing context attrs."""
        assert element_config.__class__.__name__ in str(element_config)

    def test_spatial_element_should_normalize_bbox_and_bounds(self):
        """Spatial element bbox and bounds inputs become BBox objects."""
        element_config = ShapesElement(
            name="cells",
            element_id="sample_cells",
            bbox=[0, 0, 10, 10],
            bounds=[1, 1, 9, 9],
        )

        assert element_config.bbox == BBox.from_input([0, 0, 10, 10])
        assert element_config.bounds == BBox.from_input([1, 1, 9, 9])


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    def test_create_spatial_context(self):
        """Spatial context is created and bbox is normalized."""
        context = SpatialContext(coordinate_system="test", bbox=[0, 0, 10, 10])
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])

    def test_create_spatial_context_without_coordinate_system(self, mock_sdata_image):
        """Spatial context is created and bbox is normalized."""
        #
        elements = [
            ImagesElement.from_inputs(name="y", element_id="test_hires_image"),
            ShapesElement.from_inputs(name="y", element_id="test_shapes"),
        ]
        context = SpatialContext.from_resolved_elements(
            sdata=mock_sdata_image, elements=elements, coordinate_system=False
        )
        assert context.coordinate_system is None

    def test_bounds_should_prefer_bbox_when_both_are_set(self):
        """Bbox takes precedence over bounds for shared context extents."""
        context = SpatialContext(bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9])

        assert context.bounds == BBox.from_input([0, 0, 10, 10])

    def test_coordinate_system_update_should_clear_cached_extents(self):
        """Changing coordinate systems invalidates bbox and bounds state."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=[0, 0, 10, 10],
            bounds=[1, 1, 9, 9],
        )

        context.coordinate_system = "aligned"

        assert context.coordinate_system == "aligned"
        assert context.bbox is None
        assert context.bounds is None

    def test_from_resolved_elements_skips_coordinate_system_for_tables_only(
        self, mock_sdata
    ):
        """Table-only selections should not resolve spatial coordinates."""
        context_request = SpatialContext(coordinate_system="global", bbox=[0, 0, 10, 10])
        elements = [TablesElement(name="table", element_id="test_rna")]

        context = SpatialContext.from_resolved_elements(
            sdata=mock_sdata, elements=elements, context=context_request
        )

        assert context.coordinate_system is None
        assert context.bbox == BBox.from_input([0, 0, 10, 10])

    def test_from_resolved_elements_preserves_context_bounds(self, mock_sdata):
        """Resolved spatial context keeps bounds when bbox is absent."""
        context_request = SpatialContext(bounds=[1, 1, 9, 9])
        elements = [TablesElement(name="table", element_id="test_rna")]

        context = SpatialContext.from_resolved_elements(
            sdata=mock_sdata, elements=elements, context=context_request
        )

        assert context.bbox is None
        assert context.bounds == BBox.from_input([1, 1, 9, 9])
