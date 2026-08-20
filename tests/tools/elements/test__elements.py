"""Tests for base elements in the resolver module."""

import dask.array as da
import pytest
from spatialdata import SpatialData
from spatialdata.transformations import get_transformation
from xarray import DataArray

from sidus.tools.elements._elements import (
    BaseElement,
    DirectElementRequest,
    ElementRequest,
    ImagesElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
    element_request,
    label,
    point,
    shape,
    table,
)
from sidus.tools.elements._elements import (
    image as image_element,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.query._query import QueryNormalizer
from sidus.utils._spatial import BBox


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
        ],
        ids=[
            "empty request",
            "name-only request",
            "name and sampleid request",
            "element_id-only request",
            "numeric element_id request",
            "numeric name and element_id with use_keys=False",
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
                "where": "response",
            },
            name="fallback",
        )
        config = QueryNormalizer(column="phenotype", where="response")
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
            name="cells", element_id="cell_table", element_type="tables", sampleid="sampleA"
        )

    def test_should_round_trip_serialized_request(self):
        """Serialized requests reconstruct without derived or nested config drift."""
        request = ElementRequest(
            element_type="shapes",
            element_id="cells",
            sampleid="sampleA",
            where={"region": "CD8"},
            scale=0.5,
            kwargs={"column": "phenotype", "coordinate_system": "cells"},
        )
        assert isinstance(request.kwargs, QueryNormalizer)
        assert request.kwargs.query.fields == ("phenotype",)
        assert request.kwargs.base_config == {"coordinate_system": "cells", "scale": 0.5}

        serialized = request.model_dump()

        assert "resolution_key" not in serialized
        assert ElementRequest.model_validate(serialized) == request

    def test_should_raise_when_value_is_invalid(self):
        """Invalid values raise TypeError with element type and key context."""
        with pytest.raises(TypeError, match="Invalid input type for 'element'"):
            ElementRequest(element_type="tables", element_id=object(), name="cells")

    def test_should_raise_for_unsupported_element_property(self):
        """Kwargs outside the element property registry and query keys raise."""
        with pytest.raises(
            ValueError, match="Invalid element properties: foo for element type 'shapes'"
        ):
            ElementRequest(element_type="shapes", element_id="cells", foo=1)


class TestElementRequestDirectInput:
    """Coverage for direct ElementRequest parsing."""

    @pytest.mark.parametrize(
        ("element_type", "sampleid", "key", "expected"),
        [
            ("images", "sampleA", "0", "sampleA_0"),
            ("images", "sampleA", "0_images", "sampleA_0_images"),
            ("images", None, "0_images", "input_0_images"),
            (None, None, "0_images", "input_0_images"),
            ("images", 7, 1, "7_1_images"),
            ("images", None, 1, "input_1_images"),
            ("images", None, None, "input_0_images"),
        ],
    )
    def test_direct_element_key_formats_keys(self, element_type, sampleid, key, expected):
        """Direct element keys depend on sampleid and registration mode."""
        sdata = SpatialData()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        out = DirectElementRequest(
            element_type=element_type,
            element=image,
            name=key,
            sampleid=sampleid,
        )
        out.register(sdata)
        assert out.element_id == expected
        assert expected in sdata

    @pytest.mark.parametrize(
        ("fixture_name", "helper"),
        [
            ("mock_image", image_element),
            ("image_multiscale", image_element),
            ("polygon_small", shape),
            ("mock_points", point),
            ("mock_adata", table),
        ],
    )
    def test_all_elements_can_register_and_dont_raise_on_self_repeat(
        self, request: pytest.FixtureRequest, fixture_name, helper
    ):
        """Direct element keys depend on sampleid and registration mode."""
        sdata = SpatialData()
        element = request.getfixturevalue(fixture_name)
        out = helper(element_id=element, sampleid="test", name="new")
        assert isinstance(out, DirectElementRequest)
        out.register(sdata)
        assert out.element_id == "test_new"
        assert "test_new" in sdata
        # duplicate self should not raise, users may want to rerun something and the
        # workflow updates the users spatialdata so it does not have to be replicated
        # from disk.
        out.register(sdata)

    def test_should_raise_when_direct_element_key_already_exists(self):
        """Duplicate generated direct element keys raise ValueError."""
        sdata = SpatialData()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(TypeError, match="Direct element input "):
            DirectElementRequest(
                element_type="labels",
                element=image,
                name="invalid",
                kwargs={"column": 1.5},
            ).register(sdata)
        #
        assert "input_invalid_images" not in sdata
        #
        DirectElementRequest(
            element_type="images", element=image, sampleid="sampleA"
        ).register(sdata)
        # the same element should not raise, but a new element with the same key should
        DirectElementRequest(
            element_type="images", element=image, sampleid="sampleA"
        ).register(sdata)
        #
        image_2 = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(ValueError, match="The key already exists in the SpatialData"):
            DirectElementRequest(
                element_type="images", element=image_2, sampleid="sampleA"
            ).register(sdata)

    def test_direct_table_key_uses_singular_table_suffix(self, mock_adata):
        """Generated direct table keys use the singular ``table`` suffix."""
        out = DirectElementRequest(element_type="tables", element=mock_adata)
        assert out.element_id == "input_0_table"

    @pytest.mark.parametrize(
        ("own", "fallback", "expected"),
        [
            ("own_cs", "context_cs", "own_cs"),
            (None, "context_cs", "context_cs"),
            (None, None, "global"),
        ],
        ids=["own wins", "fallback fills", "global default"],
    )
    def test_register_stamps_the_effective_coordinate_system(self, own, fallback, expected):
        """The request's own coordinate system wins over the register fallback."""
        sdata = SpatialData()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        out = DirectElementRequest(element_type="images", element=image, coordinate_system=own)
        out.register(sdata, coordinate_system=fallback)
        assert set(get_transformation(sdata[out.element_id], get_all=True)) == {expected}

    def test_with_context_own_fields_win_and_unset_fields_fill(self):
        """`with_context` keeps own fields, fills unset ones, and merges kwargs."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        named = DirectElementRequest(
            element_type="images",
            element=image,
            sampleid="own_sample",
            name="own_name",
            coordinate_system="own_cs",
            kwargs={"scale": 0},
        )
        kept = named.with_context(sampleid="ctx", name=2, coordinate_system="ctx_cs")
        assert kept.resolution_key == named.resolution_key
        assert kept.coordinate_system == "own_cs"
        #
        filled = DirectElementRequest(element_type="images", element=image).with_context(
            sampleid="ctx", name=2, coordinate_system="ctx_cs", scale=1
        )
        assert filled.element_id == "ctx_2_images"
        assert filled.coordinate_system == "ctx_cs"
        assert filled.kwargs == {"scale": 1}

    def test_should_raise_for_unsupported_direct_element_property(self):
        """Unsupported direct-request kwargs raise at construction."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            DirectElementRequest(element_type="images", element=image, kwargs={"foo": 1})


class TestLayerHelpers:
    """Coverage for helper constructors returning ElementRequest objects."""

    def test_should_build_generic_layer_request_with_kwargs(self):
        """Layer helper should preserve selector fields and kwargs."""
        req = element_request(
            element_type=DataElementType.IMAGES,
            element_id="sampleid_test_hires_image",
            sampleid="pt15",
            name="main",
            scale=0.5,
        )
        assert req.element_type == DataElementType.IMAGES
        assert req.element_id == "sampleid_test_hires_image"
        assert req.sampleid == "pt15"
        assert req.name == "main"
        assert req.kwargs.base_config["scale"] == pytest.approx(0.5)

    def test_coordinate_system_is_stored_as_element_config(self):
        """The coordinate_system keyword lands in a non-direct request's config."""
        req = shape("cells", coordinate_system="cells_cs")
        assert req.kwargs.base_config == {"coordinate_system": "cells_cs"}

    @pytest.mark.parametrize(
        ("helper", "expected_type"),
        [
            (image_element, DataElementType.IMAGES),
            (shape, DataElementType.SHAPES),
            (point, DataElementType.POINTS),
            (label, DataElementType.LABELS),
            (table, DataElementType.TABLES),
        ],
    )
    def test_should_build_typed_layer_requests(self, helper, expected_type):
        """Typed helper wrappers should set the expected element type."""
        req: BaseElement = helper(element_id="x")
        assert req.element_type == expected_type

    def test_direct_element_with_a_layer_request(self):
        """Duplicate generated direct element keys raise ValueError."""
        image_data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        request = image_element(element_id=image_data, sampleid="sampleA", name="main")
        assert request.element_type == "images"
        assert request.name == "main"
        assert request.sampleid == "sampleA"
        assert isinstance(request, DirectElementRequest)


class TestBaseElement:
    """Coverage for resolved element config helper methods."""

    def test_from_inputs_should_dispatch_to_registered_element_class(self):
        """BaseElement.from_inputs creates the registered concrete class."""
        out = BaseElement.from_inputs(
            element_type="images", name="image", element_id="sample_image", channels="DAPI"
        )

        assert out == ImagesElement(name="image", element_id="sample_image", channels="DAPI")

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
    def test_string_representation_should_not_require_spatial_context(self, element_config):
        """Element representations should tolerate missing context attrs."""
        assert element_config.__class__.__name__ in str(element_config)

    def test_spatial_element_should_normalize_bbox_and_bounds(self):
        """Spatial element bbox and bounds inputs become BBox objects."""
        element_config = ShapesElement(
            name="cells", element_id="sample_cells", bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9]
        )

        assert element_config.bbox == BBox.from_input([0, 0, 10, 10])
        assert element_config.bounds == BBox.from_input([1, 1, 9, 9])


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    def test_spatial_context_lifecycle(self):
        """BBox is normalized and cleared when coordinate system changes.

        Bounds prefer bbox and also cleared when coordinate system changes.
        """
        context = SpatialContext(
            coordinate_system="test", bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9]
        )
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
        assert context.bounds == BBox.from_input([0, 0, 10, 10])

        context.coordinate_system = "aligned"
        assert context.coordinate_system == "aligned"
        assert context.bbox is None
        assert context.bounds is None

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

    def test_from_resolved_elements_skips_coordinate_system_for_tables_only(self, mock_sdata):
        """Table-only selections should not resolve spatial coordinates."""
        context_request = SpatialContext(
            coordinate_system="global", bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9]
        )
        elements = [TablesElement(name="table", element_id="test_rna")]
        context = SpatialContext.from_resolved_elements(
            sdata=mock_sdata, elements=elements, context=context_request
        )

        assert context.coordinate_system is None
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
        assert context.bounds == BBox.from_input([0, 0, 10, 10])
