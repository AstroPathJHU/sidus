"""Targeted tests for :mod:`sidus.tools.handlers._handler_base`."""

from dataclasses import dataclass

import pytest

from sidus.tools.elements._elements import (
    DataElementType,
    ImagesElement,
    SpatialContext,
    TablesElement,
    UpdateScope,
)
from sidus.tools.handlers._handler_base import DataHandlerBase
from tests._helpers_tests import _dummy_sdata


class _ImagesHandler(DataHandlerBase):
    """Minimal typed handler used to test base class convenience paths."""

    element_type = DataElementType.IMAGES

    def __init__(self, *args, flag: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.flag = flag


class _TablesHandler(DataHandlerBase):
    """Minimal tables handler for table-specific base behavior tests."""

    element_type = DataElementType.TABLES


@dataclass(frozen=True)
class _BothProperty:
    """Simple property-like object used to exercise BOTH scope behavior."""

    name: str
    update_scope: str
    parser: callable


class TestDataHandlerBase:
    """Focused tests for shared handler utilities in DataHandlerBase."""

    def test_should_copy_sequence_and_expose_collection_helpers(
        self, image_cyx
    ):
        """Constructor should store list copy and expose collection helpers."""
        sdata = _dummy_sdata(image_cyx)
        elements = (
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                element_type=DataElementType.IMAGES,
                sampleid="test",
            ),
            ImagesElement(
                name="lowres",
                element_id="test_lowres_image",
                element_type=DataElementType.IMAGES,
                sampleid="test2",
            ),
        )
        handler = DataHandlerBase(sdata, elements, SpatialContext())

        assert isinstance(handler.elements, list)
        assert len(handler) == 2
        assert [e.element_id for e in handler] == [
            "test_hires_image",
            "test_lowres_image",
        ]
        assert handler.samples == ["test", "test2"]

    def test_should_filter_and_select_elements(self, image_cyx):
        """query/get helpers should filter by element and sample ids."""
        sdata = _dummy_sdata(image_cyx)
        elements = [
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                element_type=DataElementType.IMAGES,
                sampleid="test",
            ),
            ImagesElement(
                name="lowres",
                element_id="test_lowres_image",
                element_type=DataElementType.IMAGES,
                sampleid="test",
            ),
        ]
        handler = DataHandlerBase(sdata, elements, SpatialContext())

        queried = handler.query_elements(element_id="test_hires_image")
        assert [e.element_id for e in queried] == ["test_hires_image"]

        by_sample = handler.element_ids(sampleid="test", by_sample=True)
        assert by_sample == {"test": ["test_hires_image", "test_lowres_image"]}

        got = handler.get_element(
            element_id="test_hires_image", as_object=False
        )
        assert got.element_id == "test_hires_image"

        with pytest.raises(ValueError, match="No elements found"):
            handler.get_element(element_id="missing", as_object=False)

        with pytest.raises(ValueError, match="Multiple elements found"):
            handler.get_element(sampleid="test", as_object=False)

    def test_should_return_objects_and_configs_when_requested(self, image_cyx):
        """Object/config toggles should return expected payload format."""
        sdata = _dummy_sdata(image_cyx)
        elements = [
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                element_type=DataElementType.IMAGES,
                sampleid="test",
            )
        ]
        handler = DataHandlerBase(sdata, elements, SpatialContext())

        obj = handler.get_element(as_object=True)
        assert obj is sdata["test_hires_image"]

        out = handler.get_element(as_object=True, include_configs=True)
        assert out["element"] is sdata["test_hires_image"]
        assert out["element_id"] == "test_hires_image"
        assert out["sampleid"] == "test"

    def test_from_inputs_should_validate_handler_typing_and_cls_kwargs(
        self, image_cyx
    ):
        """from_inputs should require typed handlers and pass cls kwargs."""
        sdata = _dummy_sdata(image_cyx)

        with pytest.raises(TypeError, match="typed handler class"):
            DataHandlerBase.from_inputs(sdata, sampleid="test")

        handler = _ImagesHandler.from_inputs(
            sdata,
            sampleid="test",
            images="hires_image",
            cls_kwargs={"flag": "ok"},
        )
        assert isinstance(handler, _ImagesHandler)
        assert handler.flag == "ok"

        with pytest.raises(ValueError, match="Could not find any matching"):
            _ImagesHandler.from_inputs(
                sdata,
                sampleid="missing",
                images="hires_image",
            )

    def test_should_resolve_and_set_attrs_by_scope(self, image_cyx, mocker):
        """Attribute precedence and scoped updates should be respected."""
        sdata = _dummy_sdata(image_cyx)
        element = ImagesElement(
            name="hires",
            element_id="test_hires_image",
            element_type=DataElementType.IMAGES,
            sampleid="test",
        )
        context = SpatialContext(coordinate_system="global")
        handler = DataHandlerBase(sdata, [element], context)

        handler.set_attrs(element_id="test_hires_image", bbox=(0, 10, 1, 9))
        got_bbox = handler.get_attr("bbox", element_id="test_hires_image")
        assert tuple(got_bbox)[:4] == (0.0, 10.0, 1.0, 9.0)

        # explicit input always wins
        assert (
            handler.get_coordinate_system(
                coordinate_system="pixel", element_id="test_hires_image"
            )
            == "pixel"
        )

        # context fallback for context-scoped property
        assert (
            handler.get_coordinate_system(element_id="test_hires_image")
            == "global"
        )

        # unknown attrs go to element.kwargs
        handler.set_attrs(element_id="test_hires_image", custom_label="abc")
        got_element = handler.get_element(
            element_id="test_hires_image", as_object=False
        )
        assert got_element.kwargs["custom_label"] == "abc"

        # exercise BOTH behavior by patching registry for this test only
        mocker.patch.dict(
            "sidus.tools.handlers._handler_base.ELEMENT_PROPERTY_REGISTRY",
            {
                "dummy_prop": _BothProperty(
                    name="dummy_prop",
                    update_scope=UpdateScope.BOTH,
                    parser=lambda x: f"parsed::{x}",
                )
            },
        )
        handler.set_attrs(element_id="test_hires_image", dummy_prop="v")
        assert handler.context.dummy_prop == "parsed::v"
        got_element = handler.get_element(
            element_id="test_hires_image", as_object=False
        )
        assert getattr(got_element, "dummy_prop", None) is None

    def test_bounds_should_support_bbox_and_tables_guard(self, image_cyx):
        """Spatial bounds APIs should set bbox and guard table-only handlers."""
        sdata = _dummy_sdata(image_cyx)

        images = [
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                element_type=DataElementType.IMAGES,
                sampleid="test",
                bbox=(0, 10, 0, 8),
            ),
            ImagesElement(
                name="lowres",
                element_id="test_lowres_image",
                element_type=DataElementType.IMAGES,
                sampleid="test",
                bbox=(2, 12, -2, 6),
            ),
        ]
        handler = DataHandlerBase(sdata, images, SpatialContext())

        bbox = handler.get_bounds(bbox=(1, 2, 3, 4))
        assert tuple(bbox)[:4] == (1.0, 2.0, 3.0, 4.0)

        assert handler.context.bounds is None
        _ = handler.get_attr("bounds", scope="context")
        assert tuple(handler.context.bounds)[:4] == (0.0, 12.0, -2.0, 8.0)

        table_elements = [
            TablesElement(
                name="table",
                element_id="test_rna",
                element_type=DataElementType.TABLES,
                sampleid="test",
            )
        ]
        table_handler = _TablesHandler(sdata, table_elements, SpatialContext())
        with pytest.raises(NotImplementedError, match="cannot be computed"):
            _ = table_handler.get_attr("bounds", scope="context")
