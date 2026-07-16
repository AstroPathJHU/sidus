"""Targeted tests for :mod:`sidus.tools.handlers._handler_base`."""

import pytest

from sidus.shared.utils._spatial import BBox
from sidus.tools.elements._elements import (
    ImagesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.tools.handlers._tables import TablesHandler


class TestDataHandlerBase:
    """Focused tests for shared handler utilities in DataHandlerBase."""

    def test_should_copy_sequence_and_expose_collection_helpers(
        self, mock_sdata_image
    ):
        """Constructor should store list copy and expose collection helpers."""
        elements = (
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                sampleid="test",
            ),
            ImagesElement(
                name="lowres",
                element_id="test_lowres_image",
                sampleid="test2",
            ),
        )
        handler = DataHandlerBase(mock_sdata_image, elements, SpatialContext())

        assert isinstance(handler.elements, list)
        assert len(handler) == 2
        assert [e.element_id for e in handler] == [
            "test_hires_image",
            "test_lowres_image",
        ]
        assert handler.samples == ["test", "test2"]

    def test_should_filter_and_select_elements(self, mock_sdata_image):
        """query/get helpers should filter by element and sample ids."""
        elements = [
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                sampleid="test",
            ),
            ImagesElement(
                name="lowres",
                element_id="test_lowres_image",
                sampleid="test",
            ),
        ]
        handler = DataHandlerBase(mock_sdata_image, elements, SpatialContext())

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

    def test_should_return_objects_and_configs_when_requested(
        self, mock_sdata_image
    ):
        """Object/config toggles should return expected payload format."""
        elements = [
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                sampleid="test",
            )
        ]
        handler = DataHandlerBase(mock_sdata_image, elements, SpatialContext())

        obj = handler.get_element(as_object=True)
        assert obj is mock_sdata_image["test_hires_image"]

        out = handler.get_element(as_object=True, include_configs=True)
        assert out["element"] is mock_sdata_image["test_hires_image"]
        assert out["element_id"] == "test_hires_image"
        assert out["sampleid"] == "test"

    def test_from_inputs_should_validate_handler_typing_and_cls_kwargs(
        self, mock_sdata
    ):
        """from_inputs should require typed handlers and pass cls kwargs."""
        with pytest.raises(TypeError, match="typed handler class"):
            DataHandlerBase.from_inputs(mock_sdata, sampleid="test")

        handler = TablesHandler.from_inputs(
            mock_sdata, sampleid="test", cls_kwargs={"dtype": "rna"}
        )
        assert isinstance(handler, TablesHandler)
        assert handler.dtype == "rna"

        with pytest.raises(ValueError, match="Could not find any matching "):
            TablesHandler.from_inputs(
                mock_sdata, sampleid="missing", images="hires_image"
            )

    def test_resolve_and_set_attrs_by_scope(self, mock_sdata_image):
        """Attribute precedence and scoped updates should be respected."""
        element = ImagesElement(
            name="hires",
            element_id="test_hires_image",
            sampleid="test",
        )
        context = SpatialContext(coordinate_system="global")
        handler = DataHandlerBase(mock_sdata_image, [element], context)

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
        handler.set_attrs(element_id="test_hires_image", bounds=(0, 10, 1, 9))
        assert handler.context.bounds == BBox.from_input((0, 10, 1, 9))
        got_element = handler.get_element(
            element_id="test_hires_image", as_object=False
        )
        assert getattr(got_element, "bounds", None) is None

    def test_bounds_should_support_bbox_and_tables_guard(
        self, mock_sdata_image
    ):
        """Spatial bounds APIs should set bbox and guard table-only handlers."""
        images = [
            ImagesElement(
                name="hires",
                element_id="test_hires_image",
                sampleid="test",
                bbox=(0, 10, 0, 8),
            ),
            ImagesElement(
                name="lowres",
                element_id="test_lowres_image",
                sampleid="test",
                bbox=(2, 12, -2, 6),
            ),
        ]
        handler = DataHandlerBase(mock_sdata_image, images, SpatialContext())

        bbox = handler.get_bounds(bbox=(1, 2, 3, 4))
        assert tuple(bbox)[:4] == (1.0, 2.0, 3.0, 4.0)

        assert handler.context.bounds is None
        _ = handler.get_attr("bounds", scope="context")
        assert tuple(handler.context.bounds)[:4] == (0.0, 12.0, -2.0, 8.0)

        table_elements = [
            TablesElement(
                name="table",
                element_id="test_rna",
                sampleid="test",
            )
        ]
        table_handler = TablesHandler(
            mock_sdata_image, table_elements, SpatialContext()
        )
        with pytest.raises(NotImplementedError, match="cannot be computed"):
            _ = table_handler.get_attr("bounds", scope="context")
