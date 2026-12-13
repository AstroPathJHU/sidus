"""Targeted tests for :mod:`sidus.tools.handlers._handler_base`."""

import pytest

from sidus.tools.elements._elements import ImagesElement, SpatialContext, TablesElement
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.tools.handlers._tables import TablesHandler
from sidus.utils._spatial import BBox


class TestDataHandlerBase:
    """Shared element collection, selection, attribute, and bounds behavior."""

    def test_elements_select_by_id_or_sample_when_filtered(self, sdata_image):
        """Elements are held as a list and selected by id or sample, as configs or objects."""
        hires = ImagesElement(name="hires", element_id="test_hires_image", sampleid="test")
        lowres = ImagesElement(name="lowres", element_id="test_lowres_image", sampleid="test2")
        handler = DataHandlerBase(sdata_image, (hires, lowres), SpatialContext())

        assert handler.elements == [hires, lowres]
        assert len(handler) == 2
        assert list(handler) == [hires, lowres]
        assert handler.samples == ["test", "test2"]
        assert handler.query_elements(element_id="test_hires_image") == [hires]
        by_sample = {"test": ["test_hires_image"], "test2": ["test_lowres_image"]}
        assert handler.element_ids(by_sample=True) == by_sample
        assert handler.get_element(sampleid="test2", as_object=False) is lowres
        assert handler.get_element("test_hires_image") is sdata_image["test_hires_image"]
        out = handler.get_element("test_hires_image", include_configs=True)
        assert out["element"] is sdata_image["test_hires_image"]
        assert (out["element_id"], out["sampleid"]) == ("test_hires_image", "test")
        with pytest.raises(ValueError, match="No elements found"):
            handler.get_element(element_id="missing")
        with pytest.raises(ValueError, match="Multiple elements found"):
            handler.get_element()

    def test_from_inputs_builds_typed_handler_when_class_is_typed(self, sdata):
        """``from_inputs`` needs a typed class, builds it, and refuses an empty selection."""
        with pytest.raises(TypeError, match="typed handler class"):
            DataHandlerBase.from_inputs(sdata, sampleid="test")

        handler = TablesHandler.from_inputs(sdata, sampleid="test", dtype="rna")

        assert isinstance(handler, TablesHandler)
        assert handler.dtype == "rna"
        with pytest.raises(ValueError, match="No elements found matching"):
            TablesHandler.from_inputs(sdata, sampleid="missing", strict=False)

    def test_attrs_resolve_by_precedence_when_set_by_scope(self, sdata_image):
        """Explicit inputs win over context defaults; extras and bounds land in their scope."""
        element = ImagesElement(name="hires", element_id="test_hires_image", sampleid="test")
        context = SpatialContext(coordinate_system="global")
        handler = DataHandlerBase(sdata_image, [element], context)
        box = BBox(ymin=0, ymax=10, xmin=1, xmax=9)

        handler.set_attrs(element_id="test_hires_image", bbox=(0, 10, 1, 9))
        handler.set_attrs(element_id="test_hires_image", custom_label="abc")
        handler.set_attrs(element_id="test_hires_image", bounds=(0, 10, 1, 9))

        assert handler.get_attr("bbox", element_id="test_hires_image") == box
        assert handler.get_coordinate_system("test_hires_image", "pixel") == "pixel"
        assert handler.get_coordinate_system(element_id="test_hires_image") == "global"
        assert element.kwargs == {"custom_label": "abc"}
        assert handler.context.bounds == box
        assert element.bounds is None

    def test_bounds_default_to_union_when_context_scoped(self, sdata_image):
        """An explicit bbox is returned; context bounds default to the union; tables raise."""
        hires = ImagesElement(element_id="test_hires_image", bbox=(0, 10, 0, 8))
        lowres = ImagesElement(element_id="test_lowres_image", bbox=(2, 12, -2, 6))
        handler = DataHandlerBase(sdata_image, [hires, lowres], SpatialContext())
        table = TablesElement(element_id="test_rna", sampleid="test")
        table_handler = TablesHandler(sdata_image, [table], SpatialContext())

        assert handler.get_bounds(bbox=(1, 2, 3, 4)) == BBox(ymin=1, ymax=2, xmin=3, xmax=4)
        assert handler.context.bounds is None
        handler.get_attr("bounds", scope="context")
        assert handler.context.bounds == BBox(ymin=0, ymax=12, xmin=-2, xmax=8)
        with pytest.raises(NotImplementedError, match="cannot be computed"):
            table_handler.get_attr("bounds", scope="context")
