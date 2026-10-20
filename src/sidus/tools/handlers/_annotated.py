"""Access and utility functions for working with shapes.

Most methods access shapes from geopandas.GeoDataFrame
format from SpatialData instances.
"""

from typing import ClassVar

import dask.dataframe as dd
import pandas as pd
from geopandas import GeoDataFrame
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from sidus.shared._constants import SpatialCONST, SpatialDataCONST, SpatialImageCONST
from sidus.shared._types import BBoxInputType
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._request_parsers import _validate_table_name_consistency
from sidus.tools.elements._types import DataElementType, UpdateScope
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.tools.query._coordinator import QueryCoordinator
from sidus.tools.query.backends._anndata import AnnDataEngine
from sidus.tools.query.backends._spatial_frame import SpatialFrameEngine
from sidus.utils._spatial import BBox, bbox_from_points_model, bbox_from_shapes_model


class AnnotatedHandler(DataHandlerBase):
    """Handle the shapes when needed, mainly used by plotting methods."""

    def _reset_index(self, anno: GeoDataFrame | dd.DataFrame) -> GeoDataFrame | dd.DataFrame:
        """Reset the index if the index name is not in the columns."""
        if anno.index.name and anno.index.name not in anno.columns:
            return anno.reset_index(drop=False)
        return anno

    def _filter_by_bb(
        self,
        element_object: GeoDataFrame | dd.DataFrame,
        element_id: str | None = None,
        bbox: BBox | None = None,
        scope: UpdateScope | str | None = None,
    ) -> GeoDataFrame | dd.DataFrame:
        """Filter the annotation by the bounding box."""
        _ = self.get_transformed_bbox(
            element_id, bbox=bbox, scope=scope, element_object=element_object
        )
        return element_object

    def get_annotated_table(
        self,
        element_id: str,
        bbox: BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
    ) -> GeoDataFrame | dd.DataFrame:
        """Get the element's frame, annotated from its table when the element has one.

        The frame is clipped to ``bbox`` (or the element's bounds) and filtered by the
        element's query. When the query projects table labels, the frame is joined to the
        table on the resolved binding: ``inner`` keeps the rows with an annotation and
        ``left`` keeps every row, with unmatched labels missing. A table annotating
        several samples or regions contributes only the rows of the element's own sample
        and region, unless the query already filters that column. A filter through a
        ragged table field needs an explicit ``any`` or ``all`` reduction; the table
        engine refuses to reduce one implicitly. The result carries every
        frame column followed by the labels, one key column when the binding's names match
        and both when they differ. Labels keep their table dtypes, and a matched row whose
        label is missing is kept. A named index that is not already a column becomes one.

        Args:
            element_id: The element to read.
            bbox: The bounding box to clip to, in the element's coordinate system.
            scope: The scope the bounding box is read from.

        Returns:
            The annotated frame; a lazy dask frame for points.

        Raises:
            QueryCoordinationError: If the table holds several rows per binding value, or
                the plan breaks the join contract.
        """
        frame: GeoDataFrame | dd.DataFrame = self.get_element(element_id)
        element = self.get_element(element_id=element_id, as_object=False)
        #
        frame = self._filter_by_bb(frame, element.element_id, bbox, scope)
        table_name = _validate_table_name_consistency(element.query)
        table_engine = (
            None if table_name is None else AnnDataEngine(self.sdata.tables[table_name])
        )
        #
        out = QueryCoordinator(SpatialFrameEngine(frame), table_engine).execute(
            element.query.map, sampleid=element.sampleid, region=element.element_id
        )
        return self._reset_index(out)


class ShapesHandler(AnnotatedHandler):
    """Handle the shapes when needed, mainly used by plotting methods."""

    element_type = DataElementType.SHAPES

    def _set_default_bounds(self, element_id: str | None = None) -> None:
        #
        if element_id is None:
            self._set_spatial_extent()
            return
        #
        element: GeoDataFrame = self.get_element(element_id=element_id)
        bbox = bbox_from_shapes_model(element)
        transforms = self.get_transformation(element_id, element_object=element)
        #
        bbox = transform_bbox(bbox, transforms)
        self.set_attrs(element_id, bounds=bbox, scope=UpdateScope.ELEMENT)

    def _filter_by_bb(
        self,
        element_object: GeoDataFrame,
        element_id: str | None = None,
        bbox: BBox | None = None,
        scope: UpdateScope | str | None = None,
    ) -> GeoDataFrame:
        """Filter the shapes by the bounding box."""
        bbox = self.get_transformed_bbox(
            element_id, bbox=bbox, scope=scope, element_object=element_object
        )
        bbox = box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
        return element_object.loc[element_object.intersects(bbox)]

    def get_shape(self, element_id: str) -> GeoDataFrame:
        """Get the shape for the given element ID, annotated by its query.

        See :meth:`~.get_annotated_table` for the annotated frame.
        """
        return self.get_annotated_table(element_id)

    def get_shapes(self) -> dict[str, GeoDataFrame]:
        """Get the shapes for the given element filters."""
        out = {}
        elements = self.get_elements(as_objects=False)
        for element in sorted(
            elements, key=lambda item: len(self.sdata[item.element_id].index)
        ):
            out[element.element_id] = self.get_shape(element.element_id)
        return out


class PointsHandler(AnnotatedHandler):
    """Handle the points when needed, mainly used by plotting methods."""

    element_type = DataElementType.POINTS
    axes: ClassVar[list[str]] = [SpatialCONST.Z, SpatialCONST.Y, SpatialCONST.X]

    def _set_default_bounds(self, element_id: str | None = None) -> None:
        #
        if element_id is None:
            self._set_spatial_extent()
            return
        #
        element: dd.DataFrame = self.get_element(element_id=element_id)
        #
        bbox = bbox_from_points_model(element)
        #
        transforms = self.get_transformation(
            element_id, self.get_coordinate_system(element_id=element_id)
        )
        #
        bbox = transform_bbox(bbox, transforms)
        self.set_attrs(element_id, bounds=bbox, scope=UpdateScope.ELEMENT)

    def _filter_by_bb(
        self,
        element_object: dd.DataFrame,
        element_id: str | None = None,
        bbox: BBox | None = None,
        scope: UpdateScope | str | None = None,
    ) -> dd.DataFrame:
        """Filter the shapes by the bounding box."""
        bbox = self.get_transformed_bbox(
            element_id, bbox=bbox, scope=scope, element_object=element_object
        )
        mask = None
        #
        for ax in self.axes:
            lower, upper = getattr(bbox, f"{ax}min"), getattr(bbox, f"{ax}max")
            if lower is None or upper is None or ax not in element_object.columns:
                continue
            #
            ax_mask = (element_object[ax] >= lower) & (element_object[ax] <= upper)
            mask = ax_mask if mask is None else mask & ax_mask
        #
        if mask is None:
            return element_object
        #
        return element_object.loc[mask]

    def get_points_table(self, element_id: str) -> dd.DataFrame:
        """Get the points for the given element ID, annotated by its query.

        See :meth:`~.get_annotated_table` for the annotated frame; the result is a lazy
        dask frame.
        """
        return self.get_annotated_table(element_id)

    def get_points_tables(self) -> dict[str, dd.DataFrame]:
        """Get the points for the given element filters."""
        out = {}
        elements = self.get_elements(as_objects=False)
        for element in sorted(
            elements, key=lambda item: len(self.sdata[item.element_id].index)
        ):
            panno = self.get_points_table(element.element_id)
            out[element.element_id] = panno
        return out


def add_shape(
    sdata: SpatialData, shape: GeoDataFrame, label: str, *, append: bool = False, **kwargs
) -> None:
    """Add shapes with default coordinate systems.

    Runs :meth:`spatialdata.models.ShapesModel.parse` and assigns
    the shape to the :class:`~spatialdata.SpatialData` with the specified
    `label`. By default this will also add the 'global' and 'scale0'
    as
    :class:`~spatialdata.transformations.Identity`
    transformations for the shape.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        shape: The :class:`~geopandas.GeoDataFrame` data to parse (see
            :meth:`spatialdata.models.ShapesModel.parse` for details
            on input).
        label: The label to use for the geometry in the
            :class:`~spatialdata.SpatialData`.
        append: Logical switch to append if an element already exists
            with the provided `label`.
        **kwargs: Keyword arguments passed to
            :meth:`spatialdata.models.ShapesModel.parse`.
    """
    kwargs = dict(kwargs)
    kwargs.setdefault(
        SpatialCONST.TRANSFORMATIONS,
        {SpatialImageCONST.SCALE0: Identity(), SpatialDataCONST.GLOBAL_CS: Identity()},
    )
    if append and label in sdata.shapes:
        anno = sdata.shapes[label].copy()
        del sdata.shapes[label]
        sdata.shapes[label] = ShapesModel.parse(
            pd.concat([anno, shape]).reset_index(drop=True), **kwargs
        )
    else:
        sdata.shapes[label] = ShapesModel.parse(shape, **kwargs)
