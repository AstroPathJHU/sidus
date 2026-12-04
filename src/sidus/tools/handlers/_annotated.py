"""Access and utility functions for working with shapes.

Most methods access shapes from geopandas.GeoDataFrame
format from SpatialData instances.
"""

from collections.abc import Callable
from typing import ClassVar

import dask.dataframe as dd
import pandas as pd
from geopandas import GeoDataFrame
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from sidus.shared._constants import (
    SpatialCONST,
    SpatialDataCONST,
    SpatialImageCONST,
    TransformCONST,
)
from sidus.shared._types import BBoxInputType
from sidus.tools._query._coordinator import QueryCoordinator
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._request_parsers import _validate_table_name_consistency
from sidus.tools.elements._types import DataElementType, UpdateScope
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.utils._spatial import BBox, bbox_from_points_model, bbox_from_shapes_model


class AnnotatedHandler(DataHandlerBase):
    """Handle the shapes when needed, mainly used by plotting methods."""

    BBOX_FUNCS: ClassVar[dict[DataElementType, Callable[[GeoDataFrame], BBox]]] = {
        DataElementType.SHAPES: bbox_from_shapes_model,
        DataElementType.POINTS: bbox_from_points_model,
    }

    def _set_default_bounds(self, element_id: str | None = None) -> None:
        #
        if element_id is None:
            self._set_spatial_extent()
            return
        bbox = transform_bbox(
            self.BBOX_FUNCS.get(self.element_type)(self.get_element(element_id=element_id)),
            self.get_transformation(element_id),
        )
        self.set_attrs(element_id, bounds=bbox, scope=UpdateScope.ELEMENT)

    def _filter_by_bb(
        self,
        element_object: GeoDataFrame | dd.DataFrame,
        element_id: str | None = None,
        bbox: BBox | None = None,
        scope: UpdateScope | str | None = None,
    ) -> GeoDataFrame | dd.DataFrame:
        """Filter the annotation by the bounding box."""
        raise NotImplementedError

    def _annotated_frame(
        self,
        element_id: str,
        bbox: BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
    ) -> GeoDataFrame | dd.DataFrame | pd.DataFrame:
        """Clip, filter, and annotate one element's frame by its query.

        See :meth:`~.AnnotatedHandler.query` for the frame's contract.

        Args:
            element_id: The element to read.
            bbox: The bounding box to clip to, in the element's coordinate system. When
                omitted, the box configured at element or context scope is used; with
                none, the frame is read whole.
            scope: The scope the bounding box is read from.

        Returns:
            The annotated frame, a lazy dask frame for points; or the computed grouped
            relation when the query groups.
        """
        frame: GeoDataFrame | dd.DataFrame = self.get_element(element_id)
        element = self.get_element(element_id=element_id, as_object=False)
        #
        bbox = self.get_bbox(element.element_id, bbox, scope or UpdateScope.BOTH)
        if bbox:
            frame = self._filter_by_bb(frame, element.element_id, bbox, scope)
        #
        table_name = _validate_table_name_consistency(element.query)
        table_engine = (
            None if table_name is None else AnnDataEngine(self.sdata.tables[table_name])
        )
        #
        return QueryCoordinator(SpatialFrameEngine(frame), table_engine).execute(
            element.query.map, sampleid=element.sampleid, region=element.element_id
        )

    def query(
        self, element_id: str | None = None
    ) -> (
        GeoDataFrame
        | dd.DataFrame
        | pd.DataFrame
        | dict[str, GeoDataFrame | dd.DataFrame | pd.DataFrame]
    ):
        """Select the elements' frames, annotated from their tables by their queries.

        Each frame is clipped to the bounding box configured at element or context
        scope, or read whole when none is, and filtered by the element's query. When
        the query projects table labels, the frame is joined to the table on the
        resolved binding: ``inner`` keeps the rows with an annotation and ``left`` keeps
        every row, with unmatched labels missing. A table annotating several
        samples or regions contributes only the rows of the element's own sample and
        region, unless the query already filters that column. A filter through a ragged
        table field needs an explicit ``any`` or ``all`` reduction; the table engine
        refuses to reduce one implicitly. The result carries every frame column followed
        by the labels, one key column when the binding's names match and both when they
        differ. Labels keep their table dtypes, and a matched row whose label is missing
        is kept. The frame keeps its source index, which may be the binding key; a
        grouped query returns its grouped relation instead, which carries no geometry,
        coordinates, instance index, transformations, or ``attrs``.

        Args:
            element_id: The element to select. When omitted, every element the handler
                was resolved to is selected.

        Returns:
            The annotated frame for ``element_id``, or a dict of annotated frames keyed by
            element id, smallest frame first, when no element is named. Shapes are
            :class:`~geopandas.GeoDataFrame` frames; points are lazy
            :class:`~dask.dataframe.DataFrame` frames. A grouped query returns its grouped
            relation as a computed :class:`~pandas.DataFrame`, for points too, see the
            Grouped plans section of :mod:`~sidus.tools.query_api`.

        Raises:
            ValueError: If ``element_id`` is not one of the handler's elements.
            QueryCoordinationError: If the table holds several rows per binding value, or
                the query breaks the join contract.
            CompileError: If the frame or its table cannot serve a grouping key or a
                reduced field, such as a floating-point or geometry key, or a spanning,
                multi-column, or ragged read on the table side; the Grouped plans section
                of :mod:`~sidus.tools.query_api` lists each refusal.
        """
        if element_id is None:
            return {
                element.element_id: self._annotated_frame(element.element_id)
                for element in sorted(
                    self.get_elements(as_objects=False),
                    key=lambda item: len(self.sdata[item.element_id].index),
                )
            }
        return self._annotated_frame(element_id)


class ShapesHandler(AnnotatedHandler):
    """Handle the shapes when needed, mainly used by plotting methods."""

    element_type = DataElementType.SHAPES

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


class PointsHandler(AnnotatedHandler):
    """Handle the points when needed, mainly used by plotting methods."""

    element_type = DataElementType.POINTS
    axes: ClassVar[list[str]] = [SpatialCONST.Z, SpatialCONST.Y, SpatialCONST.X]

    def _filter_by_bb(
        self,
        element_object: dd.DataFrame,
        element_id: str | None = None,
        bbox: BBox | None = None,
        scope: UpdateScope | str | None = None,
    ) -> dd.DataFrame:
        """Filter the points by the bounding box."""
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
        return element_object if mask is None else element_object.loc[mask]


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
        TransformCONST.TRANSFORMATIONS,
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
