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
from spatialdata.models import ShapesModel, get_table_keys
from spatialdata.transformations import Identity

from sidus.shared._constants import SpatialDataCONST
from sidus.shared.utils._spatial import (
    BBox,
    BBoxInputType,
    bbox_from_points_model,
)
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import (
    DataElementType,
    PointsElement,
    ShapesElement,
)
from sidus.tools.elements._query_config import QueryConfigSet
from sidus.tools.elements._request_parsers import (
    _validate_table_name_consistency,
)
from sidus.tools.handlers._handler_base import DataHandlerBase, UpdateScope
from sidus.tools.handlers._tables import TablesFilter


class AnnotatedHandler(DataHandlerBase):
    """Handle the shapes when needed, mainly used by plotting methods."""

    def _reset_index(
        self, anno: GeoDataFrame | dd.DataFrame
    ) -> GeoDataFrame | dd.DataFrame:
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
            element_id,
            bbox=bbox,
            scope=scope,
            element_object=element_object,
        )
        return element_object

    def _query_anno_table_groups(
        self,
        anno: GeoDataFrame | dd.DataFrame,
        element: ShapesElement | PointsElement,
    ) -> tuple[GeoDataFrame | dd.DataFrame, QueryConfigSet]:
        """Query the shapes filters on the ganno and return rest."""
        for groups in element.groups.queries:
            #
            if groups.table_name is not None:
                continue
            #
            vals = groups.value
            #
            if vals is not None:
                anno = anno[
                    anno[groups.field].isin(
                        vals if isinstance(vals, list) else [vals]
                    )
                ]
        #
        return anno

    def get_table_annotation(
        self,
        anno: GeoDataFrame | dd.DataFrame,
        element: ShapesElement | PointsElement,
    ) -> GeoDataFrame | dd.DataFrame:
        """Get the table annotation for the given column and table filters."""
        #
        columns = [
            q for q in element.column.queries if q.table_name is not None
        ]
        groups = [q for q in element.groups.queries if q.table_name is not None]
        #
        table_name = _validate_table_name_consistency([*columns, *groups])
        #
        if table_name is None:
            return anno
        #
        tables_filter = TablesFilter.from_inputs(
            self.sdata, tables=table_name, column=columns, groups=groups
        )
        common_mask, awkward_mask = tables_filter.handle_groups_filter()
        #
        table = tables_filter.table
        _, _, instance_key = get_table_keys(table)
        #
        if anno.index.name != instance_key:
            anno = anno.set_index(instance_key)
        #
        anno = anno.loc[anno.index.notna()]
        #
        if tables_filter.column.field in anno.columns:
            anno = anno.drop(columns=tables_filter.column.field)
        #
        if tables_filter.column.field is None:
            common_mask = slice(None) if common_mask is None else common_mask
            common_mask = anno.index.isin(
                table.obs.loc[common_mask, instance_key]
            )
            return anno.loc[common_mask]
        #
        anno_common = table.obs.loc[:, instance_key].isin(anno.index)
        if common_mask is not None:
            common_mask = anno_common & common_mask
        else:
            common_mask = anno_common
        #
        instances = tables_filter.get_data(
            common_mask=common_mask, awkward_mask=awkward_mask
        )
        #
        if isinstance(instances, pd.Series):
            instances = instances.to_numpy()
        #
        anno.loc[
            table.obs.loc[common_mask, instance_key], tables_filter.column.field
        ] = instances
        #
        return anno.dropna(subset=[tables_filter.column.field])

    def get_annotated_table(
        self,
        element_id: str,
        bbox: BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
    ) -> GeoDataFrame | dd.DataFrame:
        """Get the table annotation for the given element ID."""
        anno: GeoDataFrame | dd.DataFrame = self.get_element(element_id)
        element = self.get_element(element_id=element_id, as_object=False)
        #
        anno = anno.reset_index(drop=False)
        anno = self._filter_by_bb(anno, element.element_id, bbox, scope)
        anno = self._query_anno_table_groups(anno, element)
        anno = self.get_table_annotation(anno, element)
        #
        return self._reset_index(anno)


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
        xmin, ymin, xmax, ymax = element.total_bounds
        bbox = BBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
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
            element_id,
            bbox=bbox,
            scope=scope,
            element_object=element_object,
        )
        bbox = box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
        return element_object.loc[element_object.intersects(bbox)]

    def get_shape(self, element_id: str) -> GeoDataFrame:
        """Get the shape for the given element ID."""
        return self.get_annotated_table(element_id)

    def get_shapes(self) -> dict[str, GeoDataFrame]:
        """Get the shapes for the given element filters."""
        out = {}
        elements = self.get_elements(as_objects=False)
        for element in sorted(
            elements, key=lambda item: len(self.sdata[item.element_id].index)
        ):
            ganno = self.get_shape(element.element_id)
            out[element.element_id] = ganno
        return out


class PointsHandler(AnnotatedHandler):
    """Handle the points when needed, mainly used by plotting methods."""

    element_type = DataElementType.POINTS
    X = "x"
    Y = "y"
    Z = "z"
    axes: ClassVar[list[str]] = [Z, Y, X]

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
            element_id,
            self.get_coordinate_system(element_id=element_id),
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
            element_id,
            bbox=bbox,
            scope=scope,
            element_object=element_object,
        )
        mask = None

        for ax in self.axes:
            min_key = f"{ax}min"
            max_key = f"{ax}max"

            if min_key not in bbox or max_key not in bbox:
                continue

            ax_mask = (element_object[ax] >= bbox[min_key]) & (
                element_object[ax] <= bbox[max_key]
            )

            mask = ax_mask if mask is None else mask & ax_mask

        if mask is None:
            return element_object

        return element_object.loc[mask]

    def get_points_table(self, element_id: str) -> dd.DataFrame:
        """Get the points for the given element ID."""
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
    sdata: SpatialData,
    shape: GeoDataFrame,
    label: str,
    *,
    append: bool = False,
    **kwargs,
):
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
        "transformations",
        {
            SpatialDataCONST.SCALE0: Identity(),
            SpatialDataCONST.GLOBAL_CS: Identity(),
        },
    )
    if append and label in sdata.shapes:
        anno = sdata.shapes[label].copy()
        del sdata.shapes[label]
        sdata.shapes[label] = ShapesModel.parse(
            pd.concat([anno, shape]).reset_index(drop=True),
            **kwargs,
        )
    else:
        sdata.shapes[label] = ShapesModel.parse(shape, **kwargs)
