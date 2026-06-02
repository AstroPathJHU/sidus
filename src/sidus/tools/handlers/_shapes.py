"""Access and utility functions for working with shapes.

Most methods access shapes from geopandas.GeoDataFrame
format from SpatialData instances.
"""

import pandas as pd
from geopandas import GeoDataFrame
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata.models import ShapesModel, get_table_keys
from spatialdata.transformations import Identity

from sidus.shared._constants import SpatialDataCONST
from sidus.shared.utils._spatial import BBox
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import (
    DataElementType,
    ShapesElement,
    UpdateScope,
)
from sidus.tools.elements._request_parsers import (
    _validate_table_name_consistency,
)
from sidus.tools.elements._target_config import TargetConfig
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.tools.handlers._tables import TablesFilter


class ShapesHandler(DataHandlerBase):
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
        transforms = self.get_transformation(
            element_id,
            self.get_coordinate_system(element_id=element_id),
        )
        #
        bbox = transform_bbox(bbox, transforms)
        self.set_attrs(element_id, bounds=bbox, scope=UpdateScope.ELEMENT)

    def _reset_index(self, ganno: GeoDataFrame) -> GeoDataFrame:
        """Reset the index if the index name is not in the columns."""
        if ganno.index.name and ganno.index.name not in ganno.columns:
            return ganno.reset_index(drop=False)
        return ganno

    def _filter_by_bb(
        self, element_id: str, ganno: GeoDataFrame
    ) -> GeoDataFrame:
        """Filter the shapes by the bounding box."""
        bbox = self.get_bounds(element_id)
        #
        transforms = self.get_transformation(
            element_id, self.get_coordinate_system()
        )
        bbox = transform_bbox(bbox, transforms, inverse=True)
        #
        bbox = box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
        return ganno.loc[ganno.intersects(bbox)]

    def _query_shapes_filters(
        self, ganno: GeoDataFrame, groups: dict[str, TargetConfig]
    ) -> tuple[GeoDataFrame, dict[str, TargetConfig]]:
        """Query the shapes filters on the ganno and return rest."""
        table_filters = {}
        #
        for group, group_kwargs in groups.items():
            #
            if group_kwargs.table_name is not None:
                table_filters[group] = group_kwargs
                continue
            #
            vals = group_kwargs.vals
            #
            if vals is not None:
                ganno = ganno[
                    ganno[group].isin(
                        vals if isinstance(vals, list) else [vals]
                    )
                ]
        #
        return ganno, table_filters

    def get_table_annotation(
        self,
        ganno: GeoDataFrame,
        table_name: str,
        column: dict[str, TargetConfig],
        table_filters: dict[str, TargetConfig],
    ) -> GeoDataFrame:
        """Get the table annotation for the given column and table filters."""
        table_filter = TablesFilter.from_inputs(self.sdata, tables=table_name)
        column, column_values = next(iter(column.items()))
        common_mask, obsm_mask = table_filter.handle_groups_filter(
            table_filters, column=column
        )
        #
        table = table_filter.table()
        _, _, instance_key = get_table_keys(table)
        #
        if ganno.index.name != instance_key:
            ganno = ganno.set_index(instance_key)
        #
        ganno = ganno.loc[ganno.index.notna()]
        #
        if column in ganno.columns:
            ganno = ganno.drop(columns=column)
        #
        if column_values.table_name is None:
            common_mask = ganno.index.isin(
                table.obs.loc[common_mask, instance_key]
            )
            return ganno.loc[common_mask]
        #
        ganno_common = table.obs.loc[:, instance_key].isin(ganno.index)
        if common_mask is not None:
            common_mask = ganno_common & common_mask
        else:
            common_mask = ganno_common
        #
        column_vals = {
            k: v
            for k, v in column_values.to_dict().items()
            if v is not None and k != "table_name"
        }
        #
        instances = table_filter.get_data(
            column=column,
            common_mask=common_mask,
            obsm_mask=obsm_mask,
            **column_vals,
        )
        #
        if isinstance(instances, pd.Series):
            instances = instances.to_numpy()
        #
        ganno.loc[table.obs.loc[common_mask, instance_key], column] = instances
        #
        return ganno.dropna(subset=[column])

    def get_shape(self, element_id: str) -> GeoDataFrame:
        """Get the shape for the given element ID."""
        ganno: GeoDataFrame = self.get_element(element_id)
        element: ShapesElement = self.get_element(
            element_id=element_id, as_object=False
        )
        #
        if not element.column:
            index_names = ganno.index.names
            index_name = "index" if index_names[0] is None else index_names[0]
            self.set_attrs(
                element.element_id,
                column={index_name: TargetConfig(index_name)},
            )
        #
        table_name = _validate_table_name_consistency(
            {**element.column, **element.groups}
        )
        #
        ganno = ganno.reset_index(drop=False)
        #
        ganno = self._filter_by_bb(element.element_id, ganno)
        #
        ganno, table_filters = self._query_shapes_filters(ganno, element.groups)
        #
        if table_name is None:
            return self._reset_index(ganno)
        #
        ganno = self.get_table_annotation(
            ganno, table_name, element.column, table_filters
        )
        return self._reset_index(ganno)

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
