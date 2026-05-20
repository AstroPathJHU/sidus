"""
Access and utility functions for working with shapes.

Most methods access shapes from geopandas.GeoDataFrame
format from SpatialData instances.
"""

from geopandas import GeoDataFrame
import pandas as pd
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata.transformations import Identity
from spatialdata.models import get_table_keys, ShapesModel

from sidus.shared._constants import SpatialDataCONST as SDCONST
from sidus.shared._docs import _docstring
from sidus.tools.sdata_utils._element_resolver_utils import (
    _validate_table_name_consistency,
)
from sidus.tools.sdata_utils._elements import ShapesElement, TargetConfig
from sidus.tools.sdata_utils._handler_base import DataHandlerBase
from sidus.tools.sdata_utils._elements import DataElementType
from sidus.tools.sdata_utils._tables import TablesFilter
from sidus.tools.sdata_utils._utils import _get_scaled_bb


@_docstring.interpd
class ShapesHandler(DataHandlerBase):
    """
    Handle the shapes when needed, mainly used by plotting methods.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance or a
            :class:`~geopandas.GeoDataFrame` containing the shape annotations.
        %(element_sampleid)s
        element_id: The element id for the shape annotations. This can be a
            string, a list of strings, or a :class:`~geopandas.GeoDataFrame`
            containing the shape annotations with an index that matches the
            element id.
        bb: The bounding box for the shapes. If None, it will be determined
            automatically based on the shapes and the coordinate system.
        %(element_coordinate_system)s
        %(annotated_element_column)s
        %(element_groups)s
        %(set_table_annotation_target)s
    """

    element_type = DataElementType.SHAPES

    def _reset_index(self, ganno: GeoDataFrame) -> GeoDataFrame:
        """
        Reset the index if the index name is not in the columns.
        """
        if ganno.index.name and ganno.index.name not in ganno.columns:
            return ganno.reset_index(drop=False)
        return ganno

    def _filter_by_bb(
        self, element_id: str, ganno: GeoDataFrame
    ) -> GeoDataFrame:
        """
        Filter the shapes by the bounding box.
        """
        if self.context.bbox is None:
            self.context.bbox = self.get_bbox(
                element_id=element_id, bbox=self.context.bbox
            )
        #
        scaled_bb = _get_scaled_bb(
            ganno, self.context.bbox.as_array, self.get_coordinate_system()
        )
        bbox = box(*scaled_bb)
        ganno = ganno.loc[ganno.intersects(bbox)]
        #
        return ganno

    def _query_shapes_filters(
        self, ganno: GeoDataFrame, groups: dict[str, TargetConfig]
    ) -> tuple[GeoDataFrame, dict[str, TargetConfig]]:
        """
        Query the shapes filters on the ganno and return rest
        """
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
        """
        Get the table annotation for the given column and table filters.
        """
        table_filter = TablesFilter.from_inputs(
            self.sdata, table_name=table_name
        )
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
            instances = instances.values
        #
        ganno.loc[table.obs.loc[common_mask, instance_key], column] = instances
        #
        return ganno.dropna(subset=[column])

    def _get_shape(self, element_config: ShapesElement) -> GeoDataFrame:
        """
        Get the shape for the given ganno.
        """
        ganno: GeoDataFrame = self.get_element(element_config.element_id)
        #
        if not element_config.column:
            index_names = ganno.index.names
            index_name = "index" if index_names[0] is None else index_names[0]
            self.set_attrs(
                element_config.element_id,
                column={index_name: TargetConfig(index_name)},
            )
        #
        table_name = _validate_table_name_consistency(
            {**element_config.column, **element_config.groups}
        )
        #
        ganno = ganno.reset_index(drop=False)
        #
        ganno = self._filter_by_bb(element_config.element_id, ganno)
        #
        ganno, table_filters = self._query_shapes_filters(
            ganno, element_config.groups
        )
        #
        if table_name is None:
            return self._reset_index(ganno)
        #
        ganno = self.get_table_annotation(
            ganno, table_name, element_config.column, table_filters
        )
        return self._reset_index(ganno)

    def get_shapes(self) -> dict[str, GeoDataFrame]:
        """
        Get the shapes for the given element filters.
        """
        out = {}
        elements = self.get_elements(as_objects=False)
        for element in sorted(
            elements, key=lambda item: len(self.sdata[item.element_id].index)
        ):
            ganno = self._get_shape(element)
            out[element.element_id] = ganno
        return out


def add_shape(
    sdata: SpatialData,
    shape: GeoDataFrame,
    label: str,
    append: bool = False,
    **kwargs,
):
    """
    Add shapes with default coordinate systems.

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
            SDCONST.SCALE0: Identity(),
            SDCONST.GLOBAL_CS: Identity(),
        },
    )
    # if AstroPathCONST.CELLID in shape.columns:
    #    shape[AstroPathCONST.CELLID] = shape[AstroPathCONST.CELLID].astype(str)
    if append and label in sdata.shapes:
        anno = sdata.shapes[label].copy()
        del sdata.shapes[label]
        sdata.shapes[label] = ShapesModel.parse(
            pd.concat([anno, shape]).reset_index(drop=True),
            **kwargs,
        )
    else:
        sdata.shapes[label] = ShapesModel.parse(shape, **kwargs)
