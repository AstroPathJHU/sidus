"""
Factories for creating style objects for spatial plotting from inputs.
"""

from collections.abc import Mapping
from dataclasses import asdict

from geopandas import GeoDataFrame

from sidus.plotting._spatial._shade import DiscreteDataShadeStyle
from sidus.plotting._spatial._shapes_render import (
    DatashaderShapesRender,
    ShapesGeomRender,
)
from sidus.tools._utils import _is_discrete
from sidus.tools.handlers._shapes import ShapesHandler
from sidus.plotting._spatial._base_styles import PlotContext, ShapeStyle
from sidus.plotting._spatial._geoms import (
    GeomStyle,
    CellsPolygonGeomStyle,
    CellsPointsGeomStyle,
    SpotsGeomStyle,
)
from sidus.plotting._spatial._shade import DataShadeStyle
from sidus.tools.spatial import _is_point


class ShapesRendererFactory:
    """
    Factory for resolving style kwargs for shapes plotting.

    Args:
        shapes_handler: ShapesHandler instance to access shape elements.
        plot_context: PlotContext instance with global plotting settings.
        style: Initial ShapeStyle to use as a base for resolving styles.
    """

    def __init__(
        self,
        shapes_handler: ShapesHandler,
        plot_context: PlotContext,
        style: ShapeStyle,
    ):
        self.handler = shapes_handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def _get_shape_key(self, ganno: GeoDataFrame) -> tuple[GeoDataFrame, str]:
        """
        Separates cells and annotation geometries.

        Cell geometeries are identified by having a "cellid" column and
        annotations by having a "lname" column.
        """
        if "lname" in ganno.columns:
            return ganno[ganno["lname"].notna()].copy(), "annos"
        if "cellid" in ganno.columns:
            return ganno[ganno["cellid"].notna()].copy(), "cells"
        if "cell_id" in ganno.columns:
            return ganno[ganno["cell_id"].notna()].copy(), "cells"
        if "spot_id" in ganno.columns:
            return ganno[ganno["spot_id"].notna()].copy(), "spots"
        return ganno.copy(), "shapes"

    def _update_shapes_style(
        self, element_id: str, ganno: GeoDataFrame, shape_type: str
    ):
        """Update style and optionally re-resolve image properties."""
        #
        shape_element = self.handler.get_element(element_id, as_object=False)
        self.style = ShapeStyle.from_element(
            ganno, shape_element, self._init_style, f"{shape_type}_kwargs"
        )

    def _resolve_column(self, shape_type: str) -> None:
        #
        column = None
        column_filter = self.style.column
        #
        if column_filter:
            if isinstance(column_filter, Mapping):
                column = next(iter(column_filter.keys()))
            elif isinstance(column_filter, str):
                column = column_filter
            else:
                raise ValueError(
                    f"Unsupported column filter type: {type(column_filter)}. "
                    f"for column filter - {column_filter}"
                )
            if column in ("cellid", "cell_id", "spot_id"):
                column = None

        if (
            shape_type == "annos"
            and self.style.color is None
            and column is None
        ):
            column = "lname"
        #
        self.style.column = column

    def _resolve_geopandas_style(
        self, ganno: GeoDataFrame, shape_type: str
    ) -> (
        GeomStyle
        | CellsPolygonGeomStyle
        | CellsPointsGeomStyle
        | SpotsGeomStyle
    ):
        """Resolve style for geopandas plotting."""
        if shape_type == "cells" and (
            _is_point(ganno) or len(ganno.index) > 5000
        ):
            return CellsPointsGeomStyle
        if shape_type == "cells":
            return CellsPolygonGeomStyle
        if shape_type == "spots":
            return SpotsGeomStyle
        return GeomStyle

    def _resolve_datashader_style(
        self, ganno: GeoDataFrame
    ) -> DataShadeStyle | DiscreteDataShadeStyle:
        """Resolve style for datashader plotting."""
        if not self.style.column:
            return DataShadeStyle
        #
        if self.style.categorical is False or not _is_discrete(
            ganno[self.style.column]
        ):
            return DataShadeStyle
        #
        return DiscreteDataShadeStyle

    def resolve_shape_renderer(
        self, element_id: str, ganno: GeoDataFrame
    ) -> ShapesGeomRender | DatashaderShapesRender | None:
        """Resolve shape key, style, and merged kwargs for one element."""
        shape_clone, shape_type = self._get_shape_key(ganno)
        #
        self._update_shapes_style(element_id, shape_clone, shape_type)
        self._resolve_column(shape_type)
        #
        if self.style.column is not None:
            if ganno[self.style.column].isnull().all():
                return None
        #
        if self.style.backend == "auto":
            if len(ganno.index) >= self.plot_context.datashader_threshold:
                self.style.backend = "datashader"
            else:
                self.style.backend = "geopandas"
        #
        if self.style.backend == "geopandas":
            #
            style_cls = self._resolve_geopandas_style(ganno, shape_type)
            render_cls = ShapesGeomRender
            #
        elif self.style.backend == "datashader":
            #
            style_cls = self._resolve_datashader_style(ganno)
            render_cls = DatashaderShapesRender
            #
        else:
            raise ValueError(
                f"Unsupported backend '{self.style.backend}' for shapes "
                f"plotting."
            )
        #
        style = style_cls.from_inputs(**asdict(self.style))
        renderer = render_cls(style, shape_type, self.plot_context)
        #
        return renderer
