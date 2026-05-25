"""
Factories for creating style objects for spatial plotting from inputs.
"""

from geopandas import GeoDataFrame


class ShapesStyleFactory:
    """
    Factory for resolving style kwargs for shapes plotting.

    Args:
        ganno: The GeoDataFrame to be plotted.
        element_kwargs: The user-provided element-specific
            plotting kwargs (e.g. for a specific shape).
        shapes_kwargs: The user-provided global shapes
            plotting kwargs.
    """

    def _get_shape_key(self, ganno: GeoDataFrame) -> str:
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
