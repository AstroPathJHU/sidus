"""Synthetic samples for counting cells in tissue compartments.

Each sample is a square of good tissue around a square tumor, with cells on the midline,
so every distance, count, and area can be checked by hand.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from anndata import AnnData
from shapely.geometry import Polygon, box
from spatialdata import SpatialData
from spatialdata.models import PointsModel, ShapesModel, TableModel

from sidus.shared._constants.pkgconst import MODALITYCONST
from sidus.utils._tables import update_sidus_attrs


@dataclass
class CompartmentConfig:
    """Square samples of good tissue, each with a centered square tumor and cells on a line.

    Every sample is a ``tissue``-pixel square of good tissue holding a tumor square that
    spans ``tumor`` on both axes, and one cell at each x of ``cells_x`` on the midline
    ``y = tissue / 2``. On the midline a cell's distance to the tumor is checked by hand:
    the gap to the nearest tumor edge, negative inside. The cells table is a merged table
    annotating each sample's points, ``sampleid_<id>_cells_points``, and the annotations
    are ``sampleid_<id>_annotations`` with an ``lname`` column.

    Args:
        sampleids: The samples.
        tissue: The side of the good tissue square, in pixels.
        tumor: The tumor square's (min, max) on both axes, in pixels.
        cells_x: Each cell's x position on the midline, in pixels.
        without_tumor: Samples drawn with no tumor polygon.
        extra_layers: Further layers as boxes (xmin, ymin, xmax, ymax) on every sample.
        obs: Further cell columns, one value per x of ``cells_x``, repeated on every sample.
        uns: Entries added to the cells table's ``uns``, such as ``astropath_keys``.
        distance_columns: Whether to write each layer's distance column, ``tdist`` for the
            tumor and ``<layer>_dist`` for others, ``NaN`` on a sample lacking the layer.
        table_name: The name of the merged cells table.
    """

    sampleids: tuple[str, ...] = ("s1", "s2")
    tissue: float = 100.0
    tumor: tuple[float, float] = (25.0, 75.0)
    cells_x: tuple[float, ...] = (10.0, 25.0, 30.0, 40.0, 50.0, 70.0, 90.0)
    without_tumor: tuple[str, ...] = ()
    extra_layers: Mapping[str, tuple[float, float, float, float]] = MappingProxyType({})
    obs: Mapping[str, Any] = MappingProxyType({})
    uns: Mapping[str, Any] = MappingProxyType({})
    distance_columns: bool = True
    table_name: str = "merged_mIF"


def _compartment_layers(config: CompartmentConfig, sampleid: str) -> dict[str, Polygon]:
    low, high = config.tumor
    layers = {"good tissue": box(0, 0, config.tissue, config.tissue)}
    if sampleid not in config.without_tumor:
        layers["tumor"] = box(low, low, high, high)
    layers.update({name: box(*bounds) for name, bounds in config.extra_layers.items()})
    return layers


def create_compartment_sdata(config: CompartmentConfig) -> SpatialData:
    """Create the samples of a :class:`CompartmentConfig` as one SpatialData."""
    elements, obs_frames, regions = {}, [], []
    x = np.asarray(config.cells_x, dtype=float)
    y = np.full_like(x, config.tissue / 2)
    layer_names = ["good tissue", "tumor", *config.extra_layers]
    for sampleid in config.sampleids:
        layers = _compartment_layers(config, sampleid)
        region = f"sampleid_{sampleid}_cells_points"
        regions.append(region)
        cellids = [f"{sampleid}_{i}" for i in range(len(x))]
        # annotation polygons and cell points
        elements[f"sampleid_{sampleid}_annotations"] = ShapesModel.parse(
            gpd.GeoDataFrame(
                {"lname": list(layers), "sampleid": sampleid}, geometry=list(layers.values())
            )
        )
        elements[region] = PointsModel.parse(pd.DataFrame({"x": x, "y": y, "cellid": cellids}))
        # cell rows, with the signed distance to each layer, negative inside
        obs = pd.DataFrame({"sampleid": sampleid, "region": region, "cellid": cellids})
        for name, values in config.obs.items():
            obs[name] = list(values)
        if config.distance_columns:
            for name in layer_names:
                column = "tdist" if name == "tumor" else name.replace(" ", "_") + "_dist"
                obs[column] = np.nan
                if name in layers:
                    distance = shapely.distance(layers[name].boundary, shapely.points(x, y))
                    inside = shapely.contains_xy(layers[name], x, y)
                    obs[column] = np.where(inside, -distance, distance)
        obs_frames.append(obs)
    obs = pd.concat(obs_frames, ignore_index=True)
    obs.index = obs.index.astype(str)
    obs["sampleid"] = pd.Categorical(obs["sampleid"], categories=list(config.sampleids))
    obs["region"] = pd.Categorical(obs["region"], categories=regions)
    table = TableModel.parse(
        AnnData(X=np.zeros((len(obs), 1)), obs=obs),
        region=regions,
        region_key="region",
        instance_key="cellid",
    )
    table.uns.update(config.uns)
    elements[config.table_name] = table
    sdata = SpatialData.init_from_elements(elements)
    update_sidus_attrs(
        sdata,
        config.table_name,
        datatype=MODALITYCONST.MIF_DATATYPE,
        modality="astropath_mIF",
        merged_key=config.table_name,
        sampleid_key="sampleid",
    )
    return sdata
