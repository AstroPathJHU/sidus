"""This module defines shared types used in ``sidus``.

It includes type aliases that provide a consistent source for internal
reusable typing.
"""

from collections.abc import Mapping
from typing import Any, TypeAlias

from anndata import AnnData
from dask import dataframe as dd
from geopandas import GeoDataFrame
from xarray import DataArray, DataTree

ElementType: TypeAlias = (
    AnnData | DataArray | DataTree | GeoDataFrame | dd.DataFrame
)

SpatialElementType: TypeAlias = (
    DataArray | DataTree | GeoDataFrame | dd.DataFrame
)

ImageElementType: TypeAlias = (
    str | DataArray | DataTree | Mapping[str, Any] | list
)
TablesElementType: TypeAlias = str | AnnData | Mapping[str, Any] | list
ShapesElementType: TypeAlias = str | GeoDataFrame | Mapping[str, Any] | list
PointsElementType: TypeAlias = str | dd.DataFrame | Mapping[str, Any] | list
