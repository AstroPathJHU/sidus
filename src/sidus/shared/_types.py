"""This module defines shared types used in ``sidus``.

It includes type aliases that provide a consistent source for internal
reusable typing.
"""

import pathlib
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Self, TypeAlias

import anndata
import dask.array
import dask.dataframe
import geopandas
import matplotlib.colors as mcolors
import numpy  # noqa: ICN001
import numpy as np
import xarray
from matplotlib.typing import ColorType
from pandas import DataFrame

BBoxInputType: TypeAlias = (
    dict[str, float | tuple[float, float]]
    | tuple[float, float, float, float]
    | tuple[float, float, float, float, float, float]
)

type ColorInputType = (
    str
    | Sequence[ColorType | np.ndarray]
    | np.ndarray
    | DataFrame
    | Mapping[str | int | float, ColorType | np.ndarray]
    | mcolors.Colormap
)


ElementType: TypeAlias = (
    anndata.AnnData
    | xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
)

ImageElementType: TypeAlias = (
    str | xarray.DataArray | xarray.DataTree | Mapping[str, Any] | list
)

ImageInputTypes: TypeAlias = (
    pathlib.Path
    | str
    | xarray.DataArray
    | xarray.DataTree
    | dask.array.Array
    | numpy.ndarray
)

SpatialElementType: TypeAlias = (
    xarray.DataArray | xarray.DataTree | geopandas.GeoDataFrame | dask.dataframe.DataFrame
)

ShapesElementType: TypeAlias = str | geopandas.GeoDataFrame | Mapping[str, Any] | list

TablesElementType: TypeAlias = str | anndata.AnnData | Mapping[str, Any] | list

TransformInputTypes: TypeAlias = (
    str | pathlib.Path | numpy.ndarray | dask.array.Array | list | tuple
)

PointsElementType: TypeAlias = str | dask.dataframe.DataFrame | Mapping[str, Any] | list


class BaseStrEnum(StrEnum):
    """Base string enum class with case-insensitive matching and formatting.

    Enum members should be defined with lower case string values to ensure
    consistent behavior. Will match members from their enum name or value,
    regardless of case.
    """

    def __format__(self, format_spec: str) -> str:
        """Format operators with optional user-facing case conversion.

        Used for string formatting of operators in error messages and other
        user-facing contexts.
        """
        if format_spec == "lower":
            return self.value.lower()
        if format_spec == "upper":
            return self.value.upper()
        return str(self.value)

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member.

        Allows case-insensitive string matching and direct enum member
        matching in the constructor. Returns ``None`` when no match is found.

        Avoids needing repeated isinstance() or try/except branches when
        constructing an enum member internally.
        """
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member):
                return member
        return None


class BaseStrEnumWithAlias(BaseStrEnum):
    """Base class for query operators and logical operators.

    The group attribute is used to store an alias for the operator,
    which can be used for user-facing representations of the operator.
    """

    def __new__(cls, value: str, alias: str):
        """Create a new enum member with the given value and group."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.group = alias
        return member

    group: str

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member.

        Allows case-insensitive string matching and direct enum member
        matching in the constructor.

        Raises:
            ValueError: If no enum member or alias matches ``value``.
        """
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member.group):
                return member
        #
        formatted_members = [member.value for member in cls]
        formatted_groups = [member.group for member in cls]
        #
        msg = (
            f"Invalid query operator {value!r} of type {type(value)!r}. "
            f"Expected one of {formatted_members!r} or one of "
            f"{formatted_groups!r}."
        )
        raise ValueError(msg)
