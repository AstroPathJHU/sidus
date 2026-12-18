"""transformation, coordinate system and bounding box utilities."""

from collections.abc import Mapping
from typing import NamedTuple, Self

import dask.dataframe as dd
import numpy as np
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.transformations import BaseTransformation, Identity, get_transformation
from spatialdata.transformations._utils import _get_transformations, _set_transformations
from xarray import DataArray, DataTree

from sidus.logging.exceptions import BBoxInputError, CoordinateSystemError
from sidus.shared._constants.dataconst import SpatialCONST
from sidus.shared._constants.pkgconst import SpatialDataCONST
from sidus.shared._types import BBoxInputType
from sidus.utils._images import ImageProperties
from sidus.utils._utils import _as_2d


def _compare_affine_transformations(
    left: Mapping[str, BaseTransformation],
    right: Mapping[str, BaseTransformation],
    input_axes: tuple[str, str] = SpatialCONST.SPATIAL_AXES_2D,
    output_axes: tuple[str, str] = SpatialCONST.SPATIAL_AXES_2D,
) -> bool:
    """Whether two transformation mappings list the same systems in order, by equal x-y maps.

    The comparison goes through x-y affine matrices because a store reads an image's affine
    back on the image's own axes.

    Args:
        left: The left transformation mapping.
        right: The right transformation mapping.
        input_axes: The input axes.
        output_axes: The output axes.

    Returns:
        True if the transformations are equal, False otherwise.
    """
    return list(left) == list(right) and all(
        np.array_equal(
            left[name].to_affine_matrix(input_axes, output_axes),
            right[name].to_affine_matrix(input_axes, output_axes),
        )
        for name in right
    )


def _validate_transform_attrs(
    element: AnnData | DataArray | DataTree | GeoDataFrame | dd.DataFrame | None,
    coordinate_system: str | None = None,
) -> None:
    """Validate that an element has transforms attr, allowing for a fallback.

    If the ``element`` is an :class:`~anndata.AnnData` or ``None``, it returns
    ``None``.

    If the ``coordinate_system`` is ``None``, it will check if the element
    has any transforms. If it does not, it will add a ``"global"`` transform
    as an ``Identity`` transform. This replicates the behavior of spatialdata
    parsers when no transforms are provided.

    If the ``coordinate_system`` is not ``None``, it will instead check if the
    element has transforms or if it has a transform with that name. If it does
    not, it will add a transform with that name as an ``Identity`` transform.
    Creating the attrs if needed. This diverges from the spatialdata behavior.

    Args:
        element: The element to validate the transforms for.
        coordinate_system: The coordinate system to check for. If ``None``,
            it will check for any transforms. If not ``None``, it will check for
            a transform with that name.

    .. note::

        The transforms are added in place.
    """
    if isinstance(element, AnnData) or element is None:
        return
    #
    transforms = _get_transformations(element)
    #
    if transforms is not None and (
        coordinate_system is None
        or (isinstance(coordinate_system, str) and coordinate_system in transforms)
    ):
        return
    #
    transforms = {} if transforms is None else transforms
    name = "global" if coordinate_system is None else coordinate_system
    transforms[name] = Identity()
    #
    _set_transformations(element, transforms)


def _validate_coordinate_system_consistency(
    sdata: SpatialData,
    elements: list[str] | None = None,
    *,
    coordinate_system: str | bool | None = None,
) -> str | list[str] | None:
    """Validate that the coordinate system is consistent across the elements.

    Args:
        sdata: The SpatialData instance to validate.
        elements: The list of elements to validate. If None, it will validate
            all elements in the SpatialData instance.
        coordinate_system: The coordinate system to validate. ``True`` is
            treated the same as ``None``. If None, it will be set to
            "global" if it exists in the SpatialData instance, or to the
            first coordinate system in the list of coordinate systems.

    Raises:
        CoordinateSystemError: If the coordinate system is not consistent
            across the elements.
        ValueError: If no common coordinate system is found across all
            elements (only possible when `coordinate_system` is not given).

    Returns:
        ``None`` if there are no elements to validate or
        ``coordinate_system`` is ``False``; the requested coordinate
        system if one was given; the single coordinate system common to
        all elements ("global" preferred when common); or a list of
        coordinate systems when more than one is common to all elements.
    """
    coordinate_system = None if coordinate_system is True else coordinate_system
    #
    if sdata is None or coordinate_system is False:
        return None
    #
    if elements is None:
        elements = []
        for element in ["images", "labels", "shapes", "points"]:
            elements.extend(list(getattr(sdata, element).keys()))
    #
    if not elements:
        return None
    #
    element_coordinate_systems = {}
    #
    for element_id in elements:
        element = sdata[element_id]
        element_coordinate_systems[element_id] = list(
            get_transformation(element, get_all=True).keys()
        )
    #
    if coordinate_system is not None:
        missing_cs = [
            element_id
            for element_id, coordinate_systems in element_coordinate_systems.items()
            if coordinate_system not in coordinate_systems
        ]
        if not missing_cs:
            return coordinate_system
        raise CoordinateSystemError(
            CoordinateSystemError.CS_NOT_IN_SD_ELEMENT, coordinate_system, missing_cs
        )
    # find common coordinate systems across all elements
    common_coordinate_systems = set.intersection(
        *[
            set(coordinate_systems)
            for coordinate_systems in element_coordinate_systems.values()
        ]
    )
    #
    if len(common_coordinate_systems) == 0:
        raise CoordinateSystemError(
            CoordinateSystemError.NO_COMMON_CS, element_coordinate_systems, elements
        )
    if SpatialDataCONST.GLOBAL_CS in common_coordinate_systems:
        return SpatialDataCONST.GLOBAL_CS
    common_cs = list(common_coordinate_systems)
    #
    return common_cs[0] if len(common_cs) == 1 else common_cs


def _validate_coordinate_system(
    element: DataArray | DataTree | GeoDataFrame | dd.DataFrame | None = None,
    coordinate_system: str | None = None,
) -> str | None:
    """Validate the coordinate system for a given element.

    Similar behavior to get_transformation, if coordinate system is None,
    it will return "global" if it exists in the element. Deviates in that
    it will still return a coordinate system vs throwing an error.

    If only one coordinate system exists, it will return that one. If multiple
    coordinate systems exist, it will return the first one that has an Identity transform,
    or the first one in the list if none have an Identity transform.

    May pass a warning in the future.

    Args:
        element: The element to validate the coordinate system for.
        coordinate_system: The coordinate system to validate. If None, it will
            be set to "global" if it exists in the element, or to the first
            coordinate system in the list of coordinate systems.

    Raises:
        CoordinateSystemError: If the coordinate system is not found in the element.

    Returns:
        The validated coordinate system.
    """
    if element is None:
        return None
    #
    transforms = get_transformation(element, get_all=True)
    coordinate_systems = list(transforms.keys())
    #
    if coordinate_system is not None:
        if coordinate_system not in coordinate_systems:
            raise CoordinateSystemError(
                CoordinateSystemError.CS_NOT_IN_ELEMENT,
                coordinate_system,
                type(element).__name__,
            )
        return coordinate_system
    #
    if len(coordinate_systems) <= 1:
        return None if len(coordinate_systems) == 0 else coordinate_systems[0]
    #
    if SpatialDataCONST.GLOBAL_CS in coordinate_systems:
        return SpatialDataCONST.GLOBAL_CS
    #
    for cs, transform in transforms.items():
        if isinstance(transform, Identity):
            return cs
    #
    return coordinate_systems[0]


def _validate_transforms(
    element: DataArray | DataTree | GeoDataFrame | dd.DataFrame,
    coordinate_system: str | None = None,
    *,
    transforms: BaseTransformation | np.ndarray | None = None,
) -> BaseTransformation:
    """Validates the transformation matrix.

    See :func:`~._validate_coordinate_system` for coordinate system validation behavior and
    deviations from :func:`~spatialdata.transformations.get_transformation`.

    Args:
        element: The element to validate the transformation for.
        coordinate_system: The coordinate system to validate the transformation for.
        transforms: The transformation matrix to validate.

    Returns:
        The valid BaseTransformation.

    Raises:
        ValueError: If ``coordinate_system`` is ``None`` and no explicit ``transforms`` is
            given, or if no transformation could be found for the resolved coordinate system.
            Unlike :func:`_validate_transform_attrs` and :func:`_validate_coordinate_system`,
            there is no "global" fallback here.
        TypeError: If the resolved `transforms` is not a `BaseTransformation` instance.
    """
    if transforms is None and coordinate_system is not None:
        coordinate_system = _validate_coordinate_system(element, coordinate_system)
        transforms = get_transformation(element, coordinate_system)
    #
    if transforms is None:
        msg = "The operation requires a transform or coordinate system."
        raise ValueError(msg)
    #
    if not isinstance(transforms, BaseTransformation):
        msg = (
            f"Unsupported transform type, got {type(transforms)}, must be a "
            "BaseTransformation instance."
        )
        raise TypeError(msg)
    #
    return transforms


class BBox(NamedTuple):
    """Bounding box with optional min and max values for x, y, and z."""

    ymin: float | None = None
    ymax: float | None = None
    xmin: float | None = None
    xmax: float | None = None
    zmin: float | None = None
    zmax: float | None = None

    @classmethod
    def from_dict(cls, bbox: Mapping[str, tuple[float, float] | float | None]) -> Self:
        """Create a BBox from a dictionary input.

        Args:
            bbox: A dictionary with keys "x" and "y" (optionally "z")
                containing tuples of (min, max) or keys for "ymin", "ymax",
                "xmin", "xmax", "zmin", and "zmax".

        Returns:
            A BBox of (ymin, ymax, xmin, xmax, zmin, zmax).
        """
        if {SpatialCONST.X, SpatialCONST.Y} <= set(bbox):
            z = bbox.get(SpatialCONST.Z, (None, None))
            return cls(*bbox[SpatialCONST.Y], *bbox[SpatialCONST.X], *z)
        return cls(
            ymin=bbox.get("ymin"),
            ymax=bbox.get("ymax"),
            xmin=bbox.get("xmin"),
            xmax=bbox.get("xmax"),
            zmin=bbox.get("zmin"),
            zmax=bbox.get("zmax"),
        )

    @classmethod
    def from_sequence(
        cls,
        bbox: (
            tuple[float, float, float, float] | tuple[float, float, float, float, float, float]
        ),
    ) -> Self:
        """Create a BBox from a sequence input.

        Args:
            bbox: A sequence of (ymin, ymax, xmin, xmax) or
                (ymin, ymax, xmin, xmax, zmin, zmax).

        Returns:
            A BBox of (ymin, ymax, xmin, xmax, zmin, zmax).
        """
        if len(bbox) not in (4, 6):
            msg = (
                f"Invalid bbox sequence: {bbox}. Must have 4 or 6 elements. "
                f"Got {len(bbox)} elements instead."
            )
            raise ValueError(msg)
        return cls(*bbox)

    @classmethod
    def from_input(
        cls,
        bbox: BBoxInputType | None = None,
    ) -> Self | None:
        """Normalize the bounding box input to a named tuple.

        Args:
            bbox: The bounding box input to normalize. This can be a dictionary
                with keys "x" and "y" (optionally "z") containing tuples of
                (min, max) or keys for "ymin", "ymax", "xmin", "xmax", "zmin",
                and "zmax". Could also be a flat sequence of exactly 4 values
                (ymin, ymax, xmin, xmax) or exactly 6 values
                (ymin, ymax, xmin, xmax, zmin, zmax); nested sequence forms
                are not supported.

        Raises:
            BBoxInputError: If an axis's minimum is above its maximum.
            TypeError: If ``bbox`` is none of the accepted forms.

        Returns:
            A BBox of (ymin, ymax, xmin, xmax, zmin, zmax) or
            None if the input is None.
        """
        if bbox is None:
            return None
        #
        if isinstance(bbox, cls):
            parsed = bbox
        elif isinstance(bbox, dict):
            parsed = cls.from_dict(bbox)
        elif isinstance(bbox, (tuple, list)):
            parsed = cls.from_sequence(bbox)
        else:
            msg = (
                f"Invalid bbox input: {bbox}. Must be a dict with keys 'x' and "
                "'y' and optionally 'z' containing tuples of (min, max) or keys "
                "for 'ymin', 'ymax', 'xmin', 'xmax', (optionally 'zmin' and "
                "'zmax'), or a tuple of (ymin, ymax, xmin, xmax, (optionally "
                "'zmin', 'zmax'))."
            )
            raise TypeError(msg)
        # an axis is compared only when both of its bounds are set
        for axis in SpatialCONST.SPATIAL_AXES:
            low, high = getattr(parsed, f"{axis}min"), getattr(parsed, f"{axis}max")
            if low is not None and high is not None and low > high:
                raise BBoxInputError(axis, low, high)
        #
        return parsed

    @classmethod
    def from_dataframe(cls, mins: tuple[float, ...], maxs: tuple[float, ...]) -> Self:
        """Create a BBox from a DataFrame with min and max values for x, y, and/or z.

        Both min and max values must be present for an axis to be included in the BBox.
        """
        bbox = {
            f"{axis}{stat}": values[axis]
            for axis in SpatialCONST.SPATIAL_AXES
            if axis in mins and axis in maxs
            for stat, values in (("min", mins), ("max", maxs))
        }
        if not np.isfinite(list(bbox.values())).all():
            return cls()
        return cls.from_dict(bbox)

    @property
    def as_array(self) -> np.ndarray:
        """Return the bounding box as a numpy array of shape (k, 2).

        Rows correspond to (ymin, ymax), (xmin, xmax), and (zmin, zmax), in
        that order, for the ``k`` dims that are fully specified (both min
        and max set). A dim with either bound set to None is dropped.
        """
        coords = []
        if self.ymin is not None and self.ymax is not None:
            coords.append([self.ymin, self.ymax])
        if self.xmin is not None and self.xmax is not None:
            coords.append([self.xmin, self.xmax])
        if self.zmin is not None and self.zmax is not None:
            coords.append([self.zmin, self.zmax])
        return np.array(coords)

    def to_output_domain(self, spacing: np.ndarray) -> tuple[tuple[int, int], np.ndarray]:
        """Return the pixel shape and pixel-center origin for this bbox.

        Args:
            spacing: The pixel spacing to sample the bounding box at, as a
                scalar or a 2-element array of (y, x) spacing.

        Raises:
            ValueError: If any of ``ymin``, ``ymax``, ``xmin``, or ``xmax``
                is unset (``None``).

        Returns:
            A 2-tuple of ``(output_shape, output_origin)``: the ``(y, x)``
            pixel shape of the output domain, and the physical ``(y, x)``
            coordinate of the center of the first output pixel.
        """
        for bound in ("ymin", "ymax", "xmin", "xmax"):
            if getattr(self, bound) is None:
                msg = f"BBox.{bound} must be set to compute an output domain."
                raise ValueError(msg)
        #
        physical_min = np.array([self.ymin, self.xmin])
        physical_max = np.array([self.ymax, self.xmax])
        #
        span = physical_max - physical_min
        out_shape = np.maximum(np.ceil(span / spacing).astype(np.int64), 1)
        out_origin = physical_min + spacing / 2.0
        #
        return tuple(out_shape.tolist()), _as_2d(out_origin, dtype=np.float64)

    def __bool__(self) -> bool:
        """Return True if any of the bounding box values are set (not None)."""
        return any(
            getattr(self, bound) is not None
            for bound in ("ymin", "ymax", "xmin", "xmax", "zmin", "zmax")
        )


def bbox_from_points_model(
    ddf: dd.DataFrame,
    axes: tuple[str, str, str] = (SpatialCONST.Z, SpatialCONST.Y, SpatialCONST.X),
    *,
    with_counts: bool = False,
    column: str | None = None,
) -> BBox | tuple[BBox, int]:
    """Calculate the bounding box from a Dask DataFrame of points.

    Args:
        ddf: The Dask DataFrame of points to calculate the bounding box for.
        axes: The axes to consider for the bounding box calculation. Axes
            not present in ``ddf.columns`` are dropped.
        with_counts: If True, compute the number of points in the Dask DataFrame,
            using the same compute iteration as the bbox computation; returns 0 if empty.
            If False, do not compute and only the bbox is returned.
        column: The name of the column to use for filtering points. If provided,
            only points with non-null values in this column will be considered
            for the bounding box calculation and count.

    Raises:
        ValueError: If none of the requested axes are present in
            ``ddf.columns``.

    Returns:
        The bounding box spanning the requested axes; and the number of rows
        if ``with_counts`` is True.
    """
    present_axes = [ax for ax in axes if ax in ddf.columns]
    if not present_axes:
        msg = (
            f"None of the requested axes {axes} were found in the Dask "
            f"DataFrame columns: {list(ddf.columns)}."
        )
        raise ValueError(msg)
    #
    axes = ddf[present_axes]
    if column is not None:
        valid = ddf[column].notnull()
        axes = ddf.loc[valid, present_axes]
    #
    if not with_counts:
        return BBox.from_dataframe(*dd.compute(axes.min(), axes.max()))
    count = valid.sum() if column is not None else ddf.shape[0]
    mins, maxs, counts = dd.compute(axes.min(), axes.max(), count)
    return (BBox(), counts) if counts == 0 else (BBox.from_dataframe(mins, maxs), counts)


def bbox_from_shapes_model(
    gdf: GeoDataFrame, *, with_counts: bool = False, column: str | None = None
) -> BBox | tuple[BBox, int]:
    """Calculate the bounding box from a GeoDataFrame of shapes.

    Args:
        gdf: The GeoDataFrame of shapes to calculate the bounding box for.
        with_counts: If True, also return the number of shapes in the GeoDataFrame.
        column: The name of the column to use for filtering shapes. If provided,
            only shapes with non-null values in this column will be considered
            for the bounding box calculation and count.

    Returns:
        The bounding box spanning the shapes; and the number of shapes if
        ``with_counts`` is True.
    """
    if column is not None:
        valid = gdf[column].notna()
        geometry = gdf.loc[valid].geometry
    else:
        geometry = gdf.geometry

    xmin, ymin, xmax, ymax = geometry.total_bounds
    bbox = (
        BBox()
        if not np.isfinite([xmin, ymin, xmax, ymax]).all()
        else BBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
    )
    if not with_counts:
        return bbox
    return (bbox, valid.sum()) if column is not None else (bbox, len(gdf))


def _get_bbox_edges(
    min_samples: int, max_samples: int, props: ImageProperties
) -> tuple[np.ndarray, np.ndarray]:
    """Get edge points of the input image bounding box in physical space."""
    #
    bbox = props.bbox_physical
    #
    edge_min = bbox[:, 0]
    edge_max = bbox[:, 1]
    #
    n_samples = np.clip(
        int(np.sqrt(props.shape[0] * props.shape[1])), min_samples, max_samples
    )
    #
    yy = np.linspace(edge_min[0], edge_max[0], n_samples)
    xx = np.linspace(edge_min[1], edge_max[1], n_samples)
    #
    y_edges = np.concatenate(
        (
            np.full_like(xx, edge_min[0]),
            np.full_like(xx, edge_max[0]),
            np.tile(yy, 2),
        )
    )
    x_edges = np.concatenate(
        (
            np.tile(xx, 2),
            np.full_like(yy, edge_min[1]),
            np.full_like(yy, edge_max[1]),
        )
    )
    #
    return y_edges, x_edges
