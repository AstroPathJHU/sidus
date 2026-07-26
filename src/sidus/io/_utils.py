"""Utilities for data input and output."""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import dask
import pandas as pd
import zarr
from packaging.version import Version, parse
from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity, Scale, Sequence
from spatialdata.transformations._utils import compute_coordinates
from xarray import DataArray, DataTree, open_zarr

from sidus.shared._constants import SpatialDataCONST


def _readtsv(path, **kwargs):
    """Uses pandas to read a tsv file and return a pandas df."""
    return pd.read_csv(path, sep="\t", **kwargs)


def _writetsv(data, path, *, index=False, **kwargs):
    """Write a pandas dataframe to a tsv file."""
    data.to_csv(path, sep="\t", index=index, **kwargs)


def _is_url(path: str) -> bool:
    """Check if a path is a URL."""
    parsed = urlparse(path)
    return bool(parsed.scheme and parsed.netloc)


def _is_absolute_path(path: str) -> bool:
    """Check if a path is an absolute filesystem path or a URL."""
    return _is_url(path) or Path(path).is_absolute()


def _resolve_path(
    path: str, reference_path: str | Path | None = None, *, as_string: bool = True
) -> str:
    """Resolve a path with an optional reference path.

    Absolute filesystem paths and URLs are returned unchanged.
    Relative paths are interpreted relative to `reference_path`.
    """
    path = str(path)

    if _is_absolute_path(path) or reference_path is None:
        return path if as_string else Path(path)

    reference_path = str(reference_path)

    if _is_url(reference_path):
        qualified_path = reference_path.rstrip("/") + "/" + path.lstrip("/")
        return qualified_path if as_string else Path(qualified_path)

    qualified_path = Path(reference_path) / path
    return qualified_path if as_string else Path(qualified_path)


@dataclass
class PathUtils:
    """Base class for utility methods when working with paths classes.

    This is a metaclass that has some utilities for editing and testing paths,
    wrapping the input into a :class:`~pathlib.Path` call so that the methods
    can be standardized.

    Using it as a base of all paths classes also allows setting up the
    argument documentation inheritance schema starting with this class, which
    is its more useful function.
    """

    @staticmethod
    def _resolve_path(
        input_path: Path | str, *, validate: bool = False, var_name: str | None = None
    ) -> Path:
        """Resolve a path to an absolute path."""
        input_path = Path(input_path)
        input_path = input_path.expanduser()
        #
        if validate and not input_path.exists():
            msg = f"Path '{input_path}' does not exist."
            if var_name:
                msg = f"Path '{input_path}' for variable '{var_name}' does not exist."
            raise FileNotFoundError(msg)
        #
        return input_path

    @staticmethod
    def _path_join(value1: Path | str, value2: Path | str | list[Path | str]) -> Path:
        """:meth:`~pathlib.PurePath.joinpath` convience; second value can be a list.

        Args:
            value1: left side of path join
            value2: right side of path join
        """
        if isinstance(value2, (tuple, list)):
            p = value1
            for v in value2:
                p = Path.joinpath(p, v)
            return p
        return Path.joinpath(value1, value2)

    @staticmethod
    def _parse_version(version_number) -> Version:
        """Parse a version number using version.parse to compare two versions.

        Args:
            version_number: the version number to parse into numeric that can
                be compared.
        """
        return parse(version_number)

    def _compare_versions(self, version_1: str, version_2: str, *, is_greater: bool = True) -> bool:
        """Compare two version numbers using ``packaging.version.parse``.

        Will return true if ``version_1`` > ``version_2`` and ``is_greater``
        is ``True``.

        Args:
            version_1: the left side of the comparison
            version_2: the right side of the comparison
            is_greater: check if ``version_1`` is greater than
                ``version_2`` (default: ``True``) else check the
                opposite
        """
        if is_greater:
            return parse(version_1) > parse(version_2)
        return parse(version_1) < parse(version_2)


def _get_data_from_ome_image(image_path: Path | str, level: int) -> tuple[DataArray, list[str]]:
    """Get data and c_coords from a single OME image scale."""
    darr = dask.array.from_zarr(image_path, component=str(level))
    xdata = DataArray(darr, dims=("c", "y", "x"), name="image")
    #
    z = zarr.open(image_path)
    c_coords = [c["label"] for c in z.attrs["omero"]["channels"]]
    #
    return xdata, c_coords


def _get_data_from_image(image_path: Path | str, scale_name: str) -> tuple[DataArray, list[str]]:
    """Get data and c_coords from a single image scale."""
    xdata = open_zarr(image_path, group=scale_name, chunks={"y": 2048, "x": 2048, "c": -1})
    #
    c_coords = xdata.coords["c"].array.tolist()
    return xdata["image"].transpose("c", "y", "x"), c_coords


def _add_image_scale(
    image_path: Path | str, level: int, scale_name: str, *, is_ome: bool
) -> DataArray:
    """Add a single image scale to the :class:`~xarray.DataTree`.

    This function reads an image from the specified path and creates a
    single scale from the original image. The scale is represented as a
    :class:`~spatialdata.models.Image2DModel` object, which can be added to a
    :class:`~spatialdata.SpatialData` object.
    """
    if is_ome:
        xdata, c_coords = _get_data_from_ome_image(image_path, level)
    else:
        xdata, c_coords = _get_data_from_image(image_path, scale_name)
    #
    _scale = pow(2, level)
    im_scale = {"x": _scale, "y": _scale}
    #
    transform = Identity()
    if level == 0:
        transform = Identity()
    else:
        transform = Sequence([Scale([_scale, _scale], axes=("x", "y")), Identity()])
    #
    im = Image2DModel.parse(
        xdata,
        scale=im_scale,
        transformations={SpatialDataCONST.GLOBAL_CS: transform},
        c_coords=c_coords,
    )
    im.attrs["source_path"] = str(image_path)
    im.attrs["group"] = scale_name
    return im.to_dataset(name="image", promote_attrs=True)


def read_multiscale_image(image_path: Path | str) -> DataTree:
    """Read a multiscale :class:`~xarray.DataTree` from a zarr store.

    This function reads an image from the specified path and creates a
    multiscale representation of the image by generating multiple scales
    from the original image. Each scale is represented as a separate
    :class:`~spatialdata.models.Image2DModel` object, which can be added to a
    :class:`~spatialdata.SpatialData` object.

    Args:
        image_path: The path to the image file.
        n_scales: The number of scales to generate from the image.
    """
    z = zarr.open(image_path, mode="r")
    is_ome = "multiscales" in z.attrs
    #
    data_objects = {}
    for level, scale_name in enumerate(z.keys()):
        scale_id = scale_name if "scale" in scale_name else f"scale{level}"
        data_objects[scale_id] = _add_image_scale(image_path, level, scale_name, is_ome=is_ome)
    img = compute_coordinates(DataTree.from_dict(data_objects))
    img.attrs["source_path"] = str(image_path)
    return img
