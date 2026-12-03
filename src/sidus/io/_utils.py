"""Utilities for data input and output."""

from collections.abc import Callable
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import dask
import pandas as pd
import zarr
from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity, Scale, Sequence
from spatialdata.transformations._utils import compute_coordinates
from xarray import DataArray, DataTree, open_zarr

from sidus.shared._constants import (
    ImageIOCONST,
    SpatialCONST,
    SpatialDataCONST,
    SpatialImageCONST,
)


def _readtsv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Uses pandas to read a tsv file and return a pandas df."""
    return pd.read_csv(path, sep="\t", **kwargs)


def _writetsv(data: pd.DataFrame, path: str | Path, *, index: bool = False, **kwargs) -> None:
    """Write a pandas dataframe to a tsv file."""
    data.to_csv(path, sep="\t", index=index, **kwargs)


def _is_url(path: str | Path) -> bool:
    """Check if a path is a URL."""
    parsed = urlparse(str(path))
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
    is its more useful than its function.
    """

    URL_ERROR = "URL paths are not implemented, got: '{input_path}'"

    @staticmethod
    def _resolve_relative_path(
        input_path: Path | str,
        append_to_method: Callable[[Path | str], Path] | None = None,
        *,
        validate: bool = False,
    ) -> Path:
        """Resolve a native path relative to an optional reference path."""
        if _is_url(input_path):
            raise NotImplementedError(PathUtils.URL_ERROR.format(input_path=input_path))
        #
        input_path = Path(input_path).expanduser()
        if append_to_method is not None and not input_path.is_absolute():
            input_path = append_to_method(input_path)
        input_path = input_path.resolve()
        #
        if validate and not input_path.exists():
            msg = f"Could not find path '{input_path}'."
            raise FileNotFoundError(msg)
        #
        return input_path

    def _search_on_path(
        self, path_value: Path | str, *, use_dirname: bool = False
    ) -> Path | None:
        """Return normalized filesystem matches for a path or glob pattern.

        Searches for files on the filesystem. If the input was a directory and exists it is
        returned. Otherwise a glob pattern is used to search for matching files and the first
        one is returned. A file or directory that does not exist returns ``None``

        Args:
            path_value: The path or glob pattern to search for.
            use_dirname: If True, return the directory name of the first match,
                otherwise return the full path.

        Returns:
            The first matching path (or directory name) or ``None`` if no matches are found.
        """
        p = Path(path_value)
        #
        if not p.name:
            return None if not p.parent.is_dir() else p.parent if use_dirname else p
        #
        if "**" in (parts := p.parts):
            split_idx = parts.index("**")
            match = list(Path(*parts[:split_idx]).glob(Path(*parts[split_idx:]).as_posix()))
        else:
            match = list(p.parent.glob(p.name))
        #
        return None if not match else Path(match[0]).parent if use_dirname else Path(match[0])

    def _search_default_paths(
        self,
        defaults: SequenceABC[Path | str],
        fallbacks: SequenceABC[Path | str] = (),
        append_to_method: Callable[[Path | str], Path] | None = None,
        *,
        input_path: bool | Path | str | None = None,
        use_dirname: bool = False,
    ) -> Path | None:
        """Search for a valid path from defaults and fallbacks.

        Searches for the first valid path in the list of defaults, and if none are found,
        searches the list of fallbacks.

        Args:
            defaults: A sequence of paths to lookup
            fallbacks: A sequence of paths to fallback to
            append_to_method: A function to append to each path
            input_path: The user provided input is passed here. Fallbacks are only checked if
                the user supplied True to the input path.
            use_dirname: If True, return the directory name of the first match,
                otherwise return the full path.
        """
        for default in defaults:
            element_path = default if append_to_method is None else append_to_method(default)
            if valid := self._search_on_path(element_path, use_dirname=use_dirname):
                return valid
        #
        if input_path is None:
            return None
        #
        for fallback in fallbacks:
            element_path = fallback if append_to_method is None else append_to_method(fallback)
            if _valid := self._search_on_path(element_path, use_dirname=use_dirname):
                return _valid
        #
        return None


def _get_data_from_ome_image(
    image_path: Path | str, level: int
) -> tuple[DataArray, list[str]]:
    """Get data and c_coords from a single OME image scale."""
    darr = dask.array.from_zarr(image_path, component=str(level))
    xdata = DataArray(darr, dims=SpatialCONST.IMAGE_DIMS_2D, name=SpatialImageCONST.IMAGE_KEY)
    #
    z = zarr.open(image_path)
    channels = z.attrs[ImageIOCONST.OMERO][ImageIOCONST.OMERO_CHANNELS]
    c_coords = [c[ImageIOCONST.OMERO_LABEL] for c in channels]
    #
    return xdata, c_coords


def _get_data_from_image(
    image_path: Path | str, scale_name: str
) -> tuple[DataArray, list[str]]:
    """Get data and c_coords from a single image scale."""
    chunks = {
        SpatialCONST.Y: ImageIOCONST.CHUNK_SIZE,
        SpatialCONST.X: ImageIOCONST.CHUNK_SIZE,
        SpatialCONST.C: -1,
    }
    xdata = open_zarr(image_path, group=scale_name, chunks=chunks)
    #
    c_coords = xdata.coords[SpatialCONST.C].array.tolist()
    image = xdata[SpatialImageCONST.IMAGE_KEY].transpose(*SpatialCONST.IMAGE_DIMS_2D)
    return image, c_coords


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
    #
    transform = Identity()
    if level == 0:
        transform = Identity()
    else:
        transform = Sequence(
            [
                Scale([_scale, _scale], axes=(SpatialCONST.X, SpatialCONST.Y)),
                Identity(),
            ]
        )
    #
    im = Image2DModel.parse(
        xdata,
        scale={SpatialCONST.X: _scale, SpatialCONST.Y: _scale},
        transformations={SpatialDataCONST.GLOBAL_CS: transform},
        c_coords=c_coords,
    )
    im.attrs[ImageIOCONST.SOURCE_PATH] = str(image_path)
    im.attrs[ImageIOCONST.GROUP] = scale_name
    return im.to_dataset(name=SpatialImageCONST.IMAGE_KEY, promote_attrs=True)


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
    is_ome = ImageIOCONST.MULTISCALES in z.attrs
    #
    data_objects = {}
    for level, scale_name in enumerate(z.keys()):
        scale_id = scale_name
        if SpatialCONST.SCALE not in scale_name:
            scale_id = f"{SpatialCONST.SCALE}{level}"
        data_objects[scale_id] = _add_image_scale(image_path, level, scale_name, is_ome=is_ome)
    img = compute_coordinates(DataTree.from_dict(data_objects))
    img.attrs[ImageIOCONST.SOURCE_PATH] = str(image_path)
    return img
