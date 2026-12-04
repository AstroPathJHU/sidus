"""IO exceptions for image handling."""

from pathlib import Path
from typing import Any

from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError


class ImageReadInputError(SidusTypeError):
    """Raised when an invalid input is passed."""

    INVALID_IMAGE_INPUT = (
        "a str or Path to a .zarr store, .zarr displacement store, .ndpi file, "
        ".ome.tif/.ome.tiff file, .nii/.nii.gz file, or an xarray DataArray, Dataset, or "
        "DataTree"
    )

    def __init__(self, path: str | Path, *, is_reader: bool = False) -> None:
        input_type = "image reader" if is_reader else "image"
        msg = (
            "a reader for " + self.INVALID_IMAGE_INPUT
            if is_reader
            else self.INVALID_IMAGE_INPUT
        )
        super().__init__(input_type, msg, path)


class UnknownXarrayTypeError(SidusTypeError):
    """Raised when a DataTree-like zarr store does not contain scale groups."""

    INVALID_XARRAY_INPUT = (
        "either a DataArray or Dataset with 'image' variable, "
        "a DataTree with groups named as 'scaleN', a sequence or a mapping containing "
        "only xarray.DataArray objects"
    )

    def __init__(self, image: Any, group_keys: list[str] | None = None) -> None:
        super().__init__("image", self.INVALID_XARRAY_INPUT, image, group_keys)


class OMEZarrReadError(SidusValueError):
    """Raised during metadata validation.

    Raised under the following conditions:
        - Raised when no axes definition can be resolved.
        - Raised when axes metadata and coordinate-system axes conflict.
        - Raised when a coordinate system does not define axes.
    """

    INVALID_ZARR_STORE = (
        "Zarr store could not be read for the given location: '%s'. Check that the location "
        "is a valid zarr store, exists, and is an ome-zarr, dataarray, or datatree store. "
        "If the store appears to follow the documented specifications please report this issue."
    )

    OME_METADATA_ERROR = "Expected exactly one '%s' in OME-Zarr metadata, found '%s'."

    def __init__(self, path: str | Path, context: tuple[str, int] | None = None) -> None:
        msg = self.INVALID_ZARR_STORE
        if context is not None:
            msg = msg + " " + self.OME_METADATA_ERROR % context
        super().__init__(msg, str(path))


class OMEZarrTransformError(SidusValueError):
    """Raised when transform input/output coordinate systems are missing."""

    INVALID_TRANSFORM = (
        "Invalid transform found: '%s'. 'Input' and 'output' coordinate systems for a "
        "transform must have the same axes, must be defined, and 'output' coordinate systems "
        "must have unique names. One 'output' coordinate system can be unspecified, which is "
        "taken to specify the 'physical' coordinate system."
    )

    def __init__(self, transform: Any) -> None:
        super().__init__(self.INVALID_TRANSFORM, transform)


class DisplacementFieldReadError(SidusValueError):
    """Raised when a displacement field is invalid."""

    INVALID_DISPLACEMENT_ENTRIES = (
        "Invalid displacement field. Expected %s. Found '%s' in '%s'. "
    )

    def __init__(self, mode: str, entries: str, path: str) -> None:
        super().__init__(self.INVALID_DISPLACEMENT_ENTRIES, mode, entries, path)


class TIFFReadError(SidusValueError):
    """Raised when a TIFF image cannot be read."""

    UNSUPPORTED_AXES = (
        "The image '%s' has axes '%s' of shape %s, which are neither interleaved RGB, 'YXS' "
        "with three samples, nor channel-first, 'CYX'."
    )


class UnsupportedAstroPathImageVersionError(SidusValueError):
    """Raised when AstroPath OME-Zarr image version is unsupported."""

    UNSUPPORTED_ASTROPATH_IMAGE_VERSION = (
        "Unsupported AstroPath ImageVersion. Expected '1.0', got %s (Note a "
        "value of 0.0 may indicate this is not an AstroPath OME ZARR image "
        "which is not yet implemented)."
    )

    def __init__(self, image_version: str) -> None:
        super().__init__(self.UNSUPPORTED_ASTROPATH_IMAGE_VERSION, image_version)
