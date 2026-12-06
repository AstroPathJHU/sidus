"""Miscellaneous exceptions for sidus."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from sidus.logging.exceptions._base_exceptions import SidusValueError
from sidus.logging.sidus_logging import sidus_logger


class ColumnInputError(TypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    COLUMN_INPUT_ERROR = "`column` must be a string or a mapping, not %s."

    def __init__(self, col_type: str | dict[str, str]) -> None:
        sidus_logger.error(self.COLUMN_INPUT_ERROR, type(col_type))
        super().__init__(self.COLUMN_INPUT_ERROR % type(col_type))


class CoordinateSystemError(SidusValueError):
    """Raised when an invalid coordinate system is passed."""

    CS_NOT_IN_ELEMENT = (
        "The coordinate system was not found in the element. Got coordinate system: %r "
        "and element of type: %r."
    )

    NO_COMMON_CS = (
        "No common coordinate system found across elements: %r. The following "
        "coordinate systems were found across the elements: %r."
    )

    CS_NOT_IN_SD_ELEMENT = (
        "The coordinate system was not found in the element(s) for coordinate "
        "system: %r and element(s): %r. All elements must have the coordinate system "
        "requested."
    )

    def __init__(self, msg: str, cs: str, element: str | list[str]) -> None:
        super().__init__(msg, cs, element)


class DeprecatedAndReplacementArgumentError(SidusValueError):
    """Raised when both a deprecated argument and its replacement are passed."""

    DEPRCATED_AND_REPLACEMENT_ARGUMENT = (
        "Received both deprecated argument %r and new replacement argument %r."
    )

    def __init__(self, deprecated: str, replacement: str) -> None:
        super().__init__(self.DEPRCATED_AND_REPLACEMENT_ARGUMENT, deprecated, replacement)


class MalformedDocstringSubstitutionError(SidusValueError):
    """Raised when a decorated docstring keeps a malformed substitution placeholder."""

    MALFORMED_SUBSTITUTION = (
        "Malformed docstring substitution in %s: %s. Expected the form '%%{key}s'."
    )

    def __init__(self, obj: object, fragments: Sequence[str]) -> None:
        name = getattr(obj, "__qualname__", None) or repr(obj)
        super().__init__(self.MALFORMED_SUBSTITUTION, name, ", ".join(fragments))


class ImageDimensionalityError(SidusValueError):
    """Raised when image properties do not describe a supported spatial dimensionality."""

    UNSUPPORTED_NDIM = (
        "Unsupported spatial dimensionality: %r. Supported dimensionality is 2 or 3."
    )

    def __init__(self, ndim: Any) -> None:
        super().__init__(self.UNSUPPORTED_NDIM, ndim)


class ChunkBatchSizeError(SidusValueError):
    """Raised when a chunked raster pass is asked to compute a non-positive batch of chunks."""

    NON_POSITIVE_BATCH_SIZE = "`batch_size` must be positive, got %r."

    def __init__(self, batch_size: Any) -> None:
        super().__init__(self.NON_POSITIVE_BATCH_SIZE, batch_size)


class LabelDtypeRangeError(SidusValueError):
    """Raised when label values do not fit the integer data type of a labels raster."""

    LABEL_OUT_OF_RANGE = (
        "Labels span %r to %r, which does not fit %s, whose range is %r to %r."
    )

    def __init__(self, low: Any, high: Any, dtype: Any) -> None:
        info = np.iinfo(dtype)
        super().__init__(self.LABEL_OUT_OF_RANGE, low, high, info.dtype, info.min, info.max)


class RasterShapeUndefinedError(SidusValueError):
    """Raised when a raster shape must be inferred from geometries that have no extent."""

    NO_EXTENT = "The geometries have no extent to infer a raster shape from; give `shape`."

    def __init__(self) -> None:
        super().__init__(self.NO_EXTENT)


class RasterGridInputError(SidusValueError):
    """Raised when an image cannot set the pixel grid geometries are rasterized onto.

    Raised for an image given beside a raster shape, an image given without the coordinate
    system its coordinates lie in, and an image that is not an Identity in that system.
    """

    SHAPE_AND_IMAGE = "Give `shape` or `image`, not both; `image` sets the raster shape."
    NO_COORDINATE_SYSTEM = "`image` needs the `coordinate_system` its coordinates lie in."
    NOT_IN_SYSTEM = (
        "`image` must carry an Identity transformation to %r, as an image queried in that "
        "coordinate system does; it carries %r."
    )
