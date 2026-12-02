"""sidus logging exceptions."""

from pathlib import Path
from typing import ClassVar

from sidus.logging.exceptions._base_exceptions import SidusValueError
from sidus.logging.sidus_logging import sidus_logger


class InvalidInputPathError(TypeError):
    """Raised when an invalid input path is passed."""

    INVALID_INPUT_PATH = (
        "Invalid input path: %s of type %s. Input must be a boolean, Path or str."
    )

    def __init__(self, path: str | Path) -> None:
        sidus_logger.error(self.INVALID_INPUT_PATH, path, type(path))
        super().__init__(self.INVALID_INPUT_PATH % (path, type(path)))


class MissingLowResImageError(ValueError):
    """Raised when a low res image is missing for multiscale Visium."""

    MISSING_LOWRES_IMAGE = (
        "low resolution image is required for multiscale, but missing for sampleid: %s"
    )

    def __init__(self, sampleid: str) -> None:
        sidus_logger.error(self.MISSING_LOWRES_IMAGE, sampleid)
        super().__init__(self.MISSING_LOWRES_IMAGE % sampleid)


class MissingHighResImageError(ValueError):
    """Raised when a high res image is missing for multiscale Visium."""

    MISSING_HIRES_IMAGE = (
        "high resolution image is required for multiscale, but missing for sampleid: %s"
    )

    def __init__(self, sampleid: str) -> None:
        sidus_logger.error(self.MISSING_HIRES_IMAGE, sampleid)
        super().__init__(self.MISSING_HIRES_IMAGE % sampleid)


class InvalidAstroPathSampleIDError(ValueError):
    """Raised when an invalid sampleid is passed."""

    INVALID_SAMPLEID = (
        "Invalid sampleid: %s. SampleID must be convertable to integer for AstroPath loading"
    )

    def __init__(self, sampleid: str) -> None:
        sidus_logger.error(self.INVALID_SAMPLEID, sampleid)
        super().__init__(self.INVALID_SAMPLEID % sampleid)


class XOAOutputError(SidusValueError):
    """Raised when a Xenium Onboard Analysis (XOA) output cannot be loaded."""

    UNREADABLE_VERSION: ClassVar[str] = (
        "The XOA version could not be read from the manifest '%s'; found %r. The manifest "
        "must hold an 'analysis_sw_version' or a xeniumranger version of the form "
        "'xenium-<major>.<minor>.<patch>'."
    )
    UNSUPPORTED_VERSION: ClassVar[str] = (
        "The XOA output '%s' cannot be loaded: XOA version %s is below the oldest supported "
        "version, %s."
    )
    CELL_ID_MISMATCH: ClassVar[str] = (
        "The cells table files '%s' and '%s' disagree on their cell ids; both must list the "
        "same cells in the same order."
    )
    EMPTY_BOUNDARIES: ClassVar[str] = (
        "The boundary file '%s' holds no polygons, and a shapes element cannot be empty; turn "
        "its flag off to load the rest of the XOA output."
    )


class AlignedImageError(SidusValueError):
    """Raised when an image aligned to a Xenium sample cannot be loaded."""

    DUPLICATE_KIND: ClassVar[str] = (
        "The aligned image search in '%s' found more than one image of kind '%s': %s. Pin the "
        "image to load under that kind in 'aligned_images_kwargs_io'."
    )
    MALFORMED_ALIGNMENT: ClassVar[str] = (
        "The alignment file '%s' does not hold an affine matrix: it must be a 3 by 3 numeric "
        "matrix whose last row is [0, 0, 1] and whose linear part is invertible."
    )
    UNSUPPORTED_AXES: ClassVar[str] = (
        "The image '%s' has axes '%s' of shape %s, which are neither interleaved RGB, 'YXS' "
        "with three samples, nor channel-first, 'CYX'."
    )


class SamplesCsvError(SidusValueError):
    """Raised when a cell of a samples.csv cannot be read."""

    NOT_A_JSON_OBJECT: ClassVar[str] = (
        "The samples.csv cell of sample '%s' in column '%s' is not a JSON object. A column "
        "whose name ends in '_kwargs' or '_kwargs_io' holds a JSON object in each cell."
    )
