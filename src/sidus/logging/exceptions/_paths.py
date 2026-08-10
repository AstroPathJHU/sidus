"""sidus logging exceptions."""

from pathlib import Path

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
