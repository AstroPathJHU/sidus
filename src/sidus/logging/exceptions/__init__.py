"""Package exceptions for sidus."""

from sidus.logging.exceptions._analysis import RNAAnalysisInputError
from sidus.logging.exceptions._element_lookup import (
    AnnotationTableLookupError,
    ElementLookupError,
    TableRegionKeyMismatchError,
)
from sidus.logging.exceptions._misc import (
    ColumnInputError,
    CoordinateSystemError,
)
from sidus.logging.exceptions._paths import (
    InvalidAstroPathSampleIDError,
    InvalidInputPathError,
    MissingHighResImageError,
    MissingLowResImageError,
)

__all__ = [
    "AnnotationTableLookupError",
    "ColumnInputError",
    "CoordinateSystemError",
    "ElementLookupError",
    "InvalidAstroPathSampleIDError",
    "InvalidInputPathError",
    "MissingHighResImageError",
    "MissingLowResImageError",
    "RNAAnalysisInputError",
    "TableRegionKeyMismatchError",
]
