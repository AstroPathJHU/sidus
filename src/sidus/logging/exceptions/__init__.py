"""Package exceptions for sidus."""

from sidus.logging.exceptions._analysis import RNAAnalysisInputError
from sidus.logging.exceptions._element_lookup import (
    AnnotationTableLookupError,
    DataElementTypeError,
    DirectElementAssignmentError,
    ElementLookupError,
    InvalidElementRequestInputTypeError,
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
    "DataElementTypeError",
    "DirectElementAssignmentError",
    "ElementLookupError",
    "InvalidAstroPathSampleIDError",
    "InvalidElementRequestInputTypeError",
    "InvalidInputPathError",
    "MissingHighResImageError",
    "MissingLowResImageError",
    "RNAAnalysisInputError",
    "TableRegionKeyMismatchError",
]
