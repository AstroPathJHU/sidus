"""Package exceptions for sidus."""

from sidus.logging.exceptions._analysis import RNAAnalysisInputError
from sidus.logging.exceptions._element_lookup import (
    AnnotationTableLookupError,
    DirectElementAssignmentError,
    ElementInputTypeError,
    ElementLookupError,
    ElementTypeError,
    TableRegionKeyMismatchError,
)
from sidus.logging.exceptions._misc import (
    ColumnInputError,
    CoordinateSystemError,
)
from sidus.logging.exceptions._paths import (
    AmbiguousPathError,
    InvalidAstroPathSampleIDError,
    InvalidInputPathError,
    MissingHighResImageError,
    MissingLowResImageError,
)

__all__ = [
    "AmbiguousPathError",
    "AnnotationTableLookupError",
    "ColumnInputError",
    "CoordinateSystemError",
    "DirectElementAssignmentError",
    "ElementInputTypeError",
    "ElementLookupError",
    "ElementTypeError",
    "InvalidAstroPathSampleIDError",
    "InvalidInputPathError",
    "MissingHighResImageError",
    "MissingLowResImageError",
    "RNAAnalysisInputError",
    "TableRegionKeyMismatchError",
]
