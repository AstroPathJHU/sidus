"""Package exceptions for sidus."""

from sidus.logging.exceptions._analysis import RNAAnalysisInputError
from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError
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
    CompileError,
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
    "CompileError",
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
    "SidusTypeError",
    "SidusValueError",
    "TableRegionKeyMismatchError",
]
