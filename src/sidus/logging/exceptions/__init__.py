"""Package exceptions for sidus."""

from sidus.logging.exceptions._analysis import RNAAnalysisInputError
from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError
from sidus.logging.exceptions._element_lookup import (
    AnnotationTableLookupError,
    DirectElementAssignmentError,
    DirectTableDtypeMismatchError,
    ElementInputTypeError,
    ElementLookupError,
    ElementTypeError,
)
from sidus.logging.exceptions._misc import (
    ColumnInputError,
    CoordinateSystemError,
    MalformedDocstringSubstitutionError,
)
from sidus.logging.exceptions._paths import (
    InvalidAstroPathSampleIDError,
    InvalidInputPathError,
    MissingHighResImageError,
    MissingLowResImageError,
)
from sidus.logging.exceptions._plotting import (
    AlphaRangeError,
    AxesInputError,
    ImageCropTooSmallError,
    SchemeNonNumericColumnError,
)
from sidus.logging.exceptions._query import CompileError, CompileLookUpError, InvalidDtypeError

__all__ = [
    "AlphaRangeError",
    "AnnotationTableLookupError",
    "AxesInputError",
    "ColumnInputError",
    "CompileError",
    "CompileLookUpError",
    "CoordinateSystemError",
    "DirectElementAssignmentError",
    "DirectTableDtypeMismatchError",
    "ElementInputTypeError",
    "ElementLookupError",
    "ElementTypeError",
    "ImageCropTooSmallError",
    "InvalidAstroPathSampleIDError",
    "InvalidDtypeError",
    "InvalidInputPathError",
    "MalformedDocstringSubstitutionError",
    "MissingHighResImageError",
    "MissingLowResImageError",
    "RNAAnalysisInputError",
    "SchemeNonNumericColumnError",
    "SidusTypeError",
    "SidusValueError",
]
