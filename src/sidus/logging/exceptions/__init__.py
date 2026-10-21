"""Package exceptions for sidus."""

from sidus.logging.exceptions._analysis import RNAAnalysisInputError
from sidus.logging.exceptions._base_exceptions import (
    OperationInputError,
    SidusTypeError,
    SidusValueError,
)
from sidus.logging.exceptions._element_lookup import (
    AnnotationTableLookupError,
    DirectElementAssignmentError,
    DirectTableDtypeMismatchError,
    ElementInputTypeError,
    ElementLookupError,
    ElementTypeError,
    InvalidTableNameConsistencyError,
    JoinResolutionError,
)
from sidus.logging.exceptions._misc import (
    ColumnInputError,
    CoordinateSystemError,
    ImageDimensionalityError,
    MalformedDocstringSubstitutionError,
)
from sidus.logging.exceptions._paths import (
    InvalidAstroPathSampleIDError,
    InvalidInputPathError,
    MissingHighResImageError,
    MissingLowResImageError,
)
from sidus.logging.exceptions._plotting import (
    AlphaOrderError,
    AlphaRangeError,
    AxesInputError,
    ImageCropTooSmallError,
    SchemeNonNumericColumnError,
)
from sidus.logging.exceptions._query import (
    CompileError,
    CompileLookUpError,
    InvalidDtypeError,
    MergeKeyTypeError,
    QueryCoordinationError,
    QueryMaskError,
    QueryMaskShapeError,
    QueryReturnFormError,
)

__all__ = [
    "AlphaOrderError",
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
    "ImageDimensionalityError",
    "InvalidAstroPathSampleIDError",
    "InvalidDtypeError",
    "InvalidInputPathError",
    "InvalidTableNameConsistencyError",
    "JoinResolutionError",
    "MalformedDocstringSubstitutionError",
    "MergeKeyTypeError",
    "MissingHighResImageError",
    "MissingLowResImageError",
    "OperationInputError",
    "QueryCoordinationError",
    "QueryMaskError",
    "QueryMaskShapeError",
    "QueryReturnFormError",
    "RNAAnalysisInputError",
    "SchemeNonNumericColumnError",
    "SidusTypeError",
    "SidusValueError",
]
