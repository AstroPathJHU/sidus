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
    ChunkBatchSizeError,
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
    CompileIncompatibleComparisonError,
    CompileIncompatibleFilterError,
    CompileKindMismatchError,
    CompileLookUpError,
    InvalidDtypeError,
    MergeKeyTypeError,
    QueryCoordinationError,
    QueryMaskError,
    QueryMaskShapeError,
    QueryPlanTypeError,
)

__all__ = [
    "AlphaOrderError",
    "AlphaRangeError",
    "AnnotationTableLookupError",
    "AxesInputError",
    "ChunkBatchSizeError",
    "ColumnInputError",
    "CompileError",
    "CompileIncompatibleComparisonError",
    "CompileIncompatibleFilterError",
    "CompileKindMismatchError",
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
    "QueryPlanTypeError",
    "RNAAnalysisInputError",
    "SchemeNonNumericColumnError",
    "SidusTypeError",
    "SidusValueError",
]
