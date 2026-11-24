"""Array utilities.

Awkward-field helpers read ragged ``obsm`` fields and compare their layouts.

The missing-value rule lives here. A dense read marks a missing entry with a mask and a
ragged read with a ``None`` element; a stored null or ``NaN`` is missing in either.
:func:`~.is_missing` finds missing entries in either form, :func:`~.fill_missing` fills
each ``None`` or masked one and keeps a stored ``NaN``, :func:`~.mask_missing` makes
chosen entries missing, and :func:`~.fill_mask` turns a mask into the plain selection
every consumer reads, each missing entry ``False``.
"""

from collections.abc import Sequence
from typing import Any

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import issparse, sparray, spmatrix


def _awkward_mask_like(
    array: ak.Array, field: str | None = None, *, include: bool = True
) -> ak.Array:
    """Return a boolean mask with the same ragged shape as awkward rows.

    Args:
        array: The awkward array to create a mask for.
        field: The field to use for the mask. If None, the mask will be created
            for the entire array.
        include: If True, the mask will be True for all elements. If False, the
            mask will be False for all elements.

    Returns:
        A boolean mask with the same ragged shape as the input array.
    """
    op = np.ones_like if include else np.zeros_like
    if field is not None:
        return op(array[field], dtype=bool)
    return op(array, dtype=bool)


def _validate_awkward_field(array: ak.Array, field: str) -> None:
    """Raise if ``field`` is not present in the Awkward array.

    Args:
        array: The Awkward array to validate.
        field: The field to validate.

    Raises:
        KeyError: If the field is not present in the Awkward array.
    """
    if field is not None and field in ak.fields(array):
        return
    msg = f"Invalid Awkward field {field!r}. Expected one of {ak.fields(array)!r}."
    raise KeyError(msg)


def _get_awkward_field_from_iter(
    field: str | list[str], table: AnnData | None = None, array: ak.Array | None = None
) -> ak.Array:
    """Get the awkward field from a table.obsm field or an array.

    Args:
        field: The field to get from the awkward array. Can be a string or a list
            of strings for nested fields.
        table: The AnnData table to get the field from.
        array: The awkward array to get the field from.

    Returns:
        The awkward array with the requested field.

    Raises:
        ValueError: If both table and array are provided or if neither is provided.
        KeyError: If the field is not found in the table.obsm or array.
        KeyError: If the field is not found in the nested fields of the awkward array.
    """
    if (table is array is None) or (table is not None and array is not None):
        msg = "Must provide either a table or an array, but not both."
        raise ValueError(msg)
    #
    to_validate = field.split(":") if isinstance(field, str) else list(field)
    #
    if array is not None:
        _validate_awkward_field(array, to_validate[0])
        obsm_field = array[to_validate[0]]
    elif to_validate[0] in table.obsm:
        obsm_field = table.obsm[to_validate[0]]
    else:
        msg = (
            f"Invalid Awkward field {field!r}. Field was not found in "
            f"table.obsm. Available fields: {list(table.obsm.keys())!r}."
        )
        raise KeyError(msg)
    #
    if len(to_validate) == 1:
        return obsm_field
    #
    for group in to_validate[1:]:
        _validate_awkward_field(obsm_field, group)
        obsm_field = obsm_field[group]
    #
    return obsm_field


def _check_awkward_compatibility(array_fields: Sequence[ak.Array]) -> bool:
    """Whether every ragged ``array`` has the same jagged layout.

    Two obsm arrays under different names combine element-wise whenever
    their rows line up -- per-element annotations of one neighbour list,
    say. Names are not the question, layouts are, so this compares the
    layouts rather than assuming a shared name implies a shared shape.

    Compared against the schema, and against ``offsets`` where both are
    ``ListOffsetArray``, which is the layout itself rather than a summary
    of it. A table that diverges from the schema still fails at execution,
    where awkward reports it as "cannot broadcast nested list".
    """
    layouts = [ak.to_layout(array) for array in array_fields]
    if all(isinstance(layout, ak.contents.ListOffsetArray) for layout in layouts):
        first = np.asarray(layouts[0].offsets)
        return all(np.array_equal(first, np.asarray(other.offsets)) for other in layouts[1:])
    #
    counts = [ak.to_numpy(ak.num(array)) for array in array_fields]
    return all(np.array_equal(counts[0], other) for other in counts[1:])


def is_missing(data: Any) -> np.ndarray | ak.Array:
    """Return where ``data`` is missing: a null or ``NaN`` value, or a masked entry.

    A ragged read is missing at each ``None`` or ``NaN`` element.
    """
    if isinstance(data, ak.Array):
        return ak.is_none(ak.nan_to_none(data), axis=-1)
    if isinstance(data, pd.api.extensions.ExtensionArray):
        return np.asarray(pd.isna(data))
    return np.ma.getmaskarray(data) | pd.isna(np.ma.getdata(data))


def fill_missing(data: Any, value: Any) -> np.ndarray | ak.Array:
    """Return ``data`` with ``value`` at each ``None`` element or masked entry.

    A stored ``NaN`` is kept, so a plain array passes through unchanged.
    """
    if isinstance(data, ak.Array):
        return ak.fill_none(data, value)
    return np.ma.filled(data, value)


def mask_missing(data: Any, missing: Any) -> np.ma.MaskedArray | ak.Array:
    """Return ``data`` made missing where ``missing`` is ``True``.

    A ragged read takes ``None`` there; a dense read is masked there.
    """
    if isinstance(data, ak.Array):
        return ak.mask(data, ~missing)
    return np.ma.masked_array(data, mask=missing)


def fill_mask(mask: Any) -> np.ndarray | ak.Array:
    """Return ``mask`` as the plain boolean selection it makes, each missing entry ``False``.

    Every place a mask is consumed, to keep rows, cut a table, or select elements, reads it
    through this rule, so a missing entry selects nothing.

    Args:
        mask: A mask in the shape it was read in: a boolean :class:`~numpy.ndarray`, a
            boolean :class:`~numpy.ma.MaskedArray` whose masked entries are missing, or an
            :class:`~awkward.Array` that may carry ``None`` elements.

    Returns:
        A boolean :class:`~awkward.Array` for a ragged mask, otherwise a boolean
        :class:`~numpy.ndarray`.
    """
    return (
        ak.fill_none(mask, value=False)
        if isinstance(mask, ak.Array)
        else np.asarray(np.ma.filled(mask, fill_value=False), dtype=bool)
    )


def list_lengths(values: ak.Array) -> np.ndarray:
    """Return the length of each list in the ragged ``values``, ``0`` for a ``None`` list."""
    return ak.to_numpy(ak.fill_none(ak.num(values, axis=1), 0))


def explode(
    values: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Series,
    counts: np.ndarray,
) -> np.ndarray | pd.api.extensions.ExtensionArray | pd.Series:
    """Return ``values`` with one entry per list element.

    Args:
        values: A ragged array, flattened into a nullable
            :class:`~pandas.api.extensions.ExtensionArray` with each ``None`` element
            ``NA``; or a flat array, each entry repeated across its list's elements.
        counts: Each list's length, as :func:`~.list_lengths` returns it.
    """
    if not isinstance(values, ak.Array):
        return values.repeat(counts)
    flat = ak.to_numpy(ak.flatten(values, axis=1), allow_missing=True)
    out = pd.array(np.ma.getdata(flat))
    out[np.ma.getmaskarray(flat)] = pd.NA
    return out


def to_masked_numeric(
    values: (
        ak.Array
        | np.ndarray
        | pd.api.extensions.ExtensionArray
        | pd.Series
        | spmatrix
        | sparray
    ),
) -> np.ma.MaskedArray | ak.Array | spmatrix | sparray:
    """Return ``values`` as a numeric array, each missing entry masked.

    A ragged array keeps its lists, each missing element ``None``; a sparse matrix is
    returned as stored. A floating array widens to ``float64``, so a large sum keeps its
    precision. A non-numeric array, such as strings or categories, becomes ``int8`` zeros
    masked where it is missing, keeping only where it is present.
    """
    if issparse(values):
        return values
    if isinstance(values, pd.Series):
        values = values.array
    if isinstance(values, ak.Array) and values.ndim > 1:
        elements = to_masked_numeric(ak.flatten(values, axis=1))
        return ak.unflatten(ak.from_numpy(elements), list_lengths(values))
    if isinstance(values, ak.Array):
        values = ak.to_numpy(values, allow_missing=True)
    elif isinstance(values, pd.api.extensions.ExtensionArray):
        dtype = getattr(values.dtype, "numpy_dtype", None)
        data = (
            np.zeros(len(values), dtype=np.int8)
            if dtype is None
            else values.to_numpy(dtype=dtype, na_value=0)
        )
        values = np.ma.masked_array(data, mask=is_missing(values))
    masked = mask_missing(values, is_missing(values))
    dtype = np.ma.getdata(masked).dtype
    if np.issubdtype(dtype, np.floating):
        return masked.astype(np.float64)  # pylint: disable=no-member
    if dtype.kind not in "biu":
        zeros = np.zeros(masked.shape, dtype=np.int8)
        return np.ma.masked_array(zeros, mask=np.ma.getmaskarray(masked))
    return masked


def _operands_align(left: ak.Array | np.ndarray, right: ak.Array | np.ndarray) -> bool:
    """Return whether two evaluated reads can combine element-wise."""
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        try:
            np.broadcast_shapes(np.shape(left), np.shape(right))
        except ValueError:
            return False
        return True
    #
    if isinstance(left, ak.Array) and isinstance(right, ak.Array):
        return _check_awkward_compatibility([left, right])
    #
    ragged, flat = (left, right) if isinstance(left, ak.Array) else (right, left)
    return np.ndim(flat) == 0 or (np.ndim(flat) == 1 and len(flat) == len(ragged))
