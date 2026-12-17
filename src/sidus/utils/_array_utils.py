"""Array utilities.

Awkward-field helpers read ragged ``obsm`` fields and compare their layouts.

The missing-value rule lives here. A dense read marks a missing entry with a mask and a
ragged read with a ``None`` element; a stored null or ``NaN`` is missing in either.
:func:`~.is_missing` finds missing entries in either form, :func:`~.fill_missing` fills each
``None`` or masked one and keeps a stored ``NaN``, :func:`~.mask_missing` makes chosen entries
missing, :func:`~.mask_nullable` does so for a series in its :func:`~.nullable_dtype`, and
:func:`~.fill_mask` turns a mask into the plain selection every consumer reads, each missing
entry ``False``.
"""

from collections.abc import Sequence
from typing import Any

import awkward as ak
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
from anndata import AnnData
from scipy.sparse import issparse, sparray, spmatrix

_STRINGS_PER_GATHER = 1 << 15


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


def is_uint64(dtype: Any) -> bool:
    """Whether ``dtype`` is the unsigned 64-bit integer, plain or nullable."""
    return dtype in (np.dtype(np.uint64), pd.UInt64Dtype())


def nullable_dtype(dtype: Any) -> pd.BooleanDtype | pd.Int64Dtype | pd.UInt64Dtype | None:
    """Return the nullable dtype a boolean or integer column takes to hold a missing entry.

    A boolean column becomes :class:`~pandas.BooleanDtype`, an unsigned 64-bit column
    :class:`~pandas.UInt64Dtype`, and any other integer column :class:`~pandas.Int64Dtype`, so
    its values stay exact where a missing entry would otherwise make it float. Any other
    dtype holds a missing entry as it is, and gives ``None``.
    """
    if pd.api.types.is_bool_dtype(dtype):
        return pd.BooleanDtype()
    if is_uint64(dtype):
        return pd.UInt64Dtype()
    return pd.Int64Dtype() if pd.api.types.is_integer_dtype(dtype) else None


def mask_nullable(
    values: pd.Series | dd.Series, missing: pd.Series | dd.Series | np.ndarray
) -> pd.Series | dd.Series:
    """Return the series ``values`` missing where ``missing`` is ``True``, lazy on dask.

    An integer or boolean series takes its :func:`~.nullable_dtype` first, so the values it
    keeps stay exact.
    """
    nullable = nullable_dtype(values.dtype)
    values = values if nullable is None else values.astype(nullable)
    return values.mask(missing)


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


def _holds_strings(elements: ak.Array) -> bool:
    """Return whether each of the flat ``elements`` is a string or ``None``.

    A bytestring field returns ``False`` and keeps the NumPy route, since Arrow builds text.
    """
    content = elements.type.content
    if isinstance(content, ak.types.OptionType):
        content = content.content
    return content.parameter("__array__") == "string"


def _gather_string_bytes(layout: ak.contents.ListArray) -> tuple[np.ndarray, np.ndarray]:
    """Return the offsets and bytes of the gathered strings in ``layout``.

    Bytes are copied :data:`~._STRINGS_PER_GATHER` strings at a time, so the gather index
    never spans every character.
    """
    starts = np.asarray(layout.starts.data, dtype=np.int64)
    lengths = np.asarray(layout.stops.data, dtype=np.int64) - starts
    content = np.asarray(layout.content.data)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    data = np.empty(offsets[-1], dtype=np.uint8)
    #
    for lo in range(0, len(lengths), _STRINGS_PER_GATHER):
        hi = min(lo + _STRINGS_PER_GATHER, len(lengths))
        base, end = offsets[lo], offsets[hi]
        index = np.arange(end - base, dtype=np.int64)
        index += np.repeat(starts[lo:hi] - (offsets[lo:hi] - base), lengths[lo:hi])
        data[base:end] = content[index]
    return offsets, data


def _string_bytes(layout: ak.contents.Content) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``int64`` offsets, from zero, and the bytes of a string ``layout``."""
    if isinstance(layout, ak.contents.ListArray):
        return _gather_string_bytes(layout)
    packed = layout.to_ListOffsetArray64()
    offsets = np.asarray(packed.offsets.data)
    data = np.asarray(packed.content.data)[offsets[0] : offsets[-1]]
    return (offsets - offsets[0] if offsets[0] else offsets), data


def _arrow_strings(elements: ak.Array) -> pd.api.extensions.ExtensionArray:
    """Return the flat string ``elements`` as an Arrow-backed array, ``None`` as NA."""
    validity, nulls = None, 0
    if elements.layout.is_option:
        present = np.logical_not(ak.to_numpy(ak.is_none(elements, axis=0)))
        nulls = len(present) - int(np.count_nonzero(present))
        if nulls:
            validity = pa.py_buffer(np.packbits(present, bitorder="little"))
        elements = ak.fill_none(elements, "", axis=0)
    offsets, data = _string_bytes(elements.layout)
    strings = pa.LargeStringArray.from_buffers(
        len(elements),
        pa.py_buffer(offsets),
        pa.py_buffer(np.ascontiguousarray(data)),
        validity,
        nulls,
    )
    return pd.array(strings, dtype="string[pyarrow]")


def _nullable_view(data: np.ndarray, missing: np.ndarray) -> pd.api.extensions.ExtensionArray:
    """Return ``data`` as a nullable array, NA where ``missing``, viewing it where it can.

    A boolean, integer, ``float32``, or ``float64`` array is wrapped read-only, without a copy,
    so no write through the result reaches the store ``data`` may view. A ``float16`` array is
    wrapped as a ``float32`` copy, which holds each of its values exactly, since pandas has no
    nullable ``float16``; any other dtype is copied.
    """
    if data.dtype == np.float16:
        return pd.arrays.FloatingArray(data.astype(np.float32), missing)
    if data.dtype.kind in "iu":
        masked = pd.arrays.IntegerArray
    elif data.dtype.kind == "b":
        masked = pd.arrays.BooleanArray
    elif data.dtype in (np.float32, np.float64):
        masked = pd.arrays.FloatingArray
    else:
        out = pd.array(data)
        out[missing] = pd.NA
        return out
    view = data.view()
    view.flags.writeable = False
    return masked(view, missing, copy=False)


def explode(
    values: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Series,
    counts: np.ndarray,
) -> np.ndarray | pd.api.extensions.ExtensionArray | pd.Series:
    """Return ``values`` with one entry per list element.

    A ragged field's lists flatten, each ``None`` element :data:`~pandas.NA`. A ragged boolean,
    integer, ``float32``, or ``float64`` field may share the store's own buffer; a ``float16``
    field widens to ``float32``, which holds each of its values exactly.

    Args:
        values: A ragged array, or a flat array whose entries each repeat across their list's
            elements.
        counts: Each list's length, as :func:`~.list_lengths` returns it.

    Returns:
        For a flat ``values``, its entries repeated, in its own type. For a ragged string field,
        an Arrow-backed :class:`~pandas.StringDtype` array. For a ragged numeric field, a
        read-only nullable array of its dtype, or a ``Float32`` copy for ``float16``.
    """
    if not isinstance(values, ak.Array):
        return values.repeat(counts)
    elements = ak.flatten(values, axis=1)
    if _holds_strings(elements):
        return _arrow_strings(elements)
    flat = ak.to_numpy(elements, allow_missing=True)
    return _nullable_view(np.ma.getdata(flat), is_missing(flat))


def read_through(
    values: ak.Array,
    indices: Sequence[ak.Array],
    slots: int | slice | Sequence[int] | None = None,
) -> ak.Array | np.ma.MaskedArray | pd.api.extensions.ExtensionArray:
    """Return the ragged ``values`` read through the per-row positions in ``indices``.

    The index arrays join along the list axis in the order given, and ``slots`` picks from the
    joined lists; each picked position reads its row's list of ``values``, in index order. A
    missing position, or an int or sequence slot past a row's end, reads as missing.

    Args:
        values: A ragged array with one list per row.
        indices: Ragged integer arrays of the same rows, each value a position in its row's
            list of ``values``.
        slots: The positions of the joined index lists to read, as an int, a slice, or a
            sequence of non-negative ints; ``None`` for every position.

    Returns:
        For an int ``slots``, one value per row, an Arrow-backed :class:`~pandas.StringDtype`
        array for a string field and otherwise a :class:`~numpy.ma.MaskedArray`. For any other
        ``slots``, an :class:`~awkward.Array` with one list per row.
    """
    # pylint infers awkward's dispatched functions as returning no array
    # pylint: disable=unsubscriptable-object
    joined = indices[0] if len(indices) == 1 else ak.concatenate(indices, axis=1)
    joined = ak.to_packed(joined)  # awkward cannot slice by a gathered optional index
    if slots is None or isinstance(slots, slice):
        return values[joined if slots is None else joined[:, slots]]
    picks = [slots] if isinstance(slots, int) else list(slots)
    joined = ak.pad_none(joined, max(picks, default=-1) + 1, axis=1)
    read = values[joined[:, picks]]
    if not isinstance(slots, int):
        return read
    first = ak.firsts(read, axis=1)
    return _arrow_strings(first) if _holds_strings(first) else ak.to_numpy(first)


def mark_through(
    values: ak.Array,
    indices: Sequence[ak.Array],
    slots: int | slice | Sequence[int] | None = None,
) -> ak.Array:
    """Return a mask in the list structure of ``values``, true at each record ``indices`` name.

    A record is marked when :func:`~.read_through` over the same ``indices`` and ``slots``
    reads it.

    Args:
        values: As for :func:`~.read_through`.
        indices: As for :func:`~.read_through`.
        slots: As for :func:`~.read_through`.

    Returns:
        A boolean :class:`~awkward.Array` with one list per row, as long as that row's list of
        ``values``.
    """
    positions = read_through(ak.local_index(values, axis=1), indices, slots)
    lengths = list_lengths(values)
    named = positions + (np.cumsum(lengths) - lengths)
    if isinstance(named, ak.Array):
        named = ak.to_numpy(ak.flatten(ak.drop_none(named), axis=None))
    mask = np.zeros(int(np.sum(lengths)), dtype=bool)
    mask[np.ma.compressed(named)] = True
    return ak.unflatten(mask, lengths)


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


def to_codes(
    values: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Series,
) -> np.ma.MaskedArray | ak.Array:
    """Return ``values`` as non-negative integer codes, one per distinct value.

    Each missing entry is masked. A ragged array keeps its lists, each missing element
    ``None``, and its strings are coded through Arrow.
    """
    if isinstance(values, ak.Array) and values.ndim > 1:
        lengths = list_lengths(values)
        return ak.unflatten(ak.from_numpy(to_codes(explode(values, lengths))), lengths)
    if isinstance(values, ak.Array):
        values = ak.to_numpy(values, allow_missing=True)
    masked = np.ma.isMaskedArray(values)
    codes, _ = pd.factorize(np.ma.getdata(values) if masked else values)
    hidden = np.ma.getmaskarray(values) if masked else False
    return np.ma.masked_array(codes, mask=hidden | (codes < 0))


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
