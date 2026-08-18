"""Utilities for interacting with :class:`~spatialdata.SpatialData`."""

from collections.abc import Mapping
from re import compile as re_compile
from re import escape as re_escape

from sidus.shared._constants import DCONST, SIDUSCONST
from sidus.utils._utils import _as_list


def sidus_element_label(
    sampleid: str | int | None,
    element_label: str,
    sample_label: str | bool | None = None,  # noqa: FBT001
) -> str:
    """Generalize element label creation.

    Args:
        sampleid: The sample identifier to prefix the element label with, if any.
        element_label: The base element label (EX: 'image', 'shapes').
        sample_label: Controls the optional prefix placed before ``sampleid``.
            ``None`` or ``False`` omits the prefix. ``True`` uses
            :attr:`SIDUSCONST.SAMPLE_LABEL`. A string uses that value as the
            prefix.

    Returns:
        The joined element label, e.g. ``sampleid_1_image``.
    """
    sampleid = str(sampleid) if sampleid is not None else None
    if sample_label is None or sample_label is False:
        return f"{sampleid}{DCONST.LABEL_SPACER}{element_label}"
    if sample_label is True:
        return DCONST.LABEL_SPACER.join((SIDUSCONST.SAMPLE_LABEL, sampleid, element_label))
    return DCONST.LABEL_SPACER.join((sample_label, sampleid, element_label))


def _validate_lookup_element_input(
    element_name: str, label: str | None = None, sampleid: str | int | None = None
) -> None:
    """Validates the input to lookup element."""
    if label is None and sampleid is None:
        msg = (
            "Either element 'label' or 'sampleid' must "
            f"be provided for lookup in '{element_name}'."
        )
        raise ValueError(msg)
    #
    if label is not None and not isinstance(label, str):
        msg = (
            "Lookup element 'label' must be a string, got "
            f"expected 'label' of '{label}' with type '{type(label)}'"
        )
        raise TypeError(msg)
    #
    if sampleid is not None and not isinstance(sampleid, (str, int)):
        msg = (
            "Lookup element 'sampleid' must be a string or int, got "
            f"expected 'sampleid' of '{sampleid}' with type '{type(sampleid)}'"
        )
        raise TypeError(msg)


def _validate_lookup_elements(
    output: list,
    element_name: str,
    label: str | None,
    sampleid: str | int | None,
    *,
    expected: int | bool | None,
) -> list:
    """Validate the output of a lookup function for a given element type."""
    output = _as_list(output)
    #
    if expected is None or expected is False:
        return output
    #
    if not output:
        msg = (
            "Could not find any matching elements for"
            f" 'label': '{label}', 'sampleid': '{sampleid}' in '{element_name}'"
        )
        raise ValueError(msg)
    #
    if expected is True:
        return output
    #
    if not isinstance(expected, int):
        msg = f"'expected' must be None, bool, or int, got '{type(expected)}'"
        raise TypeError(msg)
    #
    if len(output) != expected:
        msg = (
            f"Expected '{expected}' elements, but found '{len(output)}' elements: "
            f"{output} 'label': '{label}', 'sampleid': '{sampleid}' in '{element_name}'"
        )
        raise ValueError(msg)
    #
    return output


def lookup_element(
    element: list[str] | Mapping[str],
    label: str | None = None,
    sampleid: str | int | None = None,
    *,
    expected: int | bool | None = None,
    exclusive_label: bool = True,
) -> list:
    """Lookup element keys by full name, suffix-like label, and/or sampleid.

    Elements are assumed to follow a naming scheme like
    sampleid_<sampleid>_<label> (e.g., sampleid_1_image,
    sampleid_1_annotations, sampleid_1_cell_geoms).

    The lookup will attempt to find the best match for the provided label and
    sampleid. In broad strokes the ``sampleid`` is an optional prefix that
    may or may not be in the element key. The ``label`` can also be optional
    by setting exclusive_label to ``False``, but the default is for the
    label to be required in the element key. The function will return all
    matching keys that meet the criteria.

    Search order is as follows:

        1. If a full key is provided as the label, it will be returned as the
           sole match regardless of the sampleid.
        2. If a suffix-like label is provided, the function will search for
           keys that end with the label, optionally prefixed by the sampleid.
        3. If no label is provided, the function will search for keys that
           start with the sampleid.

    Args:
        element: The :class:`~spatialdata.SpatialData` element to perform the lookup on
            (EX: 'images', 'shapes', 'tables') or a list of keys.
        label: Either a full key or the suffix-like label to search for. Set
            ``exclusive_label`` to ``True`` to require the label in the
            element key with no trailing characters. ``label`` is treated as
            a regular-expression fragment (e.g. ``.`` matches any character),
            unlike ``sampleid`` which is matched literally.
        sampleid: A specific sampleid to lookup. This will be used to find
            keys that start with the sampleid, optionally followed by a
            "sampleid _ " prefix. The sampleid is optional if the label is a
            full key. Since valid :class:`~spatialdata.SpatialData` names
            only contain ``[A-Za-z0-9_.-]``, ``sampleid`` is matched
            literally (any ``.`` it contains is escaped before being used
            in the lookup regular expression).
        expected: If provided and is an integer, will check the number of
            matching elements to the expected number or throw an error.
            ``True`` evaluates to any and ``False`` or ``None`` evaluates
            to no check.
        exclusive_label: If ``True``, the label must be included in the
            element key with no additional trailing characters (matches are
            preferred to have the "sampleid" prefix if provided). If ``False``
            the label does not need to be included in the element key, and
            the search will return all keys that match the sampleid prefix.

    Returns:
        If no matches are found, an empty list will be returned unless
        ``expected`` is provided, in which case an error will be raised.
        If one or multiple matches are found, all will be returned, again
        validated against the ``expected`` argument if provided.

    Examples:
        >>> images = {"sampleid_1_image": "image1", "sampleid_2_image": "image2"}
        >>> lookup_element(images, label="image")
        ['sampleid_1_image', 'sampleid_2_image']
        >>> lookup_element(images, label="image", sampleid=1)
        ['sampleid_1_image']
        >>> lookup_element(images, label="image", sampleid=1, expected=1)
        ['sampleid_1_image']
        >>> lookup_element(images, label="image", sampleid=3, exclusive_label=False)
        []

    Raises:
        ValueError: If neither ``label`` nor ``sampleid`` is provided.
        TypeError: If the provided label is not a string.
        TypeError: If the provided sampleid is not a string or integer.
        ValueError: If no matching elements are found and ``expected`` is
            not ``None`` or ``False``.
        ValueError: If the number of matching elements does not match the
            expected number when ``expected`` is an integer.
    """
    element_name = type(element).__name__
    validation_args = (element_name, label, sampleid)
    #
    keys = list(element.keys()) if not isinstance(element, list) else element
    #
    _validate_lookup_element_input(element_name, label, sampleid)
    sampleid = str(sampleid) if sampleid is not None else None
    #
    if label is not None and label in keys:
        return _validate_lookup_elements(label, *validation_args, expected=expected)
    #
    if label and sampleid and f"{sampleid}_" not in label:
        #
        preferred = f"{sampleid}{DCONST.LABEL_SPACER}{label}"
        if preferred in keys:
            return _validate_lookup_elements(preferred, *validation_args, expected=expected)
        #
        preferred = DCONST.LABEL_SPACER.join((SIDUSCONST.SAMPLE_LABEL, sampleid, label))
        if preferred in keys:
            return _validate_lookup_elements(preferred, *validation_args, expected=expected)
    #
    sample_pattern = ""
    if sampleid is not None:
        sample_pattern = DCONST.LABEL_SPACER.join(
            (
                f"^(?:{SIDUSCONST.SAMPLE_LABEL}",
                f")?{re_escape(sampleid)}{DCONST.LABEL_SPACER}",
            )
        )
    #
    search_str = sample_pattern
    #
    if label is not None:
        search_str = f"{sample_pattern}.*{DCONST.LABEL_SPACER}{label}$"
    #
    matched_elements = list(filter(re_compile(search_str).match, keys))
    #
    if matched_elements or (exclusive_label and label is not None):
        return _validate_lookup_elements(matched_elements, *validation_args, expected=expected)
    #
    if sampleid is not None:
        return _validate_lookup_elements(
            list(filter(re_compile(sample_pattern).match, keys)),
            *validation_args,
            expected=expected,
        )
    #
    return _validate_lookup_elements([], *validation_args, expected=expected)
