"""Utilities for interacting with :class:`~spatialdata.SpatialData`."""

from re import compile as re_compile

from sidus.shared._constants import DCONST, SIDUSCONST
from sidus.shared.utils._utils import _as_list, _join_list


def sidus_element_label(
    sampleid: str | int | None,
    element_label: str,
    sample_label: str | None = None,
) -> str:
    """Generalize element label creation."""
    sampleid = str(sampleid) if sampleid is not None else None
    if sample_label is not None:
        if isinstance(sample_label, bool):
            return _join_list(SIDUSCONST.SAMPLE_LABEL, sampleid, element_label)
        return _join_list(sample_label, sampleid, element_label)
    return _join_list(sampleid, element_label)


def _validate_lookup_elements(
    output: list,
    element_name: str,
    label: str | None,
    sampleid: str | int | None,
    expected: int | None,
) -> list:
    """Validate the output of a lookup function for a given element type."""
    output = _as_list(output)
    #
    if expected is None or expected is False:
        return output
    #
    if len(output) == 0:
        msg = (
            f"Could not find any matching elements for"
            f" (label: {label}, sampleid: {sampleid}) in {element_name}"
        )
        raise ValueError(msg)
    #
    if expected is True:
        return output
    #
    if not isinstance(expected, int):
        msg = f"'expected' must be None, bool, or int, got {type(expected)}"
        raise TypeError(msg)
    #
    if len(output) != expected:
        msg = (
            f"Expected {expected} elements, but found {len(output)} elements: "
            f"{output} (label: {label}, sampleid: {sampleid}) in "
            f"{element_name}"
        )
        raise ValueError(msg)
    #
    return output


def lookup_element(
    element,
    label: str | None = None,
    sampleid: str | int | None = None,
    expected: int | None = None,
    *,
    exclusive_label: bool = False,
) -> list:
    """Lookup element keys by full name, suffix-like label, and/or sampleid.

    Elements are assumed to follow a naming scheme like
    sampleid_<sampleid>_<label> (e.g., sampleid_1_image,
    sampleid_1_annotations, sampleid_1_cell_geoms)

    Args:
        element: The spatial data element to perform the lookup on
            (EX: 'images', 'shapes', 'tables') or a list of keys.
        label: Either a full key or the suffix-like label to search for.
        sampleid: A specific sampleid to lookup. This will be used to find
            as a prefix with or without a prepending "sampleid _ ".
        exclusive_label: If True, the label must be included in the
            element key with no additional characters (other than the sampleid
            prefix if sampleid is provided).
        expected: If provided, will check the number of matching elements to
            the expected number or throw an error. ``True`` evaluates to any.

    Returns:
        A list of all matching keys.
    """
    element_name = type(element).__name__
    validation_args = (element_name, label, sampleid, expected)
    #
    keys = list(element.keys()) if not isinstance(element, list) else element
    #
    if label is None and sampleid is None:
        msg = (
            f"Either 'element label' or 'sampleid' must be provided"
            f" for lookup in {element_name}."
        )
        raise ValueError(msg)
    #
    if label is not None and not isinstance(label, str):
        msg = f"Lookup element label must be a string, got {type(label)}"
        raise TypeError(msg)
    #
    if sampleid is not None and not isinstance(sampleid, (str, int)):
        msg = f"Lookup sampleid must be a string or int, got {type(sampleid)}"
        raise TypeError(msg)

    sampleid = str(sampleid) if sampleid is not None else None
    #
    if label is not None and label in keys:
        return _validate_lookup_elements(label, *validation_args)
    #
    if label and sampleid and f"{sampleid}_" not in label:
        #
        preferred = _join_list(sampleid, label)
        if preferred in keys:
            return _validate_lookup_elements(preferred, *validation_args)
        #
        preferred = _join_list(SIDUSCONST.SAMPLE_LABEL, sampleid, label)
        if preferred in keys:
            return _validate_lookup_elements(preferred, *validation_args)
    #
    sample_pattern = ""
    if sampleid is not None:
        sample_pattern = _join_list(
            f"^(?:{SIDUSCONST.SAMPLE_LABEL}",
            f")?{sampleid}{DCONST.LABEL_SPACER}",
        )
    #
    search_str = sample_pattern
    #
    if label is not None:
        search_str = _join_list(
            sample_pattern, f"{label}$", sep=f".*{DCONST.LABEL_SPACER}"
        )
    #
    matched_elements = list(filter(re_compile(search_str).match, keys))
    #
    if matched_elements or exclusive_label:
        return _validate_lookup_elements(matched_elements, *validation_args)
    #
    if sampleid is not None:
        return _validate_lookup_elements(
            list(filter(re_compile(sample_pattern).match, keys)),
            *validation_args,
        )
    #
    return _validate_lookup_elements([], *validation_args)
