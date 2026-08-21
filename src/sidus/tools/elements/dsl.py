"""Programmatic constructors for SpatialData element requests.

Each factory builds one element request directly and is used by public entry points to
select elements without going through raw grammar. :func:`~.element_request` is the
type-agnostic constructor, and the typed helpers :func:`~.image`, :func:`~.label`,
:func:`~.shape`, :func:`~.point`, and :func:`~.table` build requests for one element
type. Normalizing raw selection grammar -- strings, mappings, sequences -- is a
separate concern, owned by :class:`~.ElementRequestNormalizer`.
"""

import anndata
import dask.dataframe
import geopandas
import xarray

from sidus.shared._docs import _docstring
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import (
    DirectElementRequest,
    ElementRequest,
    is_direct_element_input,
)
from sidus.tools.elements._types import DataElementType


@_docstring.interpd
def element_request(
    element_type: str,
    element_id: ElementType | int | str | None = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    *,
    coordinate_system: str | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create a request for elements from a :class:`~spatialdata.SpatialData` instance.

    The convenience helper creates requests to retrieve spatial elements and tables
    from, or dynamically add them to, a :class:`~spatialdata.SpatialData` instance.
    This interface provides uniform language for selecting elements across the package.
    The typed DSL helper functions (:func:`~.image`, :func:`~.shape`, etc.) can be used
    to create typed requests on input. Raw grammar is also accepted as input with
    accepted shapes defined by the entry points that support them. Requests are
    resolved to their target element or elements using the ``element_type``,
    ``element_id``, ``name``, and ``sampleid`` inputs.

    Args:
        element_type: One of "images", "labels", "shapes", "points", or "tables".
            Determines how the requested element is looked up and processed.
        element_id: Key, suffix, identifier, or direct element that
            :class:`~spatialdata.SpatialData` supports, such as a
            :class:`~xarray.DataArray` or :class:`~geopandas.GeoDataFrame`.
        %{request_sampleid}s
        %{request_name}s
        %{request_coordinate_system}s
        %{request_config_kwargs}s

    Returns:
        A normalized :class:`~.ElementRequest`, or a :class:`~.DirectElementRequest`
        for direct element objects, to be resolved against a
        :class:`~spatialdata.SpatialData` instance during processing.

    Raises:
        ValueError: If ``element_type`` is missing or does not resolve to a supported
            element type.

    %{element_config_note}s

    Examples:
        Request the ``hires`` image for sample ``A`` and add it to a resolver:

        .. code-block:: python

            request = element_request("images", "hires", sampleid="A", channels="DAPI")
            resolver.add_request(request)

    .. seealso::

        The typed DSL helpers :func:`~.image`, :func:`~.shape`, :func:`~.point`,
        :func:`~.label`, and :func:`~.table`.

        Details on internal implementations:

            - :class:`~.ElementRequest` and :class:`~.DirectElementRequest` for how
              request arguments are normalized and validated.
            - :class:`~.BaseElement` and its subclasses for the resolved element
              configuration.
    """
    if is_direct_element_input(element_id):
        request = DirectElementRequest(
            element_type=element_type,
            element=element_id,
            sampleid=sampleid,
            name=name,
            coordinate_system=coordinate_system,
            kwargs=kwargs,
        )
    else:
        if coordinate_system is not None:
            kwargs["coordinate_system"] = coordinate_system
        request = ElementRequest(
            element_type=element_type,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            **kwargs,
        )
    if request.element_type is None:
        msg = (
            "'element_type' must be provided to create an element request."
            f"Got {element_type} with type {type(element_type).__name__}."
        )
        raise ValueError(msg)
    return request


@_docstring.interpd
def image(
    element_id: xarray.DataArray | xarray.DataTree | int | str | None = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    *,
    coordinate_system: str | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create a request for an image from a :class:`~spatialdata.SpatialData` instance.

    Create a request for an image from, or dynamically add one to, a
    :class:`~spatialdata.SpatialData` instance during a workflow. Requests are resolved
    to their target element using the ``element_id``, ``name``, and ``sampleid`` inputs
    to the element or elements that they reference.

    Args:
        element_id: Key, suffix, identifier, :class:`~xarray.DataArray`, or
            :class:`~xarray.DataTree` that :class:`~spatialdata.SpatialData` supports.
        %{request_sampleid}s
        %{request_name}s
        %{request_coordinate_system}s
        **kwargs: Additional configuration for how the image should be handled during
            processing, including the supported element properties (``bbox``,
            ``scale``, ``channels``, ``use_autofluorescence``, etc.).

    %{element_config_note}s

    Examples:
        Request the ``hires`` image for sample ``A`` with a channel selection:

        >>> request = image("hires", sampleid="A", channels="DAPI")
        >>> request.element_id
        'hires'
    """
    return element_request(
        DataElementType.IMAGES,
        element_id,
        sampleid,
        name,
        coordinate_system=coordinate_system,
        **kwargs,
    )


@_docstring.interpd
def label(
    element_id: xarray.DataArray | xarray.DataTree | int | str | None = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    *,
    coordinate_system: str | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create a request for a label image from a :class:`~spatialdata.SpatialData` instance.

    Create a request for a label image from, or dynamically add one to, a
    :class:`~spatialdata.SpatialData` instance during a workflow. Requests are resolved
    to their target element using the ``element_id``, ``name``, and ``sampleid`` inputs
    to the element or elements that they reference.

    Args:
        element_id: Key, suffix, identifier, :class:`~xarray.DataArray`, or
            :class:`~xarray.DataTree` that :class:`~spatialdata.SpatialData` supports.
        %{request_sampleid}s
        %{request_name}s
        %{request_coordinate_system}s
        **kwargs: Additional configuration for how the label image should be handled
            during processing, including the supported element properties (``bbox``,
            ``scale``, etc.).

    %{element_config_note}s

    Examples:
        Request the ``nuclei`` label image at the full-resolution scale:

        >>> request = label("nuclei", scale=0)
        >>> request.element_id
        'nuclei'
    """
    return element_request(
        DataElementType.LABELS,
        element_id,
        sampleid,
        name,
        coordinate_system=coordinate_system,
        **kwargs,
    )


@_docstring.interpd
def shape(
    element_id: geopandas.GeoDataFrame | int | str | None = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    *,
    coordinate_system: str | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create a request for shapes from a :class:`~spatialdata.SpatialData` instance.

    Create a request for a shapes element from, or dynamically add one to, a
    :class:`~spatialdata.SpatialData` instance during a workflow. Requests are resolved
    to their target element using the ``element_id``, ``name``, and ``sampleid`` inputs
    to the element or elements that they reference.

    Args:
        element_id: Key, suffix, identifier, or :class:`~geopandas.GeoDataFrame` that
            :class:`~spatialdata.SpatialData` supports.
        %{request_sampleid}s
        %{request_name}s
        %{request_coordinate_system}s
        **kwargs: Additional configuration for how the shapes should be handled during
            processing, including the supported element properties (``bbox``, etc.) and
            query keys (``column``, ``where``, etc.) for tables annotating the shapes.

    %{element_config_note}s

    Examples:
        Request the ``cell_boundaries`` shapes colored by an annotation column:

        >>> request = shape("cell_boundaries", column="phenotype")
        >>> request.element_id
        'cell_boundaries'
    """
    return element_request(
        DataElementType.SHAPES,
        element_id,
        sampleid,
        name,
        coordinate_system=coordinate_system,
        **kwargs,
    )


@_docstring.interpd
def point(
    element_id: dask.dataframe.DataFrame | int | str | None = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    *,
    coordinate_system: str | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create a request for points from a :class:`~spatialdata.SpatialData` instance.

    Create a request for a points element from, or dynamically add one to, a
    :class:`~spatialdata.SpatialData` instance during a workflow. Requests are resolved
    to their target element using the ``element_id``, ``name``, and ``sampleid`` inputs
    to the element or elements that they reference.

    Args:
        element_id: Key, suffix, identifier, or :class:`~dask.dataframe.DataFrame`
            that :class:`~spatialdata.SpatialData` supports.
        %{request_sampleid}s
        %{request_name}s
        %{request_coordinate_system}s
        **kwargs: Additional configuration for how the points should be handled during
            processing, including the supported element properties (``bbox``, etc.) and
            query keys (``column``, ``where``, etc.) for tables annotating the points.

    %{element_config_note}s

    Examples:
        Request the ``transcripts`` points for sample ``A``:

        >>> request = point("transcripts", sampleid="A")
        >>> request.element_id
        'transcripts'
    """
    return element_request(
        DataElementType.POINTS,
        element_id,
        sampleid,
        name,
        coordinate_system=coordinate_system,
        **kwargs,
    )


@_docstring.interpd
def table(
    element_id: anndata.AnnData | int | str | None = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    *,
    coordinate_system: str | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create a request for a table from a :class:`~spatialdata.SpatialData` instance.

    Create a request for a table from, or dynamically add one to, a
    :class:`~spatialdata.SpatialData` instance during a workflow. Requests are resolved
    to their target element using the ``element_id``, ``name``, and ``sampleid`` inputs
    to the element or elements that they reference.

    Args:
        element_id: Key, suffix, identifier, or :class:`~anndata.AnnData` that
            :class:`~spatialdata.SpatialData` supports.
        %{request_sampleid}s
        %{request_name}s
        %{request_coordinate_system}s
        **kwargs: Additional configuration for how the table should be handled during
            processing, including the supported element properties (``layer_name``,
            ``dtype``, etc.) and query keys (``column``, ``where``, etc.) for the
            table's data.

    %{element_config_note}s

    Examples:
        Request the mIF table with a column target for downstream processing:

        >>> request = table("table", dtype="mif", column="PDL1")
        >>> request.element_id
        'table'
    """
    return element_request(
        DataElementType.TABLES,
        element_id,
        sampleid,
        name,
        coordinate_system=coordinate_system,
        **kwargs,
    )
