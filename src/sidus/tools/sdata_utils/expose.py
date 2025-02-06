"""
Expose some of the elements from the module.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Optional

from spatialdata import SpatialData

from .accessors import TablesUtil, ImageHandler
from ...shared._docs import _docstring


@_docstring.interpd
def preprocess(
    *args,
    on_project: Optional[bool] = True,
    on_samples: Optional[bool] = True,
    filter_housekeeping: Optional[bool] = True,
    qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
    filter_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
    filter_cells_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
):
    """
    Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesUtil:args)s
        on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
        on_samples: Perform metrics only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        qc_metrics_kwargs: Keyword argument mapping for
            :func:`scanpy.pp.calculate_qc_metrics`.
        filter_genes_kwargs: Keyword argument mapping for
            :func:`scanpy.pp.filter_genes`.
        filter_cells_kwargs: Keyword argument mapping for
            :func:`scanpy.pp.filter_cells`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    TablesUtil(*args, **kwargs).preprocess(
        on_project=on_project,
        on_samples=on_samples,
        filter_housekeeping=filter_housekeeping,
        qc_metrics_kwargs=qc_metrics_kwargs,
        filter_genes_kwargs=filter_genes_kwargs,
        filter_cells_kwargs=filter_cells_kwargs,
    )


@_docstring.interpd
def sc_qc_metrics(
    sdata: SpatialData,
    table_name: Optional[str] = None,
    dtype: Optional[str] = None,
    layer: Optional[str] = None,
    **kwargs,
):
    """
    Get QC metrics iterating on the datatype tables.

    Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
    setting some default values.

    Args:
        %(TablesUtil:args)s
        on_project: Perform metrics only on the :term:`merged_key`
            of the :term:`datatype_key` group.
        on_samples: Perform metrics only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        kwargs: keyword arguments passed to
            :func:`scanpy.pp.calculate_qc_metrics`. Defaults
            are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
    """
    TablesUtil(sdata, table_name, dtype, layer).sc_qc_metrics(**kwargs)


def crop_xarray_image(*args, **kwargs):
    """
    Crop an image from a :class:`~spatialdata.SpatialData` dask image.

    Args:
        sdata: :class:`~spatialdata.SpatialData` object
        element_id: name of element in sdata to crop
        bb: The bounding box to get (xmin, ymin, xmax, ymax).
            Defaults to None to get the whole image.
        scale: Specify a scale to use. Defaults to None and auto generates the
            best scale to use based on viewport size and optimal image size
            of 1024x1024.
        h: The height of the view port (defaults to 3)
        w: The width of the view port (defaults to 3)
        dpi: The dpi of the view port (defaults to 300)
        default_coordinate_system: Base coordinate system for coordinates.
            Defaults to "scale0".

    Returns:
        A Dask array of the image

    .. seealso::

        :meth:`.ImageHandler.crop_image`
    """
    return ImageHandler(*args, **kwargs).crop_image()
