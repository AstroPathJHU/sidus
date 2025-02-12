"""
Default pipelines to preprocess the data (filter genes and run qc metrics).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Optional

from pandas import Series
import scanpy as sc
from spatialdata import SpatialData

from ..tools.sdata_utils.accessors import TablesUtil
from ..shared._constants import DCONST
from ..shared._docs import _docstring


class PreProcessScanpy(TablesUtil):
    """
    Basic preprocessing done by scanpy (filter genes/cells and run qc metrics).
    """

    def _sc_qc_metrics(self, table_name: str, **kwargs) -> None:
        """
        Get QC metrics on a single qc metric.

        Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
        setting some default values.

        Args:
            table_name: The table to run :func:`scanpy.pp.calculate_qc_metrics`
                on.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
        """
        kwargs.setdefault("inplace", True)
        kwargs.setdefault("log1p", True)
        kwargs.setdefault("percent_top", None)
        #
        sc.pp.calculate_qc_metrics(self.dtview.table(table_name), **kwargs)

    def sc_qc_metrics(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        **kwargs,
    ) -> None:
        """
        Get QC metrics iterating on the datatype tables.

        Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
        setting some default values.

        Args:
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._sc_qc_metrics(c_table_name, **kwargs)

    def _validate_qc_metric_exist(self, table_name: str, **kwargs) -> None:
        """
        Validate mertics was run on a table by checking for "total_gene_counts"

        If not run then the QC metrics will be performed on the table.

        Args:
            table_name: The table to run :func:`scanpy.pp.calculate_qc_metrics`
                on.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and for immune
                receptor data ``percent_top=None``.
        """
        if DCONST.TOTAL_COUNTS not in self.dtview.table(table_name).var.columns:
            self._sc_qc_metrics(table_name, **kwargs)

    def _qc_housekeeping_genes(self, table_name: str):
        adata = self.dtview.sdata[table_name]
        #
        adata.var["mt"] = adata.var_names.str.startswith("MT-")
        adata.var["ribo"] = adata.var_names.str.contains("^RP[SL]")
        adata.var["hb"] = adata.var_names.str.contains("^HB[^P]")

    def _filter_housekeeping_genes(
        self,
        table_name: str,
        filter_mt: Optional[bool] = True,
        filter_ribo: Optional[bool] = True,
        filter_hb: Optional[bool] = True,
    ):
        adata = self.dtview.sdata[table_name]
        #
        _filt = Series(False, index=adata.var.index)
        #
        if filter_mt:
            _filt = _filt | adata.var_names.str.startswith("MT-")
        if filter_ribo:
            _filt = _filt | adata.var_names.str.contains("^RP[SL]")
        if filter_hb:
            _filt = _filt | adata.var_names.str.contains("^HB[^P]")
        #
        del self.dtview.sdata[table_name]
        self.dtview.sdata[table_name] = adata[:, ~_filt].copy()

    def preprocess(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        filter_housekeeping: Optional[bool] = True,
        qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_cells_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ):
        """
        Preprocess the data by running qc metrics and filter cells/genes.

        Args:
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
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        if filter_genes_kwargs:
            filter_genes_kwargs = dict(filter_genes_kwargs)
            filter_genes_kwargs.setdefault("min_cells", 1)
        #
        for c_table_name in table_names:
            #
            if filter_housekeeping:
                self._filter_housekeeping_genes(c_table_name)
            else:
                self._qc_housekeeping_genes(c_table_name)
                qc_metrics_kwargs = dict(qc_metrics_kwargs)
                qc_metrics_kwargs.setdefault("qc_vars", ["mt", "hb", "ribo"])
            #
            self._validate_qc_metric_exist(c_table_name, **qc_metrics_kwargs)
            #
            if filter_genes_kwargs:
                sc.pp.filter_genes(
                    self.dtview.table(c_table_name), **filter_genes_kwargs
                )
            #
            if filter_cells_kwargs:
                sc.pp.filter_cells(
                    self.dtview.table(c_table_name), **filter_cells_kwargs
                )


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
    PreProcessScanpy(*args, **kwargs).preprocess(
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
    PreProcessScanpy(sdata, table_name, dtype, layer).sc_qc_metrics(**kwargs)
