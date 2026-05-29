"""Default pipelines to preprocess the data.

filter genes and run qc metrics
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import scanpy as sc
from pandas import Series
from spatialdata import SpatialData

from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer


class PreProcessScanpy(TablesAnalyzer):
    """Basic preprocessing done by scanpy.

    Runs filter genes/cells and run qc metrics.
    """

    def _sc_qc_metrics(self, table_name: str, **kwargs) -> None:
        """Get QC metrics on a single qc metric.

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
        sc.pp.calculate_qc_metrics(self.thandler.table(table_name), **kwargs)

    @_docstring.interpd
    def sc_qc_metrics(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ) -> None:
        """Get QC metrics iterating on the datatype tables.

        Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
        setting some default values.

        Args:
            %(on_project)s
            %(on_samples)s
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
        """
        self.thandler.apply_method_to_tables(
            self._sc_qc_metrics,
            on_project=on_project,
            on_samples=on_samples,
            **kwargs,
        )

    def _validate_qc_metric_exist(self, table_name: str, **kwargs) -> None:
        """Validate mertics was run on a table by checking "total_gene_counts".

        If not run then the QC metrics will be performed on the table.

        Args:
            table_name: The table to run :func:`scanpy.pp.calculate_qc_metrics`
                on.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and for immune
                receptor data ``percent_top=None``.
        """
        if (
            DCONST.TOTAL_COUNTS
            not in self.thandler.table(table_name).var.columns
        ):
            self._sc_qc_metrics(table_name, **kwargs)

    def _qc_housekeeping_genes(self, table_name: str):
        adata = self.thandler.sdata[table_name]
        #
        adata.var["mt"] = adata.var_names.str.startswith("MT-")
        adata.var["ribo"] = adata.var_names.str.contains("^RP[SL]")
        adata.var["hb"] = adata.var_names.str.contains("^HB[^P]")

    def _filter_housekeeping_genes(
        self,
        table_name: str,
        *,
        filter_mt: bool = True,
        filter_ribo: bool = True,
        filter_hb: bool = True,
    ):
        adata = self.thandler.sdata[table_name]
        #
        _filt = Series(data=False, index=adata.var.index)
        #
        if filter_mt:
            _filt = _filt | adata.var_names.str.startswith("MT-")
        if filter_ribo:
            _filt = _filt | adata.var_names.str.contains("^RP[SL]")
        if filter_hb:
            _filt = _filt | adata.var_names.str.contains("^HB[^P]")
        #
        if _filt.any():
            del self.thandler.sdata[table_name]
            self.thandler.sdata[table_name] = adata[:, ~_filt].copy()

    def _preprocess(
        self,
        table_name: str,
        *,
        filter_housekeeping: bool = True,
        qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_cells_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ):
        """Preprocess the data by running qc metrics and filter cells/genes.

        Args:
            table_name: The table to run
                :func:`scanpy.pp.calculate_qc_metrics`,
                :func:`scanpy.pp.filter_genes`, and
                :func:`scanpy.pp.filter_cells` on.
            filter_housekeeping: Whether to filter housekeeping genes. If
                ``False``, the QC metrics will be calculated for the
                housekeeping genes but they will not be filtered out.
            qc_metrics_kwargs: Keyword argument mapping for
                :func:`scanpy.pp.calculate_qc_metrics`.
            filter_genes_kwargs: Keyword argument mapping for
                :func:`scanpy.pp.filter_genes`.
            filter_cells_kwargs: Keyword argument mapping for
                :func:`scanpy.pp.filter_cells`.
        """
        if filter_housekeeping:
            self._filter_housekeeping_genes(table_name)
        else:
            self._qc_housekeeping_genes(table_name)
            qc_metrics_kwargs = dict(qc_metrics_kwargs)
            qc_metrics_kwargs.setdefault("qc_vars", ["mt", "hb", "ribo"])
        #
        self._validate_qc_metric_exist(table_name, **qc_metrics_kwargs)
        #
        if filter_genes_kwargs:
            filter_genes_kwargs = dict(filter_genes_kwargs)
            filter_genes_kwargs.setdefault("min_cells", 1)
            sc.pp.filter_genes(
                self.thandler.table(table_name), **filter_genes_kwargs
            )
        #
        if filter_cells_kwargs:
            sc.pp.filter_cells(
                self.thandler.table(table_name), **filter_cells_kwargs
            )

    @_docstring.interpd
    def preprocess(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ):
        """Preprocess the data by running qc metrics and filter cells/genes.

        Args:
            %(on_project)s
            %(on_samples)s
        """
        self.thandler.apply_method_to_tables(
            self._preprocess,
            on_project=on_project,
            on_samples=on_samples,
            **kwargs,
        )


@_docstring.interpd
def preprocess(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    filter_housekeeping: bool = True,
    qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
    filter_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
    filter_cells_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
):
    """Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesAnalyzer:args)s
        %(on_project)s
        %(on_samples)s
        qc_metrics_kwargs: Keyword argument mapping for
            :func:`scanpy.pp.calculate_qc_metrics`.
        filter_genes_kwargs: Keyword argument mapping for
            :func:`scanpy.pp.filter_genes`.
        filter_cells_kwargs: Keyword argument mapping for
            :func:`scanpy.pp.filter_cells`.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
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
    table_name: str | None = None,
    dtype: str | None = None,
    layer_name: str | None = None,
    **kwargs,
):
    """Get QC metrics iterating on the datatype tables.

    Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
    setting some default values.

    Args:
        %(TablesAnalyzer:args)s
        %(on_project)s
        %(on_samples)s
        kwargs: keyword arguments passed to
            :func:`scanpy.pp.calculate_qc_metrics`. Defaults
            are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
    """
    PreProcessScanpy(
        sdata, table_name=table_name, dtype=dtype, layer_name=layer_name
    ).sc_qc_metrics(**kwargs)
