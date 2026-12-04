"""Default pipelines to preprocess the data.

filter genes and run qc metrics
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import scanpy as sc

from sidus.logging.warnings import deprecated_arg_name
from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer


class PreProcessScanpy(TablesAnalyzer):
    """Basic preprocessing done by scanpy.

    Runs filter genes/cells and run qc metrics.
    """

    _HOUSEKEEPING_PATTERNS: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"mt": "^MT-", "ribo": "^RP[SL]", "hb": "^HB[^P]"}
    )
    _GENE_THRESHOLDS: ClassVar[frozenset[str]] = frozenset(
        {"min_counts", "min_cells", "max_counts", "max_cells"}
    )

    def _sc_qc_metrics(self, table_name: str, **kwargs) -> None:
        """Run :func:`~scanpy.pp.calculate_qc_metrics` on a single table.

        Args:
            table_name: The table to run :func:`~scanpy.pp.calculate_qc_metrics` on.
            **kwargs: Keyword arguments for :func:`~scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, ``percent_top=None``, and ``layer`` as
                the handler's ``layer_name``.
        """
        kwargs.setdefault("inplace", True)
        kwargs.setdefault("log1p", True)
        kwargs.setdefault("percent_top", None)
        kwargs.setdefault("layer", self.tables.layer_name)
        #
        sc.pp.calculate_qc_metrics(self.tables.table(table_name), **kwargs)

    @_docstring.interpd
    def sc_qc_metrics(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ) -> None:
        """Get QC metrics iterating on the datatype tables.

        Runs :func:`~scanpy.pp.calculate_qc_metrics` across the input tables, reading the
        analyzer's ``layer_name``.

        Args:
            %{on_project}s
            %{on_samples}s
            **kwargs: Keyword arguments for :func:`~scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, ``percent_top=None``, and ``layer`` as
                the analyzer's ``layer_name``.
        """
        self.tables.apply_method_to_tables(
            self._sc_qc_metrics,
            on_project=on_project,
            on_samples=on_samples,
            **kwargs,
        )

    def _ensure_qc_metrics(self, table_name: str, *, stale: bool, **kwargs) -> None:
        """Run QC metrics on a table whose QC is stale or whose ``var`` lacks ``total_counts``.

        Args:
            table_name: The table to check.
            stale: Whether the table's existing QC columns no longer describe it.
            **kwargs: Keyword arguments for :meth:`~.PreProcessScanpy._sc_qc_metrics`.
        """
        if stale or DCONST.TOTAL_COUNTS not in self.tables.table(table_name).var.columns:
            self._sc_qc_metrics(table_name, **kwargs)

    def _qc_housekeeping_genes(self, table_name: str) -> None:
        """Flag the housekeeping genes as boolean ``var`` columns named by their group."""
        adata = self.tables.sdata[table_name]
        #
        for group, pattern in self._HOUSEKEEPING_PATTERNS.items():
            adata.var[group] = adata.var_names.str.contains(pattern)

    def _filter_housekeeping_genes(
        self,
        table_name: str,
        *,
        filter_mt: bool = True,
        filter_ribo: bool = True,
        filter_hb: bool = True,
    ) -> bool:
        """Replace the table with a copy lacking the selected housekeeping gene groups.

        Returns:
            Whether any gene was removed.
        """
        adata = self.tables.sdata[table_name]
        selected = {"mt": filter_mt, "ribo": filter_ribo, "hb": filter_hb}
        #
        _filt = np.zeros(adata.n_vars, dtype=bool)
        for group, pattern in self._HOUSEKEEPING_PATTERNS.items():
            if selected[group]:
                _filt |= adata.var_names.str.contains(pattern)
        #
        if not _filt.any():
            return False
        del self.tables.sdata[table_name]
        self.tables.sdata[table_name] = adata[:, ~_filt].copy()
        return True

    def _preprocess(
        self,
        table_name: str,
        *,
        filter_housekeeping: bool,
        qc_metrics_kwargs: Mapping[str, Any],
        filter_genes_kwargs: Mapping[str, Any],
        filter_cells_kwargs: Mapping[str, Any],
    ) -> None:
        """Preprocess one table; :meth:`~.PreProcessScanpy.preprocess` documents the arguments.

        Earlier QC is stale when the housekeeping step changed what it describes: genes were
        removed, or the housekeeping QC columns were requested.
        """
        if filter_housekeeping:
            qc_stale = self._filter_housekeeping_genes(table_name)
        else:
            self._qc_housekeeping_genes(table_name)
            qc_metrics_kwargs = {
                "qc_vars": list(self._HOUSEKEEPING_PATTERNS),
                **qc_metrics_kwargs,
            }
            qc_stale = True
        #
        self._ensure_qc_metrics(table_name, stale=qc_stale, **qc_metrics_kwargs)
        #
        if filter_genes_kwargs:
            filter_genes_kwargs = dict(filter_genes_kwargs)
            if filter_genes_kwargs.keys().isdisjoint(self._GENE_THRESHOLDS):
                filter_genes_kwargs["min_cells"] = 1
            sc.pp.filter_genes(self.tables.table(table_name), **filter_genes_kwargs)
        #
        if filter_cells_kwargs:
            sc.pp.filter_cells(self.tables.table(table_name), **filter_cells_kwargs)

    @_docstring.interpd
    def preprocess(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        filter_housekeeping: bool = True,
        qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_cells_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        """Preprocess the data by running QC metrics and filtering genes and cells.

        QC metrics are computed for a table that has none and recomputed when housekeeping
        genes are removed from it or flagged in it. Genes and cells are filtered only when
        their filter mapping is given, so the defaults filter neither.

        Args:
            %{on_project}s
            %{on_samples}s
            filter_housekeeping: Remove the mitochondrial (``MT-``), ribosomal (``RPS``,
                ``RPL``), and hemoglobin (``HB``, except ``HBP``) genes. When ``False``, the
                genes are kept, flagged in ``var`` as ``mt``, ``ribo``, and ``hb``, and their
                share of each cell's counts is added to the QC metrics.
            qc_metrics_kwargs: Keyword argument mapping for
                :func:`~scanpy.pp.calculate_qc_metrics`. Defaults are ``inplace=True``,
                ``log1p=True``, ``percent_top=None``, and ``layer`` as the analyzer's
                ``layer_name``.
            filter_genes_kwargs: Keyword argument mapping for :func:`~scanpy.pp.filter_genes`,
                with ``min_cells=1`` unless it names ``min_counts``, ``min_cells``,
                ``max_counts``, or ``max_cells``. Genes are filtered only when it is non-empty.
            filter_cells_kwargs: Keyword argument mapping for :func:`~scanpy.pp.filter_cells`.
                Cells are filtered only when it is non-empty.
        """
        self.tables.apply_method_to_tables(
            self._preprocess,
            on_project=on_project,
            on_samples=on_samples,
            filter_housekeeping=filter_housekeeping,
            qc_metrics_kwargs=qc_metrics_kwargs,
            filter_genes_kwargs=filter_genes_kwargs,
            filter_cells_kwargs=filter_cells_kwargs,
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
) -> None:
    """Preprocess the data by running QC metrics and filtering genes and cells.

    QC metrics are computed for a table that has none and recomputed when housekeeping genes
    are removed from it or flagged in it. Genes and cells are filtered only when their filter
    mapping is given, so the defaults filter neither.

    Args:
        %{TablesAnalyzer:args}s
        %{PreProcessScanpy.preprocess:args}s
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.

    Examples:
        .. code-block:: python

            from sidus import externals

            externals.preprocess(sdata, "sample1", filter_genes_kwargs={"min_cells": 3})
    """
    PreProcessScanpy(*args, **kwargs).preprocess(
        on_project=on_project,
        on_samples=on_samples,
        filter_housekeeping=filter_housekeeping,
        qc_metrics_kwargs=qc_metrics_kwargs,
        filter_genes_kwargs=filter_genes_kwargs,
        filter_cells_kwargs=filter_cells_kwargs,
    )


_QC_METRICS_ARGS = (
    "expr_type",
    "var_type",
    "qc_vars",
    "percent_top",
    "layer",
    "use_raw",
    "inplace",
    "log1p",
    "parallel",
)


@deprecated_arg_name(dict.fromkeys(_QC_METRICS_ARGS, "qc_metrics_kwargs"))
@_docstring.interpd
def sc_qc_metrics(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
) -> None:
    """Get QC metrics iterating on the datatype tables.

    Runs :func:`~scanpy.pp.calculate_qc_metrics` across the selected tables, reading the
    analyzer's ``layer_name``.

    Args:
        %{TablesAnalyzer:args}s
        %{PreProcessScanpy.sc_qc_metrics:args}s
        qc_metrics_kwargs: Keyword argument mapping for
            :func:`~scanpy.pp.calculate_qc_metrics`. Defaults are ``inplace=True``,
            ``log1p=True``, ``percent_top=None``, and ``layer`` as the analyzer's
            ``layer_name``.
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.

    Examples:
        .. code-block:: python

            from sidus import externals

            externals.sc_qc_metrics(sdata, "sample1", qc_metrics_kwargs={"log1p": False})
    """
    PreProcessScanpy(*args, **kwargs).sc_qc_metrics(
        on_project=on_project, on_samples=on_samples, **qc_metrics_kwargs
    )
