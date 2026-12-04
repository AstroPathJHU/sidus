"""Base class for analysis."""

import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from numpy.typing import NDArray

from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import RNAAnalysisInputError
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import DCONST, GENESETCONST
from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer
from sidus.utils._utils import _get_std_label


@_docstring.interpd
class GetMetrics(TablesAnalyzer):
    """Base class for gathering metrics for analysis.

    Args:
        %{TablesAnalyzer:args}s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """

    @staticmethod
    def validate_var_sets(
        var_sets: str | Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Return the var sets to analyze, looking up a default var set by name.

        Args:
            var_sets: A named default var set ("t_cells" or "b_cells") or a mapping of ID
                to (var names,).

        Returns:
            The default var sets for a name, or the given mapping.

        Raises:
            RNAAnalysisInputError: If ``var_sets`` names no default var set or is empty.
        """
        default_sets = GENESETCONST.DEFAULT_LYMPHOCYTE_GENE_SETS
        if isinstance(var_sets, str):
            if var_sets not in default_sets:
                raise RNAAnalysisInputError(
                    RNAAnalysisInputError.UNKNOWN_VAR_SET, var_sets, list(default_sets)
                )
            return default_sets[var_sets]
        if not var_sets:
            raise RNAAnalysisInputError(RNAAnalysisInputError.EMPTY_VAR_SETS)
        return var_sets

    def _score_vars(
        self,
        table_name: str,
        var_sets: Mapping[str, Any],
        **kwargs,
    ) -> None:
        """Score each var set on `table_name` with :func:`~scanpy.tl.score_genes`."""
        for var_set_id, var_ids in var_sets.items():
            kwargs["score_name"] = _get_std_label(var_set_id, DCONST.SCORE_EXTEN)
            adata = self.tables.table(table_name)
            sc.tl.score_genes(adata, var_ids, **kwargs)

    @_docstring.interpd
    def score_vars(
        self,
        var_sets: str | Mapping[str, Any],
        *,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ) -> None:
        """Score var sets on each selected table with :func:`~scanpy.tl.score_genes`.

        Args:
            var_sets: A named default var set ("t_cells" or "b_cells") or a mapping of ID
                to (var names,). Each ID names the score column added to
                :attr:`~anndata.AnnData.obs`, lower-cased with spaces replaced by "_" and
                suffixed "_score".
            %{on_project}s
            %{on_samples}s
            **kwargs: Keyword arguments for :func:`~scanpy.tl.score_genes`; ``layer``
                defaults to the analyzer's ``layer_name``.

        Raises:
            RNAAnalysisInputError: If ``var_sets`` names no default var set or is empty.
            RuntimeError: If scoring fails on a table.
        """
        var_sets = self.validate_var_sets(var_sets)
        #
        kwargs.setdefault("layer", self.tables.layer_name)
        #
        self.tables.apply_method_to_tables(
            self._score_vars,
            on_project=on_project,
            on_samples=on_samples,
            var_sets=var_sets,
            **kwargs,
        )

    @staticmethod
    def _index_and_count_vars(
        adata: AnnData, table_name: str, var_set_id: str, var_names: str | list[str]
    ) -> NDArray[Any]:
        """Sum the `var_names` columns of `X` per observation, in the dtype of `X`.

        Names absent from `adata` are left out with a warning that `table_name` and
        `var_set_id` label, and the count fails when none is present.
        """
        var_names = pd.Index([var_names] if isinstance(var_names, str) else var_names)
        idx = adata.var_names.get_indexer(var_names)
        absent = list(var_names[idx == -1])
        #
        if len(absent) == len(var_names):
            raise RNAAnalysisInputError(
                RNAAnalysisInputError.NO_VARS_IN_TABLE, var_set_id, absent, table_name
            )
        if absent:
            with sidus_warning():
                warnings.warn(
                    WARN.VARS_ABSENT_FROM_TABLE % (var_set_id, absent, table_name),
                    UserWarning,
                    stacklevel=2,
                )
        return np.ravel(np.sum(adata.X[:, idx[idx != -1]], axis=1))

    def _count_vars(
        self,
        table_name: str,
        var_sets: Mapping[str, Any],
    ) -> None:
        """Add the per-observation sum of each var set to `obs` of `table_name`."""
        adata = self.tables.table(table_name)
        for var_set_id, var_ids in var_sets.items():
            count_name = _get_std_label(var_set_id, DCONST.COUNTS_EXTEN)
            adata.obs[count_name] = self._index_and_count_vars(
                adata, table_name, var_set_id, var_ids
            )

    @_docstring.interpd
    def count_vars(
        self,
        var_sets: str | Mapping[str, Any],
        *,
        on_project: bool = True,
        on_samples: bool = True,
    ) -> None:
        """Count var sets on each selected table as the per-cell sum of their vars in ``X``.

        Vars of a set that a table lacks are left out of its count with a warning.

        Args:
            var_sets: A named default var set ("t_cells" or "b_cells") or a mapping of ID
                to (var names,). Each ID names the count column added to
                :attr:`~anndata.AnnData.obs`, lower-cased with spaces replaced by "_" and
                suffixed "_counts".
            %{on_project}s
            %{on_samples}s

        Raises:
            RNAAnalysisInputError: If ``var_sets`` names no default var set or is empty.
            RuntimeError: If a var set has none of its vars in a table.
        """
        var_sets = self.validate_var_sets(var_sets)
        self.tables.apply_method_to_tables(
            self._count_vars,
            on_project=on_project,
            on_samples=on_samples,
            var_sets=var_sets,
        )


@_docstring.interpd
def score_vars(
    *args,
    var_sets: str | Mapping[str, Any],
    on_project: bool = True,
    on_samples: bool = True,
    score_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
) -> None:
    """Score var sets on each selected table with :func:`~scanpy.tl.score_genes`.

    Args:
        %{TablesAnalyzer:args}s
        var_sets: A named default var set ("t_cells" or "b_cells") or a mapping of ID
            to (var names,). Each ID names the score column added to
            :attr:`~anndata.AnnData.obs`, lower-cased with spaces replaced by "_" and
            suffixed "_score".
        %{on_project}s
        %{on_samples}s
        score_genes_kwargs: Keyword argument mapping for :func:`~scanpy.tl.score_genes`;
            ``layer`` defaults to ``layer_name``.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.

    Raises:
        RNAAnalysisInputError: If ``var_sets`` names no default var set or is empty.
        RuntimeError: If scoring fails on a table.
    """
    GetMetrics(*args, **kwargs).score_vars(
        var_sets=var_sets, on_project=on_project, on_samples=on_samples, **score_genes_kwargs
    )


@_docstring.interpd
def count_vars(
    *args,
    var_sets: str | Mapping[str, Any],
    on_project: bool = True,
    on_samples: bool = True,
    **kwargs,
) -> None:
    """Count var sets on each selected table as the per-cell sum of their vars in ``X``.

    Vars of a set that a table lacks are left out of its count with a warning.

    Args:
        %{TablesAnalyzer:args}s
        var_sets: A named default var set ("t_cells" or "b_cells") or a mapping of ID
            to (var names,). Each ID names the count column added to
            :attr:`~anndata.AnnData.obs`, lower-cased with spaces replaced by "_" and
            suffixed "_counts".
        %{on_project}s
        %{on_samples}s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.

    Raises:
        RNAAnalysisInputError: If ``var_sets`` names no default var set or is empty.
        RuntimeError: If a var set has none of its vars in a table.
    """
    GetMetrics(*args, **kwargs).count_vars(
        var_sets=var_sets, on_project=on_project, on_samples=on_samples
    )
