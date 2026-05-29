"""Base class for analysis."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import scanpy as sc
from anndata import AnnData
from numpy.typing import NDArray

from sidus.logging.exceptions import RNAAnalysisInputError
from sidus.shared._constants import DCONST, GENESETCONST
from sidus.shared._docs import _docstring
from sidus.shared.utils._utils import _get_std_label
from sidus.tools.handlers._tables import TablesAnalyzer


@_docstring.interpd
class GetMetrics(TablesAnalyzer):
    """Base class for gathering metrics for analysis.

    Args:
        %(TablesAnalyzer:args)s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """

    @staticmethod
    def validate_var_sets(
        var_sets: str | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Checks var set inputs and returns defaults if requested.

        Can be used to return the default var set list. If both inputs
        are empty or both are added, will return an error.

        Args:
            var_sets: must be passed as a mapping of ID to (var names,) or as
                string for default var sets (i.e. "t_cells" or "b_cells").
        """
        if isinstance(var_sets, str):
            var_sets = GENESETCONST.DEFAULT_LYMPHOCYTE_GENE_SETS.get(var_sets)
        if len(var_sets) == 0:
            raise RNAAnalysisInputError
        return var_sets

    def _score_vars(
        self,
        table_name: str,
        var_sets: str | Mapping[str, Any],
        **kwargs,
    ) -> None:
        """Use :func:`scanpy.tl.score_genes` to score a mapping of var sets.

        Args:
            table_name: The table name to perform the scoring on.
            var_sets: A mapping of ID to (var names,) where the ID is the name
                of the score added to :attr:`~anndata.AnnData.obs` as a
                column, converted to lower case and spaces replaced with
                "_" and appended with "_score".
            **kwargs: Keyword arguments that are passed to
                :func:`~scanpy.tl.score_genes`.
        """
        for var_set_id, var_ids in var_sets.items():
            kwargs["score_name"] = _get_std_label(
                var_set_id, DCONST.SCORE_EXTEN
            )
            adata = self.thandler.table(table_name)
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
        """Scores a mapping of var sets iterating on the datatype tables.

        Uses :meth:`~.GetMetrics._score_vars` to loop through the mappings
        and run each var set. That method in turn implements
        :func:`scanpy.tl.score_genes`.

        Args:
            var_sets: A named default var set (i.e. "t_cells" or "b_cells")
                or a mapping of ID to (var names,) where the ID is the name of
                the score added to :attr:`~anndata.AnnData.obs` as a column,
                converted to lower case and spaces replaced with "_" and
                appended with "_score".
            %(on_project)s
            %(on_samples)s
            **kwargs: Keyword arguments that are passed to
                :func:`~scanpy.tl.score_genes`.
        """
        var_sets = self.validate_var_sets(var_sets)
        #
        kwargs.setdefault("layer", self.thandler.layer_name)
        #
        self.thandler.apply_method_to_tables(
            self._score_vars,
            on_project=on_project,
            on_samples=on_samples,
            var_sets=var_sets,
            **kwargs,
        )

    @staticmethod
    def _index_and_count_vars(
        adata: AnnData, var_names: str | list[str]
    ) -> NDArray[np.floating[Any]]:
        """Do a summation on the `var_name` columns.

        Args:
            adata: The AnnData to perform the counting on.
            var_names: The var names to count. Can be a single var name or a
                list of var names.

        Returns:
            A numpy array of the counts for each observation.
        """
        var_names = [var_names] if isinstance(var_names, str) else var_names
        idx = adata.var.index.get_indexer(var_names)
        return np.ravel(np.sum(adata.X[:, idx], axis=1))

    def _count_vars(
        self,
        table_name: str,
        var_sets: str | Mapping[str, Any],
    ) -> None:
        """Counts the total number of a set of vars and adds a column in obs.

        Args:
            table_name: The table name to perform the counting on.
            var_sets: A mapping of ID to (vars,) where the ID is the name of
                the count added to :attr:`~anndata.AnnData.obs` as a column,
                converted to lower case and spaces replaced with "_" and
                appended with "_counts".
        """
        adata = self.thandler.table(table_name)
        for var_set_id, var_ids in var_sets.items():
            count_name = _get_std_label(var_set_id, DCONST.COUNTS_EXTEN)
            adata.obs[count_name] = self._index_and_count_vars(adata, var_ids)

    @_docstring.interpd
    def count_vars(
        self,
        var_sets: str | Mapping[str, Any],
        *,
        on_project: bool = True,
        on_samples: bool = True,
    ) -> None:
        """Counts a mapping of var sets iterating on the datatype tables.

        Args:
            var_sets: A named default var set (i.e. "t_cells" or "b_cells")
                or a mapping of ID to (vars,) where the ID is the name of
                the score added to :attr:`~anndata.AnnData.obs` as a column,
                converted to lower case and spaces replaced with "_" and
                appended with "_score".
            %(on_project)s
            %(on_samples)s
        """
        var_sets = self.validate_var_sets(var_sets)
        self.thandler.apply_method_to_tables(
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
    **kwargs,
):
    """Counts a mapping of var sets iterating on the datatype tables.

    Args:
        %(TablesAnalyzer:args)s
        var_sets: A named default var set (i.e. "t_cells" or "b_cells")
            or a mapping of ID to (vars,) where the ID is the name of
            the score added to :attr:`~anndata.AnnData.obs` as a column,
            converted to lower case and spaces replaced with "_" and
            appended with "_score".
        %(on_project)s
        %(on_samples)s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """
    GetMetrics(*args, **kwargs).score_vars(
        var_sets=var_sets, on_project=on_project, on_samples=on_samples
    )


@_docstring.interpd
def count_vars(
    *args,
    var_sets: str | Mapping[str, Any],
    on_project: bool = True,
    on_samples: bool = True,
    **kwargs,
):
    """Scores a mapping of var sets iterating on the datatype tables.

    Uses :meth:`~.GetMetrics._score_vars` to loop through the mappings
    and run each var set. That method in turn implements
    :func:`scanpy.tl.score_genes`.

    Args:
        %(TablesAnalyzer:args)s
        var_sets: A named default var set (i.e. "t_cells" or "b_cells")
            or a mapping of ID to (vars,) where the ID is the name of
            the score added to :attr:`~anndata.AnnData.obs` as a column,
            converted to lower case and spaces replaced with "_" and
            appended with "_score".
        %(on_project)s
        %(on_samples)s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """
    GetMetrics(*args, **kwargs).count_vars(
        var_sets=var_sets, on_project=on_project, on_samples=on_samples
    )
