""" base class for analysis """

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Optional, Union


from anndata import AnnData
import numpy as np
import scanpy as sc

from ..logging.exceptions import RNAAnalysisInputError
from ..shared._constants import GENESETCONST, DCONST
from ..tools._utils import _get_std_label
from ..tools.sdata_utils.accessors import TablesUtil


class GetMetrics(TablesUtil):
    """
    Base class for gathering metrics for analysis
    """

    @staticmethod
    def validate_var_sets(
        var_sets: Union[str, Mapping[str, Any]]
    ) -> Mapping[str, Any]:
        """
        Checks var set inputs and returns defaults if requested.

        Can be used to return the default var set list. If both inputs
        are empty or both are added, will return an error.

        Args:
            var_sets: must be passed as a mapping of ID to [var names,] or as
                string for default var sets (i.e. "t_cells" or "b_cells").
        """
        if isinstance(var_sets, str):
            var_sets = GENESETCONST.DEFAULT_LYMPHOCYTE_GENE_SETS.get(var_sets)
        if len(var_sets) == 0:
            raise RNAAnalysisInputError
        return var_sets

    def _score_vars(
        self,
        adata: AnnData,
        var_sets: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> None:
        """
        Use :func:`scanpy.tl.score_genes` to score a mapping of var sets.

        Args:
            adata: A :class:`~anndata.AnnData` to perform the scoring on.
            var_sets: A mapping of ID to [var names,] where the ID is the name
                of the score added to :attr:`~anndata.AnnData.obs` as a
                column, converted to lower case and spaces replaced with
                "_" and appended with "_score".
            **kwargs: Keyword arguments that are passed to
                :func:`~scanpy.tl.score_genes`.
        """
        for var_set_id, var_ids in var_sets.items():
            score_name = _get_std_label(var_set_id, DCONST.SCORE_EXTEN)
            sc.tl.score_genes(adata, var_ids, score_name=score_name, **kwargs)

    def score_vars(
        self,
        var_sets: Union[str, Mapping[str, Any]],
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        **kwargs,
    ) -> None:
        """
        Scores a mapping of var sets iterating on the datatype tables.

        Uses :meth:`~.GetMetrics._score_vars` to loop through the mappings
        and run each var set. That method in turn implements
        :func:`scanpy.tl.score_genes`.

        Args:
            var_sets: A named default var set (i.e. "t_cells" or "b_cells")
                or a mapping of ID to [var names,] where the ID is the name of
                the score added to :attr:`~anndata.AnnData.obs` as a column,
                converted to lower case and spaces replaced with "_" and
                appended with "_score".
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            **kwargs: Keyword arguments that are passed to
                :func:`~scanpy.tl.score_genes`.
        """
        var_sets = self.validate_var_sets(var_sets)
        #
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._score_vars(
                self.dtview.table(c_table_name), var_sets, **kwargs
            )

    @staticmethod
    def _index_and_count_vars(
        adata: AnnData, var_names: Union[str, list]
    ) -> np.ndarray:
        """Do a summation on the `var_name` columns"""
        if isinstance(var_names, str):
            var_names = [var_names]
        idx = adata.var.index.get_indexer(var_names)
        return np.ravel(np.sum(adata.X[:, idx], axis=1))

    def _count_vars(
        self,
        adata: AnnData,
        var_sets: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        """
        Counts the total number of a set of vars and adds a column in obs.

        Args:
            adata: A :class:`~anndata.AnnData` to perform the scoring on.
            var_sets: A mapping of ID to [vars,] where the ID is the name of
                the count added to :attr:`~anndata.AnnData.obs` as a column,
                converted to lower case and spaces replaced with "_" and
                appended with "_counts".
        """
        for var_set_id, var_ids in var_sets.items():
            count_name = _get_std_label(var_set_id, DCONST.COUNTS_EXTEN)
            adata.obs[count_name] = self._index_and_count_vars(adata, var_ids)

    def count_vars(
        self,
        var_sets: Union[str, Mapping[str, Any]],
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
    ) -> None:
        """
        Counts a mapping of var sets iterating on the datatype tables.

        Args:
            var_sets: A named default var set (i.e. "t_cells" or "b_cells")
                or a mapping of ID: [vars,] where the ID is the name of
                the score added to :attr:`~anndata.AnnData.obs` as a column,
                converted to lower case and spaces replaced with "_" and
                appended with "_score".
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
        """
        # RNADCONST.GENE_SET_COUNTS
        var_sets = self.validate_var_sets(var_sets)
        table_names = self._get_tables_to_iter(on_project, on_samples)
        for c_table_name in table_names:
            self._count_vars(self.dtview.table(c_table_name), var_sets)
