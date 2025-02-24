"""
Default pipelines to cluster expression data.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Union, Optional
from pathlib import Path

import pandas
import scanpy as sc

from ..shared._docs import _docstring
from ..tools.sdata_utils.accessors import TablesUtil
from ..tools._utils import SIDUSRAND


@_docstring.interpd
class ClusterExprScanpy(TablesUtil):
    """
    Default pipelines to cluster based on expression data (i.e. non-spatial)

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.

    Args:
        %(TablesUtil:args)s
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """

    sc_cluster = {
        "scale": sc.pp.scale,
        "pca": sc.pp.pca,
        "neighbors": sc.pp.neighbors,
        "umap": sc.tl.umap,
        "leiden": sc.tl.leiden,
    }

    def _scale_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("layer", self.dtview.layer_name)
        #
        return kwargs

    def _pca_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("layer", self.dtview.layer_name)
        #
        return kwargs

    def _leiden_set_defaults(self, **kwargs):
        """
        default leiden clustering settings
        """
        kwargs.setdefault("flavor", "igraph")
        kwargs.setdefault("directed", False)
        kwargs.setdefault("n_iterations", 2)
        kwargs.setdefault("random_state", SIDUSRAND)
        #
        return kwargs

    def cluster_leiden(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        scale: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
        pca: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
        neighbors: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
        umap: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
        leiden: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    ):
        """
        run basic scanpy leiden clustering pipeline, scale to leiden

        Args:
            on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            scale: Keyword argument mapping for :func:`scanpy.pp.scale`.
            pca: Keyword argument mapping for :func:`scanpy.pp.pca`.
            neighbors: Keyword argument mapping for :func:`scanpy.pp.neighbors`.
            umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
            leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._apply_method(self.sc_cluster, "scale", scale, c_table_name)
            self._apply_method(self.sc_cluster, "pca", pca, c_table_name)
            self._apply_method(
                self.sc_cluster, "neighbors", neighbors, c_table_name
            )
            self._apply_method(self.sc_cluster, "umap", umap, c_table_name)
            self._apply_method(self.sc_cluster, "leiden", leiden, c_table_name)

    def import_clusters(
        self, table_name: str, clusters_filename: Union[str, Path]
    ):
        """Imports the cluster file and appends it to the provided table"""
        clusters = pandas.read_csv(clusters_filename)
        clusters_formatted = clusters.set_index("index").drop(
            columns="Unnamed: 0"
        )
        adata = self.dtview.table(table_name)
        adata.obs = adata.obs.join(clusters_formatted)


@_docstring.interpd
def cluster_leiden(
    *args,
    on_project: Optional[bool] = True,
    on_samples: Optional[bool] = True,
    scale: Union[bool, Mapping[str, Any]] = False,
    pca: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    neighbors: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    umap: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    leiden: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    **kwargs,
):
    """
    Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesUtil:args)s
        on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
        on_samples: Perform only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        scale: Keyword argument mapping for :func:`scanpy.pp.scale`.
        pca: Keyword argument mapping for :func:`scanpy.pp.pca`.
        neighbors: Keyword argument mapping for :func:`scanpy.pp.neighbors`.
        umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
        leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    ClusterExprScanpy(*args, **kwargs).cluster_leiden(
        on_project=on_project,
        on_samples=on_samples,
        scale=scale,
        pca=pca,
        neighbors=neighbors,
        umap=umap,
        leiden=leiden,
    )


@_docstring.interpd
class RankAndDendrogramScanpy(TablesUtil):
    """
    Default pipelines to cluster based on expression data (i.e. non-spatial)

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.

    Args:
        %(TablesUtil:args)s
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """

    sc_rank_and_dendrogram = {
        "rank_genes_groups": sc.tl.rank_genes_groups,
        "dendrogram": sc.tl.dendrogram,
    }

    def _rank_genes_groups_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("layer", self.dtview.layer_name)
        kwargs.setdefault("groupby", "leiden")
        kwargs.setdefault("method", "wilcoxon")
        kwargs.setdefault("mask_var", "highly_variable")
        #
        return kwargs

    def _dendrogram_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("groupby", "leiden")
        #
        return kwargs

    def cluster_leiden(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        rank_genes_groups: Union[bool, Mapping[str, Any]] = MappingProxyType(
            {}
        ),
        dendrogram: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    ):
        """
        run basic scanpy leiden clustering pipeline, scale to leiden

        Args:
            on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            rank_genes_groups: Keyword argument mapping for
                :func:`scanpy.tl.rank_genes_groups`.
            dendrogram: Keyword argument mapping for
                :func:`scanpy.tl.dendrogram`.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._apply_method(
                self.sc_rank_and_dendrogram,
                "rank_genes_groups",
                rank_genes_groups,
                c_table_name,
            )
            self._apply_method(
                self.sc_rank_and_dendrogram,
                "dendrogram",
                dendrogram,
                c_table_name,
            )


@_docstring.interpd
def rank_groups_and_get_dendrogram(
    *args,
    on_project: Optional[bool] = True,
    on_samples: Optional[bool] = True,
    rank_genes_groups: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    dendrogram: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    **kwargs,
):
    """
    rank groups and get dendrogram.

    Args:
        %(TablesUtil:args)s
        on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
        on_samples: Perform only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        rank_genes_groups: Keyword argument mapping for
                :func:`scanpy.tl.rank_genes_groups`.
        dendrogram: Keyword argument mapping for
            :func:`scanpy.tl.dendrogram`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    RankAndDendrogramScanpy(*args, **kwargs).cluster_leiden(
        on_project=on_project,
        on_samples=on_samples,
        rank_genes_groups=rank_genes_groups,
        dendrogram=dendrogram,
    )
