"""
Default pipelines to cluster expression data.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Union, Optional
from pathlib import Path

from pandas import read_csv as pd_read_csv
import scanpy as sc

from ..shared._docs import _docstring
from ..tools._utils import SIDUSRAND
from ..tools.sdata_utils.accessors import TablesUtil
from ..tools.sdata_utils.helpers import _set_rand_state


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
    defaults = {
        "scale": {"layer": "<layer_name>"},
        "pca": {"layer": "<layer_name>"},
        "leiden": {
            "flavor": "igraph",
            "directed": False,
            "n_iterations": 2,
            "random_state": SIDUSRAND,
        },
    }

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
            %(on_project)s
            %(on_samples)s
            scale: Keyword argument mapping for :func:`scanpy.pp.scale`.
            pca: Keyword argument mapping for :func:`scanpy.pp.pca`.
            neighbors: Keyword argument mapping for :func:`scanpy.pp.neighbors`.
            umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
            leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._apply_method_to_tables_from_dict(
                self.sc_cluster, "scale", scale, c_table_name
            )
            self._apply_method_to_tables_from_dict(
                self.sc_cluster, "pca", pca, c_table_name
            )
            self._apply_method_to_tables_from_dict(
                self.sc_cluster, "neighbors", neighbors, c_table_name
            )
            self._apply_method_to_tables_from_dict(
                self.sc_cluster, "umap", umap, c_table_name
            )
            self._apply_method_to_tables_from_dict(
                self.sc_cluster, "leiden", leiden, c_table_name
            )
            _set_rand_state(self.dtview.table(c_table_name))

    def import_clusters(
        self, table_name: str, clusters_filename: Union[str, Path]
    ):
        """Imports the cluster file and appends it to the provided table"""
        clusters = pd_read_csv(clusters_filename)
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
    pca: Union[bool, Mapping[str, Any]] = True,
    neighbors: Union[bool, Mapping[str, Any]] = True,
    umap: Union[bool, Mapping[str, Any]] = True,
    leiden: Union[bool, Mapping[str, Any]] = True,
    **kwargs,
):
    """
    Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesUtil:args)s
        %(on_project)s
        %(on_samples)s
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
def apply_umap(
    *args,
    on_project: Optional[bool] = True,
    on_samples: Optional[bool] = True,
    umap: Union[bool, Mapping[str, Any]] = True,
    **kwargs,
):
    """
    Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesUtil:args)s
        %(on_project)s
        %(on_samples)s
        umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    ClusterExprScanpy(*args, **kwargs).cluster_leiden(
        on_project=on_project, on_samples=on_samples, umap=umap
    )


@_docstring.interpd
def apply_leiden(
    *args,
    on_project: Optional[bool] = True,
    on_samples: Optional[bool] = True,
    scale: Union[bool, Mapping[str, Any]] = False,
    pca: Union[bool, Mapping[str, Any]] = False,
    neighbors: Union[bool, Mapping[str, Any]] = False,
    umap: Union[bool, Mapping[str, Any]] = False,
    leiden: Union[bool, Mapping[str, Any]] = True,
    **kwargs,
):
    """
    Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesUtil:args)s
        %(on_project)s
        %(on_samples)s
        leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    ClusterExprScanpy(*args, **kwargs).cluster_leiden(
        on_project=on_project,
        on_samples=on_samples,
        leiden=leiden,
        scale=scale,
        pca=pca,
        neighbors=neighbors,
        umap=umap,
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
    defaults = {
        "rank_genes_groups": {
            "layer": "<layer_name>",
            "groupby": "leiden",
            "method": "wilcoxon",
            "mask_var": "highly_variable",
        },
        "dendrogram": {"groupby": "leiden"},
    }

    def rank_genes_groups(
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
            %(on_project)s
            %(on_samples)s
            rank_genes_groups: Keyword argument mapping for
                :func:`scanpy.tl.rank_genes_groups`.
            dendrogram: Keyword argument mapping for
                :func:`scanpy.tl.dendrogram`.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._apply_method_to_tables_from_dict(
                self.sc_rank_and_dendrogram,
                "rank_genes_groups",
                rank_genes_groups,
                c_table_name,
            )
            self._apply_method_to_tables_from_dict(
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
    rank_genes_groups: Union[bool, Mapping[str, Any]] = True,
    dendrogram: Union[bool, Mapping[str, Any]] = True,
    **kwargs,
):
    """
    rank groups and get dendrogram.

    Args:
        %(TablesUtil:args)s
        %(on_project)s
        %(on_samples)s
        rank_genes_groups: Keyword argument mapping for
                :func:`scanpy.tl.rank_genes_groups`.
        dendrogram: Keyword argument mapping for
            :func:`scanpy.tl.dendrogram`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    RankAndDendrogramScanpy(*args, **kwargs).rank_genes_groups(
        on_project=on_project,
        on_samples=on_samples,
        rank_genes_groups=rank_genes_groups,
        dendrogram=dendrogram,
    )
