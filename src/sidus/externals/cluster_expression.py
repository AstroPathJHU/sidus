"""Default pipelines to cluster expression data."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import scanpy as sc
from pandas import read_csv as pd_read_csv

from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer
from sidus.utils._utils import SIDUSRAND


@_docstring.interpd
class ClusterExprScanpy(TablesAnalyzer):
    """Default pipelines to cluster based on expression data (non-spatial).

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.

    Args:
        %{TablesAnalyzer:args}s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """

    methods: ClassVar[dict[str, Any]] = {
        "scale": {"name": sc.pp.scale, "layer": "<layer_name>"},
        "pca": {"name": sc.pp.pca, "layer": "<layer_name>"},
        "neighbors": {"name": sc.pp.neighbors},
        "umap": {"name": sc.tl.umap},
        "leiden": {
            "name": sc.tl.leiden,
            "flavor": "igraph",
            "directed": False,
            "n_iterations": 2,
            "random_state": SIDUSRAND,
        },
    }

    @_docstring.interpd
    def cluster_leiden(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        scale: bool | Mapping[str, Any] = MappingProxyType({}),
        pca: bool | Mapping[str, Any] = MappingProxyType({}),
        neighbors: bool | Mapping[str, Any] = MappingProxyType({}),
        umap: bool | Mapping[str, Any] = MappingProxyType({}),
        leiden: bool | Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        """Run basic scanpy leiden clustering pipeline, scale to leiden.

        Args:
            %{on_project}s
            %{on_samples}s
            scale: Keyword argument mapping for :func:`scanpy.pp.scale`.
            pca: Keyword argument mapping for :func:`scanpy.pp.pca`.
            neighbors: Keyword argument mapping for :func:`scanpy.pp.neighbors`.
            umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
            leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        """
        table_names = self.tables.get_tables_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        #
        for c_table_name in table_names:
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("scale"), scale, c_table_name
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("pca"), pca, c_table_name
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("neighbors"), neighbors, c_table_name
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("umap"), umap, c_table_name
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("leiden"), leiden, c_table_name
            )
            self.tables.set_valid_random_state(c_table_name)

    def import_clusters(self, table_name: str, clusters_filename: str | Path) -> None:
        """Imports the cluster file and appends it to the provided table."""
        clusters = pd_read_csv(clusters_filename)
        clusters_formatted = clusters.set_index("index").drop(columns="Unnamed: 0")
        adata = self.tables.table(table_name)
        adata.obs = adata.obs.join(clusters_formatted)


@_docstring.interpd
def cluster_leiden(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    scale: bool | Mapping[str, Any] = False,
    pca: bool | Mapping[str, Any] = True,
    neighbors: bool | Mapping[str, Any] = True,
    umap: bool | Mapping[str, Any] = True,
    leiden: bool | Mapping[str, Any] = True,
    **kwargs,
) -> None:
    """Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %{TablesAnalyzer:args}s
        %{on_project}s
        %{on_samples}s
        scale: Keyword argument mapping for :func:`scanpy.pp.scale`.
        pca: Keyword argument mapping for :func:`scanpy.pp.pca`.
        neighbors: Keyword argument mapping for :func:`scanpy.pp.neighbors`.
        umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
        leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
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
    on_project: bool = True,
    on_samples: bool = True,
    umap: bool | Mapping[str, Any] = True,
    **kwargs,
) -> None:
    """Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %{TablesAnalyzer:args}s
        %{on_project}s
        %{on_samples}s
        umap: Keyword argument mapping for :func:`scanpy.tl.umap`.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """
    ClusterExprScanpy(*args, **kwargs).cluster_leiden(
        on_project=on_project, on_samples=on_samples, umap=umap
    )


@_docstring.interpd
def apply_leiden(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    scale: bool | Mapping[str, Any] = False,
    pca: bool | Mapping[str, Any] = False,
    neighbors: bool | Mapping[str, Any] = False,
    umap: bool | Mapping[str, Any] = False,
    leiden: bool | Mapping[str, Any] = True,
    **kwargs,
) -> None:
    """Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %{TablesAnalyzer:args}s
        %{on_project}s
        %{on_samples}s
        leiden: Keyword argument mapping for :func:`scanpy.tl.leiden`.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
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
class RankAndDendrogramScanpy(TablesAnalyzer):
    """Default pipelines to cluster based on expression data (non-spatial).

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.

    Args:
        %{TablesAnalyzer:args}s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """

    methods: ClassVar[dict[str, Any]] = {
        "rank_genes_groups": {
            "name": sc.tl.rank_genes_groups,
            "layer": "<layer_name>",
            "groupby": "leiden",
            "method": "wilcoxon",
            "mask_var": "highly_variable",
        },
        "dendrogram": {"name": sc.tl.dendrogram, "groupby": "leiden"},
    }

    @_docstring.interpd
    def rank_genes_groups(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        rank_genes_groups: bool | Mapping[str, Any] = MappingProxyType({}),
        dendrogram: bool | Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        """Run basic scanpy leiden clustering pipeline, scale to leiden.

        Args:
            %{on_project}s
            %{on_samples}s
            rank_genes_groups: Keyword argument mapping for
                :func:`scanpy.tl.rank_genes_groups`.
            dendrogram: Keyword argument mapping for
                :func:`scanpy.tl.dendrogram`.
        """
        table_names = self.tables.get_tables_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        #
        for c_table_name in table_names:
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("rank_genes_groups"),
                rank_genes_groups,
                c_table_name,
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("dendrogram"), dendrogram, c_table_name
            )


@_docstring.interpd
def rank_groups_and_get_dendrogram(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    rank_genes_groups: bool | Mapping[str, Any] = True,
    dendrogram: bool | Mapping[str, Any] = True,
    **kwargs,
) -> None:
    """Rank groups and get dendrogram.

    Args:
        %{TablesAnalyzer:args}s
        %{on_project}s
        %{on_samples}s
        rank_genes_groups: Keyword argument mapping for
                :func:`scanpy.tl.rank_genes_groups`.
        dendrogram: Keyword argument mapping for
            :func:`scanpy.tl.dendrogram`.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """
    RankAndDendrogramScanpy(*args, **kwargs).rank_genes_groups(
        on_project=on_project,
        on_samples=on_samples,
        rank_genes_groups=rank_genes_groups,
        dendrogram=dendrogram,
    )
