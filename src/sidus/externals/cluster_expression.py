"""Default pipelines to cluster expression data."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import scanpy as sc
from pandas import read_csv as pd_read_csv

from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer


@_docstring.interpd
class ClusterExprScanpy(TablesAnalyzer):
    """Cluster expression tables with :mod:`scanpy` (non-spatial).

    :meth:`~.ClusterExprScanpy.cluster_leiden` runs scaling, PCA, the neighbors graph, UMAP,
    and leiden clustering on each selected table; :meth:`~.ClusterExprScanpy.import_clusters`
    joins cluster assignments computed elsewhere onto a table.

    Args:
        %{TablesAnalyzer:args}s
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.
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
        },
    }

    @_docstring.interpd
    def cluster_leiden(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        scale: bool | Mapping[str, Any] = False,
        pca: bool | Mapping[str, Any] = True,
        neighbors: bool | Mapping[str, Any] = True,
        umap: bool | Mapping[str, Any] = True,
        leiden: bool | Mapping[str, Any] = True,
    ) -> None:
        """Run the scale, PCA, neighbors, UMAP, and leiden steps on each selected table.

        A step argument of ``True`` runs the step with the pipeline defaults, a mapping runs
        it with those keyword arguments over the defaults, and ``False`` or an empty mapping
        skips it. Leiden clusters are written to ``obs["leiden"]``.

        Args:
            %{on_project}s
            %{on_samples}s
            scale: The :func:`~scanpy.pp.scale` step, which scales the layer the analysis
                reads in place.
            pca: The :func:`~scanpy.pp.pca` step on the layer the analysis reads.
            neighbors: The :func:`~scanpy.pp.neighbors` step.
            umap: The :func:`~scanpy.tl.umap` step.
            leiden: The :func:`~scanpy.tl.leiden` step, by default the undirected ``igraph``
                flavor with two iterations.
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

    def import_clusters(self, table_name: str, clusters_filename: str | Path) -> None:
        """Join cluster assignments from a CSV file onto a table's observations.

        The CSV holds an ``index`` column of observation names and one column per cluster
        assignment; an ``Unnamed: 0`` row-number column, which :meth:`~pandas.DataFrame.to_csv`
        writes by default, is dropped. Observations the CSV does not list get NaN.

        Args:
            table_name: The table to join the clusters onto.
            clusters_filename: The path to the CSV file.

        Raises:
            ValueError: If a CSV column is already in the table's ``obs``.
        """
        clusters = pd_read_csv(clusters_filename, index_col="index", dtype={"index": str})
        clusters = clusters.drop(columns="Unnamed: 0", errors="ignore")
        adata = self.tables.table(table_name)
        adata.obs = adata.obs.join(clusters)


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
    """Cluster expression tables with PCA, the neighbors graph, UMAP, and leiden.

    A step argument of ``True`` runs the step with the pipeline defaults, a mapping runs it
    with those keyword arguments over the defaults, and ``False`` or an empty mapping skips
    it. Leiden clusters are written to ``obs["leiden"]``.

    Args:
        %{TablesAnalyzer:args}s
        %{ClusterExprScanpy.cluster_leiden:args}s
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.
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
    """Embed expression tables with UMAP over an existing neighbors graph.

    Run :func:`~.cluster_expression.cluster_leiden` with ``umap=False`` first to build the
    graph. A ``umap`` of ``True`` runs the step with its defaults, a mapping runs it with
    those keyword arguments over the defaults, and ``False`` or an empty mapping skips it.

    Args:
        %{TablesAnalyzer:args}s
        %{on_project}s
        %{on_samples}s
        umap: The :func:`~scanpy.tl.umap` step.
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.
    """
    ClusterExprScanpy(*args, **kwargs).cluster_leiden(
        on_project=on_project,
        on_samples=on_samples,
        scale=False,
        pca=False,
        neighbors=False,
        umap=umap,
        leiden=False,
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
    """Cluster expression tables with leiden over an existing neighbors graph.

    By default only the leiden step runs; run :func:`~.cluster_expression.cluster_leiden`
    with ``leiden=False`` first to build the graph. A step argument of ``True`` runs the
    step with the pipeline defaults, a mapping runs it with those keyword arguments over the
    defaults, and ``False`` or an empty mapping skips it. Leiden clusters are written to
    ``obs["leiden"]``.

    Args:
        %{TablesAnalyzer:args}s
        %{ClusterExprScanpy.cluster_leiden:args}s
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.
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
    """Rank marker genes per leiden cluster with :mod:`scanpy`.

    :meth:`~.RankAndDendrogramScanpy.rank_genes_groups` ranks genes per ``obs["leiden"]``
    cluster and builds the dendrogram of those clusters on each selected table.

    Args:
        %{TablesAnalyzer:args}s
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.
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
        rank_genes_groups: bool | Mapping[str, Any] = True,
        dendrogram: bool | Mapping[str, Any] = True,
    ) -> None:
        """Rank genes per leiden cluster and build the cluster dendrogram on each table.

        A step argument of ``True`` runs the step with the pipeline defaults, a mapping runs
        it with those keyword arguments over the defaults, and ``False`` or an empty mapping
        skips it.

        Args:
            %{on_project}s
            %{on_samples}s
            rank_genes_groups: The :func:`~scanpy.tl.rank_genes_groups` step on the layer the
                analysis reads, by default a Wilcoxon test over the genes
                ``var["highly_variable"]`` marks.
            dendrogram: The :func:`~scanpy.tl.dendrogram` step.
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
    """Rank genes per leiden cluster and build the cluster dendrogram.

    A step argument of ``True`` runs the step with the pipeline defaults, a mapping runs it
    with those keyword arguments over the defaults, and ``False`` or an empty mapping skips
    it.

    Args:
        %{TablesAnalyzer:args}s
        %{RankAndDendrogramScanpy.rank_genes_groups:args}s
        **kwargs: Keyword arguments for :class:`~.TablesAnalyzer`.
    """
    RankAndDendrogramScanpy(*args, **kwargs).rank_genes_groups(
        on_project=on_project,
        on_samples=on_samples,
        rank_genes_groups=rank_genes_groups,
        dendrogram=dendrogram,
    )
