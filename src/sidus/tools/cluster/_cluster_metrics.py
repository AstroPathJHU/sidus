"""
This module contains functionality for evaluating clustering results.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from anndata import AnnData
import numpy as np
from igraph import Graph
from pandas import DataFrame
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score

from sidus.externals.cluster_expression import apply_leiden
from sidus.logging import sidus_logger
from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer


def compute_igraph_modularity(
    adata: AnnData, labels: np.ndarray, graph: csr_matrix | None = None
) -> Any:
    """
    Compute the modularity of a graph using igraph.

    If graph is None, it will use the connectivities from the AnnData object.

    Args:
        adata: AnnData object containing the graph data.
        labels: Array-like of labels for the nodes in the graph.
        graph: Optional; a sparse matrix representing the graph. If None,
            uses adata.obsp['connectivities'].

    Returns:
        The modularity score of the graph.
    """

    if graph is None:
        graph = adata.obsp["connectivities"]

    if isinstance(graph, str):
        if graph in adata.obsp.keys():
            graph = adata.obsp[graph]
        else:
            raise ValueError(f"Graph '{graph}' not found in adata.obsp.")
    elif not hasattr(graph, "tocoo"):
        raise TypeError(
            "Graph must be a sparse matrix or a string key in adata.obsp."
        )

    if graph.shape[0] != len(labels):
        raise ValueError(
            "The number of nodes in the graph does "
            "not match the number of labels."
        )

    # Create the igraph Graph object
    sources, targets = graph.nonzero()
    weights = graph[sources, targets].A1
    edges = list(zip(sources.tolist(), targets.tolist()))

    g = Graph(n=graph.shape[0], edges=edges, edge_attrs={"weight": weights})
    return g.modularity(membership=labels, weights="weight")


@_docstring.interpd
class ClusterEval(TablesAnalyzer):
    """
    class for evaluating clustering results.

    Args:
        %(TablesAnalyzer:args)s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """

    def __init__(
        self,
        *args,
        method: str = "leiden",
        param_list: list | None = None,
        use_rep: str = "X_pca",
        cluster_prefix: str = "cluster",
        neighbors_key: str = "neighbors",
        leiden_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> None:
        super().__init__(*args, use_tables_filter=True, **kwargs)
        self._method = method.lower()
        self._param_list = param_list
        self._use_rep = use_rep
        self._cluster_prefix = cluster_prefix
        self._leiden_kwargs = leiden_kwargs
        self._neighbors_key = neighbors_key
        self._metrics = []

    @property
    def param_list(self) -> list:
        """
        Get the parameter list for the clustering method.
        """
        if self._param_list is not None:
            return self._param_list
        if self._method == "leiden":
            return np.arange(0.1, 1, 0.05)
        if self._method == "kmeans":
            return np.arange(5, 20, 1)
        raise ValueError(
            f"method must be 'leiden' or 'kmeans' not {self._method}"
        )

    def cluster_key(self, param: float | int) -> str:
        """
        Generate the cluster key based on the method and parameter.
        """
        if self._method == "leiden":
            return f"{self._cluster_prefix}_{param:.2f}"
        return f"{self._cluster_prefix}_k{param}"

    def _leiden_clustering(self, c_table_name: str, param: float) -> np.ndarray:
        apply_leiden(
            self.thandler.sdata,
            table_name=c_table_name,
            leiden={
                "resolution": param,
                "key_added": self.cluster_key(param),
                "neighbors_key": self._neighbors_key,
                **self._leiden_kwargs,
            },
        )
        adata = self.thandler.table(table_name=c_table_name)
        return adata.obs[self.cluster_key(param)].astype(str).to_numpy()

    def _kmeans_clustering(self, c_table_name: str, param: int) -> np.ndarray:
        adata = self.thandler.table(table_name=c_table_name)
        kmeans = KMeans(n_clusters=param, n_init="auto", random_state=0)
        labels = kmeans.fit_predict(
            self.thandler.layer(adata, layer=self._use_rep)
        ).astype(str)
        adata.obs[self.cluster_key(param)] = labels
        return labels

    def _get_metrics(
        self, c_table_name: str, param: float | int, labels: np.ndarray
    ) -> None:
        """
        Calculate clustering metrics for the given labels.
        """
        adata = self.thandler.table(table_name=c_table_name)
        n_clusters = len(np.unique(labels))
        sidus_logger.debug("Number of clusters: %d", n_clusters)
        if n_clusters < 2:
            return
        ch_index = calinski_harabasz_score(
            self.thandler.layer(adata, layer=self._use_rep), labels
        )
        sidus_logger.debug("Calinski-Harabasz Index: %.2f", ch_index)
        if self._method == "leiden":
            labels_int = [int(lbl) for lbl in labels]
            connectivities_key = adata.uns[self._neighbors_key][
                "connectivities_key"
            ]
            graph = adata.obsp.get(connectivities_key)
            mod = compute_igraph_modularity(adata, labels_int, graph=graph)
        else:
            mod = np.nan
        sidus_logger.debug("Modularity: %.4f", mod)

        self._metrics.append(
            {
                "table_name": c_table_name,
                "method": self._method,
                "param": param,
                "cluster_key": self.cluster_key(param),
                "n_clusters": n_clusters,
                "modularity": mod,
                "calinski_harabasz": ch_index,
            }
        )

    def evaluate_clustering(
        self, on_project: bool = True, on_samples: bool = True
    ) -> DataFrame:
        """
        Evaluate clustering quality across resolutions (Leiden) or k (KMeans).

        Args:
            %(on_project)s
            %(on_samples)s
        """
        table_names = self.thandler.get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            sidus_logger.debug(
                "Evaluating clustering for table: %s", c_table_name
            )
            for param in self.param_list:
                sidus_logger.debug(
                    "Evaluating %s with param=%.2f", self._method, param
                )
                #
                if self._method == "leiden":
                    labels = self._leiden_clustering(c_table_name, param)

                else:
                    labels = self._kmeans_clustering(c_table_name, param)
                #
                self._get_metrics(c_table_name, param, labels)
        #
        return DataFrame(self._metrics)


@_docstring.interpd
def evaluate_clustering(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    method: str = "leiden",
    param_list: list | None = None,
    use_rep: str = "X_pca",
    cluster_prefix: str = "cluster",
    neighbors_key: str = "neighbors",
    leiden_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
):
    """
    Evaluate clustering quality across resolutions (Leiden) or k (KMeans).

    Args:
        %(ClusterEval:args)s
        %(on_project)s
        %(on_samples)s
        method: 'leiden' or 'kmeans'.
        param_list:  Resolutions (Leiden) or n_clusters (KMeans).
        use_rep: Key from .obsm to use for distance-based metrics.
        cluster_prefix: Prefix for storing cluster labels in obs.
    """
    return ClusterEval(
        *args,
        method=method,
        param_list=param_list,
        use_rep=use_rep,
        cluster_prefix=cluster_prefix,
        neighbors_key=neighbors_key,
        leiden_kwargs=leiden_kwargs,
        **kwargs,
    ).evaluate_clustering(on_project=on_project, on_samples=on_samples)
