"""Default pipelines to cluster based on data from external libraries.

Three pipelines exist, one for basic workflow in `scanpy`, one using
`sctransform` with an R extension (R must be installed), and a third
to import a file with the clustering data.
"""

from sidus.externals.cluster_expression import (
    apply_leiden,
    apply_umap,
    cluster_leiden,
    rank_groups_and_get_dendrogram,
)
from sidus.externals.find_hvg import basic_scanpy, sctransform
from sidus.externals.scanpy_preprocessing import preprocess, sc_qc_metrics

__all__ = (
    "preprocess",
    "sc_qc_metrics",
    "basic_scanpy",
    "sctransform",
    "cluster_leiden",
    "rank_groups_and_get_dendrogram",
    "apply_leiden",
    "apply_umap",
)
