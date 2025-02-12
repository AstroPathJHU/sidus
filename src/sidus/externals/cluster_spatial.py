"""
Default pipelines to cluster expression data spatially (i.e. find domains).

Only one method currently exists using `SpaCGN`.
"""

from typing import Optional
import random

from anndata import AnnData
import numpy as np
from scipy.sparse import issparse
import SpaGCN as spg
from spatialdata.transformations import get_transformation, Identity
import torch

from ..shared._constants import DCONST
from ..shared._docs import _docstring
from ..tools.sdata_utils.accessors import TablesUtil
from ..tools.sdata_utils.helpers import lookup_element


def _set_rand_seeds(seed=100):
    """
    Helper method to set appropriate rand seeds for spaGCN
    """
    r_seed = t_seed = seed
    random.seed(r_seed)
    torch.manual_seed(t_seed)
    np.random.seed(seed)


@_docstring.interpd
class ClusterSpatialSpaGCN(TablesUtil):
    """
    Default pipelines to cluster based on expression data (i.e. non-spatial)

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.
    """

    def _find_image(self, table_name: str):
        image = lookup_element(
            self.dtview.sdata.images,
            sampleid=table_name.split(DCONST.LABEL_SPACER)[0],
        )
        if len(image) != 1:
            raise ValueError(f"could not find related image for: {table_name}")
        return self.dtview.sdata[image[0]]

    def _get_coords(self, adata: AnnData, image):
        transformation = get_transformation(image, "scale0")
        if isinstance(transformation, Identity):
            scale = 1
        else:
            scale = transformation.scale[0]
        px_coords = adata.obsm["spatial"]
        return (
            (
                np.floor(px_coords[:, 0] / scale).astype(int).tolist(),
                np.floor(px_coords[:, 1] / scale).astype(int).tolist(),
            ),
            px_coords,
        )

    def _refine_spagcn(self, adata, px):
        adj_2d = spg.calculate_adj_matrix(
            x=px[:, 0], y=px[:, 1], histology=False
        )
        refined_pred = spg.refine(
            sample_id=adata.obs.index.tolist(),
            pred=adata.obs["pred"].tolist(),
            dis=adj_2d,
            shape="hexagon",
        )
        adata.obs["refined_pred"] = refined_pred
        adata.obs["refined_pred"] = adata.obs["refined_pred"].astype("category")

    def _spagcn(self, table_name: str, n_clusters):
        #
        adata = self.dtview.table(table_name)
        image = self._find_image(table_name)
        px, co = self._get_coords(adata, image)
        image = image["scale0"]["image"].transpose("y", "x", "c").data.compute()
        #
        adj = spg.calculate_adj_matrix(
            x=px[0],
            y=px[1],
            x_pixel=px[0],
            y_pixel=px[1],
            image=image,
            beta=49,
            alpha=1,
            histology=True,
        )
        # Find the l value given p
        lvalue = spg.search_l(0.5, adj)
        # Search for suitable resolution
        if issparse(adata.X):
            adata.X = np.asarray(adata.X.todense())
        res = spg.search_res(adata, adj, lvalue, n_clusters)
        clf = spg.SpaGCN()
        clf.set_l(lvalue)
        _set_rand_seeds()
        # Run
        clf.train(
            adata,
            adj,
            init_spa=True,
            init="louvain",
            res=res,
            tol=5e-3,
            lr=0.05,
            max_epochs=200,
        )
        y_pred, _ = clf.predict()
        adata.obs["pred"] = y_pred
        adata.obs["pred"] = adata.obs["pred"].astype("category")
        self._refine_spagcn(adata, co)

    def spagcn(
        self,
        on_project: Optional[bool] = False,
        on_samples: Optional[bool] = True,
        n_clusters: Optional[int] = 7,
    ) -> None:
        """
        Run SpaGCN on a set of samples

        Args:
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            n_clusters: Number of clusters to converge on (Defaults to
                7).
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._spagcn(c_table_name, n_clusters)


@_docstring.interpd
def spagcn(
    *args,
    on_project: Optional[bool] = False,
    on_samples: Optional[bool] = True,
    n_clusters: Optional[int] = 7,
    **kwargs,
):
    """
    Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesUtil:args)s
        on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
        on_samples: Perform metrics only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        n_clusters: Number of clusters to converge on (Defaults to
            7).
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    ClusterSpatialSpaGCN(*args, **kwargs).spagcn(
        on_project=on_project, on_samples=on_samples, n_clusters=n_clusters
    )
