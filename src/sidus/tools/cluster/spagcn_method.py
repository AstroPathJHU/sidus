"""adapted from https://github.com/jianhuupenn/SpaGCN.

The original code is licensed under the MIT License Copyright (c) 2020 JianHu,
but is not longer maintained. This version has been modified to fit into
the Sidus framework and to use current best practices.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from skimage import measure
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from xarray import DataTree

from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.tools._math import choose_bandwidth
from sidus.tools.cluster._models import GCDEC1L, DECTrainer, _set_rand_seeds
from sidus.tools.handlers._tables import (
    TablesAnalyzer,
    _get_regions_in_table,
)
from sidus.tools.sdata_utils import lookup_element
from sidus.tools.spatial import _transform_geoms, label_matrix_from_points


@dataclass
class SpaGCNTrainConfig:
    """Configuration for training DECTrainer."""

    optimizer_name: str = "adam"  # "sgd" or "adam"
    row_l2: bool = False
    lr: float = 0.005
    weight_decay: float = 0.0
    max_epochs: int = 2000
    update_interval: int = 10
    tol: float = 1e-3
    init_mode: str = "leiden"  # "kmeans", "leiden", "predefined"
    init_labels = None  # used if init_mode == "predefined"
    n_clusters: int = 7
    n_neighbors: int = 10  # for leiden init
    resolution: float = 0.4  # for leiden init
    update_mu: bool = False
    ema_mu: float = 1  # EMA centers
    ema_p: float = 1  # EMA targets
    grad_clip: float = 0.0
    verbose: bool = False


class SpaGCNModel(DECTrainer):
    """SpaGCN model trainer."""

    def __init__(self, *args, n_features=50, n_hidden=50, **kwargs):

        model = GCDEC1L(n_features, n_hidden, alpha=0.2)
        cfg = SpaGCNTrainConfig(*args, **kwargs)
        super().__init__(model, cfg)


def _tune_resolution(
    embed,
    adjacency_matrix,
    n_clusters,
    res=0.4,
    step=0.1,
    tol=5e-3,
    lr=0.5,
    max_epochs=10,
    max_run=100,
):
    """Tune resolution parameter to get desired number of clusters."""
    embed = torch.tensor(embed.copy(), dtype=torch.float32)
    adjacency_matrix = torch.tensor(
        adjacency_matrix.copy(), dtype=torch.float32
    )

    #
    def run_at(r):
        clf = SpaGCNModel(
            n_features=embed.shape[1],
            n_hidden=embed.shape[1],
            resolution=r,
            tol=tol,
            lr=lr,
            max_epochs=max_epochs,
            verbose=False,
        )
        _, _, y_pred = clf.fit_predict(embed, adjacency_matrix)
        return len(set(y_pred))

    cur = run_at(res)
    for _ in range(max_run):
        if cur == n_clusters:
            break
        d = np.sign(n_clusters - cur) or 1.0
        trial_res = res + d * step
        trial = run_at(trial_res)
        if (n_clusters - cur) * (n_clusters - trial) > 0:
            res, cur = trial_res, trial
        else:
            if trial == n_clusters:
                return trial_res
            step *= 0.5
    return res


@_docstring.interpd
class ClusterSpatialSpaGCN(TablesAnalyzer):
    """Default pipelines to cluster based on expression data (i.e. non-spatial).

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_tables_filter=True, **kwargs)

    def _find_image(self, table_name: str, image_element_id=None):
        image = lookup_element(
            self.thandler.sdata.images,
            image_element_id,
            sampleid=table_name.rsplit(DCONST.LABEL_SPACER, 1)[0],
            expected=1,
        )
        return image[0]

    def _get_transformation(self, image_id, shapes_id):
        tforms = get_transformation(self.thandler.sdata[image_id], get_all=True)
        #
        if shapes_id in tforms:
            return tforms[shapes_id]
        if "global" in tforms:
            return tforms["global"]
        raise ValueError(
            f"could not find transformation for shapes {shapes_id} "
            f"and image {image_id}"
        )

    def _find_shapes(self, table_name: str, image_id):
        # shapes = lookup_element(
        #    self.sdata.shapes,
        #    shapes_element_id,
        #    sampleid=table_name.rsplit(DCONST.LABEL_SPACER, 1)[0],
        #    expected_n=1,
        # )[0]
        #
        table = self.thandler.table(table_name)
        region, _, instance_key = get_table_keys(table)
        tform = self._get_transformation(image_id, region)
        #
        shapes = self.thandler.sdata.shapes[region]
        #
        return _get_regions_in_table(table, shapes, instance_key), tform

    def _label_to_adjacency(self, label_matrix, image_data, x, y):
        stats = measure.regionprops_table(
            label_matrix,
            intensity_image=image_data,
            properties=["label", "mean_intensity"],
        )
        c0, c1, c2 = (
            stats["mean_intensity-0"],
            stats["mean_intensity-1"],
            stats["mean_intensity-2"],
        )
        c3 = (c0 * np.var(c0) + c1 * np.var(c1) + c2 * np.var(c2)) / (
            np.var(c0) + np.var(c1) + np.var(c2)
        )
        c4 = (c3 - np.mean(c3)) / np.std(c3)
        z = c4 * np.max([np.std(x), np.std(y)]) * 1
        _x = np.array([x, y, z]).T.astype(np.float32)
        #
        return cdist(_x, _x, metric="euclidean")

    def _get_adjacency(self, image_id, shapes, tform):
        #
        image = self.thandler.sdata[image_id]
        #
        if isinstance(image, DataTree):
            image = image["scale0"]
        #
        image_data = image["image"].transpose("y", "x", "c").data.compute()
        #
        gdf = _transform_geoms(
            shapes, transform=tform, inverse=True, inplace=False
        )
        #
        y = gdf.geometry.x.to_numpy()
        x = gdf.geometry.y.to_numpy()
        #
        label_matrix = label_matrix_from_points(
            shapes, tform, size=image_data.shape[:2]
        )
        #
        adj = self._label_to_adjacency(label_matrix, image_data, x, y)
        #
        bandwidth = choose_bandwidth(adj, k_target=0.5)
        px = np.array([x, y]).T.astype(np.float32)
        #
        return np.exp(-1 * (adj**2) / (2 * (bandwidth**2))), px

    def _get_rep(self, table_name, use_rep):
        adata = self.thandler.table(table_name)
        return self.thandler.layer(adata, layer=use_rep)

    def _refine_spagcn(self, labels, px):
        #
        adj_2d = cdist(px, px, metric="euclidean")
        #
        cat = pd.Categorical(labels)
        lab_codes = cat.codes
        code_to_label = dict(enumerate(cat.categories))
        #
        nb_idx = np.argpartition(adj_2d, kth=6, axis=1)[:, :7]
        #
        out_codes = []
        for i in range(adj_2d.shape[0]):
            #
            uniq, cnts = np.unique(lab_codes[nb_idx[i]], return_counts=True)
            maj = uniq[np.argmax(cnts)]
            self_code = lab_codes[i]
            self_cnt = (
                cnts[uniq == self_code][0] if (uniq == self_code).any() else 0
            )
            if self_cnt < 6 / 2 < cnts.max():
                out_codes.append(maj)
            else:
                out_codes.append(self_code)

        return [code_to_label[c] for c in out_codes]

    def _store_results(self, table_name, y_pred, px):
        #
        adata = self.thandler.table(table_name)
        adata.obs["pred"] = y_pred
        adata.obs["pred"] = adata.obs["pred"].astype("category")
        #
        refined_pred = self._refine_spagcn(adata.obs["pred"], px)
        #
        adata.obs["refined_pred"] = refined_pred
        adata.obs["refined_pred"] = adata.obs["refined_pred"].astype("category")

    def _spagcn(self, table_name, n_clusters, image_element_id, use_rep):
        #
        x = self._get_rep(table_name, use_rep)
        image_id = self._find_image(
            table_name, image_element_id=image_element_id
        )
        shapes, tform = self._find_shapes(table_name, image_id)
        #
        adj, px = self._get_adjacency(image_id, shapes, tform)
        #
        _set_rand_seeds()
        tuned_res = _tune_resolution(x, adj, n_clusters)
        #
        clf = SpaGCNModel(
            n_features=x.shape[1], n_hidden=x.shape[1], resolution=tuned_res
        )
        _, _, y_pred = clf.fit_predict(
            torch.tensor(x.copy(), dtype=torch.float32),
            torch.tensor(adj.copy(), dtype=torch.float32),
        )
        #
        self._store_results(table_name, y_pred, px)

    @_docstring.interpd
    def spagcn(
        self,
        on_project: bool = False,
        on_samples: bool = True,
        n_clusters: int = 7,
        image_element_id=None,
        use_rep="X_pca",
    ) -> None:
        """Run SpaGCN on a set of samples.

        Args:
            %(on_project)s
            %(on_samples)s
            n_clusters: Number of clusters to converge on (Defaults to 7).
            image_element_id: Optional image element selector.
            use_rep: Table layer or embedding key to use as input.
        """
        table_names = self.thandler.get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._spagcn(c_table_name, n_clusters, image_element_id, use_rep)


@_docstring.interpd
def spagcn(
    *args,
    on_project: bool = False,
    on_samples: bool = True,
    n_clusters: int = 7,
    image_element_id=None,
    use_rep="X_pca",
    **kwargs,
):
    """Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %(TablesAnalyzer:args)s
        %(on_project)s
        %(on_samples)s
        n_clusters: Number of clusters to converge on (Defaults to 7).
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """
    ClusterSpatialSpaGCN(*args, **kwargs).spagcn(
        on_project=on_project,
        on_samples=on_samples,
        n_clusters=n_clusters,
        image_element_id=image_element_id,
        use_rep=use_rep,
    )
