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

from sidus.shared._docs import _docstring
from sidus.tools.apply_transforms import apply_transforms_to_geodataframe
from sidus.tools.cluster._models import GCDEC1L, DECTrainer, _set_rand_seeds
from sidus.tools.handlers._handler import ElementHandler
from sidus.tools.spatial import label_matrix_from_geometries
from sidus.utils._math import choose_bandwidth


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

    def __init__(self, *args, n_features: int = 50, n_hidden: int = 50, **kwargs) -> None:

        model = GCDEC1L(n_features, n_hidden, alpha=0.2)
        cfg = SpaGCNTrainConfig(*args, **kwargs)
        super().__init__(model, cfg)


def _tune_resolution(
    embed: np.ndarray,
    adjacency_matrix: np.ndarray,
    n_clusters: int,
    res: float = 0.4,
    step: float = 0.1,
    tol: float = 5e-3,
    lr: float = 0.5,
    max_epochs: int = 10,
    max_run: int = 100,
) -> float:
    """Tune resolution parameter to get desired number of clusters."""
    embed = torch.tensor(embed.copy(), dtype=torch.float32)
    adjacency_matrix = torch.tensor(adjacency_matrix.copy(), dtype=torch.float32)

    #
    def run_at(r: float) -> int:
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
class ClusterSpatialSpaGCN:
    """Default pipelines to cluster based on expression data (i.e. non-spatial).

    Three pipelines exist, one for basic workflow in `scanpy`, one using
    `sctransform` with an R extension (R must be installed), and a third
    to import a file with the clustering data.
    """

    def __init__(
        self,
        *args,
        coordinate_system: str | None = None,
        strict: bool = False,
        **kwargs,
    ) -> None:
        #
        cs = coordinate_system if coordinate_system is not None else False
        self.ehandler = ElementHandler.from_inputs(
            *args, coordinate_system=cs, strict=strict, **kwargs
        )
        self.input_coordinate_system = coordinate_system

    def _get_sample_context(self, sampleid: str) -> ElementHandler:
        """Get an ElementHandler for a given sampleid."""
        sample_context = self.ehandler.get_sample_context(
            sampleid=sampleid, coordinate_system=self.input_coordinate_system
        )
        n_tables = len(sample_context.tables)
        n_images = len(sample_context.images)
        n_shapes = len(sample_context.shapes)
        #
        if n_tables != 1 or n_images != 1 or n_shapes != 1:
            msg = (
                "Exactly one table, one image, and one shape must be present "
                f"per sample to run SpaGCN. Got the following for {sampleid=} "
                f"elements: {n_tables} tables, {n_images} images, and "
                f"{n_shapes} shapes, with ids {sample_context.element_ids}. "
                "Please filter the elements to meet this requirement."
            )
            raise ValueError(msg)
        #
        return sample_context

    def _label_to_adjacency(
        self, label_matrix: np.ndarray, image: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        #
        image_data = image.transpose("y", "x", "c").data.compute()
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

    def _get_adjacency(self, sample_context: ElementHandler) -> tuple[np.ndarray, np.ndarray]:
        #
        scale = sample_context.images.get_scale()
        scale = scale if scale is not None else "0"
        image = sample_context.images.get_image(scale=scale)
        #
        anno = sample_context.shapes.get_element()
        table = sample_context.tables.get_element()
        _, _, instance_key = get_table_keys(table)
        #
        if anno.index.name != instance_key:
            anno = anno.set_index(instance_key)
        #
        anno = anno.loc[anno.index.notna()]
        common_mask = anno.index.isin(table.obs.loc[:, instance_key])
        anno = anno.loc[common_mask]
        #
        label_matrix = label_matrix_from_geometries(
            anno,
            coordinate_system=sample_context.context.coordinate_system,
            shape=image.shape[-2:],
        )
        #
        gdf = apply_transforms_to_geodataframe(
            anno,
            coordinate_system=sample_context.context.coordinate_system,
            copy=True,
        )
        #
        y = gdf.geometry.x.to_numpy()
        x = gdf.geometry.y.to_numpy()
        #
        adj = self._label_to_adjacency(label_matrix, image, x, y)
        #
        bandwidth = choose_bandwidth(adj, k_target=0.5)
        px = np.array([x, y]).T.astype(np.float32)
        #
        return np.exp(-1 * (adj**2) / (2 * (bandwidth**2))), px

    def _refine_spagcn(self, labels: np.ndarray, px: np.ndarray) -> list[str]:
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
            self_cnt = cnts[uniq == self_code][0] if (uniq == self_code).any() else 0
            if self_cnt < 6 / 2 < cnts.max():
                out_codes.append(maj)
            else:
                out_codes.append(self_code)

        return [code_to_label[c] for c in out_codes]

    def _store_results(
        self, sample_context: ElementHandler, y_pred: np.ndarray, px: np.ndarray
    ) -> None:
        #
        adata = self.ehandler.tables.table(sample_context.tables.table_name)
        adata.obs["pred"] = y_pred
        adata.obs["pred"] = adata.obs["pred"].astype("category")
        #
        refined_pred = self._refine_spagcn(adata.obs["pred"], px)
        #
        adata.obs["refined_pred"] = refined_pred
        adata.obs["refined_pred"] = adata.obs["refined_pred"].astype("category")

    def _spagcn(self, sample: ElementHandler, n_clusters: int, use_rep: str) -> None:
        #
        sample_context = self._get_sample_context(sample)
        #
        x = sample_context.tables.get_data(layer_name=use_rep)
        #
        adj, px = self._get_adjacency(sample_context)
        #
        _set_rand_seeds()
        tuned_res = _tune_resolution(x, adj, n_clusters)
        #
        clf = SpaGCNModel(n_features=x.shape[1], n_hidden=x.shape[1], resolution=tuned_res)
        _, _, y_pred = clf.fit_predict(
            torch.tensor(x.copy(), dtype=torch.float32),
            torch.tensor(adj.copy(), dtype=torch.float32),
        )
        #
        self._store_results(sample_context, y_pred, px)

    @_docstring.interpd
    def spagcn(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        n_clusters: int = 7,
        use_rep: str = "X_pca",
    ) -> None:
        """Run SpaGCN on a set of samples.

        Args:
            %{on_project}s
            %{on_samples}s
            n_clusters: Number of clusters to converge on (Defaults to 7).
            use_rep: Table layer or embedding key to use as input.
        """
        samples = self.ehandler.tables.get_samples_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        for sample in samples:
            self._spagcn(sample, n_clusters, use_rep)


@_docstring.interpd
def spagcn(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    n_clusters: int = 7,
    use_rep: str = "X_pca",
    **kwargs,
) -> None:
    """Preprocess the data by running qc metrics and filter cells/genes.

    Args:
        %{data}s
        %{sampleid}s
        %{images}s
        %{shapes}s
        %{tables}s
        %{coordinate_system}s
        %{bbox}s
        %{on_project}s
        %{on_samples}s
        n_clusters: Number of clusters to converge on (Defaults to 7).
        use_rep: Table layer or embedding key to use as input
            (Defaults to "X_pca").
        **kwargs: Arguments to pass to the ElementHandler.
    """
    ClusterSpatialSpaGCN(*args, **kwargs).spagcn(
        on_project=on_project,
        on_samples=on_samples,
        n_clusters=n_clusters,
        use_rep=use_rep,
    )
