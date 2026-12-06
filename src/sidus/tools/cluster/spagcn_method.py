"""adapted from https://github.com/jianhuupenn/SpaGCN.

The original code is licensed under the MIT License Copyright (c) 2020 JianHu,
but is not longer maintained. This version has been modified to fit into
the Sidus framework and to use current best practices.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from geopandas import GeoDataFrame
from scipy.spatial.distance import cdist
from skimage import measure
from spatialdata.models import get_table_keys
from xarray import DataArray

from sidus.logging.exceptions import SpaGCNInputError
from sidus.shared._constants import SpaGCNCONST, SpatialCONST
from sidus.shared._docs import _docstring
from sidus.tools.apply_transforms import apply_transforms_to_geodataframe
from sidus.tools.cluster._models import GCDEC1L, DECTrainer, TrainConfig, _set_rand_seeds
from sidus.tools.handlers._handler import ElementHandler
from sidus.tools.spatial import label_matrix_from_geometries
from sidus.utils._math import choose_bandwidth


@dataclass
class SpaGCNTrainConfig(TrainConfig):
    """Configuration for training :class:`~.SpaGCNModel`, with SpaGCN's settings.

    Training differs from SpaGCN's in three ways. The target distribution is refreshed every
    ``update_interval`` epochs, 10 where SpaGCN refreshes every 3. The fit stops once fewer
    than ``tol`` of the labels change between two refreshes, 10 epochs apart, where SpaGCN
    compares consecutive epochs. The soft assignment weighs an embedding at distance ``d``
    from a cluster center by ``(1 + d**2 / alpha) ** -((alpha + 1) / 2)``, where SpaGCN's
    weight, once normalized, is ``(1 + d**2 / alpha) ** -(alpha + 1)``.
    """

    lr: float = 0.005
    weight_decay: float = 0.0
    n_neighbors: int = 10  # for leiden init
    resolution: float = 0.4  # for leiden init
    ema_mu: float = 0.0  # EMA centers
    ema_p: float = 0.0  # EMA targets
    grad_clip: float = 0.0


class SpaGCNModel(DECTrainer):
    """SpaGCN model trainer, seeded when built so that every fit starts from the same state."""

    def __init__(self, *args, n_features: int = 50, n_hidden: int = 50, **kwargs) -> None:
        _set_rand_seeds()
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
    lr: float = 0.05,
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


class _SpaGCNSample:
    """One sample's table, image, and shapes, each held once and read by name.

    Building it refuses a sample without exactly one of each, or whose table is selected with
    a query clause.
    """

    def __init__(self, sample_context: ElementHandler, sampleid: str) -> None:
        counts = (
            len(sample_context.tables),
            len(sample_context.images),
            len(sample_context.shapes),
        )
        if counts != (1, 1, 1):
            raise SpaGCNInputError(
                SpaGCNInputError.ELEMENT_COUNTS, sampleid, *counts, sample_context.element_ids
            )
        #
        self.context = sample_context
        self.table_name = sample_context.tables.element_ids()[0]
        self.image_name = sample_context.images.element_ids()[0]
        self.shapes_name = sample_context.shapes.element_ids()[0]
        sample_context.tables.refuse_query_clauses(self.table_name)
        self.table = sample_context.tables.get_element()

    def _shapes_in_table_order(self) -> GeoDataFrame:
        """Get the shapes indexed by instance id, one row per table row, in order."""
        shapes = self.context.shapes.query(self.shapes_name)
        _, _, instance_key = get_table_keys(self.table)
        if instance_key in shapes.columns:
            shapes = shapes.set_index(instance_key)
        #
        ids = pd.Index(self.table.obs[instance_key].to_numpy())
        if len(missing := ids[~ids.isin(shapes.index)]):
            raise SpaGCNInputError(
                SpaGCNInputError.MISSING_INSTANCES,
                self.table_name,
                len(missing),
                self.shapes_name,
                list(missing[: SpaGCNCONST.MAX_IDS_SHOWN]),
            )
        repeated = shapes.index[shapes.index.duplicated() & shapes.index.isin(ids)].unique()
        if len(repeated):
            raise SpaGCNInputError(
                SpaGCNInputError.DUPLICATE_INSTANCES,
                self.shapes_name,
                len(repeated),
                list(repeated[: SpaGCNCONST.MAX_IDS_SHOWN]),
            )
        #
        return shapes.loc[ids]

    def _spot_means(self, labels: np.ndarray, image: DataArray, ids: pd.Index) -> np.ndarray:
        """Get each spot's mean of the pixels labeled with its row ``i`` as ``i + 1``."""
        pixels = np.asarray(
            image.transpose(SpatialCONST.Y, SpatialCONST.X, SpatialCONST.C).data
        )
        stats = measure.regionprops_table(
            labels, intensity_image=pixels, properties=("label", "mean_intensity")
        )
        rows = stats["label"] - 1
        covered = np.zeros(len(ids), dtype=bool)
        covered[rows] = True
        if not covered.all():
            uncovered = ids[~covered]
            raise SpaGCNInputError(
                SpaGCNInputError.SPOTS_WITHOUT_PIXELS,
                len(uncovered),
                self.shapes_name,
                self.image_name,
                list(uncovered[: SpaGCNCONST.MAX_IDS_SHOWN]),
            )
        #
        n_channels = image.sizes[SpatialCONST.C]
        means = np.empty((len(ids), n_channels))
        means[rows] = np.column_stack(
            [stats[f"mean_intensity-{c}"] for c in range(n_channels)]
        )
        if len(unread := ids[~np.isfinite(means).all(axis=1)]):
            raise SpaGCNInputError(
                SpaGCNInputError.NON_FINITE_SPOTS,
                len(unread),
                self.shapes_name,
                self.image_name,
                list(unread[: SpaGCNCONST.MAX_IDS_SHOWN]),
            )
        return means

    def _histology(self, means: np.ndarray) -> np.ndarray:
        """Get each spot's z-scored color, its channel ``means`` weighted by their variance."""
        weights = means.var(axis=0)
        # every channel constant across the spots: any weighting gives one constant
        combined = means @ weights / weights.sum() if weights.sum() else means.mean(axis=1)
        spread = combined.std()
        if spread <= SpaGCNCONST.CONTRAST_RTOL * np.abs(combined).max():
            raise SpaGCNInputError(
                SpaGCNInputError.NO_CONTRAST, self.image_name, self.shapes_name
            )
        #
        return (combined - combined.mean()) / spread

    def features(self, use_rep: str) -> np.ndarray:
        """Get the table's ``use_rep``, one row per table row."""
        x = self.context.tables.query(self.table_name, layer_name=use_rep)
        if np.ndim(x) != SpaGCNCONST.MATRIX_NDIM:
            raise SpaGCNInputError(
                SpaGCNInputError.NOT_A_MATRIX, use_rep, self.table_name, np.shape(x)
            )
        if len(unread := self.table.obs_names[~np.isfinite(x).all(axis=1)]):
            raise SpaGCNInputError(
                SpaGCNInputError.NON_FINITE_FEATURES,
                use_rep,
                self.table_name,
                len(unread),
                list(unread[: SpaGCNCONST.MAX_IDS_SHOWN]),
            )
        return x

    def coordinates(self) -> np.ndarray:
        """Get each spot's ``x``, ``y``, and scaled histology, one row per table row.

        The histology z-score is scaled by the larger spread of ``x`` and ``y``.
        """
        coordinate_system = self.context.context.coordinate_system
        scale = self.context.images.get_scale()
        image = self.context.images.query(self.image_name, scale=scale or "0")
        n_channels = image.sizes[SpatialCONST.C]
        if n_channels < SpaGCNCONST.N_CHANNELS:
            raise SpaGCNInputError(SpaGCNInputError.FEW_CHANNELS, self.image_name, n_channels)
        image = image.isel({SpatialCONST.C: slice(0, SpaGCNCONST.N_CHANNELS)})
        #
        shapes = self._shapes_in_table_order()
        labels = label_matrix_from_geometries(
            shapes, coordinate_system=coordinate_system, image=image
        ).to_numpy()
        histology = self._histology(self._spot_means(labels, image, shapes.index))
        #
        centroids = apply_transforms_to_geodataframe(
            shapes, coordinate_system=coordinate_system, copy=True
        ).centroid
        xy = np.column_stack([centroids.x, centroids.y])
        return np.column_stack([xy, histology * xy.std(axis=0).max()])


@_docstring.interpd
class ClusterSpatialSpaGCN:
    """Cluster the spots of each selected sample into spatial domains with SpaGCN.

    A sample's spots are its one shapes element, annotated by its one table, on its one
    image. Spots are linked by their distance in the coordinate system, with the image's
    variance-weighted mean color over each spot as a third axis, and clustered on the
    table's ``use_rep`` through that graph. Every sample is validated and its spot inputs
    built before any table is written.

    Args:
        *args: The data and element selection, passed to :class:`~.ElementHandler`.
        coordinate_system: The coordinate system spot distances are measured in.
        %{strict}s
        **kwargs: Further element selection arguments, passed to :class:`~.ElementHandler`.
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

    @staticmethod
    def _adjacency(coordinates: np.ndarray) -> np.ndarray:
        """Get the Gaussian kernel of the spot distances, its bandwidth set by their degree."""
        distances = cdist(coordinates, coordinates, metric="euclidean")
        bandwidth = choose_bandwidth(distances, k_target=0.5)
        return np.exp(-1 * (distances**2) / (2 * (bandwidth**2)))

    @staticmethod
    def _refine(labels: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Give each spot in a minority among its nearest spots their majority label.

        The nearest spots are the six closest, or all the others in a smaller sample.
        """
        n_neighbors = min(SpaGCNCONST.N_REFINE_NEIGHBORS, len(labels) - 1)
        nearest = np.argpartition(cdist(xy, xy), kth=n_neighbors, axis=1)[:, : n_neighbors + 1]
        #
        values, codes = np.unique(labels, return_inverse=True)
        counts = (codes[nearest][:, :, None] == np.arange(len(values))).sum(axis=1)
        own = counts[np.arange(len(codes)), codes]
        relabel = (own < n_neighbors / 2) & (counts.max(axis=1) > n_neighbors / 2)
        return values[np.where(relabel, counts.argmax(axis=1), codes)]

    def _spagcn(
        self, table: AnnData, x: np.ndarray, coordinates: np.ndarray, n_clusters: int
    ) -> None:
        """Cluster one sample's spots and write ``pred`` and ``refined_pred`` to its table."""
        adjacency = self._adjacency(coordinates)
        tuned_res = _tune_resolution(x, adjacency, n_clusters)
        #
        clf = SpaGCNModel(n_features=x.shape[1], n_hidden=x.shape[1], resolution=tuned_res)
        _, _, y_pred = clf.fit_predict(
            torch.tensor(x.copy(), dtype=torch.float32),
            torch.tensor(adjacency, dtype=torch.float32),
        )
        refined_pred = self._refine(y_pred, coordinates[:, :2])
        #
        table.obs["pred"] = pd.Categorical(y_pred)
        table.obs["refined_pred"] = pd.Categorical(refined_pred)

    def spagcn(self, *, n_clusters: int = 7, use_rep: str = "X_pca") -> None:
        """Cluster every selected sample, see :func:`~.spagcn`.

        Args:
            n_clusters: The number of domains each sample's fit starts from. Training can
                empty some of them, so a sample can end with fewer.
            use_rep: The table layer or ``obsm`` key holding each spot's features as a 2-D
                matrix of finite values.
        """
        samples = []
        for sampleid in self.ehandler.tables.get_samples_to_iter(on_project=False):
            sample_context = self.ehandler.get_sample_context(
                sampleid=sampleid, coordinate_system=self.input_coordinate_system
            )
            sample = _SpaGCNSample(sample_context, sampleid)
            samples.append((sample.table, sample.features(use_rep), sample.coordinates()))
        #
        for table, x, coordinates in samples:
            self._spagcn(table, x, coordinates, n_clusters)


@_docstring.interpd
def spagcn(*args, n_clusters: int = 7, use_rep: str = "X_pca", **kwargs) -> None:
    """Cluster the spots of each sample into spatial domains with SpaGCN.

    SpaGCN groups spots that are alike in expression, lie close together, and sit on
    similar histology. Each selected sample needs exactly one table, the spots it annotates
    as one shapes element, and the image beneath them; each sample is clustered on its own,
    and a project table is left as it is. The histology of a spot is the mean color of the
    image pixels whose centers it covers, read from the image's first three channels. Each
    sample table gains two categorical ``obs`` columns: ``pred``, the domain of each spot,
    and ``refined_pred``, the same domains after each spot in a minority among its six
    nearest spots, or all the others in a smaller sample, takes their majority domain. A run
    on the same data gives the same labels.

    Args:
        %{data}s
        %{sampleid}s
        %{images}s
        %{shapes}s
        %{tables}s
        %{coordinate_system}s
        %{bbox}s
        n_clusters: The number of domains each sample's fit starts from. Training can
            empty some of them, so a sample can end with fewer.
        use_rep: The table layer or ``obsm`` key holding each spot's features as a 2-D
            matrix of finite values.
        **kwargs: Further element selection arguments.

    Raises:
        SpaGCNInputError: If a sample lacks exactly one table, image, and shapes element;
            if ``use_rep`` is not a 2-D matrix of finite values; if a table row's instance
            is missing from the shapes or held there more than once; if a spot covers no
            pixel center of the image or reads a non-finite value from it; or if the image
            has fewer than three channels or no contrast across the spots.
        TableAnalysisSelectionError: If a table is selected with a query, since SpaGCN
            clusters the whole table.

    Example:
        .. code-block:: python

            from sidus import tools as tl

            tl.spagcn(sdata, n_clusters=7, use_rep="X_pca")
            sdata["sample1_rna"].obs[["pred", "refined_pred"]]
    """
    ClusterSpatialSpaGCN(*args, **kwargs).spagcn(n_clusters=n_clusters, use_rep=use_rep)
