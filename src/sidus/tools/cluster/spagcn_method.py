"""adapted from https://github.com/jianhuupenn/SpaGCN.

The original code is licensed under the MIT License Copyright (c) 2020 JianHu,
but is not longer maintained. This version has been modified to fit into
the Sidus framework and to use current best practices.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from geopandas import GeoDataFrame
from scipy.spatial.distance import cdist
from skimage import measure
from spatialdata.models import get_table_keys
from spatialdata.transformations import (
    Scale,
    Translation,
    get_transformation,
    set_transformation,
)
from spatialdata.transformations import Sequence as TransformSequence
from xarray import DataArray

from sidus.logging.exceptions import SpaGCNInputError, TableAnalysisSelectionError
from sidus.shared._docs import _docstring
from sidus.tools._query._query import Query
from sidus.tools.apply_transforms import apply_transforms_to_geodataframe
from sidus.tools.cluster._models import GCDEC1L, DECTrainer, _set_rand_seeds
from sidus.tools.handlers._handler import ElementHandler
from sidus.tools.spatial import label_matrix_from_geometries
from sidus.utils._images import ImageProperties
from sidus.utils._math import choose_bandwidth

_PIXEL_GRID = "_spagcn_pixel_grid"
_MATRIX_NDIM = 2
_N_CHANNELS = 3
_CONTRAST_RTOL = 1e-6
_N_REFINE_NEIGHBORS = 6
_MAX_IDS_SHOWN = 10


@dataclass
class SpaGCNTrainConfig:
    """Configuration for training :class:`~.SpaGCNModel`, with SpaGCN's defaults."""

    optimizer_name: str = "adam"  # "sgd" or "adam"
    lr: float = 0.005
    weight_decay: float = 0.0
    max_epochs: int = 2000
    update_interval: int = 10
    tol: float = 1e-3
    init_mode: str = "leiden"  # "kmeans", "leiden", "predefined"
    init_labels: Sequence[int] | np.ndarray | None = None  # used if init_mode == "predefined"
    n_clusters: int = 7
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


def _shown(ids: Sequence) -> list:
    """Return the first ids of ``ids``, as many as an error message lists."""
    return list(ids[:_MAX_IDS_SHOWN])


@_docstring.interpd
class ClusterSpatialSpaGCN:
    """Cluster the spots of each selected sample into spatial domains with SpaGCN.

    A sample's spots are its one shapes element, annotated by its one table, on its one
    image. Spots are linked by their distance in the coordinate system, with the image's
    variance-weighted mean colour over each spot as a third axis, and clustered on the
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

    def _get_sample_context(self, sampleid: str) -> ElementHandler:
        """Get the handler of one sample, refusing a selection SpaGCN cannot run on."""
        sample_context = self.ehandler.get_sample_context(
            sampleid=sampleid, coordinate_system=self.input_coordinate_system
        )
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
        table_name = sample_context.tables.element_ids()[0]
        if Query(sample_context.tables.get_attr("query", element_id=table_name)):
            raise TableAnalysisSelectionError(
                TableAnalysisSelectionError.QUERY_CLAUSES, table_name
            )
        #
        return sample_context

    @staticmethod
    def _get_features(sample_context: ElementHandler, use_rep: str) -> np.ndarray:
        """Get the sample table's ``use_rep``, one row per table row."""
        table_name = sample_context.tables.element_ids()[0]
        x = sample_context.tables.query(table_name, layer_name=use_rep)
        if np.ndim(x) != _MATRIX_NDIM:
            raise SpaGCNInputError(
                SpaGCNInputError.NOT_A_MATRIX, use_rep, table_name, np.shape(x)
            )
        return x

    @staticmethod
    def _shapes_in_table_order(sample_context: ElementHandler) -> GeoDataFrame:
        """Get the sample's shapes indexed by instance id, one row per table row in its order.

        The instance id is the shapes' column named by the table's instance key, or their
        index when there is no such column.
        """
        table = sample_context.tables.get_element()
        shapes_name = sample_context.shapes.element_ids()[0]
        shapes = sample_context.shapes.get_element()
        _, _, instance_key = get_table_keys(table)
        if instance_key in shapes.columns:
            shapes = shapes.set_index(instance_key)
        #
        ids = pd.Index(table.obs[instance_key].to_numpy())
        if len(missing := ids[~ids.isin(shapes.index)]):
            raise SpaGCNInputError(
                SpaGCNInputError.MISSING_INSTANCES,
                sample_context.tables.element_ids()[0],
                len(missing),
                shapes_name,
                _shown(missing),
            )
        repeated = shapes.index[shapes.index.duplicated() & shapes.index.isin(ids)].unique()
        if len(repeated):
            raise SpaGCNInputError(
                SpaGCNInputError.DUPLICATE_INSTANCES,
                shapes_name,
                len(repeated),
                _shown(repeated),
            )
        #
        return shapes.loc[ids]

    @staticmethod
    def _label_matrix(
        shapes: GeoDataFrame, image: DataArray, coordinate_system: str
    ) -> np.ndarray:
        """Rasterize ``shapes`` on the pixel grid of ``image``, row ``i`` as label ``i + 1``.

        ``image`` carries pixel-center ``y`` and ``x`` coordinates in ``coordinate_system``;
        the shapes are mapped into the image's pixel frame, where pixel edges are integers.
        """
        properties = ImageProperties.from_spatial_image(image)
        (spacing_y, spacing_x), (origin_y, origin_x) = properties.spacing, properties.origin
        to_grid = TransformSequence(
            [
                get_transformation(shapes, coordinate_system),
                Translation(
                    [spacing_x / 2 - origin_x, spacing_y / 2 - origin_y], axes=("x", "y")
                ),
                Scale([1 / spacing_x, 1 / spacing_y], axes=("x", "y")),
            ]
        )
        grid_shapes = shapes.copy()
        set_transformation(grid_shapes, to_grid, _PIXEL_GRID)
        return label_matrix_from_geometries(
            grid_shapes,
            coordinate_system=_PIXEL_GRID,
            shape=(image.sizes["y"], image.sizes["x"]),
            copy=False,
        ).to_numpy()

    @staticmethod
    def _histology(
        labels: np.ndarray, image: DataArray, ids: pd.Index, names: tuple[str, str]
    ) -> np.ndarray:
        """Get each spot's z-scored colour, its channel means weighted by their variance.

        ``names`` are the image's and the shapes' element ids, for the error messages.
        """
        pixels = np.asarray(image.transpose("y", "x", "c").data)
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
                names[1],
                names[0],
                _shown(uncovered),
            )
        #
        means = np.empty((len(ids), image.sizes["c"]))
        means[rows] = np.column_stack(
            [stats[f"mean_intensity-{c}"] for c in range(image.sizes["c"])]
        )
        weights = means.var(axis=0)
        # every channel constant across the spots: any weighting gives one constant
        combined = means @ weights / weights.sum() if weights.sum() else means.mean(axis=1)
        spread = combined.std()
        if spread <= _CONTRAST_RTOL * np.abs(combined).max():
            raise SpaGCNInputError(SpaGCNInputError.NO_CONTRAST, *names)
        #
        return (combined - combined.mean()) / spread

    def _spot_coordinates(self, sample_context: ElementHandler) -> np.ndarray:
        """Get each spot's ``x``, ``y``, and scaled histology, one row per table row.

        The histology z-score is scaled by the larger spread of ``x`` and ``y``.
        """
        coordinate_system = sample_context.context.coordinate_system
        image_name = sample_context.images.element_ids()[0]
        scale = sample_context.images.get_scale()
        image = sample_context.images.query(image_name, scale=scale or "0")
        if image.sizes["c"] < _N_CHANNELS:
            raise SpaGCNInputError(SpaGCNInputError.FEW_CHANNELS, image_name, image.sizes["c"])
        image = image.isel(c=slice(0, _N_CHANNELS))
        #
        shapes = self._shapes_in_table_order(sample_context)
        labels = self._label_matrix(shapes, image, coordinate_system)
        names = (image_name, sample_context.shapes.element_ids()[0])
        histology = self._histology(labels, image, shapes.index, names)
        #
        centroids = apply_transforms_to_geodataframe(
            shapes, coordinate_system=coordinate_system, copy=True
        ).centroid
        xy = np.column_stack([centroids.x, centroids.y])
        return np.column_stack([xy, histology * xy.std(axis=0).max()])

    @staticmethod
    def _adjacency(coordinates: np.ndarray) -> np.ndarray:
        """Get the Gaussian kernel of the spots' distances, its bandwidth set by their degree."""
        distances = cdist(coordinates, coordinates, metric="euclidean")
        bandwidth = choose_bandwidth(distances, k_target=0.5)
        return np.exp(-1 * (distances**2) / (2 * (bandwidth**2)))

    @staticmethod
    def _refine(labels: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Give each spot in a minority among its nearest spots their majority label.

        The nearest spots are the six closest, or all the others in a smaller sample.
        """
        n_neighbors = min(_N_REFINE_NEIGHBORS, len(labels) - 1)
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
            n_clusters: The number of domains to find in each sample.
            use_rep: The table layer or ``obsm`` key holding the spot features.
        """
        samples = []
        for sampleid in self.ehandler.tables.get_samples_to_iter(on_project=False):
            sample_context = self._get_sample_context(sampleid)
            samples.append(
                (
                    sample_context.tables.get_element(),
                    self._get_features(sample_context, use_rep),
                    self._spot_coordinates(sample_context),
                )
            )
        #
        for table, x, coordinates in samples:
            self._spagcn(table, x, coordinates, n_clusters)


@_docstring.interpd
def spagcn(*args, n_clusters: int = 7, use_rep: str = "X_pca", **kwargs) -> None:
    """Cluster the spots of each sample into spatial domains with SpaGCN.

    SpaGCN groups spots that are alike in expression, lie close together, and sit on
    similar histology. Each selected sample needs exactly one table, the spots it annotates
    as one shapes element, and the image beneath them; each sample is clustered on its own,
    and a project table is left as it is. The histology of a spot is the mean colour of the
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
        coordinate_system: The coordinate system spot distances are measured in. When
            omitted, the one the selected elements share.
        n_clusters: The number of domains to find in each sample.
        use_rep: The table layer or ``obsm`` key holding each spot's features as a 2-D
            matrix.
        **kwargs: Further element selection arguments.

    Raises:
        SpaGCNInputError: If a sample lacks exactly one table, image, and shapes element;
            if ``use_rep`` is not a 2-D matrix; if a table row's instance is missing from
            the shapes or held there more than once; if a spot covers no pixel center of the
            image; or if the image has fewer than three channels or no contrast across the
            spots.
        TableAnalysisSelectionError: If a table is selected with a query, since SpaGCN
            clusters the whole table.

    Example:
        .. code-block:: python

            from sidus import tools as tl

            tl.spagcn(sdata, n_clusters=7, use_rep="X_pca")
            sdata["sample1_rna"].obs[["pred", "refined_pred"]]
    """
    ClusterSpatialSpaGCN(*args, **kwargs).spagcn(n_clusters=n_clusters, use_rep=use_rep)
