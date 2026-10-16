"""Helper functions for testing sidus.

Contains functions that setup specific use cases (`_translated_cs`, `_scaled_cs`), also
set up to carry reusable assertions functions as needed (`assert_fills_match_outlines`,
the `refuse_compute` dask scheduler, `label_values`, `computed_values`), and carries
deprecated functions which load data from disk (these are being phased out).
"""

from warnings import catch_warnings, simplefilter

import awkward as ak
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from spatialdata.transformations import Scale, set_transformation
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine
from spatialdata_io import visium as visum_rna_io
from xarray import DataArray

from sidus import externals as ext
from sidus import io
from sidus.shared._constants import MODALITYCONST, SpatialDataCONST
from sidus.utils._tables import rename_table_with_sampleid
from sidus.utils._utils import _safe_compute


def _translated_cs(image: DataArray, *, cs: str = "out", tx: float = 10.0, ty: float = -5.0):
    """Attach a simple 2D translation transform for a coordinate system."""
    m = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
    _set_transformations(image, {cs: t})
    return image


def _scaled_cs(element, *, cs: str = "scaled", sx: float = 10.0, sy: float = 10.0):
    """Attach a Scale transform for a coordinate system, alongside existing transforms."""
    set_transformation(element, Scale([sx, sy], axes=("x", "y")), cs)
    return element


def assert_fills_match_outlines(ax: Axes, n_outlines: int | None = None) -> None:
    """Assert the boundary outlines drawn on ``ax`` carry the RGBA of the polygon fills.

    Compares the face colours of the first fill collection with the edge colours of the
    first ``LineCollection`` once both have resolved their scalar mappables. When
    ``n_outlines`` is given, that many outlines must have been drawn.
    """
    __tracebackhide__ = True  # pylint: disable=unused-variable
    for collection in ax.collections:
        collection.update_scalarmappable()
    fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
    outlines = [c for c in ax.collections if isinstance(c, LineCollection)]
    fill_colors, outline_colors = fills[0].get_facecolors(), outlines[0].get_edgecolors()
    np.testing.assert_allclose(outline_colors, fill_colors)
    if n_outlines is not None:
        assert len(outline_colors) == n_outlines


def refuse_compute(*_, **__):
    """A dask scheduler that fails the test: nothing run under it may compute.

    Use as ``dask.config.set(scheduler=refuse_compute)`` around code that must stay lazy.
    """
    msg = "a dask collection was computed"
    raise AssertionError(msg)


def label_values(series: pd.Series) -> list:
    """A label column's values as plain objects, missing labels as ``None``."""
    return series.astype(object).where(series.notna(), None).tolist()


def computed_values(out):
    """A result's computed values, as a list for a series, whichever frame type produced it."""
    out = _safe_compute(out)
    return out.tolist() if isinstance(out, pd.Series) else out


def load_rna_sdata(sampleid, datafiles, *, with_attrs=True):
    """A spatial data object for pt15; phasing out."""
    sample_path = datafiles / sampleid
    #
    with catch_warnings():
        simplefilter("ignore")
        sdata = visum_rna_io(path=sample_path / "spatial_rna", dataset_id=sampleid)
    #
    if with_attrs:
        rename_table_with_sampleid(
            sdata,
            table_name=SpatialDataCONST.TABLE_ID,
            datatype=MODALITYCONST.RNA_DATATYPE,
            modality=MODALITYCONST.VISIUM_MODALITY_ID,
            merged_key=MODALITYCONST.RNA_MERGED_KEY,
            sampleid=sampleid,
        )
    return sdata


def load_astropath_plotting_sdata(sampleid, datafiles):
    """Load astropath sdata object; phasing out."""
    sample_path = datafiles / sampleid
    return io.load_astropath(
        1, sample_path, slideid=sampleid, image=True, cells_table=True, cells_boundaries=True
    )


def preprocessed_sample(
    sampleid,
    datafiles,
    *,
    dummy_categories=False,
    dummy_copy=False,
    rank_groups=False,
    awkward_array=False,
):
    """Load and preprocess the visium sample; phasing out."""
    sample_path = datafiles / sampleid
    sample = io.load_visium(sampleid, sample_path, datatype="rna")
    ext.preprocess(sample)
    #
    sample_name = f"{sampleid}_rna"
    rng = np.random.default_rng(seed=42)
    #
    if dummy_copy:
        sample["dummy"] = sample[sample_name].copy()
    #
    if dummy_categories:
        cat_1 = ["Cat", "Dog", "Hamster", "Rabbit"]
        cat_2 = ["A", "B"]
        #
        _sample_1 = rng.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = rng.choice(cat_2, len(sample[sample_name].obs.index))
        #
        sample[sample_name].obs["cat_1"] = _sample_1
        sample[sample_name].obs["cat_2"] = _sample_2
    #
    if rank_groups:
        ext.basic_scanpy(sample)
        ext.cluster_leiden(sample)
        ext.rank_groups_and_get_dendrogram(sample)
    #
    if awkward_array:
        cat_1 = ["A", "B", "C", "D"]
        _sample_1 = rng.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = rng.integers(low=0, high=100, size=len(sample[sample_name].obs.index))
        result = [
            [{"locus": _sample_1[i], "umi_count": _sample_2[i]}]
            for i, _ in enumerate(sample[sample_name].obs.index)
        ]
        sample[sample_name].obsm["airr"] = ak.Array(result)

    #
    return sample
