"""my conftest."""

from collections.abc import Mapping
from warnings import catch_warnings, simplefilter

import awkward as ak
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from spatialdata import SpatialData
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine
from spatialdata_io import visium as visum_rna_io
from xarray import DataArray

from sidus import externals as ext
from sidus import io
from sidus.shared._constants import MODALITYCONST, SpatialDataCONST
from sidus.shared.utils._tables import update_sidus_attrs
from tests._data import ConfigSettings
from tests._factories import PolygonConfig, create_polygons


def parametrize_with_names(argnames, argvalues, **kwargs):
    """A helper function to parametrize tests with informative IDs.

    This function allows you to provide a comma-separated string of argument
    names (e.g., "arg1,arg2") and a list of argument values. It will generate
    test IDs in the format "arg1:value1,arg2:value2" for each set of argument
    values, making it easier to identify which test case corresponds to which
    parameters when running tests.
    """
    # Split names into a list (e.g., "val,val2" -> ["val", "val2"])
    names = [name.strip() for name in argnames.split(",")]

    # Calculate total number of individual values we expect to process
    # for the ID function (rows * columns)
    names_consumable = names * len(argvalues)

    def idfn(value):
        # Pop the first name off the list to match the current value
        argname = names_consumable.pop(0)
        return f"{argname}:{value}"

    # Only apply our custom ID function if the user didn't provide one
    if "ids" not in kwargs:
        kwargs["ids"] = idfn

    return pytest.mark.parametrize(argnames, argvalues, **kwargs)


def _translated_cs(image: DataArray, *, cs: str = "out", tx: float = 10.0, ty: float = -5.0):
    """Attach a simple 2D translation transform for a coordinate system."""
    m = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
    _set_transformations(image, {cs: t})
    return image


def _test_polygons(sampleid="test", count=3, n_extra_samples=1, offset=0.0) -> gpd.GeoDataFrame:
    """Create a GeoDataFrame with synthetic polygon geometries for testing.

    This is a backward-compatible wrapper around the factory function.
    For new code, use create_polygons() from _factories directly.

    Returns:
        GeoDataFrame with geometry column and cell metadata columns.
    """
    sampleids = [sampleid] + [f"S_{i + 1}" for i in range(n_extra_samples)]
    #
    polygons = []
    for i, sample in enumerate(sampleids):
        config = PolygonConfig(
            sampleid=sample,
            count=count,
            seed=ConfigSettings.DEFAULT_RANDOM_SEED,
        )
        polygons.append(create_polygons(config, offset=float(i) + offset))
    #
    return pd.concat(polygons)


def _mock_sdata(
    image=None,
    sampleid="test",
    dtype="rna",
    obs_cols: str | Mapping[str, list] = "total_counts",
    *,
    with_attrs=True,
    n_cells=3,
    n_extra_samples=1,
):
    """Helper to create SpatialData with two tables, images, and one shape.

    This function creates a SpatialData object with the following structure:
        - One table with n_cells rows, containing specified obs_cols (default is "total_counts").
        - One mock table with the same number of rows and an additional column.
          "another_column" that is pointed to the "dummy_shapes" region.
        - One polygon shape GeoDataFrame with n_cells geometries.
          The default columns are "sampleid", "cell_id", "phenotype", "immune", "region",
          "geometry".
        - Optional image data if provided.

    Args:
        image: Optional image data to include in the SpatialData.
        sampleid: Sample identifier for the data.
        dtype: Data type for the table (default is "rna").
        obs_cols: Column(s) to include in the table's obs. Can be a string or a
            mapping of column names to values.
        with_attrs: If True, update the SpatialData with sidus attributes.
        n_cells: Number of cells (rows) in the table.
        n_extra_samples: Number of extra samples to create in the polygon
            shape.

    """
    polygon_config = _test_polygons(
        sampleid=sampleid, count=n_cells, n_extra_samples=n_extra_samples
    )
    #
    cell_ids = polygon_config.query("sampleid == @sampleid").index
    #
    table = AnnData(np.zeros((n_cells, 1)))
    #
    obs_vals = (
        {obs_cols: [i * 5 for i in range(1, n_cells + 1)]}
        if isinstance(obs_cols, str)
        else obs_cols
    )
    #
    for col, vals in obs_vals.items():
        if all(isinstance(v, str) for v in vals):
            table.obs[col] = pd.Categorical(vals)
        else:
            table.obs[col] = vals
    #
    table.obs["cell_id"] = cell_ids.array
    table.obs["regions"] = pd.Categorical([f"{sampleid}_shapes"] * n_cells)
    table.uns["spatialdata_attrs"] = {
        "instance_key": "cell_id",
        "region_key": "regions",
        "region": [f"{sampleid}_shapes"],
    }
    #
    dummy = table.copy()
    dummy.obs["another_column"] = pd.Series(np.arange(n_cells), dtype=float)
    dummy.obs["regions"] = pd.Categorical(["dummy_shapes"] * n_cells)
    dummy.uns["spatialdata_attrs"] = {
        "instance_key": "cell_id",
        "region_key": "regions",
        "region": ["dummy_shapes"],
    }
    #
    elements = {
        f"{sampleid}_{dtype}": table,
        "dummy": dummy,
        f"{sampleid}_shapes": polygon_config,
        "dummy_shapes": polygon_config.copy(),
    }
    if image is not None:
        elements[f"{sampleid}_hires_image"] = image
        elements[f"{sampleid}_lowres_image"] = image
    #
    sdata = SpatialData.init_from_elements(elements)
    #
    if not with_attrs:
        return sdata
    #
    return update_sidus_attrs(
        sdata,
        table_key=f"{sampleid}_{dtype}",
        datatype_key=dtype,
        modality_key=MODALITYCONST.VISIUM_MODALITY_ID,
        merged_key=MODALITYCONST.RNA_MERGED_KEY,
        sampleid=sampleid,
    )


def _mock_sdata_misaligned(
    image=None,
    sampleid="test",
    sampleid_2="test_2",
    dtype="rna",
    obs_cols: str | Mapping[str, list] = "total_counts",
    *,
    n_cells=3,
    n_extra_samples=1,
):
    """Adds a second table and shape to mock_sdata with misaligned shapes.

    The shapes are misaligned with the table, meaning that the instance_key
    in the shapes does not match the instance_key in the table.
    """
    sdata = _mock_sdata(
        image=image,
        sampleid=sampleid,
        dtype=dtype,
        obs_cols=obs_cols,
        n_cells=n_cells,
        n_extra_samples=n_extra_samples,
    )
    #
    test_2_table = sdata[f"{sampleid}_{dtype}"].copy()
    #
    test_2_table.obs["spots_id"] = test_2_table.obs["cell_id"].astype(str) + "_spots"
    test_2_table.obs["regions"] = pd.Categorical([f"{sampleid}_shapes"] * n_cells)
    test_2_table.obs = test_2_table.obs.drop(columns=["cell_id"])
    #
    test_2_table.uns["spatialdata_attrs"] = {
        "instance_key": "spots_id",
        "region_key": "regions",
        "region": [f"{sampleid}_shapes"],
    }
    #
    test_2_shapes = sdata[f"{sampleid}_shapes"].copy()
    test_2_shapes["spots_id"] = test_2_table.obs["spots_id"]
    test_2_shapes = test_2_shapes.set_index("spots_id")
    #
    sdata[f"{sampleid_2}_{dtype}"] = test_2_table
    sdata[f"{sampleid_2}_shapes"] = test_2_shapes
    #
    return update_sidus_attrs(
        sdata,
        table_key=f"{sampleid_2}_{dtype}",
        datatype_key=dtype,
        modality_key=MODALITYCONST.VISIUM_MODALITY_ID,
        merged_key=MODALITYCONST.RNA_MERGED_KEY,
        sampleid=sampleid_2,
    )


def load_rna_sdata(sampleid, datafiles, *, with_attrs=True):
    """A spatial data object for pt15."""
    sample_path = datafiles / sampleid
    #
    with catch_warnings():
        simplefilter("ignore")
        sdata = visum_rna_io(path=sample_path / "spatial_rna", dataset_id=sampleid)
    #
    if not with_attrs:
        return sdata
    #
    return update_sidus_attrs(
        sdata,
        table_key=SpatialDataCONST.TABLE_ID,
        datatype_key=MODALITYCONST.RNA_DATATYPE,
        modality_key=MODALITYCONST.VISIUM_MODALITY_ID,
        merged_key=MODALITYCONST.RNA_MERGED_KEY,
        sampleid=sampleid,
    )


def load_astropath_plotting_sdata(sampleid, datafiles):
    """Load astropath sdata object."""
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
    """Load and preprocess the visium sample."""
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
