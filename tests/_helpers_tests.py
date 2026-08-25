"""my conftest."""

from collections.abc import Mapping
from warnings import catch_warnings, simplefilter

import awkward as ak
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon
from spatialdata import SpatialData
from spatialdata.models import ShapesModel
from spatialdata.transformations import Scale, set_transformation
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine, Identity
from spatialdata_io import visium as visum_rna_io
from xarray import DataArray

from sidus import externals as ext
from sidus import io
from sidus.shared._constants import MODALITYCONST, SpatialDataCONST
from sidus.utils._tables import rename_table_with_sampleid
from tests._data import ConfigSettings
from tests._factories import (
    AnnDataConfig,
    PointsConfig,
    PolygonConfig,
    copy_and_update_anndata,
    create_anndata,
    create_points,
    create_polygons,
)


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


def _scaled_cs(element, *, cs: str = "scaled", sx: float = 10.0, sy: float = 10.0):
    """Attach a Scale transform for a coordinate system, alongside existing transforms."""
    set_transformation(element, Scale([sx, sy], axes=("x", "y")), cs)
    return element


def _test_polygons(
    sampleid="test", count=3, n_extra_samples=1, offset=0.0
) -> gpd.GeoDataFrame:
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
            sampleid=sample, count=count, seed=ConfigSettings.DEFAULT_RANDOM_SEED
        )
        polygons.append(create_polygons(config, offset=float(i) + offset))
    #
    return pd.concat(polygons)


def _annotation_shapes(sampleid="test", count=3) -> gpd.GeoDataFrame:
    """Create annotation region polygons with an ``lname`` column.

    Built with :meth:`~spatialdata.models.ShapesModel.parse` so the resulting
    GeoDataFrame carries valid transform metadata, matching the shape of a
    real annotation layer (see ``sidus.shared._features.Annotation``).
    """
    names = ["tumor", "stroma", "necrosis"]

    def _polygon(i: int) -> Polygon:
        x0, y0 = float(i), float(i)
        return Polygon([(x0, y0), (x0 + 1, y0), (x0 + 1, y0 + 1), (x0, y0 + 1)])

    records = [
        {"sampleid": sampleid, "lname": names[i % len(names)], "geometry": _polygon(i)}
        for i in range(count)
    ]
    gdf = gpd.GeoDataFrame(records, geometry="geometry")
    return ShapesModel.parse(gdf, transformations={"global": Identity()})


def _spot_shapes(sampleid="test", count=3) -> gpd.GeoDataFrame:
    """Create spot point geometries with ``radius`` and ``spot_id`` columns.

    Built with :meth:`~spatialdata.models.ShapesModel.parse` so the resulting
    GeoDataFrame carries valid transform metadata, matching the shape of a
    real spots layer (see ``sidus.shared._features.Spot``).
    """
    records = [
        {
            "sampleid": sampleid,
            "spot_id": f"{sampleid}_spot_{i + 1}",
            "radius": 1.0,
            "geometry": Point(float(i), float(i)),
        }
        for i in range(count)
    ]
    gdf = gpd.GeoDataFrame(records, geometry="geometry")
    return ShapesModel.parse(gdf, transformations={"global": Identity()})


def _mock_sdata(
    image=None,
    sampleid="test",
    dtype="rna",
    obs_cols: str | Mapping[str, list] = "total_counts",
    *,
    with_attrs=True,
    n_cells=4,
    n_extra_samples=1,
    include_awkward=False,
    points_table: bool = False,
    with_annotation: bool = False,
    with_spots: bool = False,
):
    """Helper to create SpatialData with two tables, images, and one shape.

    This function creates a SpatialData object with the following structure:
        - One table with n_cells rows, containing specified obs_cols (default is
          "total_counts").
        - One mock table with the same number of rows and an additional column.
          "another_column" that is pointed to the "dummy_shapes" region.
        - One polygon shape GeoDataFrame with n_cells geometries.
          The default columns are "sampleid", "cell_id", "phenotype", "immune", "region",
          "geometry".
        - A points Dask DataFrame with n_cells points, which can be used
            for testing point-based analyses. Has the columns
            "sampleid", "cell_id", "genes", "genes_anno", "instance_id", "x", "y".
        - Optional image data if provided.
        - Optional table annotating the points element, when `points_table` is True.

    Args:
        image: Optional image data to include in the SpatialData.
        sampleid: Sample identifier for the data.
        dtype: Data type for the table (default is "rna").
        obs_cols: Column(s) to include in the table's obs. Can be a string or a
            mapping of column names to values.
        with_attrs: If True, update the SpatialData with sidus attributes.
        n_cells: Number of cells (rows) in the table.
        n_extra_samples: Number of extra samples to create in the polygon
            shape and the table.
        include_awkward: If True, include an awkward array in the table's obsm.
        points_table: If True, add one extra table named
            "<sampleid>_points_table" that annotates the points element via
            its "instance_id" column (region "<sampleid>_points").
        with_annotation: If True, add an extra shapes element named
            "<sampleid>_annotations" with polygon geometries and an "lname"
            column.
        with_spots: If True, add an extra shapes element named
            "<sampleid>_spots" with point geometries and "radius" and
            "spot_id" columns.
    """
    polygon_config = _test_polygons(
        sampleid=sampleid, count=n_cells, n_extra_samples=n_extra_samples
    )
    points_config = create_points(PointsConfig(sampleid=sampleid, count=100))
    #
    instance_ids = polygon_config.query("sampleid == @sampleid").index
    #
    table = create_anndata(
        AnnDataConfig(
            sampleid=sampleid,
            dtype=dtype,
            obs_cols=obs_cols,
            n_cells=n_cells,
            instance_ids=instance_ids.array,
            with_attrs=with_attrs,
            include_awkward=include_awkward,
            regions=f"{sampleid}_shapes",
        )
    )
    #
    dummy = create_anndata(
        AnnDataConfig(
            sampleid="dummy",
            dtype=dtype,
            obs_cols={
                "total_counts": [i * 5 for i in range(1, n_cells + 1)],
                "regions": [f"{sampleid}_shapes"] * n_cells,
                "another_column": np.arange(n_cells, dtype=float),
            },
            n_cells=n_cells,
            instance_ids=instance_ids.array,
            with_attrs=with_attrs,
            regions="dummy_shapes",
            include_awkward=include_awkward,
        )
    )
    #
    elements = {
        f"{sampleid}_{dtype}": table,
        "dummy": dummy,
        f"{sampleid}_shapes": polygon_config,
        "dummy_shapes": polygon_config.copy(),
        f"{sampleid}_points": points_config,
    }
    if points_table:
        elements[f"{sampleid}_points_table"] = create_anndata(
            AnnDataConfig(
                sampleid=sampleid,
                dtype=dtype,
                obs_cols=obs_cols,
                n_cells=n_cells,
                with_attrs=with_attrs,
                regions=f"{sampleid}_points",
                instance_key="instance_id",
                instance_ids=list(range(n_cells)),
                include_awkward=include_awkward,
            )
        )
    if image is not None:
        elements[f"{sampleid}_hires_image"] = image
        elements[f"{sampleid}_lowres_image"] = image
    if with_annotation:
        elements[f"{sampleid}_annotations"] = _annotation_shapes(
            sampleid=sampleid, count=n_cells
        )
    if with_spots:
        elements[f"{sampleid}_spots"] = _spot_shapes(sampleid=sampleid, count=n_cells)

    _test_polygons(sampleid=sampleid, count=n_cells, n_extra_samples=n_extra_samples)
    return SpatialData.init_from_elements(elements)


def _mock_sdata_misaligned(
    image=None,
    sampleid="test",
    sampleid_2="test_2",
    dtype="rna",
    obs_cols: str | Mapping[str, list] = "total_counts",
    *,
    n_cells=50,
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
    test_2_table = copy_and_update_anndata(
        sdata[f"{sampleid}_{dtype}"],
        AnnDataConfig(
            sampleid=sampleid_2,
            dtype=dtype,
            n_cells=n_cells,
            with_attrs=True,
            instance_prefix=f"{sampleid_2}_spots_",
            instance_key="spots_id",
            regions=f"{sampleid_2}_shapes",
        ),
    )
    #
    test_2_shapes = sdata[f"{sampleid}_shapes"].copy()
    test_2_shapes["spots_id"] = test_2_table.obs["spots_id"]
    test_2_shapes = test_2_shapes.set_index("spots_id")
    #
    sdata[f"{sampleid_2}_{dtype}"] = test_2_table
    sdata[f"{sampleid_2}_shapes"] = test_2_shapes
    #
    return sdata


def load_rna_sdata(sampleid, datafiles, *, with_attrs=True):
    """A spatial data object for pt15."""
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
