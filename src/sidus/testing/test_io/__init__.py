"""On-disk sample-tree builders for loader and path tests.

Each builder writes a synthetic sample directory (AstroPath, Visium, Xenium, or an
OME-Zarr image store) into a path the caller owns, typically pytest's ``tmp_path``.
The in-memory factories they draw on live in `sidus.testing`.
"""

from sidus.testing.test_io._astropath import (
    AstroPathConfig,
    create_astropath_data,
    create_astropath_sample,
    create_astropath_sample_tree,
    materialize_astropath_to_disk,
    materialize_mergeconfig_file,
)
from sidus.testing.test_io._images import (
    create_displacement_zarr,
    create_ndpi,
    create_ome_zarr,
    create_ome_zarr_with_bijection_transform,
    create_xarray_zarr,
)
from sidus.testing.test_io._visium import (
    create_visium_base_tree,
    create_visium_sample_tree,
    make_visium_project,
    make_visium_sample,
    write_annotations_csv,
)
from sidus.testing.test_io._xenium import (
    XeniumConfig,
    create_xenium_sample,
    create_xenium_tree,
)

__all__ = (
    "AstroPathConfig",
    "XeniumConfig",
    "create_astropath_data",
    "create_astropath_sample",
    "create_astropath_sample_tree",
    "create_displacement_zarr",
    "create_ndpi",
    "create_ome_zarr",
    "create_ome_zarr_with_bijection_transform",
    "create_visium_base_tree",
    "create_visium_sample_tree",
    "create_xarray_zarr",
    "create_xenium_sample",
    "create_xenium_tree",
    "make_visium_project",
    "make_visium_sample",
    "materialize_astropath_to_disk",
    "materialize_mergeconfig_file",
    "write_annotations_csv",
)
