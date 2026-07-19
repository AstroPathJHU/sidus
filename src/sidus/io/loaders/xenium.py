"""build a xenium sample object."""

import warnings
from pathlib import Path

import numpy as np
import zarr
from anndata import AnnData
from dask.array import from_zarr
from dask.dataframe import read_parquet as dd_read_parquet
from geopandas import GeoDataFrame
from orjson import loads
from pandas import Index, Series
from pyarrow.parquet import read_table as pq_read_table
from shapely import GeometryType, from_ragged_array
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Labels2DModel, ShapesModel, TableModel
from spatialdata.models.models import _parse_transformations
from spatialdata.transformations import Identity, Scale
from spatialdata_io import xenium as xenium_sdata_io
from spatialdata_io.readers.xenium import (
    _decode_cell_id_column,
    _get_tables_and_circles,
    _initialize_raster_models_kwargs,
    _parse_version_of_xenium_analyzer,
)

from sidus.io._utils import PathUtils
from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import (
    MODALITYCONST,
    SpatialDataCONST,
    XeniumCONST,
)
from sidus.shared._docs import _docstring
from sidus.shared.utils._tables import update_sidus_attrs
from sidus.shared.utils.sdata_utils import sidus_element_label


@_docstring.interpd
class XeniumSample(PathUtils):
    """Base class to load xenium spatial rna data.

    The class builds an instance of :class:`~spatialdata.SpatialData`
    for xenium data using :func:`spatialdata_io.xenium` and stores it and
    returns it using :meth:`~.XeniumSample.load_xenium` with a few notable
    changes to the default :class:`~spatialdata.SpatialData` xenium reader
    for improved downstream scalability with multiple data modalities and
    samples.

    First, we rename the :attr:`~spatialdata.SpatialData.tables`
    default ``table`` field to ":term:`sampleid`\\_rna". Next we add the
    key input variables (defined in the parameters section below) to new
    named keys in the ``sidus_attrs``.

    Args:
        %{XeniumSpatialPaths:args}s
        **kwargs: keyword arguments for the :class:`.XeniumSpatialPaths`.


    %{path_io_note}s
    """

    def __init__(
        self,
        *args,
        datatype_key: str = MODALITYCONST.RNA_DATATYPE,
        merged_key: str = MODALITYCONST.RNA_MERGED_KEY,
        **kwargs,
    ):
        self.paths: XeniumSpatialPaths = XeniumSpatialPaths(*args, **kwargs)
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self._datatype_key = datatype_key
        self._merged_key = merged_key
        self.specs = None
        self.xenium_version = None

    @property
    def scale(self) -> Scale:
        """Scale of the spatial data in the x and y axes."""
        return Scale(
            [1.0 / self.specs["pixel_size"], 1.0 / self.specs["pixel_size"]],
            axes=("x", "y"),
        )

    @property
    def transformations(self) -> dict:
        """Transformations of the spatial data."""
        return {"global": self.scale}

    def _compare_xenium_version(self, version: str) -> bool:
        """Compare the current xenium version with a given version.

        Args:
            version: The version to compare against.

        Returns:
            True if the current version is greater than or equal to the
            given version, False otherwise.
        """
        if self.xenium_version is None:
            return False
        return self.xenium_version >= self._parse_version(version)

    def _load_images(self):
        """The images are loaded using the :func:`spatialdata_io.xenium`.

        The rest of the data is loaded using slightly modified methods.
        """
        if not (
            self.paths.spatial_io_kwargs["morphology_focus"]
            or self.paths.spatial_io_kwargs["algined_images"]
        ):
            return SpatialData()
        #
        if self.paths.xenium_sdata.exists():
            return read_zarr(self.paths.xenium_sdata)
        #
        sdata = xenium_sdata_io(
            self.paths.spatial_rna,
            nucleus_boundaries=False,
            cells_as_circles=False,
            transcripts=False,
            cells_boundaries=False,
            cells_labels=False,
            nucleus_labels=False,
            cells_table=False,
            **self.paths.spatial_io_kwargs,
        )
        #
        # rename the images to include the sampleid
        #
        for imname in list(sdata.images.keys()):
            label = sidus_element_label(self.paths.sampleid, imname)
            sdata[label] = sdata.images.pop(imname)
        #
        return sdata

    def _load_labels(self, sdata, label):
        #
        mask_id = 1
        labels_label = sidus_element_label(self.paths.sampleid, label)
        #
        if labels_label in sdata:
            return
        if label == XeniumCONST.CELLS_LABELS and not self.paths.cells_labels:
            return
        if label == XeniumCONST.NUCLEUS_LABELS:
            if not self.paths.nucleus_labels:
                return
            mask_id = 0
        #
        _, labels_model_kwargs = _initialize_raster_models_kwargs(
            {}, self.paths.labels_models_kwargs
        )
        labels = Labels2DModel.parse(
            from_zarr(
                self.paths.spatial_rna / XeniumCONST.CELLS_LABELS_SPEC,
                component=f"masks/{mask_id}",
            ),
            dims=("y", "x"),
            transformations={"global": Identity()},
            **labels_model_kwargs,
        )
        #
        sdata[labels_label] = labels

    def _create_image_backing(self, sdata: SpatialData) -> None:
        """Create image backing for the spatial data.

        This method creates an image backing for the spatial data using
        the :attr:`~spatialdata.SpatialData.images` attribute.
        """
        if not self.paths.create_image_backing:
            return sdata
        #
        if self.paths.xenium_sdata.exists():
            # check if each element is in the backing
            elements_not_in_zarr = [
                eid
                for elem, eid, _ in sdata.gen_elements()
                if f"{elem}/{eid}" not in sdata.elements_paths_on_disk()
            ]
            if len(elements_not_in_zarr) > 0:
                sdata.write_element(elements_not_in_zarr)
                return read_zarr(self.paths.xenium_sdata)
            return sdata
        #
        sdata.write(self.paths.xenium_sdata)
        #
        return read_zarr(self.paths.xenium_sdata)

    def _parse_xenium_analyzer_specs(self) -> None:
        """Parse the xenium analyzer specs file and version."""
        with Path.open(
            self.paths.spatial_rna / XeniumCONST.XENIUM_SPECS, encoding="utf-8"
        ) as f:
            self.specs = loads(f.read())
        self.xenium_version = _parse_version_of_xenium_analyzer(
            self.specs, hide_warning=False
        )

    def _get_table_target(self) -> str:

        if self.paths.cells_boundaries:
            return XeniumCONST.CELLS_BOUNDARIES
        # we can plot these right now with the table b/c there
        # are multiple nuclei per cell, sdata needs the instance key
        # to be a string... I am storing these as a list right now
        # if self.paths.nucleus_labels:
        #    return XeniumCONST.NUCLEUS_LABELS noqa: ERA001
        if self.paths.nucleus_boundaries:
            return XeniumCONST.NUCLEUS_BOUNDARIES
        if self.paths.cells_labels:
            return XeniumCONST.CELLS_LABELS
        #    "No cells or nucleus boundaries / labels requested, "
        #    "need annotation target for cells table."
        return XeniumCONST.CELLS_LABELS

    def _get_cell_metadata(self, adata: AnnData) -> None:
        """Get the cell metadata from the cells table.

        Returns:
            An AnnData object containing the cell metadata.
        """
        if not self._compare_xenium_version("2.0.0"):
            if self._compare_xenium_version("1.3.0"):
                with sidus_warning():
                    warnings.warn(
                        f"Xenium version is {self.xenium_version} which "
                        "has not been tested, please report this.",
                        UserWarning,
                        stacklevel=2,
                    )
                return
            return
        store = zarr.storage.ZipStore(
            self.paths.spatial_rna / XeniumCONST.CELLS_LABELS_SPEC,
            read_only=True,
        )
        zgroup = zarr.open(store, mode="r")
        # this is in version greater than 2.0.0
        x = zgroup["cell_summary"]
        adata.obs[XeniumCONST.Z_LEVEL] = x[
            :, x.attrs["column_names"].index(XeniumCONST.Z_LEVEL)
        ]
        adata.obs[XeniumCONST.NUCLEUS_COUNT] = x[
            :, x.attrs["column_names"].index(XeniumCONST.NUCLEUS_COUNT)
        ]
        # in versions between 1.3.0 and 2.0.0 could use
        # zgroup["seg_mask_value"][...] for labels
        adata.obs[XeniumCONST.CELLS_LABELS] = (
            zgroup["polygon_sets"]["1"]["cell_index"][...] + 1
        ).astype(str)
        #
        nuclei_labels = zgroup["polygon_sets"]["0"]["cell_index"][...]
        nuclei_label_list = [[] for _ in range(adata.shape[0])]
        for i, label in enumerate(nuclei_labels):
            nuclei_label_list[label].append(i + 1)
        #
        adata.obs[XeniumCONST.NUCLEUS_LABELS] = nuclei_label_list
        #
        store.close()

    def _load_cells_table(self, sdata) -> AnnData:
        """Load the cells table from the xenium spatial data.

        The cells table is loaded from the
        :attr:`~.XeniumSpatialPaths.spatial_rna` path using the
        ``spatialdata_io._get_tables_and_circles`` function.
        The cells table is returned as an :class:`~anndata.AnnData` object.

        The wrapper is used because spatialdata_io only allows the table to
        target the cells labels or points derived from the cells.
        """
        if not self.paths.cells_table:
            return
        #
        target = self._get_table_target()
        self.specs["region"] = sidus_element_label(self.paths.sampleid, target)
        # cells_zarr_ctx = _XeniumCells.open( noqa: ERA001
        #    self.paths.spatial_rna, self.xenium_version noqa: ERA001
        # ) noqa: ERA001
        table = _get_tables_and_circles(
            self.paths.spatial_rna,
            self.specs,
            gex_only=False,
            cells_zarr_ctx=None,
        )
        if isinstance(table, tuple):
            table = table[0]
        #
        self._get_cell_metadata(table)
        if "labels" in target:
            table.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY] = target
        #
        sdata[SpatialDataCONST.TABLE_ID] = table
        #
        update_sidus_attrs(
            sdata,
            table_key=SpatialDataCONST.TABLE_ID,
            datatype_key=self._datatype_key,
            modality_key=MODALITYCONST.XENIUM_MODALITY_ID,
            merged_key=self._merged_key,
            sampleid=self.paths.sampleid,
        )

    def _load_polygons(self, sdata, file, label):
        """Significant performance improvement loading the polygons."""
        #
        if not file:
            return
        #
        df = pq_read_table(file).to_pandas()
        #
        cell_groups = df.groupby(["cell_id"], sort=False, observed=True)
        cell_index = Series(cell_groups.indices.keys())
        cell_index = _decode_cell_id_column(cell_index)
        # pylint: disable=unexpected-keyword-arg
        offsets = (
            np.concatenate(
                ([0], cell_groups.size().cumsum().to_numpy()), dtype=int
            ),
            np.linspace(
                0,
                len(cell_groups.size()),
                len(cell_groups.size()) + 1,
                endpoint=True,
                dtype=int,
            ),
        )
        #
        coords = np.ascontiguousarray(
            df.loc[:, ["vertex_x", "vertex_y"]].values
        )
        out = from_ragged_array(
            GeometryType.POLYGON, coords=coords, offsets=offsets
        )
        #
        gdf = GeoDataFrame(
            {"geometry": out}, index=Index(cell_index, name="cell_id")
        )
        #
        shape_label = sidus_element_label(self.paths.sampleid, label)
        #
        sdata[shape_label] = ShapesModel.parse(
            gdf, transformations=self.transformations
        )

    def _load_transcripts(self, sdata):
        """Load transcript points from a file and add them to the spatial data.

        Args:
            sdata: The :class:`~spatialdata.SpatialData` instance.
        """
        if not self.paths.transcripts:
            return
        #
        data = dd_read_parquet(self.paths.transcripts)
        data["feature_name"] = data["feature_name"].apply(
            lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x),
            meta=("feature_name", "object"),
        )
        #
        data.attrs["spatialdata_attrs"] = {
            "feature_key": "feature_name",
            "instance_key": "cell_id",
        }
        #
        table = pq_read_table(self.paths.transcripts, columns=["feature_name"])
        unique_values = table.column("feature_name").unique()
        #
        data["feature_name"] = (
            data["feature_name"].astype(str).astype("category")
        )
        data["feature_name"] = data["feature_name"].cat.set_categories(
            unique_values
        )
        #
        data = data.rename(
            columns={"x_location": "x", "y_location": "y", "z_location": "z"}
        )
        #
        default_columns = ["x", "y", "z", "feature_name", "cell_id"]
        ordered_columns = default_columns + list(
            set(data.columns) - set(default_columns)
        )
        data = data[ordered_columns]
        _parse_transformations(data, self.transformations)
        #
        points_label = sidus_element_label(
            self.paths.sampleid, XeniumCONST.TRANSCRIPTS
        )
        #
        sdata[points_label] = data

    def load_xenium(self) -> SpatialData:
        """Load the default xenium :class:`~spatialdata.SpatialData`.

        Renames the :attr:`~spatialdata.SpatialData.tables` default ``table``
        field to ":term:`sampleid`\\_rna". Next we add the following key
        to the ``spatialdata_attrs``.

        New ``spatialdata_attrs`` keys:
            - ``datatype_key`` (defaults to "rna")
            - ``merged_key`` (defaults to "merged")
        """
        #
        sdata = self._load_images()
        self._load_labels(sdata, XeniumCONST.CELLS_LABELS)
        self._load_labels(sdata, XeniumCONST.NUCLEUS_LABELS)
        sdata = self._create_image_backing(sdata)
        #
        self._parse_xenium_analyzer_specs()
        self._load_cells_table(sdata)
        #
        self._load_polygons(
            sdata, self.paths.cells_boundaries, XeniumCONST.CELLS_BOUNDARIES
        )
        self._load_polygons(
            sdata, self.paths.nucleus_boundaries, XeniumCONST.NUCLEUS_BOUNDARIES
        )
        self._load_transcripts(sdata)

        # sidus keys
        return sdata


@_docstring.interpd
def load_xenium(
    *args, datatype: str = MODALITYCONST.RNA_DATATYPE, **kwargs
) -> SpatialData:
    """Load a spatial data of type ``datatype``

    Args:
        %{XeniumSample:args}s
        datatype: the data type for the spatial sample. Options are 'rna'.
        **kwargs: Keyword arguments for loading the data.

    %{path_io_note}s
    """
    if datatype == MODALITYCONST.RNA_DATATYPE:
        return XeniumSample(*args, **kwargs).load_xenium()
    msg = f"{datatype} not valid"
    raise ValueError(msg)
