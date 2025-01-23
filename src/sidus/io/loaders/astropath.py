"""
build a visium sample object.
"""

from typing import Optional, Union
from glob import glob
from pathlib import Path

from anndata import AnnData
from datatree import DataTree
from geopandas import GeoDataFrame
from numpy import array
from pandas import DataFrame, CategoricalDtype, read_csv, merge, concat
from pandas.api.types import is_string_dtype
from spatialdata import SpatialData
from spatialdata.models import ShapesModel, Image2DModel, TableModel
from spatialdata.transformations.transformations import Identity, Scale
from spatialdata.transformations._utils import compute_coordinates
from shapely import from_wkt
from xarray import open_zarr, DataArray

from .._ioutils import PathUtils
from ..paths.astropathrefs import (
    AstroPathMxFSpatialPaths,
    AstroPathProjectPaths,
)
from ...shared._constants import (
    AstroPathCONST,
    MODALITYCONST,
    SpatialDataCONST,
    SIDUSCONST,
    DCONST,
)
from ...shared._docs import _docstring
from ...tools import update_sidus_attrs, sidus_element_label


class MergeConfig(PathUtils):
    """Base class to load the merge config file for a set of samples.

    See the AstroPathPipeline documentation for more details on the
    MergeConfig files.

    Args:
        %(AstroPathProjectPaths:args)s
        **kwargs: keyword arguments for the :class:`.AstroPathProjectPaths`.

    %(path_io_note)s
    """

    def __init__(self, *args, **kwargs):
        self.paths: AstroPathProjectPaths = AstroPathProjectPaths(
            *args, **kwargs
        )
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self.__merge_config_data = None

    @property
    def merge_config_data(self) -> DataFrame:
        """
        The data from a merge config file read into a dataframe
        """
        if self.__merge_config_data is None:
            _data = read_csv(self.paths.merge_config)
            _data.columns = map(str.lower, _data.columns)
            self.__merge_config_data = _data
        #
        return self.__merge_config_data

    def _get_expression_bit_mapping(self) -> dict:
        """
        get the expression marker bit mappings for the current file
        """
        expr_opals = self.merge_config_data.loc[
            self.merge_config_data[AstroPathCONST.TARGETTYPE]
            == AstroPathCONST.EXPRESSION,
            [AstroPathCONST.OPAL, AstroPathCONST.TARGET],
        ]
        expr_bitvalues = {}
        for _, (opal, target) in expr_opals.iterrows():
            expr_bitvalues[target] = AstroPathCONST.EXPR_BITMAP.get(opal)
        return expr_bitvalues

    def _get_added_lineage_ptype_combinations(self) -> list[str]:
        # Handle coexpression status for lineage targets
        coex_targets = self.merge_config_data.loc[
            (
                self.merge_config_data[AstroPathCONST.TARGETTYPE]
                == AstroPathCONST.LINEAGE
            )
            & (
                self.merge_config_data[
                    AstroPathCONST.COEXPRESSIONSTATUS
                ].notna()
            ),
            [AstroPathCONST.TARGET, AstroPathCONST.COEXPRESSIONSTATUS],
        ]
        # Identify and process unique combinations of targets
        added_combinations = []
        for _, (target, coex) in coex_targets.iterrows():
            # Find the target corresponding to the coexpression status
            target_b = self.merge_config_data.loc[
                self.merge_config_data[AstroPathCONST.OPAL] == coex,
                AstroPathCONST.TARGET,
            ].values[0]

            # Check if the combination is new
            if not any(
                target in combo and target_b in combo
                for combo in added_combinations
            ):
                added_combinations.append(f"{target_b}{target}")
        return added_combinations

    def _get_ptype_mappings(self) -> dict:
        """
        get the ptype mapping for the current file
        """
        #
        # Extract lineage targets and initialize ptype values
        #
        ptype_targets = self.merge_config_data.loc[
            self.merge_config_data[AstroPathCONST.TARGETTYPE]
            == AstroPathCONST.LINEAGE,
            [AstroPathCONST.TARGET, AstroPathCONST.IMAGEQA],
        ]
        ptype_values = {AstroPathCONST.OTHER: 0}
        counter = 1
        #
        # Process lineage targets
        #
        for _, (target, imageqa) in ptype_targets.iterrows():
            if imageqa == AstroPathCONST.MEMBRANE:  # Skip 'membrane' targets
                continue
            # Assign unique values based on imageqa or target
            if imageqa == AstroPathCONST.TUMOR:
                ptype_values[imageqa] = counter
            else:
                ptype_values[target] = counter
            counter += 1
        added_combinations = self._get_added_lineage_ptype_combinations()
        #
        # Assign unique values for new target combinations
        #
        for target in added_combinations:
            ptype_values[target] = counter
            counter += 1
        #
        return ptype_values

    def _get_expression_columns(self) -> list[str]:
        """
        get the expression columns specified to use by the file
        """
        is_numeric = self.merge_config_data[AstroPathCONST.OPAL].str.isdecimal()
        filtered_merge_config_data = self.merge_config_data[is_numeric]

        def merge_and_clean(compartment, opal):
            merged = f"mean{compartment}{opal}"
            cleaned = "".join(e for e in merged if e.isalnum())
            return cleaned.lower()

        return filtered_merge_config_data.apply(
            lambda row: merge_and_clean(
                row[AstroPathCONST.COMPARTMENT], row[AstroPathCONST.OPAL]
            ),
            axis=1,
        ).tolist()

    def extract_merge_config_elements(self) -> dict:
        """
        extract the expr and ptype mappings and expression columns
        """
        elements = {
            "expr_bitvalues": self._get_expression_bit_mapping(),
            "ptype_values": self._get_ptype_mappings(),
            "expr_cols": self._get_expression_columns(),
        }
        #
        return elements


class AstroSampleHandler:
    """
    Methods to load AstroPath data into a spaitaldata elements

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
    """

    def __init__(self, sdata: SpatialData):
        self.sdata = sdata

    def add_astro_image(self, image, label, dims=None, transformations=None):
        """
        Add an image with specified coordinate systems.

        This is useful for adding altered images to the object.
        """
        if dims is None:
            if not isinstance(image, DataArray):
                dims = SpatialDataCONST.DEF_IMAGE_DIMS
        #
        if transformations is None:
            transformations = {SpatialDataCONST.SCALE0: Identity()}
        #
        self.sdata.images[label] = Image2DModel.parse(
            image, dims=dims, transformations=transformations
        )
        #

    def add_astro_shape(
        self,
        shape,
        label,
        transformations=None,
        append: bool = False,
        **kwargs,
    ):
        """
        Add shapes with the current image coordinate systems.

        Runs :meth:`spatialdata.models.ShapesModel.parse` and assigns
        the shape to the :class:`~spatialdata.SpatialData`, then adds the
        coordinate systems for the current :term:`sampleid`.

        Args:
            shape: The geometry data to parse (see
                :meth:`spatialdata.models.ShapesModel.parse` for details
                on input).
            label: The label to use for the geometry in the
                :class:`~spatialdata.SpatialData`.
            with_coordinate_systems: Logical for whether or not to add the
                coordinate transformations that exist for the current
                :term:`sampleid`. Note that this option may be
                removed due to redundancy with the direct assignment
                implmentation from :class:`~spatialdata.SpatialData`.
            **kwargs: Keyword arguments passed to
                :meth:`spatialdata.models.ShapesModel.parse`.
        """
        if transformations is None:
            transformations = {
                SpatialDataCONST.SCALE0: Identity(),
                SpatialDataCONST.GLOBAL_CS: Identity(),
            }
        if AstroPathCONST.CELLID in shape.columns:
            shape[AstroPathCONST.CELLID] = shape[AstroPathCONST.CELLID].astype(
                str
            )
        if append:
            anno = self.sdata.shapes[label].copy()
            del self.sdata.shapes[label]
            self.sdata.shapes[label] = ShapesModel.parse(
                concat([anno, shape]).reset_index(drop=True),
                transformations=transformations,
                **kwargs,
            )
        else:
            self.sdata.shapes[label] = ShapesModel.parse(
                shape, transformations=transformations, **kwargs
            )

    def __get_spatial_keys_from_dataframe(
        self,
        data: DataFrame,
        region_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
        instance_id: Optional[str] = AstroPathCONST.CELLID,
        label: Optional[str] = None,
    ):
        """
        Convert columns to correct types and find distinct regions.

        Args:
            data: A dataframe to get the keys from
            region_id: The region key column (Defaults to "sampleid").
            instance_id: The instance key column (Defaults to "cellid").

        Returns:
            tuple: Updated dataframe and unique regions
        """
        for spatial_ids in (region_id, instance_id):
            if not is_string_dtype(data[spatial_ids]):
                data[spatial_ids] = data[spatial_ids].astype(str)
        data[region_id] = data[region_id].astype("category")
        if "ptype" in data.columns and not isinstance(
            data["ptype"], CategoricalDtype
        ):
            data["ptype"] = data["ptype"].astype(int)
            data["ptype"] = data["ptype"].astype("category")
        # region_keys
        regions = list(data[region_id].unique())
        #
        if len(regions) == 1 and label is None:
            #
            label = DCONST.LABEL_SPACER.join(
                (
                    SIDUSCONST.SAMPLE_LABEL,
                    regions[0],
                    MODALITYCONST.MIF_MODALITY_ID,
                )
            )
        #
        return data, regions, label

    def add_table_from_dataframe(
        self,
        cells,
        expression_ids: list[str],
        region_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
        instance_id: Optional[str] = AstroPathCONST.CELLID,
        coordinate_ids: Optional[list[str]] = None,
        label: Optional[str] = None,
    ):
        """
        Add a :class:`~pandas.DataFrame` to the tables element.

        The input is converted to a :class:`~anndata.AnnData` which
        is subsequently added to the :class:`~spatialdata.SpatialData`
        :attr:`~spatialdata.SpatialData.tables` with
        :meth:`spatialdata.models.TableModel.parse`, setting the region
        key to the ``region_id`` (Defaults to "sampleid").

        Args:
            cells: A :class:`~pandas.DataFrame` to add to the class instance.
            region_id: The column from the database table to use for the
                :class:`~spatialdata.SpatialData` region key (Defaults to
                "sampleid").
            instance_id: The column database table to use for the
                :class:`~spatialdata.SpatialData` instance key (Defaults
                to 'cellid').
            coordinate_ids: A list of coordinate columns to use
                (Defaults to 'px', 'py').
            expression_ids: A list of expression columns to use in the
                :class:`~anndata.AnnData`.
            label: The label for the element which will be appended.
                (Defaults to "mIF").
        """
        #
        cells.columns = map(str.lower, cells.columns)
        cells, regions, label = self.__get_spatial_keys_from_dataframe(
            cells, region_id, instance_id, label
        )
        if coordinate_ids is None:
            coordinate_ids = SIDUSCONST.CELLS_POSITIONS
        #
        # add table
        #
        self.sdata.tables[label] = TableModel.parse(
            AnnData(
                X=cells[expression_ids].to_numpy(),
                obs=cells.drop(
                    columns=expression_ids + coordinate_ids
                ).set_index(instance_id, drop=False),
                var=DataFrame(index=expression_ids),
                obsm={
                    SpatialDataCONST.SPATIAL: cells[coordinate_ids].to_numpy()
                },
            ),
            instance_key=instance_id,
            region=regions,
            region_key=region_id,
        )


@_docstring.interpd
class AstroSample(PathUtils):
    """Base class to load AstroPath mIF data.

    The class builds an instance of :class:`~spatialdata.SpatialData`
    for data and stores it in an attribute named
    :attr:`~.AstroSample.sdata`.

    Args:
        %(AstroPathMxFSpatialPaths:args)s
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the ``spatialdata_attrs``
            (Defaults to "rna") and prepended to :term:`sampleid`
            to rename the default 'table' loaded for the sample
            (e.g. ":term:`sampleid`\\_``table_key``\\").
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the ``spatialdata_attrs`` (Defaults to "merged)".
        merge_config_path: The path to a merge config file.
        tile_shape: A 2-D tuple or list for the image tile height and width
            that the scanner used for image. This is used to remove 10 percent
            boundary of cells from the resultant image.
        **kwargs: keyword arguments for the :class:`.AstroPathMxFSpatialPaths`.

    %(path_io_note)s
    """

    def __init__(
        self,
        *args,
        datatype_key: Optional[str] = MODALITYCONST.MIF_MODALITY_ID,
        merged_key: Optional[str] = MODALITYCONST.MIF_MODALITY_MERGED_KEY,
        merge_config_path: Optional[Union[Path, str]] = None,
        tile_shape: Optional[
            Union[tuple[float, float], list[float, float]]
        ] = None,
        **kwargs,
    ):
        self.paths: AstroPathMxFSpatialPaths = AstroPathMxFSpatialPaths(
            *args, **kwargs
        )
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self.tile_shape = tile_shape if tile_shape else (1404, 1872)
        self.merge_elements = merge_config_path
        self._cells_gdf = None
        #
        self.sdata: SpatialData = self.load_astrosample_data(
            datatype_key=datatype_key,
            merged_key=merged_key,
        )
        """
        The :class:`~spatialdata.SpatialData` instance loaded.
        """

    @property
    def merge_elements(self) -> dict:
        """
        A dictionary of expr and ptype mappings and expression columns.
        """
        return self.__merge_elements

    @merge_elements.setter
    def merge_elements(self, value: Union[str, Path]):
        #
        if value is None:
            # pylint: disable = protected-access
            value = self.paths._append_sample_path("..")
            merge_config = MergeConfig(project_path=value)
        else:
            merge_config = MergeConfig(merge_config_path=value)
        #
        self.__merge_elements = merge_config.extract_merge_config_elements()

    @property
    def tile_shape(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        The bounds of the image, used to remove cells in overlaps
        """
        return self.__tile_shape

    @tile_shape.setter
    def tile_shape(self, value):
        value = array(value)
        self.__tile_shape = (value * 0.1, value - value * 0.1)

    def _add_astropath_image_scale(self, level, dt):
        scale_name = f"scale{level}"
        xdata = open_zarr(self.paths.image, group=scale_name)
        #
        _scale = pow(2, level)
        im_scale = {"x": _scale, "y": _scale}
        scale0_transformation = Scale([_scale, _scale], axes=("x", "y"))
        im_transformations = {
            scale_name: Identity(),
            SpatialDataCONST.SCALE0: scale0_transformation,
        }
        #
        im = Image2DModel.parse(
            xdata["image"].transpose("c", "y", "x"),
            scale=im_scale,
            transformations=im_transformations,
        )
        return DataTree(name=scale_name, parent=dt, data=im)

    def _build_multiscale_datatree_image(self):
        dt = DataTree(name=SpatialDataCONST.MULTISCALE)
        for level in range(0, 10):
            self._add_astropath_image_scale(level, dt)
        return compute_coordinates(dt)

    def _load_astropath_image(self):
        """load the astropath image if the path is not ``None``"""
        if self.paths.image is None:
            return
        #
        image_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.IMAGES, sample_label=True
        )
        self.dhandler.sdata[image_label] = (
            self._build_multiscale_datatree_image()
        )

    @staticmethod
    def _load_csv_files_and_merge(path):
        #
        _files = glob(f"{str(path)}/*csv")
        dfs = []
        # load geoms and concat
        for _file in _files:
            df = read_csv(_file)
            df["fid"] = _file
            dfs.append(df)
        #
        return concat(dfs, ignore_index=True)

    def _update_cell_geoms_columns(self, cell_geoms):
        # update columns
        cell_geoms["coords"] = cell_geoms["fid"].str.extract(r"\[(.*?)\]")
        cell_geoms.rename(columns={"n": "cell"}, inplace=True)
        #
        cell_geoms["sampleid"] = str(self.paths.sampleid)
        cell_geoms["hpfid"] = cell_geoms["sampleid"] + cell_geoms[
            "field"
        ].astype(str).str.zfill(4)
        cell_geoms["cellid"] = cell_geoms["hpfid"] + cell_geoms["cell"].astype(
            str
        ).str.zfill(5)
        # add optional filter for ctype
        # cell_geoms = cell_geoms.loc[cell_geoms["ctype"] == 3]
        idx = cell_geoms.groupby("cellid")["ctype"].idxmin()
        cell_geoms = cell_geoms.loc[idx].reset_index(drop=True)
        #
        return cell_geoms.drop(columns=["field", "ctype", "w", "h", "fid"])

    def _load_cell_geoms(self):
        """load the astropath cell geoms if the path is not ``None``"""
        if self.paths.cell_expressions is None or self.paths.cell_geoms is None:
            return
        #
        cell_geoms = self._load_csv_files_and_merge(self.paths.cell_geoms)
        cell_geoms = self._update_cell_geoms_columns(cell_geoms)
        # store for later
        self._cells_gdf = GeoDataFrame(
            cell_geoms.drop(columns="poly"),
            geometry=from_wkt(cell_geoms["poly"]),
        )

    def _get_cell_expressions_cellid(
        self, cell_expressions: DataFrame
    ) -> DataFrame:
        #
        cell_expressions["coords"] = (
            cell_expressions["fx"].astype(str)
            + ","
            + cell_expressions["fy"].astype(str)
        )
        ids_df = self._cells_gdf.loc[
            :, ["cellid", "cell", "hpfid", "sampleid", "coords", "x", "y"]
        ]
        cell_expressions = merge(
            cell_expressions, ids_df, on=["cell", "coords"]
        )
        #
        return cell_expressions

    def _filter_and_add_cell_geoms(self, cell_expressions: DataFrame) -> None:
        self._cells_gdf = self._cells_gdf.loc[
            self._cells_gdf["cellid"].isin(cell_expressions["cellid"])
        ]
        shape_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.CELLS_BOUNDARIES, True
        )
        self.dhandler.add_astro_shape(self._cells_gdf, label=shape_label)

    def _load_cell_expressions(self) -> None:
        """
        load the astropath cell expressions if the path is not ``None``

        if the cell geoms were loaded will use the cellid and hpfid from
        there, otherwise will generate new. The hpfid will not be the same!!
        """
        if self.paths.cell_expressions is None or self.paths.cell_geoms is None:
            return
        #
        cell_expressions = self._load_csv_files_and_merge(
            self.paths.cell_expressions
        )
        cell_expressions.columns = map(str.lower, cell_expressions.columns)
        cell_expressions["cell"] = cell_expressions["cellid"]
        cell_expressions.drop(columns=["cellid"], inplace=True)
        cell_expressions = self._get_cell_expressions_cellid(cell_expressions)
        #
        # filter cells in overlap regions
        #
        cell_expressions = cell_expressions.loc[
            (cell_expressions["cellxpos"] >= self.tile_shape[0][1])
            & (cell_expressions["cellxpos"] <= self.tile_shape[1][1])
            & (cell_expressions["cellypos"] >= self.tile_shape[0][0])
            & (cell_expressions["cellypos"] <= self.tile_shape[1][0])
        ]
        #
        self._filter_and_add_cell_geoms(cell_expressions)
        #
        self.dhandler.add_table_from_dataframe(
            cell_expressions,
            expression_ids=self.merge_elements["expr_cols"],
            coordinate_ids=["x", "y"],
        )

    def load_astrosample_data(
        self,
        datatype_key,
        merged_key,
    ):
        """
        load the astropath data into a spatial data object
        """
        self.dhandler = AstroSampleHandler(SpatialData())
        #
        self._load_astropath_image()
        self._load_cell_geoms()
        self._load_cell_expressions()
        #
        cell_label = sidus_element_label(
            self.paths.sampleid, MODALITYCONST.MIF_MODALITY_ID, True
        )
        #
        sampleid = DCONST.LABEL_SPACER.join(
            (SIDUSCONST.SAMPLE_LABEL, self.paths.sampleid)
        )
        #
        return update_sidus_attrs(
            self.dhandler.sdata,
            table_key=cell_label,
            datatype_key=datatype_key,
            merged_key=merged_key,
            sampleid=sampleid,
        )


def add_astro_image(sdata, **kwargs):
    """
    Add an image with specified coordinate systems.

    This is useful for adding altered images to the object.

    .. seealso::
        :meth:`.AstroSampleHandler.add_astro_image`
    """
    AstroSampleHandler(sdata=sdata).add_astro_image(**kwargs)


def add_astro_shape(sdata, **kwargs):
    """
    Add shapes with the current image coordinate systems.

    Runs :meth:`spatialdata.models.ShapesModel.parse` and assigns
    the shape to the :class:`~spatialdata.SpatialData`, then adds the
    coordinate systems for the current :term:`sampleid`.

    .. seealso::
        :meth:`.AstroSampleHandler.add_astro_shape`
    """
    AstroSampleHandler(sdata=sdata).add_astro_shape(**kwargs)


def add_table_from_dataframe(sdata, **kwargs):
    """
    Add a :class:`~pandas.DataFrame` to the tables element.

    The input is converted to a :class:`~anndata.AnnData` which
    is subsequently added to the :class:`~spatialdata.SpatialData`
    :attr:`~spatialdata.SpatialData.tables` with
    :meth:`spatialdata.models.TableModel.parse`, setting the region
    key to the ``region_id`` (Defaults to "sampleid").

    .. seealso::
        :meth:`.AstroSampleHandler.add_table_from_dataframe`
    """
    AstroSampleHandler(sdata=sdata).add_table_from_dataframe(**kwargs)


def load_astropath(*args, **kwargs) -> SpatialData:
    """
    load a spatial data of type ``datatype``

    Args:
        %(AstroSample:args)s
        **kwargs: Keyword arguments for loading the data.

    %(path_io_note)s
    """
    return AstroSample(*args, **kwargs).sdata
