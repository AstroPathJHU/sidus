"""build an astropath sample object."""

from pathlib import Path

import dask.dataframe as dd
from geopandas import GeoDataFrame
from pandas import DataFrame, read_csv
from pyarrow.parquet import read_table as pq_read_table
from shapely import from_wkt
from spatialdata import SpatialData
from spatialdata.models import PointsModel, ShapesModel

from sidus.io._utils import PathUtils
from sidus.io.loaders._utils import _read_as_spatialdata_image
from sidus.io.paths.astropath import AstroPathMxFSpatialPaths
from sidus.logging import sidus_logger
from sidus.shared._constants import (
    MODALITYCONST,
    SIDUSCONST,
    AstroPathCONST,
    SpatialDataCONST,
)
from sidus.shared._docs import _docstring
from sidus.shared.utils._tables import add_table_from_dataframe
from sidus.shared.utils._utils import _column_to_category
from sidus.shared.utils.sdata_utils import sidus_element_label

GEOM_COLS_TO_KEEP = ["sampleid", "hpfid", "cellid", "field", "poly"]
FIELDS_COLS_TO_KEEP = [
    "sampleid",
    "hpfid",
    "n",
    "px",
    "py",
    "mx1",
    "mx2",
    "my1",
    "my2",
    "file",
]
CELLS_METADATA_COLS = ["sampleid", "hpfid", "cellid", "exprphenotype", "region"]


class MergeConfig(PathUtils):
    """Base class to load the merge config file for a set of samples.

    See the AstroPathPipeline documentation for more details on the
    MergeConfig files.

    Args:
        batchid: A batchid for a set of samples.
        merge_config: The path to a merge config file.
    """

    def __init__(self, *, merge_config_path: str | Path | bool, batchid):
        self.merge_config = merge_config_path
        self.batchid = batchid
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self.__merge_config_data = None

    @property
    def merge_config_data(self) -> DataFrame:
        """The data from a merge config file read into a dataframe."""
        if self.__merge_config_data is None:
            _data = read_csv(self.merge_config)
            _data.columns = map(str.lower, _data.columns)
            self.__merge_config_data = _data
        #
        return self.__merge_config_data

    def _get_expression_bit_mapping(self) -> dict:
        """Get the expression marker bit mappings for the current file."""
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
                self.merge_config_data[AstroPathCONST.OPAL] == str(int(coex)),
                AstroPathCONST.TARGET,
            ].array[0]

            # Check if the combination is new
            if not any(
                target in combo and target_b in combo
                for combo in added_combinations
            ):
                added_combinations.append(f"{target_b}{target}")
        return added_combinations

    def _get_ptype_mappings(self) -> dict:
        """Get the ptype mapping for the current file."""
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

    def _target_merge_config(self) -> DataFrame:
        is_numeric = self.merge_config_data[AstroPathCONST.OPAL].str.isdecimal()
        return self.merge_config_data[is_numeric]

    def _get_expression_columns(self) -> list[str]:
        """Get the expression columns specified to use by the file."""
        filtered_merge_config_data = self._target_merge_config()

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

    def _database_expression_columns(self) -> list[str]:
        """Get the expression columns specified to use by the file."""
        filtered_merge_config_data = self._target_merge_config()

        def merge_and_clean(compartment, opal):
            merged = f"c{compartment}{opal}"
            cleaned = "".join(e for e in merged if e.isalnum())
            return cleaned.lower()

        return filtered_merge_config_data.apply(
            lambda row: merge_and_clean(
                row[AstroPathCONST.COMPARTMENT], row[AstroPathCONST.OPAL]
            ),
            axis=1,
        ).tolist()

    def extract_merge_config_elements(self) -> dict:
        """Extract the expr and ptype mappings and expression columns."""
        return {
            "expr_bitvalues": self._get_expression_bit_mapping(),
            "ptype_values": self._get_ptype_mappings(),
            "expr_cols": self._get_expression_columns(),
            "db_expr_cols": self._database_expression_columns(),
            "batchid": self.merge_config_data["batchid"].iloc[0],
            "targets": self._target_merge_config()["target"].tolist(),
        }


def filter_primary_area(df):
    #
    """Vectorized function to filter only cells in the primary area."""
    mask = (
        (df["cellxpos"] >= df["mx1"])
        & (df["cellxpos"] <= df["mx2"])
        & (df["cellypos"] >= df["my1"])
        & (df["cellypos"] <= df["my2"])
    )
    return df[mask]


def filter_primary_area_geoms(df):
    #
    """Vectorized function to filter only cells in the primary area."""
    mask = (
        (df["x"] >= df["mx1"])
        & (df["x"] <= df["mx2"])
        & (df["y"] >= df["my1"])
        & (df["y"] <= df["my2"])
    )
    df = df[mask]
    idx = df.groupby("cellid")["ctype"].idxmin()  # Get index of min "ctype"
    return df.loc[idx, GEOM_COLS_TO_KEEP]  # Keep only required columns


@_docstring.interpd
class AstroSample(PathUtils):
    r"""Base class to load AstroPath mIF data.

    The class builds an instance of :class:`~spatialdata.SpatialData`
    for data and returns it using :meth:`~.AstroSample.load_astropath`.

    Args:
        %{AstroPathMxFSpatialPaths:args}s
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the ``spatialdata_attrs``
            (Defaults to "rna") and prepended to :term:`sampleid`
            to rename the default 'table' loaded for the sample
            (e.g. ":term:`sampleid`\\_``table_key``\\").
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the ``spatialdata_attrs`` (Defaults to "merged)".
        merge_config_path: The path to a merge config file.
        **kwargs: keyword arguments for the :class:`.AstroPathMxFSpatialPaths`.

    %{path_io_note}s
    """

    def __init__(
        self,
        *args,
        datatype: str | None = None,
        merged_key: str = MODALITYCONST.MIF_MERGED_KEY,
        **kwargs,
    ):
        self.paths: AstroPathMxFSpatialPaths = AstroPathMxFSpatialPaths(
            *args, **kwargs
        )
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self.merge_elements = self._get_merge_elements()
        self._datatype_key = datatype or MODALITYCONST.MIF_DATATYPE
        self._merged_key = merged_key
        self.__fields = None

    def _get_merge_elements(self):
        #
        if None in (
            self.paths.fields,
            self.paths.cells_table,
            self.paths.merge_config,
        ):
            return None
        #
        merge_config = MergeConfig(
            merge_config_path=self.paths.merge_config,
            batchid=self.paths.batchid,
        )
        #
        return merge_config.extract_merge_config_elements()

    @property
    def fields(self):
        """Returns the fields csv file as a dataframe."""
        if self.__fields is None:
            fields = read_csv(self.paths.fields)
            fields["sampleid"] = str(self.paths.sampleid)
            fields["hpfid"] = fields["sampleid"] + fields["n"].astype(
                str
            ).str.zfill(4)

            cols_to_drop = [
                col for col in fields.columns if col not in FIELDS_COLS_TO_KEEP
            ]
            self.__fields = fields.drop(columns=cols_to_drop)
        return self.__fields

    @property
    def _sample_coordinate_system(self):
        name = f"{SIDUSCONST.SAMPLE_LABEL}_{self.paths.sampleid}"
        return {
            name: SpatialDataCONST.DEF_SHAPE_TRANSFORMATIONS[
                SpatialDataCONST.GLOBAL_CS
            ]
        }

    def _load_astropath_image(self, sdata: SpatialData):
        """Load the astropath image if the path is not `None`."""
        image_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.IMAGES, sample_label=True
        )
        #
        if self.paths.image is None or image_label in sdata:
            return
        #
        cs = f"{SIDUSCONST.SAMPLE_LABEL}_{self.paths.sampleid}"
        sdata[image_label] = _read_as_spatialdata_image(self.paths.image, cs)

    def _load_ihc_image(self, sdata: SpatialData):
        """Load the astropath ihc image if the path is not `None`."""
        ihc_image_label = sidus_element_label(
            self.paths.sampleid, f"{SIDUSCONST.IMAGES}_ihc", sample_label=True
        )
        #
        if self.paths.ihc_image is None or ihc_image_label in sdata:
            return
        #
        cs = sidus_element_label(self.paths.sampleid, "ihc", sample_label=True)
        sdata[ihc_image_label] = _read_as_spatialdata_image(
            self.paths.ihc_image, cs
        )

    def _load_he_image(self, sdata: SpatialData):
        """Load the astropath he image if the path is not `None`."""
        he_image_label = sidus_element_label(
            self.paths.sampleid, f"{SIDUSCONST.IMAGES}_he", sample_label=True
        )
        #
        if self.paths.he_image is None or he_image_label in sdata:
            return
        #
        cs = sidus_element_label(self.paths.sampleid, "he", sample_label=True)
        sdata[he_image_label] = _read_as_spatialdata_image(
            self.paths.he_image, cs
        )

    def _post_processs_cells_boundaries(
        self,
        sdata: SpatialData,
        shape_label: str,
        geoms_df: DataFrame,
        geometry_id: str,
    ) -> GeoDataFrame:
        #
        sidus_logger.debug("update cellid")
        geoms_df["cellid"] = geoms_df["cellid"].astype(str).astype(object)
        geoms_df = geoms_df.set_index("cellid").sort_index()
        #
        sidus_logger.debug("to wkt")
        geoms_df = GeoDataFrame(
            geoms_df.drop(columns=geometry_id),
            geometry=from_wkt(geoms_df[geometry_id]),
        )
        #
        sidus_logger.debug("column to cat")
        _column_to_category(geoms_df, "sampleid")
        #
        sidus_logger.debug("shapes parser")
        sdata[shape_label] = ShapesModel.parse(
            geoms_df, transformations=self._sample_coordinate_system
        )

    def _load_cells_boundaries(self, sdata: SpatialData):
        """Load the astropath cell geoms if the path is not `None`."""
        shape_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.CELLS_BOUNDARIES, sample_label=True
        )
        if shape_label in sdata:
            return
        #
        if self.paths.cells_boundaries is not None and "parquet" in str(
            self.paths.cells_boundaries
        ):
            geoms_df = pq_read_table(self.paths.cells_boundaries).to_pandas()
            self._post_processs_cells_boundaries(
                sdata, shape_label, geoms_df, "geom"
            )
            return

        if None in (self.paths.fields, self.paths.cells_boundaries):
            return
        #
        fields = self.fields
        fields["field"] = fields["n"].astype(int)
        fields = fields.drop(columns=["n"])
        #
        geoms_ddf = dd.read_csv(
            f"{self.paths.cells_boundaries!s}/*.csv", assume_missing=True
        )
        geoms_ddf["field"] = geoms_ddf["field"].astype(int)
        geoms_ddf = geoms_ddf.merge(fields, on="field", how="left")
        #
        geoms_ddf["cellid"] = geoms_ddf["hpfid"].astype(str) + geoms_ddf[
            "n"
        ].astype(int).astype(str).str.zfill(5)
        geoms_ddf = geoms_ddf.map_partitions(
            filter_primary_area_geoms,
            meta=dict.fromkeys(GEOM_COLS_TO_KEEP, "object"),
        )
        #
        geoms_df = geoms_ddf.compute()
        #
        self._post_processs_cells_boundaries(
            sdata, shape_label, geoms_df, "poly"
        )

    def _load_from_results_tables(self):
        #
        expr_ddf = dd.read_csv(
            f"{self.paths.cells_table!s}/*.csv", assume_missing=True
        )
        slideid = expr_ddf["SlideID"].astype(str)
        fx = expr_ddf["fx"].astype(int).astype(str)
        fy = expr_ddf["fy"].astype(int).astype(str)
        #
        expr_ddf["file"] = slideid + "_[" + fx + "," + fy + "].im3"
        expr_ddf["file"] = expr_ddf["file"].astype("string[pyarrow]")
        #
        fields = self.fields
        fields["file"] = fields["file"].astype("string[pyarrow]")
        #
        expr_ddf = expr_ddf.merge(fields, on="file", how="left")
        expr_ddf = expr_ddf.rename(
            columns={col: col.lower() for col in expr_ddf.columns}
        )
        expr_ddf["cellxpos"] = expr_ddf["cellxpos"].astype(float) + expr_ddf[
            "px"
        ].astype(float)
        expr_ddf["cellypos"] = expr_ddf["cellypos"].astype(float) + expr_ddf[
            "py"
        ].astype(float)
        expr_ddf["cellid"] = expr_ddf["hpfid"].astype(str) + expr_ddf[
            "cellid"
        ].astype(int).astype(str).str.zfill(5)
        # pylint: disable = protected-access
        expr_ddf = expr_ddf.map_partitions(
            filter_primary_area,
            meta=expr_ddf._meta,  # noqa: SLF001
        )
        expr_df = expr_ddf.compute()
        expr_df["cellid"] = expr_df["cellid"].astype(object)
        return expr_df.sort_values("cellid").reset_index(drop=True)

    def _load_cell_points(self, sdata: SpatialData, expr_df, pos_cols):
        #
        points_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.CELLS_POSITIONS, sample_label=True
        )
        if points_label in sdata:
            return points_label
        #
        pos = [*pos_cols, "hpfid", "cellid"]
        cols_to_drop = [col for col in expr_df.columns if col not in pos]
        positions = expr_df.drop(columns=cols_to_drop)
        positions = positions.rename(
            columns=dict(zip(pos, ["x", "y", "hpfid", "cellid"], strict=True))
        )
        #
        sdata[points_label] = PointsModel.parse(
            positions,
            transformations=self._sample_coordinate_system,
        )
        #
        return points_label

    def _load_cells_table(self, sdata: SpatialData) -> None:
        """Load the astropath cell expressions if the path is not `None`.

        if the cell geoms were loaded will use the cellid and hpfid from
        there, otherwise will generate new. The hpfid will not be the same!!
        """
        cells_label = sidus_element_label(
            self.paths.sampleid, self._datatype_key, sample_label=True
        )
        if cells_label in sdata:
            return
        if self.merge_elements is not None and "parquet" in str(
            self.paths.cells_table
        ):
            expr_df = pq_read_table(self.paths.cells_table).to_pandas()
            expr_df["cellid"] = expr_df["cellid"].astype(str).astype(object)
            pos_cols = ["px", "py"]
            metadata_cols = ["ptype", "tdist", "rdist"]
            expr_keys = self.merge_elements["db_expr_cols"]
        elif None not in (
            self.paths.cells_table,
            self.paths.fields,
            self.merge_elements,
        ):
            expr_df = self._load_from_results_tables()
            pos_cols = ["cellxpos", "cellypos"]
            metadata_cols = ["entirecellarea", "phenotype", "file"]
            expr_keys = self.merge_elements["expr_cols"]
        else:
            return
        #
        points_label = self._load_cell_points(sdata, expr_df, pos_cols)
        shape_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.CELLS_BOUNDARIES, sample_label=True
        )
        region = shape_label if shape_label in sdata else points_label
        expr_df["region"] = region
        _column_to_category(expr_df, "region")
        #
        add_table_from_dataframe(
            sdata,
            expr_df,
            expression_ids=expr_keys,
            metadata_ids=CELLS_METADATA_COLS + metadata_cols,
            coordinate_ids=pos_cols,
            datatype_key=self._datatype_key,
            modality_key=MODALITYCONST.VECTRA_MODALITY_ID,
            merged_key=self._merged_key,
            uns=self.merge_elements,
        )
        #
        cells_label = sidus_element_label(
            self.paths.sampleid, self._datatype_key, sample_label=True
        )
        sdata[cells_label].var["targets"] = self.merge_elements["targets"]
        sdata[cells_label].obs["batchid"] = self.merge_elements["batchid"]

    def _load_annotations(self, sdata: SpatialData) -> None:
        shape_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.ANNOTATIONS, sample_label=True
        )
        #
        if self.paths.annotations is None or shape_label in sdata:
            return
        annos_df = read_csv(self.paths.annotations)
        if self.paths.annotations_metadata is not None:
            annos_meta_df = read_csv(self.paths.annotations_metadata)
            annos_meta_df = annos_meta_df.drop(columns=["sampleid", "poly"])
            annos_df = annos_df.merge(annos_meta_df, how="left", on="layer")
        annos_df["sampleid"] = str(self.paths.sampleid)
        _column_to_category(annos_df, "sampleid")
        if "name" in annos_df.columns and "lname" not in annos_df.columns:
            annos_df = annos_df.rename({"name": "lname"}, axis=1)
        annos_df = GeoDataFrame(
            annos_df.drop(columns="poly"), geometry=from_wkt(annos_df["poly"])
        )
        #
        sdata[shape_label] = ShapesModel.parse(
            annos_df, transformations=self._sample_coordinate_system
        )

    def load_astropath(self, sdata: SpatialData | None = None) -> SpatialData:
        """Load the astropath data into a spatial data object."""
        sidus_logger.debug(
            "START - loading AstroPath data for sample %s", self.paths.sampleid
        )
        sdata = SpatialData() if sdata is None else sdata
        sidus_logger.debug("Loading image data")
        self._load_astropath_image(sdata)
        self._load_ihc_image(sdata)
        self._load_he_image(sdata)
        sidus_logger.debug("Loading cells boundaries")
        self._load_cells_boundaries(sdata)
        sidus_logger.debug("Loading cells table and positions")
        self._load_cells_table(sdata)
        sidus_logger.debug("Loading cells annotations")
        self._load_annotations(sdata)
        sidus_logger.debug(
            "END - loading AstroPath data for sample %s", self.paths.sampleid
        )
        #
        return sdata


@_docstring.interpd
def load_astropath(
    *args, sdata: SpatialData | None = None, **kwargs
) -> SpatialData:
    """Load a spatial data of type `datatype`.

    Args:
        %{AstroSample:args}s
        sdata: Existing spatial data to update.
        **kwargs: Keyword arguments for loading the data.

    %{path_io_note}s
    """
    return AstroSample(*args, **kwargs).load_astropath(sdata=sdata)
