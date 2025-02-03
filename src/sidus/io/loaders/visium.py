"""
build a visium sample object.
"""

from functools import partial
import logging
from typing import Optional
import warnings

from datatree import DataTree
from pandas import read_csv
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, TableModel, get_table_keys
from spatialdata.transformations import (
    get_transformation,
    remove_transformation,
    set_transformation,
)
from spatialdata.transformations.transformations import Identity
from spatialdata.transformations._utils import compute_coordinates
from spatialdata_io import visium as visum_rna_io

from .._ioutils import PathUtils
from ...logging import LOGDEFS
from ..paths.visiumrefs import VisiumSpatialPaths
from ...shared._constants import (
    VisiumCONST,
    MODALITYCONST,
    SpatialDataCONST,
    SIDUSCONST,
)
from ...shared._docs import _docstring
from ...tools.sdata_utils.helpers import update_sidus_attrs, sidus_element_label


@_docstring.interpd
class VisiumSample(PathUtils):
    """Base class to load visium spatial rna data.

    The class builds an instance of :class:`~spatialdata.SpatialData`
    for visium data using :func:`spatialdata_io.visium` and stores it
    in an attribute named :attr:`~.VisiumSample.sdata` with a few notable
    changes to the default :class:`~spatialdata.SpatialData` visium reader
    for improved downstream scalability with multiple data modalities and
    samples.

    First, we rename the :attr:`~spatialdata.SpatialData.tables`
    default ``table`` field to ":term:`sampleid`\\_rna". Next we add the
    key input variables (defined in the parameters section below) to new
    named keys in the ``sidus_attrs``.

    Args:
        %(VisiumSpatialPaths:args)s
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the ``sidus_attrs``
            (Defaults to "rna") and prepended to :term:`sampleid`
            to rename the default 'table' loaded for the sample
            (e.g. "``sampleid``\\_``table_key``\\").
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the ``sidus_attrs`` (Defaults to "merged)".
        **kwargs: keyword arguments for the :class:`.VisiumSpatialPaths`.

    .. warning::

        From the :term:`spatial_rna_path` the directory structure must follow
        the standard :spaceranger:`\\ `. This is because the read functions are
        derived from :spatialdata_io:`\\ ` which relies on all files being in
        the same directory. The ``counts_file`` to use for the RNA data can be
        configured using the argument of the same name (see the argument
        description below for more details).

    %(path_io_note)s
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.paths: VisiumSpatialPaths = VisiumSpatialPaths(*args, **kwargs)
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self.sdata: SpatialData = self.load_visium()
        """
        The :class:`~spatialdata.SpatialData` instance loaded.
        """

    def _update_shapes_element_to_spots(
        self, sdata: SpatialData, spots_label: str
    ):
        #
        table = sdata[SpatialDataCONST.TABLE_ID]
        _, region_key, instance_key = get_table_keys(table)
        sdata[self.paths.sampleid].set_index(
            sdata[self.paths.sampleid].index.astype(str), inplace=True
        )
        #
        sdata[spots_label] = sdata[self.paths.sampleid]
        del sdata[self.paths.sampleid]
        #
        region_key = table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
        table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] = [spots_label]
        table.obs[SIDUSCONST.SAMPLE_LABEL] = table.obs[region_key]
        table.obs[region_key] = spots_label
        table.obs[region_key] = table.obs[region_key].astype("category")
        # change instance keys to strings
        table.obs[instance_key] = table.obs[instance_key].astype(str)

    def _update_image_element_to_multiscale(
        self, sdata: SpatialData, spots_label: str
    ):
        #
        c_transformations = get_transformation(sdata[spots_label], get_all=True)
        #
        lowres_label = sidus_element_label(
            self.paths.sampleid, SpatialDataCONST.LOWRES_IMAGE
        )
        im_lowres = Image2DModel.parse(
            sdata[lowres_label].data,
            transformations={
                SpatialDataCONST.SCALE1: Identity(),
                SpatialDataCONST.SCALE0: c_transformations[
                    SpatialDataCONST.LOWRES_CS
                ].inverse(),
            },
            dims=SpatialDataCONST.DEF_IMAGE_DIMS,
        )
        #
        hires_label = sidus_element_label(
            self.paths.sampleid, SpatialDataCONST.HIRES_IMAGE
        )
        im_hires = Image2DModel.parse(
            sdata[hires_label].data,
            transformations={
                SpatialDataCONST.SCALE0: c_transformations[
                    SpatialDataCONST.HIRES_CS
                ].inverse(),
            },
            dims=SpatialDataCONST.DEF_IMAGE_DIMS,
        )
        #
        dt = DataTree(name=SpatialDataCONST.MULTISCALE)
        DataTree(name=SpatialDataCONST.SCALE0, parent=dt, data=im_hires)
        DataTree(name=SpatialDataCONST.SCALE1, parent=dt, data=im_lowres)
        dt = compute_coordinates(dt)
        #
        image_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.IMAGES
        )
        sdata[image_label] = dt
        #
        del sdata[hires_label]
        del sdata[lowres_label]
        remove_transformation(sdata[spots_label], remove_all=True)
        set_transformation(
            sdata[spots_label],
            Identity(),
            to_coordinate_system=SpatialDataCONST.GLOBAL_CS,
        )
        set_transformation(
            sdata[spots_label],
            Identity(),
            to_coordinate_system=SpatialDataCONST.SCALE0,
        )

    def load_visium(
        self,
        datatype_key: str = MODALITYCONST.RNA_MODALITY_ID,
        merged_key: str = MODALITYCONST.RNA_MODALITY_MERGED_KEY,
    ) -> SpatialData:
        """Load the default visium :class:`~spatialdata.SpatialData`.

        Uses :func:`spatialdata_io.visium` to load the data.

        The arguments passed are as follows:
            - ``path`` -> :attr:`~.VisiumSpatialPaths.spatial_rna`
            - ``dataset_id`` -> :attr:`~.SampleSpatialPaths.sampleid`
            - ``counts_file`` -> :attr:`~.VisiumSpatialPaths.counts_file`
            - ``**kwargs`` -> :attr:`~.VisiumSpatialPaths.spatial_io_kwargs`

        Renames the :attr:`~spatialdata.SpatialData.tables` default ``table``
        field to ":term:`sampleid`\\_rna". Next we add the following key
        to the ``spatialdata_attrs``.

        New ``spatialdata_attrs`` keys:
            - ``datatype_key`` (defaults to "rna")
            - ``merged_key`` (defaults to "merged")
        """
        #
        sdata_log = logging.getLogger(LOGDEFS.SPATIAL_DATA_LOGGER)
        sdata_init_level = sdata_log.level
        sdata_log.setLevel(logging.ERROR)
        #
        with warnings.catch_warnings():
            warnings.simplefilter(LOGDEFS.IGNORE)
            sdata = visum_rna_io(
                path=self.paths.spatial_rna,
                dataset_id=self.paths.sampleid,
                counts_file=self.paths.counts_file,
                **self.paths.spatial_io_kwargs,
            )
        sdata_log.setLevel(sdata_init_level)
        # rename shapes element to spots
        spots_label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.SPOTS_LABEL
        )
        self._update_shapes_element_to_spots(sdata, spots_label)
        self._update_image_element_to_multiscale(sdata, spots_label)
        # sidus keys
        return update_sidus_attrs(
            sdata,
            table_key=SpatialDataCONST.TABLE_ID,
            datatype_key=datatype_key,
            merged_key=merged_key,
            sampleid=self.paths.sampleid,
        )


def _read_tissue_positions_list(path: str):
    """
    Read the visium tissue positions list.

    The logic is from :func:`spatialdata_io.visium`
    """
    read_coords = None
    if str(VisiumCONST.TISSUE_POSITIONS_SPEC_1) in str(path):
        read_coords = partial(read_csv, header=None, index_col=0)
    if str(VisiumCONST.TISSUE_POSITIONS_SPEC_2) in str(path):
        read_coords = partial(read_csv, header=0, index_col=0)
    return read_coords(path)


def load_visium(
    *args, datatype: Optional[str] = MODALITYCONST.RNA_MODALITY_ID, **kwargs
) -> SpatialData:
    """
    load a spatial data of type ``datatype``

    Args:
        %(VisiumSample:args)s
        datatype: the data type for the spatial sample. Options are
            'rna', 'ir', and 'multi'.
        **kwargs: Keyword arguments for loading the data.

    %(path_io_note)s
    """
    # if datatype in (DCONST.MULTI_MODALITY_ID, DCONST.IR_MODALITY_ID):
    #    return VisiumIRSample(*args, **kwargs).spatial
    if datatype == MODALITYCONST.RNA_MODALITY_ID:
        return VisiumSample(*args, **kwargs).sdata
    raise ValueError(f"{datatype} not valid")
