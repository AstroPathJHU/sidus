"""build a visium sample object."""

import logging
import warnings
from functools import partial

from anndata.io import read_h5ad
from pandas import DataFrame, read_csv
from spatialdata import SpatialData
from spatialdata import concatenate as sd_concat
from spatialdata.models import get_table_keys
from spatialdata.transformations import (
    Identity,
    Sequence,
    get_transformation,
    set_transformation,
)
from spatialdata.transformations._utils import compute_coordinates
from spatialdata_io import visium as visum_rna_io
from xarray import DataTree

from sidus.io._utils import PathUtils
from sidus.io.paths.visium import VisiumSpatialPaths
from sidus.logging import LOGDEFS
from sidus.logging.exceptions import MissingHighResImageError, MissingLowResImageError
from sidus.shared._constants import MODALITYCONST, SIDUSCONST, SpatialDataCONST, VisiumCONST
from sidus.shared._constants.dataconst import DCONST
from sidus.shared._constants.pkgconst import SpatialImageCONST
from sidus.shared._docs import _docstring
from sidus.utils._tables import rename_table_with_sampleid
from sidus.utils.sdata_utils import lookup_element, sidus_element_label


@_docstring.interpd
class VisiumSample(PathUtils):
    """Base class to load visium spatial rna data.

    The class builds an instance of :class:`~spatialdata.SpatialData`
    for visium data using :func:`spatialdata_io.visium` and stores it and
    returns it using :meth:`~.VisiumSample.load_visium` with a few notable
    changes to the default :class:`~spatialdata.SpatialData` visium reader
    for improved downstream scalability with multiple data modalities and
    samples.

    First, we rename the :attr:`~spatialdata.SpatialData.tables`
    default ``table`` field to ":term:`sampleid`\\_rna". Next we add the
    key input variables (defined in the parameters section below) to new
    named keys in the ``sidus_attrs``.

    Args:
        %{VisiumSpatialPaths:args}s
        use_multiscale: Whether or not to use a multiscale image for the
            hires and lowres images or to leave them as separate images
            in the returned :class:`~spatialdata.SpatialData`. The latter
            is the default :class:`~spatialdata.SpatialData` method.
        **kwargs: keyword arguments for the :class:`.VisiumSpatialPaths`.

    .. warning::

        From the :term:`spatial_rna` the directory structure must follow
        the standard :spaceranger:`\\ `. This is because the read functions are
        derived from :spatialdata_io:`\\ ` which relies on all files being in
        the same directory. The ``counts_file`` to use for the RNA data can be
        configured using the argument of the same name (see the argument
        description below for more details).

    %{path_io_note}s
    """

    def __init__(
        self,
        *args,
        use_multiscale: bool = True,
        datatype: str = MODALITYCONST.RNA_DATATYPE,
        merged_key: str = MODALITYCONST.RNA_MERGED_KEY,
        **kwargs,
    ) -> None:
        super().__init__()
        self.paths: VisiumSpatialPaths = VisiumSpatialPaths(*args, **kwargs)
        """
        A dataclass to hold applicable paths for loading the data.
        """
        self._use_multiscale = use_multiscale
        self._datatype = datatype or MODALITYCONST.RNA_DATATYPE
        self._merged_key = merged_key

    def _update_spot_index_to_string(self, sdata: SpatialData) -> None:
        #
        table = sdata[SpatialDataCONST.TABLE_ID]
        region, _, instance_key = get_table_keys(table)
        #
        sdata[region].set_index(sdata[region].index.astype(str), inplace=True)
        table.obs[instance_key] = table.obs[instance_key].astype(str)

    def _get_image_labels(self, sdata: SpatialData) -> tuple[str, str, str]:
        #
        lowres_label = lookup_element(
            sdata.images, VisiumCONST.LOWRES_IMAGE, self.paths.sampleid
        )
        if len(lowres_label) == 0:
            raise MissingLowResImageError(self.paths.sampleid)
        lowres_label = lowres_label[0]
        #
        hires_label = lookup_element(
            sdata.images, VisiumCONST.HIRES_IMAGE, self.paths.sampleid
        )
        if len(hires_label) == 0:
            raise MissingHighResImageError(self.paths.sampleid)
        hires_label = hires_label[0]
        #
        image_label = sidus_element_label(self.paths.sampleid, SIDUSCONST.IMAGES)
        return lowres_label, hires_label, image_label

    def _update_transforms(
        self,
        sdata: SpatialData,
        transforms: dict,
        spots_label: str,
        hires_label: str,
        lowres_label: str,
    ) -> dict:
        #
        tform_low_id = [k for k in transforms if VisiumCONST.LOWRES_CS in k]
        #
        tform_low = transforms[tform_low_id[0]].inverse()
        tform_hi_id = [k for k in transforms if VisiumCONST.HIRES_CS in k]
        tform_hi = transforms[tform_hi_id[0]].inverse()
        tform_low.scale = tform_low.scale / tform_hi.scale
        #
        if SpatialDataCONST.GLOBAL_CS in transforms:
            spots_tform = SpatialDataCONST.GLOBAL_CS
        else:
            spots_tform = spots_label
        #
        tforms_lowres = {spots_tform: Sequence([tform_low, tform_hi])}
        tforms_hires = {spots_tform: tform_hi}
        tforms_spots = {spots_tform: transforms[spots_tform]}
        #
        set_transformation(sdata[lowres_label], transformation=tforms_lowres, set_all=True)
        set_transformation(sdata[hires_label], transformation=tforms_hires, set_all=True)
        set_transformation(sdata[spots_label], transformation=tforms_spots, set_all=True)
        return transforms[tform_hi_id[0]]

    def _create_multiscale_datatree(
        self, sdata: SpatialData, hires: str, lowres: str
    ) -> DataTree:
        #
        dt = {
            SpatialImageCONST.SCALE0: sdata[hires].to_dataset(
                name=SpatialImageCONST.IMAGE_KEY, promote_attrs=True
            ),
            SpatialImageCONST.SCALE1: sdata[lowres].to_dataset(
                name=SpatialImageCONST.IMAGE_KEY, promote_attrs=True
            ),
        }
        del sdata[hires]
        del sdata[lowres]
        #
        return compute_coordinates(DataTree.from_dict(dt))

    def _update_image_element_to_multiscale(
        self, sdata: SpatialData, spots_label: str
    ) -> None:
        transforms = get_transformation(sdata[spots_label], get_all=True)
        lowres, hires, image = self._get_image_labels(sdata)
        hires_transform = self._update_transforms(
            sdata, transforms, spots_label, hires, lowres
        )
        sdata[image] = self._create_multiscale_datatree(sdata, hires, lowres)
        set_transformation(sdata[image], Identity(), image)
        set_transformation(sdata[spots_label], hires_transform, image)

    def _add_cell_annotations(
        self, sdata: SpatialData, table_name: str = SpatialDataCONST.TABLE_ID
    ) -> None:
        """Read the visium annotations file, add them to the object in obs."""
        if self.paths.cell_annotations is None:
            return
        annos = read_csv(self.paths.cell_annotations)
        annos.columns = [c.lower() for c in annos.columns]
        #
        instance_key = get_table_keys(sdata[table_name])[2]
        if instance_key not in annos.columns:
            if VisiumCONST.INSTANCE_KEY in annos.columns:
                annos.rename(columns={VisiumCONST.INSTANCE_KEY: instance_key}, inplace=True)
            elif VisiumCONST.BARCODE in annos.columns:
                annos.rename(columns={VisiumCONST.BARCODE: instance_key}, inplace=True)
            else:
                msg = (
                    f"Visium annotations file {self.paths.cell_annotations} "
                    f"must contain a column named 'spot_id' or 'barcode' to match the "
                    f"RNA table instance key: '{instance_key}'"
                )
                raise ValueError(msg)
        #
        table = sdata[table_name]
        #
        table.obs = table.obs.join(
            annos, how=DCONST.LEFT_JOIN, on=instance_key, rsuffix=VisiumCONST.ANNOTATION_SUFFIX
        )

    def load_visium(self) -> SpatialData:
        """Load the default visium :class:`~spatialdata.SpatialData`.

        Uses :func:`spatialdata_io.visium` to load the data.

        The arguments passed are as follows:
            - ``path`` -> :attr:`~.VisiumSpatialPaths.spatial_rna`
            - ``dataset_id`` -> :attr:`~.SampleSpatialPaths.sampleid` "_spots"
            - ``counts_file`` -> :attr:`~.VisiumSpatialPaths.counts_file`
            - ``**kwargs`` -> :attr:`~.VisiumSpatialPaths.spatial_io_kwargs`

        Renames the :attr:`~spatialdata.SpatialData.tables` default ``table``
        field to ":term:`sampleid`\\_rna". Next we add the following key
        to the ``spatialdata_attrs``.

        New ``spatialdata_attrs`` keys:
            - ``datatype`` (defaults to "rna")
            - ``merged_key`` (defaults to "merged")
        """
        if self.paths.spatial_rna is None:
            msg = (
                "The 'spatial_rna' path is required to load Visium data. "
                "Please provide a valid path to the 'spatial_rna' directory."
            )
            raise ValueError(msg)
        #
        spots_label = sidus_element_label(self.paths.sampleid, SIDUSCONST.SPOTS_LABEL)
        #
        sdata_log = logging.getLogger(LOGDEFS.SPATIAL_DATA_LOGGER)
        sdata_init_level = sdata_log.level
        sdata_log.setLevel(logging.ERROR)
        #
        with warnings.catch_warnings():
            warnings.simplefilter(LOGDEFS.IGNORE)
            sdata = visum_rna_io(
                path=self.paths.spatial_rna,
                dataset_id=spots_label,
                counts_file=self.paths.counts_file,
                **self.paths.spatial_io_kwargs,
            )
        sdata_log.setLevel(sdata_init_level)
        #
        if self._use_multiscale:
            self._update_image_element_to_multiscale(sdata, spots_label)
        #
        if self.paths.h5ad_file is not None:
            del sdata.tables[SpatialDataCONST.TABLE_ID]
            sdata[SpatialDataCONST.TABLE_ID] = read_h5ad(self.paths.h5ad_file)
        #
        self._add_cell_annotations(sdata)
        # sidus keys
        rename_table_with_sampleid(
            sdata,
            table_name=SpatialDataCONST.TABLE_ID,
            sampleid=self.paths.sampleid,
            datatype=self._datatype,
            modality=MODALITYCONST.VISIUM_MODALITY_ID,
            merged_key=self._merged_key,
        )
        return sdata


def _read_tissue_positions_list(path: str) -> DataFrame:
    """Read the visium tissue positions list.

    The logic is from :func:`spatialdata_io.visium`
    """
    read_coords = None
    if str(VisiumCONST.TISSUE_POSITIONS_SPEC_1) in str(path):
        read_coords = partial(read_csv, header=None, index_col=0)
    if str(VisiumCONST.TISSUE_POSITIONS_SPEC_2) in str(path):
        read_coords = partial(read_csv, header=0, index_col=0)
    return read_coords(path)


@_docstring.interpd
def load_visium(
    *args,
    datatype: str = MODALITYCONST.RNA_DATATYPE,
    sdata: SpatialData | None = None,
    **kwargs,
) -> SpatialData:
    """Load a spatial data of type ``datatype``

    Args:
        %{VisiumSample:args}s
        datatype: the data type for the spatial sample. Options are 'rna'.
        **kwargs: Keyword arguments for loading the data.

    %{path_io_note}s
    """
    if datatype == MODALITYCONST.RNA_DATATYPE:
        new_sdata = VisiumSample(*args, datatype=datatype, **kwargs).load_visium()
        if sdata is None:
            return new_sdata
        return sd_concat([sdata, new_sdata])
    msg = f"{datatype} not valid"
    raise ValueError(msg)
