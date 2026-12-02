"""Load a Xenium Onboard Analysis (XOA) output."""

import re
import warnings
from pathlib import Path

import numpy as np
from geopandas import GeoDataFrame
from orjson import loads
from packaging.version import Version
from pyarrow.parquet import read_table as pq_read_table
from shapely import GeometryType, from_ragged_array
from spatialdata import SpatialData
from spatialdata.models import ShapesModel
from spatialdata.transformations import Scale

from sidus.io._utils import PathUtils
from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import XOAOutputError
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import MODALITYCONST, SIDUSCONST, XeniumCONST
from sidus.shared._docs import _docstring
from sidus.utils.sdata_utils import sidus_element_label


def _read_boundaries(path: Path) -> GeoDataFrame:
    """Read a boundary file as one polygon per run of vertex rows sharing a ``label_id``.

    Each row holds a polygon, assembled from the file's ragged vertex arrays, beside its
    ``cell_id`` and ``label_id``.
    """
    vertices = pq_read_table(
        path,
        columns=[
            XeniumCONST.CELL_ID,
            XeniumCONST.LABEL_ID,
            XeniumCONST.VERTEX_X,
            XeniumCONST.VERTEX_Y,
        ],
    )
    label_id = vertices[XeniumCONST.LABEL_ID].to_numpy()
    starts = np.flatnonzero(np.r_[True, label_id[1:] != label_id[:-1]])
    coords = np.column_stack(
        [vertices[XeniumCONST.VERTEX_X].to_numpy(), vertices[XeniumCONST.VERTEX_Y].to_numpy()]
    )
    offsets = (np.r_[starts, label_id.size], np.arange(starts.size + 1))
    polygons = from_ragged_array(GeometryType.POLYGON, coords, offsets=offsets)
    ids = vertices.select([XeniumCONST.CELL_ID, XeniumCONST.LABEL_ID]).take(starts)
    return GeoDataFrame(ids.to_pandas(), geometry=polygons)


@_docstring.interpd
class XeniumSample(PathUtils):
    """One sample's Xenium Onboard Analysis (XOA) output.

    Constructing the sample resolves its paths and reads the XOA version from the manifest,
    so an output that cannot be loaded is refused before any data is read;
    :meth:`~.XeniumSample.load_xenium` then returns the requested elements. XOA versions
    2.0.0 through major 4 are supported. A newer major version logs a warning and loads as
    an XOA 4 output.

    Args:
        %{XeniumSpatialPaths:args}s
        **kwargs: keyword arguments for the :class:`.XeniumSpatialPaths`.

    Raises:
        XOAOutputError: If the manifest holds no readable XOA version, or the version is
            below 2.0.0.

    %{path_io_note}s
    """

    def __init__(
        self,
        *args,
        datatype: str = MODALITYCONST.RNA_DATATYPE,
        merged_key: str = MODALITYCONST.RNA_MERGED_KEY,
        **kwargs,
    ) -> None:
        super().__init__()
        self.paths: XeniumSpatialPaths = XeniumSpatialPaths(*args, **kwargs)
        """The resolved paths of the sample's XOA output."""
        self._datatype = datatype
        self._merged_key = merged_key
        manifest = loads(self.paths.manifest.read_bytes())
        self.xoa_version: Version = self.__read_xoa_version(manifest)
        """The XOA version of the output."""
        self._pixel_size: float = manifest[XeniumCONST.PIXEL_SIZE]

    @property
    def coordinate_system(self) -> str:
        """The sample's coordinate system, the focus image's pixel space."""
        return f"{SIDUSCONST.SAMPLE_LABEL}_{self.paths.sampleid}"

    @property
    def pixel_scale(self) -> dict[str, Scale]:
        """The transformation from microns into :attr:`~.XeniumSample.coordinate_system`."""
        scale = 1.0 / self._pixel_size
        return {self.coordinate_system: Scale([scale, scale], axes=("x", "y"))}

    def __read_xoa_version(self, manifest: dict) -> Version:
        """Read the XOA version, a xeniumranger rerun's entry taking precedence."""
        rerun = manifest.get(XeniumCONST.XENIUM_RANGER) or {}
        raw = rerun.get(XeniumCONST.XENIUM_RANGER_VERSION) or manifest.get(
            XeniumCONST.ANALYSIS_SW_VERSION
        )
        match = re.match(XeniumCONST.XOA_VERSION_PATTERN, str(raw))
        if match is None:
            raise XOAOutputError(XOAOutputError.UNREADABLE_VERSION, self.paths.manifest, raw)
        version = Version(match[1])
        if version < Version(XeniumCONST.XOA_VERSION_FLOOR):
            raise XOAOutputError(
                XOAOutputError.UNSUPPORTED_VERSION,
                self.paths.spatial_rna,
                version,
                XeniumCONST.XOA_VERSION_FLOOR,
            )
        if version.major > XeniumCONST.XOA_MAJOR_CEILING:
            with sidus_warning():
                warnings.warn(
                    WARN.XOA_ABOVE_CEILING
                    % (version, self.paths.spatial_rna, XeniumCONST.XOA_MAJOR_CEILING),
                    UserWarning,
                    stacklevel=2,
                )
        return version

    def __load_boundaries(self, sdata: SpatialData) -> None:
        """Add the requested cell and nucleus boundaries to ``sdata``."""
        if self.paths.cells_boundaries is not None:
            cells = _read_boundaries(self.paths.cells_boundaries)
            label = sidus_element_label(
                self.paths.sampleid, SIDUSCONST.CELLS_BOUNDARIES, sample_label=True
            )
            sdata[label] = ShapesModel.parse(
                cells.set_index(XeniumCONST.CELL_ID).drop(columns=XeniumCONST.LABEL_ID),
                transformations=self.pixel_scale,
            )
        if self.paths.nucleus_boundaries is not None:
            nuclei = _read_boundaries(self.paths.nucleus_boundaries)
            label = sidus_element_label(
                self.paths.sampleid, SIDUSCONST.NUCLEUS_BOUNDARIES, sample_label=True
            )
            sdata[label] = ShapesModel.parse(
                nuclei.set_index(XeniumCONST.LABEL_ID).rename_axis(XeniumCONST.LABEL_INDEX),
                transformations=self.pixel_scale,
            )

    def load_xenium(self) -> SpatialData:
        """Load the requested elements of the XOA output."""
        sdata = SpatialData()
        self.__load_boundaries(sdata)
        return sdata


@_docstring.interpd
def load_xenium(*args, datatype: str = MODALITYCONST.RNA_DATATYPE, **kwargs) -> SpatialData:
    """Load one sample's Xenium Onboard Analysis (XOA) output as a SpatialData.

    XOA versions 2.0.0 through major 4 are supported. A newer major version logs a warning
    and loads as an XOA 4 output.

    Args:
        %{XeniumSample:args}s
        datatype: the data type for the spatial sample. Options are 'rna'.
        **kwargs: Keyword arguments for loading the data.

    Returns:
        The requested elements of the XOA output.

    Raises:
        XOAOutputError: If the manifest holds no readable XOA version, or the version is
            below 2.0.0.

    %{path_io_note}s
    """
    if datatype == MODALITYCONST.RNA_DATATYPE:
        return XeniumSample(*args, **kwargs).load_xenium()
    msg = f"{datatype} not valid"
    raise ValueError(msg)
