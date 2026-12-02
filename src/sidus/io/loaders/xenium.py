"""Load a Xenium Onboard Analysis (XOA) output."""

import re
import warnings
from pathlib import Path

import dask.dataframe as dd
import pandas as pd
import pyarrow.parquet as pq
from orjson import loads
from packaging.version import Version
from spatialdata import SpatialData
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale

from sidus.io._utils import PathUtils
from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import XOAOutputError
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import MODALITYCONST, SIDUSCONST, XeniumCONST
from sidus.shared._docs import _docstring
from sidus.utils.sdata_utils import sidus_element_label


def _read_feature_names(path: Path) -> list[str]:
    """Read the sorted ``feature_name`` values of a transcripts file, one row group at a time."""
    names = set()
    with pq.ParquetFile(path, read_dictionary=[XeniumCONST.FEATURE_NAME]) as parquet:
        for group in range(parquet.num_row_groups):
            column = parquet.read_row_group(group, columns=[XeniumCONST.FEATURE_NAME])
            for chunk in column[XeniumCONST.FEATURE_NAME].chunks:
                names.update(chunk.dictionary.to_pylist())
    return sorted(names)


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

    def __read_transcripts(self, path: Path) -> dd.DataFrame:
        """Read the transcripts file as a points element, lazily and whole.

        The columns are renamed and ordered here because the parse keeps the input order only
        when it renames nothing.
        """
        frame = dd.read_parquet(path).rename(columns=XeniumCONST.TRANSCRIPTS_COORDINATES)
        leading = [
            *XeniumCONST.TRANSCRIPTS_COORDINATES.values(),
            XeniumCONST.FEATURE_NAME,
            XeniumCONST.CELL_ID,
        ]
        rest = [column for column in frame.columns if column not in leading]
        frame = frame[[*leading, *rest]]
        frame[XeniumCONST.FEATURE_NAME] = frame[XeniumCONST.FEATURE_NAME].astype(
            pd.CategoricalDtype(_read_feature_names(path))
        )
        #
        return PointsModel.parse(
            frame,
            feature_key=XeniumCONST.FEATURE_NAME,
            instance_key=XeniumCONST.CELL_ID,
            sort=True,
            transformations=self.pixel_scale,
        )

    def load_xenium(self) -> SpatialData:
        """Load the requested elements of the XOA output."""
        sdata = SpatialData()
        if self.paths.transcripts is not None:
            label = sidus_element_label(
                self.paths.sampleid, SIDUSCONST.TRANSCRIPTS, sample_label=True
            )
            sdata[label] = self.__read_transcripts(self.paths.transcripts)
        return sdata


@_docstring.interpd
def load_xenium(*args, datatype: str = MODALITYCONST.RNA_DATATYPE, **kwargs) -> SpatialData:
    """Load one sample's Xenium Onboard Analysis (XOA) output as a SpatialData.

    XOA versions 2.0.0 through major 4 are supported. A newer major version logs a warning
    and loads as an XOA 4 output.

    Each element flag that is on adds one element:

    - ``transcripts``, off by default, adds the points element
      ``sampleid_<sampleid>_transcripts``, read lazily: every row and column of
      *transcripts.parquet*, with ``feature_name`` categorical. A transcript outside every
      cell keeps the ``cell_id`` ``"UNASSIGNED"``, and ``cell_id`` is the only link to the
      cells table.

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
