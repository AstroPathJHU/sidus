"""Load a Xenium Onboard Analysis (XOA) output."""

import re
import warnings

from orjson import loads
from packaging.version import Version
from spatialdata import SpatialData
from spatialdata.transformations import Identity, Scale
from xarray import DataTree

from sidus.io._utils import PathUtils
from sidus.io.loaders._images import read_ome_tiff_levels
from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import XOAOutputError
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import MODALITYCONST, SIDUSCONST, XeniumCONST
from sidus.shared._docs import _docstring
from sidus.utils.sdata_utils import sidus_element_label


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

    def __read_images(self) -> dict[str, DataTree]:
        """Read the requested images, keyed by element label."""
        if self.paths.morphology_focus is None:
            return {}
        label = sidus_element_label(self.paths.sampleid, SIDUSCONST.IMAGES, sample_label=True)
        focus = self.paths.morphology_focus / XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC
        return {label: read_ome_tiff_levels(focus, {self.coordinate_system: Identity()})}

    def load_xenium(self) -> SpatialData:
        """Load the requested elements of the XOA output."""
        return SpatialData(images=self.__read_images())


@_docstring.interpd
def load_xenium(*args, datatype: str = MODALITYCONST.RNA_DATATYPE, **kwargs) -> SpatialData:
    """Load one sample's Xenium Onboard Analysis (XOA) output as a SpatialData.

    XOA versions 2.0.0 through major 4 are supported. A newer major version logs a warning
    and loads as an XOA 4 output.

    With ``morphology_focus`` on, the focus image loads as ``sampleid_<id>_image``, mapped by
    identity into the sample's coordinate system ``sampleid_<id>``. Its levels are the pyramid
    levels its OME-TIFF stores, read lazily, so a coarse read never decodes full resolution.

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
