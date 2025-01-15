"""reference paths for the spatial sample data."""

from dataclasses import dataclass, InitVar
from typing import Union
from pathlib import Path

from .._ioutils import PathUtils
from ...shared._docs import _docstring


@_docstring.interpd
@dataclass(init=False)
class SampleSpatialPaths(PathUtils):
    """The base class for all sample paths.

    Input paths are held in class properties for easier downstream referencing
    with default locations defined relative to the input arguments
    :term:`sample_path` and :term:`sampleid`. The :term:`sampleid` should be
    provided as a unique identifier for the sample data, and will be used to
    label and search for most files in the :ref:`data_structure_diagram_doc`.

    Args:
        sampleid: The identifier for the sample, see :term:`sampleid` for more
            details.
        sample_path: A path to the sample's data, see :term:`sample_path` for
            more details.

    %(path_io_note)s
    """

    sampleid: str
    """
    A unique identifier for a sample's data.

    Will be used to name the sample data objects and used for
    processing on output filenames, see :term:`sampleid`
    for more details on how this is used.
    """
    slideid: str
    """
    A unique identifier for a sample's slide data and naming.

    Will be used to search for most data files and used for
    processing on input filenames, see :term:`slideid`
    for more details on how this is used.
    """
    sample: Path
    """
    Stores the :term:`sample_path` (i.e. the sample data directory).

    This path is used as the sample level head of the
    :ref:`data_structure_diagram_doc`. More details on the path can be found
    here :term:`sample_path`.
    """
    sample_path: InitVar[Union[Path, str]]

    def __init__(
        self,
        sampleid: str,
        sample_path: Union[Path, str],
        slideid: str = None,
        **_,
    ):
        self.sampleid = sampleid
        if slideid is None:
            slideid = sampleid
        self.slideid = slideid
        self.sample = Path(sample_path)

    def _append_sample_path(self, value: Union[Path, str]) -> Path:
        """
        Returns a new path with ``value`` appended the :term:`sample_path`.

        Uses the value stored in the :attr:`~.SampleSpatialPaths.sample` to
        generate new paths.

        Args:
            value: the value to append the path with
        """
        return self._path_join(self.sample, value)
