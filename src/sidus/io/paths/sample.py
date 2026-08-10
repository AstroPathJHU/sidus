"""reference paths for the spatial sample data."""

from collections.abc import Callable, Sequence
from dataclasses import InitVar, dataclass
from pathlib import Path

from sidus.io._utils import PathUtils
from sidus.logging.exceptions import InvalidInputPathError
from sidus.shared._constants.pathconst import PathCONST
from sidus.shared._docs import _docstring

ERROR_MSG = (
    "Elements for {sampleid} could not be found on the specified paths. "
    "Searched in {sample_path} and {default_paths}."
)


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

    %{path_io_note}s
    """

    sampleid: str
    """
    A unique identifier for a sample's data.

    Will be used to name the sample data objects and used for
    processing on output filenames, see :term:`sampleid`
    for more details on how this is used.
    """
    sample: Path
    """
    Stores the :term:`sample_path` (i.e. the sample data directory).

    This path is used as the sample level head of the
    :ref:`data_structure_diagram_doc`. More details on the path can be found
    here :term:`sample_path`.
    """
    sample_path: InitVar[Path | str]
    h5ad_file: Path | None = None

    def __init__(
        self,
        sampleid: str,
        sample_path: Path | str,
        modality: str | None = None,
        *,
        h5ad_file: Path | str | bool | None = False,
        **_,
    ) -> None:
        self.sampleid = str(sampleid)
        self.sample = self._resolve_relative_path(input_path=sample_path, validate=True)
        self._modality = modality
        self.h5ad_file = self._validate_element_args(
            defaults=PathCONST.H5AD_FILE, input_path=h5ad_file
        )

    def _append_sample_path(self, *value: Path | str | Sequence[Path | str]) -> Path:
        """Returns a new path with ``value`` appended the :term:`sample_path`.

        Uses the value stored in the :attr:`~.SampleSpatialPaths.sample` to
        generate new paths. Also replaces <sampleid> with the value of
        :attr:`~.SampleSpatialPaths.sampleid` in the returned path if present.

        Args:
            value: the value to append the path with

        Returns:
            A new path with ``value`` appended to the :term:`sample_path`.
        """
        if self._modality is not None:
            value = [self._modality, *value]
        path_value = self.sample.joinpath(*value)
        return Path(str(path_value).replace(PathCONST.STATIC_SAMPLE_ID, self.sampleid))

    def _validate_element_args(
        self,
        defaults: Path | str | Sequence[Path | str],
        fallbacks: Sequence[Path | str] = (),
        append_to_method: Callable[[Path | str], Path] | None = None,
        *,
        input_path: bool | Path | str | None = None,
        use_dirname: bool = False,
    ) -> Path | None:
        """Validate an input path or discover it from defaults and fallbacks.

        Args:
            defaults: A default path or list of paths to search for the element.
            fallbacks: A fallback path or list of paths to search for the element.
            append_to_method: A method to append the default and fallback paths to.
            input_path: An optional input path to validate or discover.
            use_dirname: Whether to return the directory name of the found path.
        """
        if input_path is False:
            return None
        if isinstance(input_path, Path | str):
            return self._resolve_relative_path(
                input_path, append_to_method=self._append_sample_path, validate=True
            )
        if not (isinstance(input_path, bool) or input_path is None):
            raise InvalidInputPathError(input_path)
        #
        if append_to_method is None:
            append_to_method = self._append_sample_path
        #
        defaults = defaults if defaults and isinstance(defaults, tuple | list) else [defaults]
        fallbacks = (
            [fallbacks] if fallbacks and not isinstance(fallbacks, tuple | list) else fallbacks
        )
        #
        out = self._search_default_paths(
            defaults,
            fallbacks,
            append_to_method,
            input_path=input_path,
            use_dirname=use_dirname,
        )
        #
        if out is None and input_path is True:
            all_paths = [*defaults, *fallbacks]
            raise FileNotFoundError(
                ERROR_MSG.format(
                    sampleid=self.sampleid, sample_path=self.sample, default_paths=all_paths
                )
            )
        return out
