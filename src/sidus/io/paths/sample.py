"""reference paths for the spatial sample data."""

from collections.abc import Callable, Sequence
from dataclasses import InitVar, dataclass
from pathlib import Path

from sidus.io._utils import PathUtils
from sidus.logging.exceptions import InvalidInputPathError
from sidus.shared._constants.pathconst import PathCONST
from sidus.shared._docs import _docstring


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
    h5ad_file: Path | str | bool | None = None

    def __init__(
        self,
        sampleid: str,
        sample_path: Path | str,
        modality: str | None = None,
        *,
        h5ad_file: Path | str | bool | None = False,
        **_,
    ):
        self.sampleid = str(sampleid)
        self.sample = self._resolve_path(sample_path, validate=True, var_name=PathCONST.SAMPLE_PATH)
        self._modality = modality
        self.h5ad_file = self._validate_element_args(PathCONST.H5AD_FILE, value=h5ad_file)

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
        if isinstance(value, bool):
            return self.sample
        if self._modality is not None:
            value = [self._modality, *value]
        path_value = self.sample.joinpath(*value)
        return Path(str(path_value).replace(PathCONST.STATIC_SAMPLE_ID, self.sampleid))

    def _search_on_path(self, value, *, use_dirname: bool = False) -> Path | None:
        path_value = Path(value)
        #
        if not path_value.name:
            if not path_value.parent.is_dir():
                return None
            return path_value.parent if use_dirname else path_value
        #
        parts = path_value.parts
        if "**" in parts:
            split_idx = parts.index("**")
            base_path = Path(*parts[:split_idx])
            pattern = Path(*parts[split_idx:]).as_posix()
            _files = list(base_path.glob(pattern))
        else:
            _files = list(path_value.parent.glob(path_value.name))
        if not _files:
            return None
        return Path(_files[0]).parent if use_dirname else Path(_files[0])

    def _validate_element_args(
        self,
        *defaults: str,
        value: bool | Path | str | None = None,
        append_to_method: Callable | None = None,
        use_dirname: bool = False,
    ) -> Path | None:
        """Validate the input args for elements.

        This allows passing a path, string or a boolean value to element
        input args. By default arguments are typically set to ``None`` or
        ``False``. When set to ``False``, the element will be skipped.  When
        set to a string or :class:`~pathlib.Path` the value will be used as
        the literal path to the element. When set to ``None`` or ``True`` the
        element path will be searched for using the default paths provided.

        Behavior details:
            - If the value is ``None``, the method will search only the first
              two provided defaults and return the first match (or ``None``).
            - If the value is ``True``, the method will search all provided
              defaults and return the first match (or ``None``).
        """
        if isinstance(value, bool):
            if value is False:
                return None
            search_all = True
        elif value is None:
            search_all = False
        elif isinstance(value, Path | str):
            return self._resolve_path(value)
        else:
            raise InvalidInputPathError(value)

        if append_to_method is None:
            append_to_method = self._append_sample_path

        for idx, default in enumerate(defaults):
            if not search_all and idx > 1:
                return None
            element_path = append_to_method(default)
            _valid = self._search_on_path(element_path, use_dirname=use_dirname)
            if _valid:
                return _valid
        #
        if search_all:
            defaults_str = ", ".join(defaults)
            msg = (
                f"Element set to 'True' for sampleid {self.sampleid}, but the default "
                f"storage locations '{defaults_str}' were not found on the path '"
                f"{element_path}'."
            )
            raise FileNotFoundError(msg)
        #
        return None
