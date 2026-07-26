"""classes for paths objects at a project level (collection of samples)."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from sidus.io._utils import PathUtils
from sidus.shared._constants.pathconst import PathCONST


@dataclass(init=False)
class ProjectSpatialPaths(PathUtils):
    """The :term:`project` level paths.

    If a :term:`project_path` is supplied, this path should be a directory
    containing the data for all samples to be analyzed and a
    :ref:`samples_csv` file in the format described there.

    A :term:`samples_csv_path` can also be provided that accepts a fully
    qualified path to the :ref:`samples_csv` file. If a
    :term:`samples_csv_path` is provided but a ``project_path`` is not
    provided the ``project_path`` will be defined as the folder containing
    the :term:`samples_csv_path`.

    Args:
        project_path: The path to a :term:`project` for a set of samples to
            analyze.
        samples_csv_path: This is the fully qualified path to the
            :ref:`samples_csv` that can be passed as input when creating
            a :term:`project`. The default location is in the
            :term:`project_path` and named :ref:`samples_csv`. If a
            :term:`samples_csv_path` is supplied without a
            :term:`project_path`, the :term:`samples_csv_path` will be taken
            as the root when trying to load the :term:`sample`\\s.

    .. seealso::

        :ref:`data_structure_diagram_doc`:
            - Diagram of the directory structure with path delination and
              descriptions.

        :func:`.load_project`:
            - Implentation of loading the :term:`project`\\.

        :ref:`loading_data`:
            - For examples of loading the data for a :term:`project`\\.
    """

    project_path: InitVar[Path | str | None]
    samples_csv_path: InitVar[Path | str | None]
    project: Path
    samples: Path
    project_kwargs: Mapping[str, Any] = field(default_factory=MappingProxyType({}))

    def __init__(
        self,
        project_path: Path | str | None = None,
        samples_csv_path: Path | str | None = None,
        **kwargs,
    ):
        #
        # Use the samples_csv_path directory if samples_csv_path is provided
        # but not project.
        #
        if project_path is None and samples_csv_path is not None:
            samples_csv_path = self._resolve_path(
                samples_csv_path, validate=True, var_name=PathCONST.SAMPLES_CSV_PATH
            )
            project_path = samples_csv_path.parent
        #
        self.project = project_path
        self.samples = samples_csv_path
        self.project_kwargs = kwargs

    @property
    def project(self) -> Path:
        """Path to the data for all samples to analyze.

        Sample level data is expected to be in named subfolders
        of this directory.
        """
        return self.__project

    @project.setter
    def project(self, value: Path | str | None):
        self.__project = (
            value
            if value is None
            else self._resolve_path(value, validate=True, var_name=PathCONST.PROJECT_PATH)
        )

    @property
    def samples(self) -> Path:
        """Path to the :ref:`samples_csv`."""
        return self.__samples

    @samples.setter
    def samples(self, value: Path | str | None):
        #
        if value is not None:
            self.__samples = self._resolve_path(
                value, validate=True, var_name=PathCONST.SAMPLES_CSV_PATH
            )
        elif self.project is not None:
            self.__samples = self.append_project_path(PathCONST.SAMPLES_SPEC)
        else:
            self.__samples = None

    def append_project_path(self, value: Path | str) -> Path:
        """Return a new path object of the project_path appended with the value.

        Args:
            value: the value to append the path with
        """
        return self.project.joinpath(value)
