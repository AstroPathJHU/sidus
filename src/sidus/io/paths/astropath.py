"""Reference paths for the spatial rna data."""

from dataclasses import dataclass, InitVar
from pathlib import Path
import re

from sidus.io.paths.sample import SampleSpatialPaths
from sidus.logging.exceptions import InvalidAstroPathSampleIDError
from sidus.shared._constants import AstroPathCONST
from sidus.shared._docs import _docstring


@_docstring.interpd
@dataclass(init=False)
class AstroPathMxFSpatialPaths(SampleSpatialPaths):
    """
    Base class for spatial mIF paths of a single sample for AstroPath datasets.

    Input paths are held in class properties for easier downstream referencing
    with default locations defined relative to the input argument
    :term:`sample_path` and :term:`sampleid`.

    Args:
        %(SampleSpatialPaths:args)s
        image: The full path to the sample whole slide image zarr
            directory, see :term:`image` for additional details.
            Set to `False` to skip loading the image.
        annotations: The full path to the sample annotations or
            list of annotations files, see :term:`annotations` for
            additional details. Set to `False` to skip loading the
            annotations.
        cells_boundaries: The full path to the sample cell geoms folder,
            see :term:`cells_boundaries` for additional details. Set to
            `False` to skip loading the cell geometries and cell tables /
            expressions.
        cells_table: The full path to the sample cell inform data
            output folder, see :term:`cells_table` for additional
            details. Set to `False` to skip loading the cell geometries and
            cell tables / expressions.
        slideid: An optional specifer that will be used in place of the
            :term:`sampleid` for loading the data. This is useful if the
            name you want to use for analysis is different than the name
            used to identify data in the directory.
        batchid: A batchid for a set of samples.
        merge_config: The path to a merge config file.
        **kwargs: Keyword arguments for :class:`.SampleSpatialPaths`.

    %(path_io_note)s
    """

    image: str | Path | bool
    dbload: str | Path | bool
    cells_table: str | Path | bool | None
    cells_boundaries: str | Path | bool | None
    nucleus_boundaries: str | Path | bool | None
    slideid: InitVar[str | None]
    batchid: str | None
    merge_config: str | Path | None
    ihc_image: str | Path | bool
    he_image: str | Path | bool

    def __init__(
        self,
        *args,
        image: str | Path | bool = True,
        dbload: str | Path | bool = True,
        cells_table: str | Path | bool | None = None,
        cells_boundaries: str | Path | bool | None = None,
        nucleus_boundaries: str | Path | bool | None = None,
        slideid: str | None = None,
        batchid: str | None = None,
        merge_config: str | Path | None = None,
        ihc_image: str | Path | bool = None,
        he_image: str | Path | bool = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if slideid:
            self.sample = self.sample.with_name(str(slideid))
        #
        if not self.sampleid.isdigit():
            raise InvalidAstroPathSampleIDError(self.sampleid)
        #
        self.image = self._validate_element_args(image, *AstroPathCONST.IMAGE)
        self.ihc_image = self._validate_element_args(
            ihc_image, AstroPathCONST.IHC_IMAGE
        )
        self.he_image = self._validate_element_args(
            he_image, AstroPathCONST.HE_IMAGE
        )
        self.dbload = self._validate_element_args(dbload, AstroPathCONST.DBLOAD)
        self.cells_table = self._validate_element_args(
            cells_table, *AstroPathCONST.CELLS_TABLE
        )
        self.cells_boundaries = self._validate_element_args(
            cells_boundaries, *AstroPathCONST.CELLS_BOUNDARIES
        )
        self.nucleus_boundaries = self._validate_element_args(
            nucleus_boundaries, *AstroPathCONST.NUCLEUS_BOUNDARIES
        )
        self.batchid = batchid
        mc_default = (
            f"{AstroPathCONST.MERGE_CONFIG}_{self.batchid}.csv"
            if self.batchid
            else f"{AstroPathCONST.MERGE_CONFIG}*.csv"
        )
        self.merge_config = self._validate_element_args(
            merge_config, mc_default
        )

    @property
    def batchid(self) -> str:
        """
        The batchid for a set of samples
        """
        return self.__batchid

    @batchid.setter
    def batchid(self, value: str):
        if value is None:
            value = self._lookup_batchid()
        self.__batchid = str(value).zfill(2) if value is not None else value

    def _lookup_batchid(self) -> str:
        """
        Find the batch ID for the sample.
        """
        im3_path = self.sample / AstroPathCONST.IM3_FOLDER
        if not im3_path.exists():
            return None
        #
        scan_dirs = [
            (int(m.group(1)), p)
            for p in im3_path.iterdir()
            if p.is_dir() and (m := re.fullmatch(r"Scan(\d+)", p.name))
        ]

        # Sort by N descending
        scan_dirs.sort(reverse=False, key=lambda x: x[0])
        # Get the highest N
        if len(scan_dirs) == 0:
            return None
        # Check each for batch.txt
        for _, scan_path in scan_dirs:
            for candidate in AstroPathCONST.BATCHID_TXT_CANDIDATES:
                batch_file = scan_path / candidate
                if batch_file.exists():
                    # Normalize the batch id read from file: strip whitespace,
                    # prefer digit groups if present, and skip empty files.
                    content = batch_file.read_text().strip()
                    if content == "":
                        continue
                    m = re.search(r"\d+", content)
                    return m.group(0) if m else content
        return None

    @property
    def annotations(self) -> Path | None:
        """
        Annotations file path (e.g. \\*_regions.csv in dbload folder).

        Searches the dbload folder for the matching file.
        """
        if self.dbload is None:
            return None
        return self._search_on_path(self.dbload / AstroPathCONST.ANNOTATIONS)

    @property
    def annotations_metadata(self) -> Path | None:
        """
        Annotations metadata file path (e.g. \\*_annotations.csv in dbload).

        Searches the dbload folder for the matching file.
        """
        if self.dbload is None:
            return None
        return self._search_on_path(
            self.dbload / AstroPathCONST.ANNOTATIONS_METADATA
        )

    @property
    def fields(self) -> Path | None:
        """
        Fields file path (e.g. \\*_fields.csv in dbload folder).

        Searches the dbload folder for the matching file.
        """
        if self.dbload is None:
            return None
        return self._search_on_path(self.dbload / AstroPathCONST.FIELDS)
