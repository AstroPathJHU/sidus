"""Tests for IO utility helpers."""

import pytest

from sidus.io._utils import PathUtils


class TestPathUtils:
    """Native path resolution and default path search."""

    @pytest.mark.parametrize(
        "input_path", ["https://example.com/data", "s3://bucket/data"], ids=["https", "s3"]
    )
    def test_raises_when_path_is_url(self, input_path):
        """A URL is refused rather than resolved as a native filesystem path."""
        with pytest.raises(NotImplementedError, match="URL paths are not implemented"):
            PathUtils()._resolve_relative_path(input_path)  # pylint: disable=protected-access

    def test_returns_default_when_default_and_searched_fallback_exist(self, tmp_path):
        """A present default is returned ahead of a present fallback that is searched."""
        default = tmp_path / "default" / "cells.parquet"
        fallback = tmp_path / "fallback" / "cells.parquet"
        for path in (default, fallback):
            path.parent.mkdir()
            path.touch()

        # pylint: disable-next=protected-access
        result = PathUtils()._search_default_paths((default,), (fallback,), input_path=True)

        assert result == default

    def test_returns_match_directory_when_use_dirname(self, tmp_path):
        """With ``use_dirname``, a single-glob default returns the directory of its match."""
        folder = tmp_path / "spatial_rna"
        folder.mkdir()
        (folder / "first.parquet").touch()

        # pylint: disable-next=protected-access
        result = PathUtils()._search_default_paths((folder / "*.parquet",), use_dirname=True)

        assert result == folder
