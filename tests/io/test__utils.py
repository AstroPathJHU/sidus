"""Tests for IO utility helpers."""

import pytest

from sidus.io._utils import PathUtils


class TestPathUtils:
    """Tests for native path resolution helpers."""

    @pytest.mark.parametrize("input_path", ["https://example.com/data", "s3://bucket/data"])
    def test_resolve_relative_path_rejects_uri_input(self, input_path):
        """Reject URIs that cannot be resolved by native filesystem access."""
        with pytest.raises(NotImplementedError, match="URL paths are not implemented"):
            PathUtils()._resolve_relative_path(input_path)  # pylint: disable=protected-access

    def test_search_default_paths_returns_preferred_match_before_fallback(self, tmp_path):
        """Return a preferred candidate without considering an available fallback."""
        preferred_path = tmp_path / "preferred" / "cells.parquet"
        fallback_path = tmp_path / "fallback" / "cells.parquet"
        preferred_path.parent.mkdir()
        fallback_path.parent.mkdir()
        preferred_path.touch()
        fallback_path.touch()

        result = PathUtils()._search_default_paths(  # pylint: disable=protected-access
            defaults=(preferred_path,), fallbacks=(fallback_path,)
        )

        assert result == preferred_path

    def test_search_default_paths_deduplicates_parent_directories(self, tmp_path):
        """Treat several matching files in one directory as one directory result."""
        reference_path = tmp_path / "spatial_rna"
        reference_path.mkdir()
        (reference_path / "first.parquet").touch()
        (reference_path / "second.parquet").touch()

        result = PathUtils()._search_default_paths(  # pylint: disable=protected-access
            defaults=(reference_path / "*.parquet",), fallbacks=(), use_dirname=True
        )

        assert result == reference_path
