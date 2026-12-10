"""Fixtures for the plotting tests."""

import pytest
from spatialdata import SpatialData

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata
from sidus.tools.elements._elements import SpatialContext
from sidus.utils._spatial import BBox


@pytest.fixture
def sdata_metrics(request: pytest.FixtureRequest) -> SpatialData:
    """An 8-spot ``test_rna`` table of QC metrics beside the builder's ``dummy`` table.

    - ``X`` is ``arange(24).reshape(8, 3)`` over var names ``CD3E``, ``CD8A``, ``MS4A1``;
      layer ``normalized`` is ``arange(100, 124)`` and ``obsm["embedding"]`` is
      ``arange(16).reshape(8, 2)``.
    - Numeric ``obs`` columns ``n_genes_by_counts`` and ``total_counts`` hold more than five
      unique values, ``array_row`` holds four; ``phenotype`` is categorical.
    - ``var`` column ``gene_ids`` is unique, ``mean_counts`` is numeric, and
      ``feature_type`` repeats one value.

    Indirect parametrization with ``True`` stores ``X`` as a CSR matrix.
    """
    table_config = AnnDataConfig(
        as_csr_matrix=getattr(request, "param", False),
        var_names=["CD3E", "CD8A", "MS4A1"],
        obs_cols={
            "n_genes_by_counts": [3, 1, 4, 1, 5, 9, 2, 6],
            "total_counts": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "array_row": [0, 0, 1, 1, 2, 2, 3, 3],
            "phenotype": ["T", "B", "T", "Tumor", "B", "T", "Tumor", "T"],
        },
        var_cols={
            "gene_ids": ["ENSG1", "ENSG2", "ENSG3"],
            "mean_counts": [0.5, 1.0, 2.0],
            "feature_type": ["rna", "rna", "rna"],
        },
    )
    return create_sdata(SpatialDataConfig(count=8, table_config=table_config))


@pytest.fixture
def plot_context() -> PlotContext:
    """Build a minimal plot context with bbox and matplotlib axes."""
    context = SpatialContext(
        coordinate_system="global", bbox=BBox.from_input((0.0, 2.0, 0.0, 2.0))
    )
    out = PlotContext(context=context)
    out.create_axes()
    return out
