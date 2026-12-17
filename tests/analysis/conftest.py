"""Tests for the var set metrics in `sidus.analysis.metrics`."""

import numpy as np
import pytest
from spatialdata import SpatialData

from sidus.analysis.compartments import CompartmentCounts
from sidus.shared._constants import CompartmentCONST
from sidus.testing import (
    AnnDataConfig,
    CompartmentConfig,
    SpatialDataConfig,
    create_compartment_sdata,
    create_sdata,
)


@pytest.fixture
def sdata_vars(request: pytest.FixtureRequest) -> SpatialData:
    """Tables `a_rna`, `dummy`, and `merged_rna` (samples `a` then `b`) over four vars.

    Six cells per sample; row `r` of `X` holds `4r` to `4r + 3`, counting on across the
    merged table, and the `alt` layer holds 10, 0, 10, 0 on every row. Accepts `param` from
    `request` as the var names; `G0` to `G3` by default.
    """
    var_names = getattr(request, "param", ["G0", "G1", "G2", "G3"])
    alt = np.tile([10.0, 0.0, 10.0, 0.0], (6, 1))
    table_config = AnnDataConfig(n_vars=4, var_names=var_names, layers={"alt": alt})
    config = SpatialDataConfig(
        sampleid="a", count=6, merged_samples=("a", "b"), table_config=table_config
    )
    return create_sdata(config)


@pytest.fixture
def sdata_compartments() -> SpatialData:
    """Two samples, `s1` and `s2`, drawn by the default `CompartmentConfig`.

    Each is a 100 px square of good tissue holding a tumor square from 25 to 75 px, with
    cells on the midline at x = 10, 25, 30, 40, 50, 70, 90.
    """
    return create_compartment_sdata(CompartmentConfig())


PHENOTYPE_OBS = {
    "phenotype": ["CD8", "CD8", "Other", "CD8", "CD8", "Other", "Other"],
    "exprphenotype": [0, 256, 256, 260, 4, 0, 256],
    "MANApos_global": [False, True, False, True, False, False, False],
    "CD8": [False] * 7,
}
MARKERS = {
    "astropath_keys": {"db_expr_cols": {"CD8": 1, "CXCL13": 256, "IL7R": 4, "Other": 0}}
}


@pytest.fixture(name="phenotyped_sdata")
def fixture_phenotyped_sdata():
    """Build the compartment samples with phenotyped cells; keywords go to the config.

    Each midline cell, from x = 10 to 90, has a lineage (CD8 at 10, 25, 40, 50), marker
    bits (CXCL13 at 25, 30, 40, 90; IL7R at 40, 50), and a MANA flag (25, 40). A
    true/false column named ``CD8``, false everywhere, and a ``CD8`` marker bit set
    nowhere check that the lineage value wins the name.
    """

    def _build(**config) -> SpatialData:
        return create_compartment_sdata(
            CompartmentConfig(obs=PHENOTYPE_OBS, uns=MARKERS, **config)
        )

    return _build


@pytest.fixture
def phenotyped_counts(phenotyped_sdata):
    """Build the counts of the phenotyped samples; keywords go to the sample config.

    Counts MANA (``CD8 & MANApos_global``) at 0.5 um per pixel in good tissue, in the
    default compartments plus the fixed band ``margin`` (-5 to 0 um) and ``beyond``, a
    band outside the tissue.
    """

    def _build(**config) -> CompartmentCounts:
        return CompartmentCounts(
            phenotyped_sdata(**config),
            tables="merged_mIF",
            phenotypes={"MANA": "CD8 & MANApos_global"},
            compartments={
                **CompartmentCONST.DEFAULT_COMPARTMENTS,
                "margin": {"layer": "tumor", "min": -5, "max": 0},
                "beyond": {"layer": "tumor", "min": 500},
            },
            analysis_area={"include": ["good tissue"]},
            microns_per_pixel=0.5,
        )

    return _build
