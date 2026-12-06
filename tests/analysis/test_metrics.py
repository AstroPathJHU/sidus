"""Tests for the var set metrics in `sidus.analysis.metrics`."""

import numpy as np
import pytest
from spatialdata import SpatialData

from sidus.analysis.metrics import GetMetrics, count_vars, score_vars
from sidus.logging.exceptions import RNAAnalysisInputError
from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata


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


class TestGetMetrics:
    """Tests for :class:`~sidus.analysis.metrics.GetMetrics`."""

    @pytest.mark.parametrize(
        ("var_sets", "fragment"),
        [("nope", "not a default var set"), ({}, "holds no var sets")],
        ids=["unknown-name", "empty-mapping"],
    )
    def test_validate_var_sets_raises_when_no_sets(self, var_sets, fragment):
        """An unknown default var set name or an empty mapping raises."""
        with pytest.raises(RNAAnalysisInputError, match=fragment):
            GetMetrics.validate_var_sets(var_sets)

    def test_validate_var_sets_returns_mapping_when_given_one(self):
        """A non-empty mapping is returned as given."""
        var_sets = {"G Set": ["G0", "G2"]}

        assert GetMetrics.validate_var_sets(var_sets) is var_sets

    @pytest.mark.parametrize(
        ("analyzer_kwargs", "score_kwargs", "sample_score", "project_score"),
        [
            ({}, {}, -1.0, -1.0),
            ({"layer_name": "alt"}, {}, 10.0, 10.0),
            ({"tables": {"a_rna": {"layer_name": "alt"}, "dummy": {}}}, {}, 10.0, -1.0),
            ({}, {"layer": "alt"}, 10.0, 10.0),
        ],
        ids=["x", "analyzer-layer-name", "table-layer-name", "scanpy-layer"],
    )
    def test_score_vars_reads_layer_when_selected_and_x_otherwise(
        self, sdata_vars, analyzer_kwargs, score_kwargs, sample_score, project_score
    ):
        """The score is the set mean less the control (`G1`, `G3`) mean in each table's layer.

        In `X` that is `4r + 1 - (4r + 2) = -1` on every row; in `alt`, `10 - 0 = 10`.
        """
        metrics = GetMetrics(sdata_vars, **analyzer_kwargs)
        metrics.score_vars({"G Set": ["G0", "G2"]}, **score_kwargs)

        assert list(sdata_vars["a_rna"].obs["g_set_score"]) == [sample_score] * 6
        assert list(sdata_vars["merged_rna"].obs["g_set_score"]) == [project_score] * 12

    @pytest.mark.parametrize(
        ("on_project", "on_samples", "counted"),
        [
            (True, True, ["a_rna", "dummy", "merged_rna"]),
            (True, False, ["merged_rna"]),
            (False, True, ["a_rna", "dummy"]),
        ],
        ids=["project-and-samples", "project-only", "samples-only"],
    )
    def test_count_vars_sums_set_when_table_selected(
        self, sdata_vars, on_project, on_samples, counted
    ):
        """Each selected table gains the per-cell sum of the set's vars; the rest do not."""
        GetMetrics(sdata_vars).count_vars(
            {"G Set": ["G0", "G2"]}, on_project=on_project, on_samples=on_samples
        )

        expected = {
            "a_rna": [2, 10, 18, 26, 34, 42],
            "dummy": [2, 10, 18, 26, 34, 42],
            "merged_rna": [2, 10, 18, 26, 34, 42, 50, 58, 66, 74, 82, 90],
        }
        assert [name for name in expected if "g_set_counts" in sdata_vars[name].obs] == counted
        for name in counted:
            assert list(sdata_vars[name].obs["g_set_counts"]) == expected[name]

    @pytest.mark.parametrize("sdata_vars", [["CD3E", "CD4", "CD8A", "LEF1"]], indirect=True)
    def test_count_vars_counts_default_sets_when_named(self, sdata_vars):
        """A default var set name counts each of its sets under the set's label."""
        GetMetrics(sdata_vars).count_vars("t_cells", on_project=False)

        obs = sdata_vars["a_rna"].obs
        assert list(obs["cd3e_counts"]) == [0, 4, 8, 12, 16, 20]
        assert list(obs["cd4_t_cells_counts"]) == [1, 5, 9, 13, 17, 21]
        assert list(obs["cd8_t_cells_counts"]) == [2, 6, 10, 14, 18, 22]
        assert list(obs["naive_t_cells_counts"]) == [3, 7, 11, 15, 19, 23]
        assert list(obs["pan_t_cells_counts"]) == [6, 22, 38, 54, 70, 86]

    def test_count_vars_drops_absent_vars_and_warns_when_some_absent(self, sdata_vars, caplog):
        """Vars absent from a table are left out of the sum and a warning names them."""
        with caplog.at_level("WARNING", logger="sidus"):
            GetMetrics(sdata_vars).count_vars({"Part": ["G0", "NOPE"]}, on_project=False)

        assert list(sdata_vars["a_rna"].obs["part_counts"]) == [0, 4, 8, 12, 16, 20]
        assert "'Part'" in caplog.text
        assert "NOPE" in caplog.text

    def test_count_vars_raises_when_no_set_var_in_table(self, sdata_vars):
        """A set with none of its vars in a table fails the count, caused by the sidus error."""
        with pytest.raises(RuntimeError, match="none of its vars") as info:
            GetMetrics(sdata_vars).count_vars({"Miss": ["NOPE1", "NOPE2"]})

        assert isinstance(info.value.__cause__, RNAAnalysisInputError)


@pytest.mark.parametrize(
    "kwargs",
    [{"layer_name": "alt"}, {"score_genes_kwargs": {"layer": "alt"}}],
    ids=["analyzer-layer-name", "scanpy-layer"],
)
def test_layer_and_selection_apply_when_passed_to_score_vars(sdata_vars, kwargs):
    """The wrapper routes analyzer, table selection, and scanpy arguments to their owners."""
    score_vars(sdata_vars, var_sets={"G Set": ["G0", "G2"]}, on_project=False, **kwargs)

    assert list(sdata_vars["a_rna"].obs["g_set_score"]) == [10.0] * 6
    assert "g_set_score" not in sdata_vars["merged_rna"].obs


@pytest.mark.parametrize(
    ("kwargs", "counted"),
    [({"sampleid": "a"}, ["a_rna"]), ({"on_samples": False}, ["merged_rna"])],
    ids=["analyzer-sampleid", "table-selection"],
)
def test_table_selection_applies_when_passed_to_count_vars(sdata_vars, kwargs, counted):
    """The wrapper routes analyzer arguments and table selection to their owners."""
    count_vars(sdata_vars, var_sets={"G Set": ["G0", "G2"]}, **kwargs)

    names = ["a_rna", "dummy", "merged_rna"]
    assert [name for name in names if "g_set_counts" in sdata_vars[name].obs] == counted
