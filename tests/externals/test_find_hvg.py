"""Tests for the scanpy and SCTransform highly variable gene pipelines."""

import numpy as np
import pytest

from sidus.externals.find_hvg import (
    FindHVGScanpy,
    FindHVGSCTransform,
    basic_scanpy,
    sctransform,
)
from sidus.logging.exceptions import HVGWorkingLayerError
from sidus.utils._utils import RUtils


class TestFindHVGScanpy:
    """`basic_scanpy` log-normalizes each table's working matrix, backed up in `counts`."""

    def test_tables_work_on_own_layer_from_counts_when_run_twice(self, fixed_totals_sdata):
        """Each table log-normalizes its own layer or `X`, restored from `counts` on rerun."""
        named, plain = fixed_totals_sdata["test_rna"], fixed_totals_sdata["dummy"]
        raw, layer = named.X.copy(), named.layers["normalized"].copy()
        tables = {"test_rna": {"layer_name": "normalized"}, "dummy": {}}
        analyzer = FindHVGScanpy(fixed_totals_sdata, tables=tables)

        analyzer.basic_scanpy(on_project=False)
        analyzer.basic_scanpy(on_project=False)

        # the layer's cells scale by 300 / 400 and 300 / 200; those of `X` the other way
        in_layer = np.log1p([[1.5, 1.5], [3.0, 1.5]])
        in_x = np.log1p([[25.5, 7.5], [13.5, 11.25]])
        np.testing.assert_allclose(named.layers["normalized"][:2, :2], in_layer, rtol=1e-6)
        np.testing.assert_array_equal(named.layers["counts"], layer)
        np.testing.assert_array_equal(named.X, raw)
        np.testing.assert_allclose(plain.X[:2, :2], in_x, rtol=1e-6)
        np.testing.assert_array_equal(plain.layers["counts"], raw)
        np.testing.assert_array_equal(plain.layers["normalized"], layer)
        assert plain.var["highly_variable"].all()

    @pytest.mark.parametrize(
        ("steps", "x", "n_flagged"),
        [
            ({"log1p": {}}, [25.5, 13.5], 30),
            ({"normalize": {"target_sum": 100}}, [2.251292, 1.704748], 30),
            ({"find_hvg": False}, [3.277145, 2.674149], 0),
        ],
        ids=["log1p-empty", "normalize-mapping", "find-hvg-false"],
    )
    def test_steps_skip_or_merge_when_given(self, fixed_totals_sdata, steps, x, n_flagged):
        """`False` and `{}` skip a step; a mapping merges its keywords over the defaults."""
        FindHVGScanpy(fixed_totals_sdata, tables="test_rna").basic_scanpy(**steps)

        adata = fixed_totals_sdata["test_rna"]
        np.testing.assert_allclose(adata.X[:2, 0], x, rtol=1e-6)
        assert sum(adata.var.get("highly_variable", [])) == n_flagged

    def test_counts_layer_name_rejected_when_given(self, fixed_totals_sdata):
        """`layer_name="counts"` is rejected: the working layer cannot be its own backup."""
        adata = fixed_totals_sdata["test_rna"]
        adata.layers["counts"] = adata.X.copy()
        analyzer = FindHVGScanpy(fixed_totals_sdata, tables="test_rna", layer_name="counts")

        with pytest.raises(HVGWorkingLayerError, match="cannot be 'counts'"):
            analyzer.basic_scanpy()

    @pytest.mark.parametrize("step", ["normalize", "log1p"], ids=["normalize", "log1p"])
    def test_raises_before_backup_when_step_names_layer(self, fixed_totals_sdata, step):
        """A step naming its own `layer` is rejected before any table changes."""
        analyzer = FindHVGScanpy(fixed_totals_sdata, tables="test_rna")

        with pytest.raises(HVGWorkingLayerError, match="cannot name a `layer`"):
            analyzer.basic_scanpy(**{step: {"layer": "normalized"}})

        assert "counts" not in fixed_totals_sdata["test_rna"].layers

    @pytest.mark.parametrize(
        ("scope", "processed"),
        [
            ({"on_project": False}, {"test_rna", "dummy"}),
            ({"on_samples": False}, {"merged_rna"}),
        ],
        ids=["samples", "project"],
    )
    def test_scope_picks_tables_when_one_side_off(self, fixed_totals_sdata, scope, processed):
        """`on_project` and `on_samples` choose between the merged and the sample tables."""
        FindHVGScanpy(fixed_totals_sdata).basic_scanpy(**scope)

        tables = fixed_totals_sdata.tables
        assert {name for name in tables if "highly_variable" in tables[name].var} == processed


class TestBasicScanpy:
    """The `basic_scanpy` wrapper routes its defaults and arguments to the analyzer."""

    def test_every_step_runs_on_every_table_when_defaults(self, fixed_totals_sdata):
        """By default every table is normalized to its median total, logged, and flagged."""
        basic_scanpy(fixed_totals_sdata)

        tables = fixed_totals_sdata.tables
        for name in tables:
            np.testing.assert_allclose(np.expm1(tables[name].X).sum(axis=1), 300, rtol=1e-5)
            assert "highly_variable" in tables[name].var

    def test_selectors_and_steps_reach_analyzer_when_given(self, fixed_totals_sdata):
        """Table selectors reach the analyzer and step arguments reach the run."""
        basic_scanpy(fixed_totals_sdata, tables="dummy", log1p=False, find_hvg=False)

        tables = fixed_totals_sdata.tables
        np.testing.assert_allclose(tables["dummy"].X.sum(axis=1), 300, rtol=1e-5)
        assert "highly_variable" not in tables["dummy"].var
        assert "counts" not in tables["test_rna"].layers


@pytest.fixture
def fake_r(mocker):
    """Replace the R session with a run whose results are read off the matrix it is sent.

    The run keeps every gene but the last and returns the genes by cells matrix doubled as the
    scaled data, unchanged as the corrected counts, and halved as the log corrected counts. It
    flags the first `variable_features_n` genes, two by default.
    """
    mocker.patch.object(RUtils, "setup_r_home")
    mocker.patch.object(RUtils, "install_seurat")

    def run_sctransform(_self, matrix, _cell_names, gene_names, _obs, **kwargs):
        kept = np.asarray(matrix, dtype=float).T[:-1]
        flagged = list(gene_names[: kwargs.get("variable_features_n", 2)])
        stats = (flagged, kept.mean(axis=1), kept.var(axis=1), kept.var(axis=1))
        return list(gene_names[:-1]), (2 * kept, kept, kept / 2), stats

    mocker.patch.object(FindHVGSCTransform, "run_sctransform", run_sctransform)


@pytest.mark.usefixtures("fake_r")
class TestFindHVGSCTransform:
    """SCTransform results replace a table or join as a new one, named as the options say."""

    def test_table_replaced_with_sct_results_when_defaults(self, fixed_totals_sdata):
        """By default the table becomes the kept genes, scaled data in `X` and `X` in `raw`."""
        source = fixed_totals_sdata["test_rna"]
        var_names = list(source.var_names)
        raw = source.X[:, :-1].copy()

        FindHVGSCTransform(fixed_totals_sdata, tables="test_rna").sctransform()

        adata = fixed_totals_sdata["test_rna"]
        assert list(adata.var_names) == var_names[:-1]
        np.testing.assert_array_equal(adata.X, 2 * raw)
        np.testing.assert_array_equal(adata.layers["raw"], raw)
        np.testing.assert_array_equal(adata.layers["counts"], raw)
        np.testing.assert_array_equal(adata.layers["data"], raw / 2)
        assert list(adata.var_names[adata.var["highly_variable"]]) == ["GENE00", "GENE01"]
        assert adata.uns["hvg"] == {"flavor": "seurat_v3"}

    @pytest.mark.parametrize(
        ("analyzer_kwargs", "sent_layer", "backup", "backup_layer"),
        [
            ({"layer_name": "normalized"}, "normalized", "raw", None),
            ({"use_x": "normalized"}, None, "normalized", "normalized"),
        ],
        ids=["layer-name", "use-x-exists"],
    )
    def test_sent_matrix_and_backup_follow_options_when_set(
        self, fixed_totals_sdata, analyzer_kwargs, sent_layer, backup, backup_layer
    ):
        """The named layer is transformed, and `X` is kept under `use_x` unless it exists."""
        source = fixed_totals_sdata["test_rna"]
        sent = source.to_df(sent_layer).to_numpy()[:, :-1]
        kept = source.to_df(backup_layer).to_numpy()[:, :-1]
        analyzer = FindHVGSCTransform(fixed_totals_sdata, tables="test_rna", **analyzer_kwargs)

        analyzer.sctransform()

        adata = fixed_totals_sdata["test_rna"]
        np.testing.assert_array_equal(adata.layers["counts"], sent)
        np.testing.assert_array_equal(adata.layers[backup], kept)

    @pytest.mark.parametrize(
        ("mimic_seurat_v3", "var_prefix", "flavor"),
        [(False, "sct_", "sctransform"), (True, "", "seurat_v3")],
        ids=["own-names", "mimic-seurat-v3"],
    )
    def test_results_named_and_added_as_new_table_when_key_added(
        self, fixed_totals_sdata, mimic_seurat_v3, var_prefix, flavor
    ):
        """`key_added` prefixes the layers and names a new table; `mimic_seurat_v3` the var."""
        raw = fixed_totals_sdata["test_rna"].X.copy()
        kwargs = {"use_x": None, "key_added": "sct", "mimic_seurat_v3": mimic_seurat_v3}

        FindHVGSCTransform(fixed_totals_sdata, tables="test_rna", **kwargs).sctransform()

        adata = fixed_totals_sdata["test_rna_sct"]
        np.testing.assert_array_equal(adata.layers["sct_scale_data"], 2 * raw[:, :-1])
        np.testing.assert_array_equal(adata.layers["sct_counts"], raw[:, :-1])
        np.testing.assert_array_equal(adata.layers["sct_data"], raw[:, :-1] / 2)
        np.testing.assert_array_equal(adata.X, raw[:, :-1])
        assert adata.var[f"{var_prefix}highly_variable"].sum() == 2
        assert {f"{var_prefix}{name}" for name in ("means", "variances")} <= set(adata.var)
        assert adata.uns["hvg"] == {"flavor": flavor}
        np.testing.assert_array_equal(fixed_totals_sdata["test_rna"].X, raw)


@pytest.mark.usefixtures("fake_r")
class TestSctransform:
    """The `sctransform` wrapper routes scope and options to the analyzer, kwargs to R."""

    def test_every_table_transformed_in_place_when_defaults(self, fixed_totals_sdata):
        """By default every table is transformed in place with `X` kept under `raw`."""
        sctransform(fixed_totals_sdata)

        tables = fixed_totals_sdata.tables
        assert set(tables) == {"test_rna", "dummy", "merged_rna"}
        assert all("raw" in tables[name].layers for name in tables)

    def test_arguments_reach_analyzer_and_run_when_given(self, fixed_totals_sdata):
        """Scope and analyzer options reach the analyzer and `sctransform_kwargs` the run."""
        sent = fixed_totals_sdata["merged_rna"].layers["normalized"][:, :-1].copy()
        kwargs = {"on_samples": False, "layer_name": "normalized", "key_added": "sct"}
        run_kwargs = {"variable_features_n": 3}

        sctransform(fixed_totals_sdata, sctransform_kwargs=run_kwargs, **kwargs)

        adata = fixed_totals_sdata["merged_rna_sct"]
        expected = {"test_rna", "dummy", "merged_rna", "merged_rna_sct"}
        assert set(fixed_totals_sdata.tables) == expected
        np.testing.assert_array_equal(adata.layers["sct_counts"], sent)
        assert adata.var["highly_variable"].sum() == 3
