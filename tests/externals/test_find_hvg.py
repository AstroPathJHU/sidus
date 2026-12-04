"""Tests for the scanpy and SCTransform highly variable gene pipelines."""

import numpy as np
import pytest
from scipy.sparse import csr_array

from sidus.externals.find_hvg import (
    FindHVGScanpy,
    FindHVGSCTransform,
    basic_scanpy,
    sctransform,
)
from sidus.logging.exceptions import HVGWorkingLayerError
from sidus.utils._utils import RUtils


class TestFindHVGScanpy:
    """Tests for :meth:`~.FindHVGScanpy.basic_scanpy`."""

    @pytest.mark.parametrize(
        "expression_sdata", [False, True], indirect=True, ids=["dense", "csr"]
    )
    def test_defaults_log_normalize_and_flag_hvg_when_steps_omitted(
        self, filtered_expression_sdata
    ):
        """`X` becomes log1p of counts scaled to the median total, again on a second run."""
        adata = filtered_expression_sdata["test_rna"]
        raw = csr_array(adata.X).toarray()
        totals = raw.sum(axis=1, keepdims=True)
        analyzer = FindHVGScanpy(filtered_expression_sdata, tables="test_rna")

        analyzer.basic_scanpy()
        analyzer.basic_scanpy()

        expected = np.log1p(raw / totals * np.median(totals))
        np.testing.assert_allclose(csr_array(adata.X).toarray(), expected, rtol=1e-6)
        np.testing.assert_array_equal(csr_array(adata.layers["counts"]).toarray(), raw)
        assert adata.var["highly_variable"].all()

    @pytest.mark.parametrize(
        ("steps", "expected"),
        [
            ({"normalize": False}, lambda raw, _: np.log1p(raw)),
            ({"log1p": {}}, lambda raw, totals: raw / totals * np.median(totals)),
            (
                {"normalize": {"target_sum": 100}},
                lambda raw, totals: np.log1p(raw / totals * 100),
            ),
        ],
        ids=["normalize-false", "log1p-empty", "normalize-mapping"],
    )
    def test_x_follows_steps_when_false_empty_or_mapping(
        self, filtered_expression_sdata, steps, expected
    ):
        """`False` and `{}` skip a step and a mapping overrides its defaults."""
        adata = filtered_expression_sdata["test_rna"]
        raw = adata.X.copy()
        totals = raw.sum(axis=1, keepdims=True)

        FindHVGScanpy(filtered_expression_sdata, tables="test_rna").basic_scanpy(**steps)

        np.testing.assert_allclose(adata.X, expected(raw, totals), rtol=1e-6)

    @pytest.mark.parametrize(
        ("find_hvg", "n_flagged"),
        [({"n_top_genes": 10}, 10), (False, 0)],
        ids=["top-10", "skip"],
    )
    def test_hvg_flags_follow_find_hvg_when_mapping_or_false(
        self, filtered_expression_sdata, find_hvg, n_flagged
    ):
        """`n_top_genes` sets how many genes are flagged; `False` adds no flags."""
        analyzer = FindHVGScanpy(filtered_expression_sdata, tables="test_rna")

        analyzer.basic_scanpy(find_hvg=find_hvg)

        assert (
            sum(filtered_expression_sdata["test_rna"].var.get("highly_variable", []))
            == n_flagged
        )

    def test_named_layer_is_log_normalized_when_layer_name_set(
        self, filtered_expression_sdata
    ):
        """The named layer is log normalized from `counts`, again on a second run."""
        adata = filtered_expression_sdata["test_rna"]
        raw = adata.X.copy()
        layer = adata.layers["normalized"].copy()
        totals = layer.sum(axis=1, keepdims=True)
        analyzer = FindHVGScanpy(
            filtered_expression_sdata, tables="test_rna", layer_name="normalized"
        )

        analyzer.basic_scanpy()
        analyzer.basic_scanpy()

        expected = np.log1p(layer / totals * np.median(totals))
        np.testing.assert_allclose(adata.layers["normalized"], expected, rtol=1e-6)
        np.testing.assert_array_equal(adata.layers["counts"], layer)
        np.testing.assert_array_equal(adata.X, raw)

    def test_x_untouched_when_layer_name_set_and_counts_exist(self, filtered_expression_sdata):
        """With `layer_name`, an existing `counts` restores the named layer and leaves `X`."""
        adata = filtered_expression_sdata["test_rna"]
        raw = adata.X.copy()
        adata.layers["counts"] = adata.layers["normalized"].copy()
        analyzer = FindHVGScanpy(
            filtered_expression_sdata, tables="test_rna", layer_name="normalized"
        )

        analyzer.basic_scanpy()

        np.testing.assert_array_equal(adata.X, raw)

    def test_counts_layer_name_rejected_when_given(self, filtered_expression_sdata):
        """`layer_name="counts"` is rejected since the working layer cannot be its own backup."""
        analyzer = FindHVGScanpy(
            filtered_expression_sdata, tables="test_rna", layer_name="counts"
        )

        with pytest.raises(HVGWorkingLayerError, match="cannot be 'counts'"):
            analyzer.basic_scanpy()

    @pytest.mark.parametrize(
        ("scope", "processed"),
        [
            ({"on_project": False}, {"test_rna", "dummy"}),
            ({"on_samples": False}, {"merged_rna"}),
        ],
        ids=["samples", "project"],
    )
    def test_tables_processed_follow_scope_when_one_side_off(
        self, filtered_expression_sdata, scope, processed
    ):
        """`on_project` and `on_samples` choose between the merged and the sample tables."""
        FindHVGScanpy(filtered_expression_sdata).basic_scanpy(**scope)

        tables = filtered_expression_sdata.tables
        assert {name for name in tables if "highly_variable" in tables[name].var} == processed


class TestBasicScanpy:
    """Tests for :func:`~.find_hvg.basic_scanpy`."""

    def test_every_step_runs_on_every_table_when_defaults(self, filtered_expression_sdata):
        """By default every table is log normalized and flagged."""
        raw = filtered_expression_sdata["dummy"].X.copy()
        totals = raw.sum(axis=1, keepdims=True)

        basic_scanpy(filtered_expression_sdata)

        tables = filtered_expression_sdata.tables
        expected = np.log1p(raw / totals * np.median(totals))
        np.testing.assert_allclose(tables["dummy"].X, expected, rtol=1e-6)
        assert all(tables[name].var["highly_variable"].all() for name in tables)

    def test_selectors_and_steps_reach_analyzer_when_given(self, filtered_expression_sdata):
        """Table selectors reach the analyzer and step arguments reach the run."""
        raw = filtered_expression_sdata["dummy"].X.copy()
        totals = raw.sum(axis=1, keepdims=True)

        basic_scanpy(filtered_expression_sdata, tables="dummy", log1p=False, find_hvg=False)

        tables = filtered_expression_sdata.tables
        np.testing.assert_allclose(
            tables["dummy"].X, raw / totals * np.median(totals), rtol=1e-6
        )
        assert "counts" not in tables["test_rna"].layers


@pytest.fixture
def fake_r(mocker):
    """Replace the R session with a run that drops the last gene and flags the first two.

    The run returns scaled data of 7, corrected counts of 3, and log corrected counts of 1.5,
    and gene statistics of 0.1, 0.2, and 0.3 plus the kept gene's position.
    """
    mocker.patch.object(RUtils, "setup_r_home")
    mocker.patch.object(RUtils, "install_seurat")

    def run_sctransform(_self, _matrix, cell_names, gene_names, _obs, **_kwargs):
        kept = list(gene_names[:-1])
        shape = (len(kept), len(cell_names))
        position = np.arange(len(kept), dtype=float)
        stats = (kept[:2], position + 0.1, position + 0.2, position + 0.3)
        return kept, (np.full(shape, 7.0), np.full(shape, 3.0), np.full(shape, 1.5)), stats

    return mocker.patch.object(
        FindHVGSCTransform, "run_sctransform", autospec=True, side_effect=run_sctransform
    )


class TestFindHVGSCTransform:
    """Tests for :meth:`~.FindHVGSCTransform.sctransform` with the R session replaced."""

    @pytest.mark.usefixtures("fake_r")
    def test_table_replaced_with_sct_results_when_defaults(self, expression_sdata):
        """By default the table is replaced by the kept genes with scaled data in `X`."""
        var_names = list(expression_sdata["test_rna"].var_names)

        FindHVGSCTransform(expression_sdata, tables="test_rna").sctransform()

        adata = expression_sdata["test_rna"]
        assert list(adata.var_names) == var_names[:-1]
        np.testing.assert_array_equal(adata.X, np.full((60, 29), 7.0))
        np.testing.assert_array_equal(adata.layers["counts"], np.full((60, 29), 3.0))
        np.testing.assert_array_equal(adata.layers["data"], np.full((60, 29), 1.5))
        assert list(adata.var_names[adata.var["highly_variable"]]) == ["MT-CO1", "RPL3"]
        np.testing.assert_allclose(adata.var["variances_norm"], np.arange(29) + 0.3)
        assert adata.uns["hvg"] == {"flavor": "seurat_v3"}

    @pytest.mark.parametrize(
        ("analyzer_kwargs", "sent_layer", "backup", "backup_layer"),
        [
            ({}, None, "raw", None),
            ({"layer_name": "normalized"}, "normalized", "raw", None),
            ({"use_x": "normalized"}, None, "normalized", "normalized"),
        ],
        ids=["defaults", "layer-name", "use-x-exists"],
    )
    def test_sent_matrix_and_backup_follow_layer_name_and_use_x(
        self, expression_sdata, fake_r, analyzer_kwargs, sent_layer, backup, backup_layer
    ):
        """The named layer or `X` is sent, and `X` is kept under `use_x` unless it exists."""
        source = expression_sdata["test_rna"]
        sent = source.to_df(sent_layer).to_numpy()
        kept = source.to_df(backup_layer).to_numpy()[:, :-1]
        analyzer = FindHVGSCTransform(expression_sdata, tables="test_rna", **analyzer_kwargs)

        analyzer.sctransform()

        np.testing.assert_array_equal(fake_r.call_args.args[1], sent)
        np.testing.assert_array_equal(expression_sdata["test_rna"].layers[backup], kept)

    @pytest.mark.parametrize(
        ("mimic_seurat_v3", "var_prefix", "flavor"),
        [(False, "sct_", "sctransform"), (True, "", "seurat_v3")],
        ids=["own-names", "mimic-seurat-v3"],
    )
    @pytest.mark.usefixtures("fake_r")
    def test_results_named_and_added_as_new_table_when_key_added(
        self, expression_sdata, mimic_seurat_v3, var_prefix, flavor
    ):
        """`key_added` prefixes the layers and names a new table; `mimic_seurat_v3` the var."""
        raw = expression_sdata["test_rna"].X.copy()
        kwargs = {"use_x": False, "key_added": "sct", "mimic_seurat_v3": mimic_seurat_v3}

        FindHVGSCTransform(expression_sdata, tables="test_rna", **kwargs).sctransform()

        adata = expression_sdata["test_rna_sct"]
        np.testing.assert_array_equal(adata.layers["sct_scale_data"], np.full((60, 29), 7.0))
        np.testing.assert_array_equal(adata.layers["sct_counts"], np.full((60, 29), 3.0))
        np.testing.assert_array_equal(adata.layers["sct_data"], np.full((60, 29), 1.5))
        np.testing.assert_array_equal(adata.X, raw[:, :-1])
        assert adata.var[f"{var_prefix}highly_variable"].sum() == 2
        assert {f"{var_prefix}{name}" for name in ("means", "variances")} <= set(adata.var)
        assert adata.uns["hvg"] == {"flavor": flavor}
        np.testing.assert_array_equal(expression_sdata["test_rna"].X, raw)


class TestSctransform:
    """Tests for :func:`~.find_hvg.sctransform` with the R session replaced."""

    @pytest.mark.usefixtures("fake_r")
    def test_every_table_replaced_when_defaults(self, expression_sdata):
        """By default every table is replaced with scaled data in `X` and a `raw` backup."""
        sctransform(expression_sdata)

        tables = expression_sdata.tables
        assert set(tables) == {"test_rna", "dummy", "merged_rna"}
        assert all((tables[name].X == 7.0).all() for name in tables)
        assert all("raw" in tables[name].layers for name in tables)

    @pytest.mark.parametrize(
        ("selection", "source", "added"),
        [
            ({"tables": "test_rna"}, "test_rna", "test_rna_sct"),
            ({"on_samples": False}, "merged_rna", "merged_rna_sct"),
        ],
        ids=["tables", "on-samples"],
    )
    def test_arguments_reach_analyzer_and_run_when_given(
        self, expression_sdata, fake_r, selection, source, added
    ):
        """Selectors and analyzer options reach the analyzer and `sctransform_kwargs` the run."""
        sent = expression_sdata[source].layers["normalized"].copy()
        kwargs = {"layer_name": "normalized", "key_added": "sct", **selection}

        sctransform(expression_sdata, sctransform_kwargs={"n_cells": 5}, **kwargs)

        assert set(expression_sdata.tables) == {"test_rna", "dummy", "merged_rna", added}
        np.testing.assert_array_equal(fake_r.call_args.args[1], sent)
        assert fake_r.call_args.kwargs == {"n_cells": 5}
