"""Tests for the scanpy preprocessing analyzer and its wrappers."""

import numpy as np
import pytest

from sidus.externals.scanpy_preprocessing import PreProcessScanpy, preprocess, sc_qc_metrics


class TestPreProcessScanpy:
    """Tests for :class:`~.PreProcessScanpy`."""

    @pytest.mark.parametrize(
        "expression_sdata", [False, True], ids=["dense", "csr"], indirect=True
    )
    def test_qc_columns_hold_counts_when_qc_run(self, expression_sdata):
        """QC adds per-cell and per-gene count columns from `X` and no top-gene percentages."""
        PreProcessScanpy(expression_sdata).sc_qc_metrics()
        obs, var = expression_sdata["test_rna"].obs, expression_sdata["test_rna"].var

        assert obs["total_counts"].iloc[[0, 1, 2, -1]].tolist() == [128, 143, 133, 0]
        assert obs["n_genes_by_counts"].iloc[:3].tolist() == [24, 29, 27]
        assert obs["log1p_total_counts"].iloc[0] == pytest.approx(4.859812, rel=1e-6)
        assert var.loc[["MT-CO1", "ABSENT"], "total_counts"].tolist() == [131, 0]
        dropout = var.loc[["MT-CO1", "ABSENT"], "pct_dropout_by_counts"]
        np.testing.assert_allclose(dropout, [10.0, 100.0], rtol=1e-12)
        assert not [col for col in obs.columns if col.startswith("pct_counts_in_top")]

    @pytest.mark.parametrize(
        ("analyzer_kwargs", "qc_kwargs", "expected", "dummy_expected"),
        [
            ({"layer_name": "normalized"}, {}, [3435, 4335, 5235], [3435, 4335, 5235]),
            (
                {"tables": {"test_rna": {"layer_name": "normalized"}, "dummy": {}}},
                {},
                [3435, 4335, 5235],
                [128, 143, 133],
            ),
            ({"layer_name": "normalized"}, {"layer": None}, [128, 143, 133], [128, 143, 133]),
        ],
        ids=["layer-name", "table-layer-name", "explicit-x"],
    )
    def test_qc_reads_layer_when_layer_name_set(
        self, expression_sdata, analyzer_kwargs, qc_kwargs, expected, dummy_expected
    ):
        """QC sums each table's layer unless scanpy's `layer` is passed explicitly."""
        PreProcessScanpy(expression_sdata, **analyzer_kwargs).sc_qc_metrics(**qc_kwargs)

        assert expression_sdata["test_rna"].obs["total_counts"].iloc[:3].tolist() == expected
        assert (
            expression_sdata["dummy"].obs["total_counts"].iloc[:3].tolist() == dummy_expected
        )

    @pytest.mark.parametrize(
        ("qc_first", "runs"),
        [(False, 1), (False, 2), (True, 1)],
        ids=["once", "twice", "after-qc"],
    )
    def test_drops_housekeeping_when_filter_on(self, expression_sdata, qc_first, runs):
        """Housekeeping genes go, `HBP1` stays, QC follows the kept genes, attrs survive."""
        sidus_attrs = dict(expression_sdata["test_rna"].uns["sidus_attrs"])
        spatialdata_attrs = dict(expression_sdata["test_rna"].uns["spatialdata_attrs"])
        analyzer = PreProcessScanpy(expression_sdata)
        if qc_first:
            analyzer.sc_qc_metrics()
        for _ in range(runs):
            analyzer.preprocess()
        table = expression_sdata["test_rna"]

        expected = ["HBP1", "ABSENT", *(f"GENE{i:02d}" for i in range(24))]
        assert list(table.var_names) == expected
        assert table.obs["total_counts"].iloc[:3].tolist() == [118, 131, 125]
        assert table.var.loc[["HBP1", "ABSENT"], "total_counts"].tolist() == [94, 0]
        assert table.uns["sidus_attrs"] == sidus_attrs
        assert table.uns["spatialdata_attrs"] == spatialdata_attrs

    @pytest.mark.parametrize("qc_first", [False, True], ids=["no-prior-qc", "after-qc"])
    def test_preprocess_flags_housekeeping_when_filter_off(self, expression_sdata, qc_first):
        """Housekeeping genes stay, flagged in `var`, with their share of counts in `obs`."""
        analyzer = PreProcessScanpy(expression_sdata)
        if qc_first:
            analyzer.sc_qc_metrics()
        analyzer.preprocess(filter_housekeeping=False)
        table = expression_sdata["test_rna"]
        flagged = {key: list(table.var_names[table.var[key]]) for key in ("mt", "ribo", "hb")}

        assert table.n_vars == 30
        assert flagged == {"mt": ["MT-CO1"], "ribo": ["RPL3", "RPS4"], "hb": ["HBB"]}
        pct = table.obs[["pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"]].iloc[0]
        np.testing.assert_allclose(pct, [1.5625, 5.46875, 0.78125], rtol=1e-12)

    @pytest.mark.parametrize(
        ("genes_kwargs", "cells_kwargs", "n_vars", "n_obs"),
        [
            ({}, {}, 26, 60),
            ({"min_cells": 1}, {}, 25, 60),
            ({"inplace": True}, {}, 25, 60),
            ({}, {"min_genes": 1}, 26, 59),
            ({"min_counts": 50}, {}, 25, 60),
        ],
        ids=["no-mappings", "min-cells", "default-min-cells", "min-genes", "min-counts"],
    )
    def test_preprocess_filters_when_mappings_given(
        self, expression_sdata, genes_kwargs, cells_kwargs, n_vars, n_obs
    ):
        """Only given mappings filter; genes default to `min_cells=1` with no threshold set."""
        PreProcessScanpy(expression_sdata).preprocess(
            filter_genes_kwargs=genes_kwargs, filter_cells_kwargs=cells_kwargs
        )

        assert expression_sdata["test_rna"].shape == (n_obs, n_vars)

    @pytest.mark.parametrize(
        ("on_project", "on_samples", "expected"),
        [(True, True, [26, 26, 26]), (False, True, [26, 26, 30]), (True, False, [30, 30, 26])],
        ids=["project-and-samples", "samples-only", "project-only"],
    )
    def test_preprocess_selects_tables_when_scoped(
        self, expression_sdata, on_project, on_samples, expected
    ):
        """`on_project` covers `merged_rna` and `on_samples` covers `test_rna` and `dummy`."""
        analyzer = PreProcessScanpy(expression_sdata)
        analyzer.preprocess(on_project=on_project, on_samples=on_samples)

        tables = ("test_rna", "dummy", "merged_rna")
        assert [expression_sdata[name].n_vars for name in tables] == expected


class TestPreprocess:
    """Tests for :func:`~.scanpy_preprocessing.preprocess`."""

    def test_preprocess_routes_arguments_when_sample_selected(self, expression_sdata):
        """Selection and analyzer arguments go to the analyzer, the rest to preprocessing."""
        preprocess(
            expression_sdata,
            "test",
            layer_name="normalized",
            filter_housekeeping=False,
            qc_metrics_kwargs={"log1p": False},
            filter_genes_kwargs={"min_cells": 1},
            filter_cells_kwargs={"min_genes": 1},
        )
        table = expression_sdata["test_rna"]

        assert table.shape == (59, 29)
        assert table.obs["total_counts"].iloc[:3].tolist() == [3435, 4335, 5235]
        assert "pct_counts_mt" in table.obs
        assert "log1p_total_counts" not in table.obs
        assert [expression_sdata[name].n_vars for name in ("dummy", "merged_rna")] == [30, 30]


class TestScQcMetrics:
    """Tests for :func:`~.scanpy_preprocessing.sc_qc_metrics`."""

    @pytest.mark.parametrize(
        ("args", "kwargs"),
        [(("test",), {}), ((), {"tables": "test_rna"}), ((), {"sampleid": "test"})],
        ids=["positional-sampleid", "tables", "sampleid"],
    )
    def test_qc_routes_arguments_when_selected(self, expression_sdata, caplog, args, kwargs):
        """Selection and analyzer arguments reach the analyzer, the mapping reaches scanpy."""
        with caplog.at_level("WARNING", logger="sidus"):
            sc_qc_metrics(
                expression_sdata,
                *args,
                layer_name="normalized",
                qc_metrics_kwargs={"log1p": False},
                **kwargs,
            )
        obs = expression_sdata["test_rna"].obs

        assert obs["total_counts"].iloc[:3].tolist() == [3435, 4335, 5235]
        assert "log1p_total_counts" not in obs
        assert "deprecated" not in caplog.text
        untouched = ("dummy", "merged_rna")
        qc_run = ["n_genes_by_counts" in expression_sdata[n].obs for n in untouched]
        assert qc_run == [False, False]

    @pytest.mark.parametrize(
        "kwargs",
        [{"log1p": False}, {"log1p": True, "qc_metrics_kwargs": {"log1p": False}}],
        ids=["direct", "beside-mapping"],
    )
    def test_qc_warns_when_scanpy_argument_direct(self, expression_sdata, caplog, kwargs):
        """A scanpy argument outside the mapping warns once and joins it; the mapping wins."""
        with caplog.at_level("WARNING", logger="sidus"):
            sc_qc_metrics(expression_sdata, **kwargs)

        message = "'log1p' is deprecated use 'qc_metrics_kwargs' instead."
        assert caplog.text.count(message) == 1
        assert "log1p_total_counts" not in expression_sdata["test_rna"].obs
        assert "total_counts" in expression_sdata["test_rna"].var
