"""Tests for the scanpy preprocessing analyzer and its wrappers."""

import numpy as np
import pytest

from sidus.externals.scanpy_preprocessing import PreProcessScanpy, preprocess, sc_qc_metrics


class TestPreProcessScanpy:
    """QC reads each table's layer, and preprocessing keeps QC current with the genes kept."""

    @pytest.mark.parametrize(
        ("qc", "expected"),
        [({}, [3435, 4335, 5235]), ({"layer": None}, [128, 143, 133])],
        ids=["table-layer-name", "explicit-x"],
    )
    def test_qc_reads_table_layer_when_layer_not_passed(self, expression_sdata, qc, expected):
        """QC sums each table's own layer, or `X`, unless scanpy's `layer` is passed."""
        tables = {"test_rna": {"layer_name": "normalized"}, "dummy": {}}

        PreProcessScanpy(expression_sdata, tables=tables).sc_qc_metrics(**qc)

        obs, dummy = expression_sdata["test_rna"].obs, expression_sdata["dummy"].obs
        assert obs["total_counts"].iloc[:3].tolist() == expected
        assert dummy["total_counts"].iloc[:3].tolist() == [128, 143, 133]
        assert "log1p_total_counts" in obs
        assert not [col for col in obs.columns if col.startswith("pct_counts_in_top")]

    def test_drops_housekeeping_and_reruns_qc_when_filter_on(self, expression_sdata):
        """Housekeeping genes go, `HBP1` stays, earlier QC is redone, and the attrs survive."""
        sidus_attrs = dict(expression_sdata["test_rna"].uns["sidus_attrs"])
        spatialdata_attrs = dict(expression_sdata["test_rna"].uns["spatialdata_attrs"])
        analyzer = PreProcessScanpy(expression_sdata)
        analyzer.sc_qc_metrics()

        analyzer.preprocess()

        table = expression_sdata["test_rna"]
        expected = ["HBP1", "ABSENT", *(f"GENE{i:02d}" for i in range(24))]
        assert list(table.var_names) == expected
        assert table.obs["total_counts"].iloc[:3].tolist() == [118, 131, 125]
        assert table.var.loc[["HBP1", "ABSENT"], "total_counts"].tolist() == [94, 0]
        assert table.uns["sidus_attrs"] == sidus_attrs
        assert table.uns["spatialdata_attrs"] == spatialdata_attrs

    def test_flags_housekeeping_and_reruns_qc_when_filter_off(self, expression_sdata):
        """Housekeeping genes stay, flagged in `var`; earlier QC gains their count shares."""
        analyzer = PreProcessScanpy(expression_sdata)
        analyzer.sc_qc_metrics()

        analyzer.preprocess(filter_housekeeping=False)

        table = expression_sdata["test_rna"]
        flagged = {key: list(table.var_names[table.var[key]]) for key in ("mt", "ribo", "hb")}
        assert table.n_vars == 30
        assert flagged == {"mt": ["MT-CO1"], "ribo": ["RPL3", "RPS4"], "hb": ["HBB"]}
        pct = table.obs[["pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"]].iloc[0]
        np.testing.assert_allclose(pct, [1.5625, 5.46875, 0.78125], rtol=1e-12)

    @pytest.mark.parametrize(
        ("genes", "cells", "shape"),
        [
            ({}, {}, (60, 26)),
            ({"inplace": True}, {}, (60, 25)),
            ({}, {"min_genes": 1}, (59, 26)),
            ({"min_counts": 50}, {}, (60, 25)),
        ],
        ids=["no-mappings", "default-min-cells", "min-genes", "min-counts"],
    )
    def test_filters_only_when_mappings_given(self, expression_sdata, genes, cells, shape):
        """Only given mappings filter; genes default to `min_cells=1` with no threshold set."""
        PreProcessScanpy(expression_sdata).preprocess(
            filter_genes_kwargs=genes, filter_cells_kwargs=cells
        )

        assert expression_sdata["test_rna"].shape == shape

    @pytest.mark.parametrize(
        ("project", "samples", "expected"),
        [(False, True, [26, 26, 30]), (True, False, [30, 30, 26])],
        ids=["samples-only", "project-only"],
    )
    def test_selects_tables_when_scoped(self, expression_sdata, project, samples, expected):
        """`on_project` covers `merged_rna` and `on_samples` covers `test_rna` and `dummy`."""
        PreProcessScanpy(expression_sdata).preprocess(on_project=project, on_samples=samples)

        tables = ("test_rna", "dummy", "merged_rna")
        assert [expression_sdata[name].n_vars for name in tables] == expected


class TestPreprocess:
    """The `preprocess` wrapper routes selection to the analyzer, the rest to preprocessing."""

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
    """The `sc_qc_metrics` wrapper routes its arguments and folds in direct scanpy keywords."""

    def test_qc_routes_arguments_when_sample_selected(self, expression_sdata, caplog):
        """Selection and analyzer arguments reach the analyzer, the mapping reaches scanpy."""
        qc_kwargs = {"log1p": False}
        with caplog.at_level("WARNING", logger="sidus"):
            sc_qc_metrics(
                expression_sdata, "test", layer_name="normalized", qc_metrics_kwargs=qc_kwargs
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
