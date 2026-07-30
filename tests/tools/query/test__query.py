"""Behavior tests for AnnData query selection."""

from typing import Any

import numpy as np
import pytest
from anndata import AnnData
from anndata.acc import A

from sidus.tools.query._query import TablesFilter, TablesSelector, _AnnDataSelector
from sidus.tools.query._query_config import QueryConfig


class TestAnnDataSelector:
    """Tests for resolving AnnData representations."""

    VAR_NAMES = ("field", "var_column", "layer_name", "table_key")

    @pytest.mark.parametrize(
        ("config", "expected"),
        [  # column, var_column, layer, table_key
            pytest.param(
                (None, None, "normalized", None), A.layers["normalized"], id="from layer only"
            ),
            pytest.param((None, None, None, None), A.X, id="from none only"),
            pytest.param(
                (None, None, "embedding", None), A.obsm["embedding"], id="layer to obsm"
            ),
            pytest.param((None, None, None, "layers"), A.X, id="layer from Acc"),
        ],
    )
    def test_select_for_configs(
        self,
        mock_adata: AnnData,
        config: tuple[str | None, str | None, str | None, Any],
        expected: Any,
    ):
        """Default and explicit X inputs resolve to the primary matrix accessor."""
        keywords = dict(zip(self.VAR_NAMES, config, strict=True))
        out = _AnnDataSelector.select_view(mock_adata, QueryConfig(**keywords))
        if expected is None:
            assert out is None
        else:
            np.testing.assert_array_equal(out, np.array(mock_adata[expected]))

    @pytest.mark.parametrize(
        ("config", "expected"),
        [  # column, var_column, layer, table_key
            pytest.param(("shared", None, None, "var"), A.var["shared"], id="table key"),
            pytest.param(
                ("ENSG1", "gene_id", "normalized", None), A.var["gene_id"], id="feature layer"
            ),
        ],
    )
    def test_select_for_configs_on_var_obs(
        self,
        mock_adata: AnnData,
        config: tuple[str | None, str | None, str | None, Any],
        expected: Any,
    ):
        """Default and explicit X inputs resolve to the primary matrix accessor."""
        keywords = dict(zip(self.VAR_NAMES, config, strict=True))
        out = _AnnDataSelector.select_view(mock_adata, QueryConfig(**keywords))
        if expected is None:
            assert out is None
        else:
            np.testing.assert_array_equal(out, np.array(mock_adata[expected]))


class TestTablesSelector:
    """Tests for projecting resolved AnnData representations."""

    @pytest.mark.parametrize(
        "layer_name", [None, "X", "normalized"], ids=["default", "explicit-X", "named-layer"]
    )
    def test_select_from_queries_projects_primary_matrix(
        self, mock_adata: AnnData, layer_name: str | None
    ):
        """Default and explicit X projections return the complete primary matrix."""
        out = TablesSelector(mock_adata, layer_name=layer_name).select_from_queries()
        layer_name = None if layer_name == "X" else layer_name
        np.testing.assert_array_equal(out, np.asarray(mock_adata.layers[layer_name]))

    @pytest.mark.parametrize(
        ("field", "var_column", "layer_name", "expected"),
        [
            pytest.param("var1", None, None, [0, 3, 6, 9]),
            pytest.param("ENSG1", "gene_id", None, [0, 3, 6, 9]),
            pytest.param("ENSG1", "gene_id", "normalized", [100, 103, 106, 109]),
        ],
        ids=[
            "var-name-from-x",
            "alternate-var-identifier-from-x",
            "alternate-var-identifier-from-layer",
        ],
    )
    def test_selects_feature_target_when_var_source_identifies_feature(
        self,
        mock_adata: AnnData,
        field: str,
        var_column: str | None,
        layer_name: str | None,
        expected: list[int],
    ):
        """A var source locates one expression feature at the public selector boundary."""
        column = QueryConfig(field=field, var_column=var_column, layer_name=layer_name)
        out = TablesSelector(mock_adata, column=column).select_from_queries()

        assert out.ndim == 1
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("field", "axis", "expected"),
        [
            pytest.param("group", "obs", ["A", "B", "A", "C"], id="obs-metadata"),
            pytest.param("feature_type", "var", ["rna", "protein", "rna"], id="var-metadata"),
        ],
    )
    def test_returns_metadata_when_source_matches_requested_axis(
        self, mock_adata: AnnData, field: str, axis: str, expected: list[str]
    ):
        """Axis-aligned metadata remains a labeled public selection result."""
        out = TablesSelector(
            mock_adata, column=QueryConfig(field=field), axis=axis
        ).select_from_queries()

        assert np.asarray(out).tolist() == expected


OBS_INITIAL_MASK = "OBS is always used to initialize the group mask"
REDUCTION = "TablesFilter does not reduce representations before comparison."
CROSS_AXIS = "Cross-axis metadata comparisons are not rejected yet."
TWO_DIMENSIONAL = "TablesFilter does not yet reject two-dimensional group predicates."
OR_START_FROM_POSITIVE = "OR branches currently start from an all-true mask."


class TestTablesFilter:
    """Tests for group predicates resolved through public query inputs."""

    @pytest.mark.parametrize(
        ("groups", "axis", "expected"),
        [
            pytest.param({"group": "A"}, "obs", [True, False, True, False], id="obs"),
            pytest.param(
                {"feature_type": "rna"},
                "var",
                [True, False, True],
                id="var",
                marks=pytest.mark.xfail(strict=True, reason=OBS_INITIAL_MASK),
            ),
        ],
    )
    def test_returns_axis_aligned_mask_when_metadata_predicate_is_local(
        self,
        mock_adata: AnnData,
        groups: dict[str, str],
        axis: str,
        expected: list[bool],
    ):
        """Metadata predicates produce one mask entry for each join-axis entity."""
        mask, awkward_mask = TablesFilter(
            mock_adata, groups=groups, axis=axis
        ).get_group_masks()

        assert awkward_mask is None
        assert mask.index.equals(getattr(mock_adata, f"{axis}_names"))
        np.testing.assert_array_equal(mask.to_numpy(), expected)

    def test_combines_initial_mask_when_metadata_predicate_is_local(self, mock_adata: AnnData):
        """A supplied mask is intersected with an observation-local predicate."""
        initial_mask = np.array([True, True, False, True])

        mask, _ = TablesFilter(mock_adata, groups={"group": "A"}).get_group_masks(initial_mask)

        np.testing.assert_array_equal(mask.to_numpy(), [True, False, False, False])

    @pytest.mark.xfail(strict=True, reason=OR_START_FROM_POSITIVE)
    def test_combines_query_masks_when_later_query_uses_or_join(self, mock_adata: AnnData):
        """A later OR predicate is combined with the existing local group mask."""
        groups = [
            {"group": "A"},
            {"score": {"value": 3, "operation": "ge", "join": "or"}},
        ]

        mask, _ = TablesFilter(mock_adata, groups=groups).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), [True, False, True, True])

    @pytest.mark.parametrize(
        ("layer_name", "aggregator", "operation", "value", "expected"),
        [
            pytest.param(
                "X",
                "mean",
                "gt",
                5,
                [False, False, True, True],
                marks=pytest.mark.xfail(strict=True, reason=REDUCTION),
            ),
            pytest.param(
                "detected",
                "all",
                "eq",
                True,
                [False, True, False, False],
                marks=pytest.mark.xfail(strict=True, reason=REDUCTION),
            ),
            pytest.param(
                "detected",
                "any",
                "eq",
                True,
                [True, True, False, True],
                marks=pytest.mark.xfail(strict=True, reason=REDUCTION),
            ),
        ],
        ids=["mean", "all", "any"],
    )
    def test_reduces_representation_before_applying_group_operator(
        self, mock_adata, layer_name, aggregator, operation, value, expected
    ):
        """Representation aggregation reduces raw values to the requested join axis."""
        mock_adata.layers["detected"] = np.array(
            [
                [True, True, False],
                [True, True, True],
                [False, False, False],
                [True, False, True],
            ],
        )
        groups = QueryConfig(
            layer_name=layer_name, aggregator=aggregator, operation=operation, value=value
        )

        mask, _ = TablesFilter(mock_adata, groups=groups).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), expected)

    @pytest.mark.xfail(strict=True, reason=TWO_DIMENSIONAL)
    def test_raises_when_representation_predicate_has_no_aggregator(self, mock_adata: AnnData):
        """Full representations cannot silently produce a two-dimensional group mask."""
        groups = QueryConfig(layer_name="X", operation="gt", value=5)

        with pytest.raises(ValueError, match="aggregator"):
            TablesFilter(mock_adata, groups=groups).get_group_masks()

    @pytest.mark.parametrize(
        ("groups", "axis"),
        [
            pytest.param(
                {"feature_type": "rna"},
                "obs",
                marks=pytest.mark.xfail(strict=True, reason=CROSS_AXIS),
            ),
            pytest.param(
                {"group": "A"},
                "var",
                marks=pytest.mark.xfail(strict=True, reason=CROSS_AXIS),
            ),
        ],
        ids=["var-source-on-obs-axis", "obs-source-on-var-axis"],
    )
    def test_raises_when_metadata_predicate_crosses_join_axis(
        self, mock_adata: AnnData, groups: dict[str, str], axis: str
    ):
        """Cross-axis metadata comparisons are rejected before mask broadcasting."""
        with pytest.raises(NotImplementedError, match="Cross-axis"):
            TablesFilter(mock_adata, groups=groups, axis=axis).get_group_masks()
