"""Behavior tests for applying query configurations to AnnData tables.

``TablesFilter`` produces axis-aligned masks; ``TablesSelector`` projects data.
Both read their axis and raggedness off the compiled artifact rather than
re-deriving it, so the alignment rules are asserted here directly.
"""

import awkward as ak
import numpy as np
import pytest
from anndata import AnnData

from sidus.tools.query._query import TablesFilter, TablesSelector
from sidus.tools.query._query_config import Query


class TestTablesSelector:
    """Projecting resolved AnnData representations."""

    @pytest.mark.parametrize(
        "layer_name",
        [None, "X", "normalized"],
        ids=["default", "explicit-X", "named-layer"],
    )
    def test_projects_a_whole_matrix(self, mock_adata: AnnData, layer_name: str | None):
        """Naming only a layer projects that matrix whole.

        The three cases take two paths: ``None`` and ``"X"`` fall back to
        ``table.X`` with nothing projected, while a named layer compiles a
        column and reads the layer through it.
        """
        out = TablesSelector(mock_adata, layer_name=layer_name).select_from_queries()
        expected = mock_adata.X if layer_name in (None, "X") else mock_adata.layers[layer_name]
        np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))

    @pytest.mark.parametrize(
        ("field", "var_column", "layer_name", "expected"),
        [
            pytest.param("var1", None, None, [0, 3, 6, 9], id="var-name-from-x"),
            pytest.param(
                "ENSG1", "gene_id", None, [0, 3, 6, 9], id="alternate-var-identifier"
            ),
            pytest.param(
                "ENSG1", "gene_id", "normalized", [100, 103, 106, 109], id="from-layer"
            ),
        ],
    )
    def test_selects_one_feature_when_var_source_identifies_it(
        self, mock_adata: AnnData, field, var_column, layer_name, expected
    ):
        """A var source locates one expression feature across observations."""
        column = Query(field=field, var_column=var_column, layer_name=layer_name)
        out = TablesSelector(mock_adata, column=column).select_from_queries()

        assert np.asarray(out).ndim == 1
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("field", "axis", "expected"),
        [
            pytest.param("group", "obs", ["A", "B", "A", "C"], id="obs-metadata"),
            pytest.param("feature_type", "var", ["rna", "protein", "rna"], id="var-metadata"),
        ],
    )
    def test_returns_metadata_for_the_requested_axis(
        self, mock_adata: AnnData, field, axis, expected
    ):
        """Metadata is read from whichever axis the selection runs along."""
        out = TablesSelector(
            mock_adata, column=Query(field=field), axis=axis
        ).select_from_queries()

        assert np.asarray(out).tolist() == expected

    def test_mask_restricts_the_selection(self, mock_adata: AnnData):
        """A supplied mask narrows the table before projecting."""
        mask = np.array([True, False, True, False])
        out = TablesSelector(
            mock_adata, column=Query(field="group"), mask=mask
        ).select_from_queries()

        assert np.asarray(out).tolist() == ["A", "A"]

    def test_multiple_columns_concatenate(self, mock_adata: AnnData):
        """Several projections stack into one array along axis 0.

        They are concatenated, not placed side by side, so the result is one
        flat run of ``score`` twice rather than a two-column table.
        """
        out = TablesSelector(
            mock_adata, column=Query(column=["score", "score"])
        ).select_from_queries()

        np.testing.assert_array_equal(np.asarray(out), [1, 2, 3, 4, 1, 2, 3, 4])


class TestTablesFilter:
    """Group predicates resolved through public query inputs."""

    @pytest.mark.parametrize(
        ("groups", "axis", "expected"),
        [
            pytest.param({"group": "A"}, "obs", [True, False, True, False], id="obs"),
            pytest.param({"feature_type": "rna"}, "var", [True, False, True], id="var"),
        ],
    )
    def test_returns_axis_aligned_mask(self, mock_adata: AnnData, groups, axis, expected):
        """A mask has one entry per entity on the join axis, labeled by it.

        The var case previously failed: the mask was always initialized on obs,
        so a var predicate could not produce a var-length result.
        """
        mask, ragged = TablesFilter(mock_adata, groups=groups, axis=axis).get_group_masks()

        assert ragged is None
        assert mask.index.equals(getattr(mock_adata, f"{axis}_names"))
        np.testing.assert_array_equal(mask.to_numpy(), expected)

    def test_combines_a_supplied_mask(self, mock_adata: AnnData):
        """An existing mask is intersected with the predicate."""
        initial = np.array([True, True, False, True])
        mask, _ = TablesFilter(mock_adata, groups={"group": "A"}).get_group_masks(initial)

        np.testing.assert_array_equal(mask.to_numpy(), [True, False, False, False])

    def test_empty_query_returns_the_supplied_mask(self, mock_adata: AnnData):
        """With nothing to filter on, the input mask passes through."""
        initial = np.array([True, False, True, False])
        mask, ragged = TablesFilter(mock_adata).get_group_masks(initial)

        assert ragged is None
        np.testing.assert_array_equal(mask.to_numpy(), initial)

    def test_empty_query_without_a_mask_is_none(self, mock_adata: AnnData):
        """Nothing in, nothing out."""
        assert TablesFilter(mock_adata).get_group_masks() == (None, None)

    def test_combines_query_masks_when_later_query_uses_or_join(self, mock_adata: AnnData):
        """Alternatives combine with OR rather than starting from all-true.

        Previously an OR branch began from an all-true mask, so it could only
        widen the result to everything.
        """
        groups = [{"group": "A"}, {"score": {"value": 3, "operator": "ge"}}]

        mask, _ = TablesFilter(mock_adata, groups=groups).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), [True, False, True, True])

    def test_and_of_two_predicates(self, mock_adata: AnnData):
        """Sibling keys must both hold."""
        mask, _ = TablesFilter(
            mock_adata, groups={"group": "A", "score": {"value": 2, "operator": "gt"}}
        ).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), [False, False, True, False])

    @pytest.mark.parametrize(
        ("groups", "axis"),
        [
            pytest.param({"feature_type": "rna"}, "obs", id="var-source-on-obs-axis"),
            pytest.param({"group": "A"}, "var", id="obs-source-on-var-axis"),
        ],
    )
    def test_raises_when_predicate_crosses_the_join_axis(
        self, mock_adata: AnnData, groups, axis
    ):
        """A predicate on the other axis is rejected before broadcasting."""
        with pytest.raises(NotImplementedError, match="Cross-axis"):
            TablesFilter(mock_adata, groups=groups, axis=axis).get_group_masks()


class TestTablesFilterReduction:
    """Representations spanning both axes must be reduced to the join axis."""

    @pytest.fixture
    def table_with_detected(self, mock_adata: AnnData) -> AnnData:
        """The fixture table with a boolean ``detected`` layer added.

        Mutates ``mock_adata`` in place and hands back the same object, which
        is safe only because that fixture is function-scoped.
        """
        mock_adata.layers["detected"] = np.array(
            [
                [True, True, False],
                [True, True, True],
                [False, False, False],
                [True, False, True],
            ]
        )
        return mock_adata

    @pytest.mark.parametrize(
        ("layer_name", "aggregator", "operator", "value", "expected"),
        [
            pytest.param("X", "mean", "gt", 5, [False, False, True, True], id="mean"),
            pytest.param("detected", "all", "eq", True, [False, True, False, False], id="all"),
            pytest.param("detected", "any", "eq", True, [True, True, False, True], id="any"),
        ],
    )
    def test_reduces_representation_before_comparing(
        self,
        table_with_detected: AnnData,
        layer_name,
        aggregator,
        operator,
        value,
        expected,
    ):
        """An aggregator collapses the non-join axis before the comparison.

        Previously the comparison ran against the full two-dimensional layer,
        so the mask never matched the join axis.
        """
        groups = {
            "field": None,
            "layer_name": layer_name,
            "agg": aggregator,
            "operator": operator,
            "value": value,
        }
        mask, _ = TablesFilter(table_with_detected, groups=groups).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), expected)

    def test_raises_when_representation_predicate_has_no_aggregator(self, mock_adata: AnnData):
        """A full representation cannot silently produce a 2-D mask."""
        groups = {"field": None, "layer_name": "X", "operator": "gt", "value": 5}

        with pytest.raises(ValueError, match="aggregator"):
            TablesFilter(mock_adata, groups=groups).get_group_masks()


class TestTablesFilterRagged:
    """Ragged predicates keep their element detail alongside the flat mask."""

    def test_returns_both_the_reduced_and_ragged_masks(self, mock_adata_awkward: AnnData):
        """The pair is the reduced obs mask and the element-level mask."""
        mask, ragged = TablesFilter(mock_adata_awkward, groups={"awk:a": 5}).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), [False, False, True, False])
        assert ak.to_list(ragged) == [[False], [False, False], [False, True, False], []]

    def test_ragged_detail_survives_combination(self, mock_adata_awkward: AnnData):
        """Two ragged predicates combine element-wise before reduction.

        Row 2 holds ``a=5`` and ``c=9`` on different elements, so no single
        element satisfies both and the reduced mask is empty.
        """
        groups = {"awk:a": 5, "awk:c": 9}
        mask, ragged = TablesFilter(mock_adata_awkward, groups=groups).get_group_masks()

        assert not mask.to_numpy().any()
        assert ak.to_list(ragged) == [[False], [False, False], [False, False, False], []]

    def test_ragged_mask_intersects_a_supplied_mask(self, mock_adata_awkward: AnnData):
        """The reduced mask still combines with an existing one."""
        initial = np.array([True, True, False, True])
        mask, ragged = TablesFilter(mock_adata_awkward, groups={"awk:a": 5}).get_group_masks(
            initial
        )

        assert ragged is not None
        np.testing.assert_array_equal(mask.to_numpy(), [False, False, False, False])


class TestTablesFilterSample:
    """Sample constraints are added only when they apply."""

    def test_adds_a_sample_constraint(self, mock_adata: AnnData):
        """A sampleid the table carries becomes a constraint on the sample key.

        Every row of this single-sample table satisfies it, so the mask is
        all-True -- what is asserted is that a mask exists at all, where an
        unconstrained query would have returned ``None``.
        """
        mask, _ = TablesFilter(mock_adata, sampleid="test").get_group_masks()

        assert mask is not None
        assert mask.to_numpy().all()

    def test_ignores_an_unknown_sample(self, mock_adata: AnnData):
        """A sampleid the table does not carry adds no constraint."""
        assert TablesFilter(mock_adata, sampleid="absent").get_group_masks() == (None, None)

    def test_keeps_an_explicit_sample_predicate(self, mock_adata: AnnData):
        """An existing constraint on the sample key is not duplicated."""
        sample_key = mock_adata.uns["sidus_attrs"]["sampleid_key"]
        out = TablesFilter(mock_adata, sampleid="test", groups={sample_key: "test"})

        assert len(out.query) == 1
