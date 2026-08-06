"""Behavior tests for applying query configurations to AnnData tables.

``TablesFilter`` produces axis-aligned masks; ``TablesSelector`` projects data.
Both read their axis and raggedness off the compiled artifact rather than
re-deriving it, so the alignment rules are asserted here directly.

Evaluation semantics belong to the backend and are covered exhaustively in
``backends/test__anndata.py``; what is asserted here is the front end's own
behavior -- sample resolution, and that the axis and masks reach the engine.
"""

import awkward as ak
import numpy as np
import pandas as pd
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

    def test_selects_one_feature_when_var_source_identifies_it(self, mock_adata: AnnData):
        """A var source locates one expression feature across observations.

        The one integration case for var-identified reads; the layer variants
        are covered at the backend. Passing a whole ``Query`` as the column is
        also how a built plan reaches the projection clause.
        """
        column = Query(field="ENSG1", var_column="gene_id")
        out = TablesSelector(mock_adata, column=column).select_from_queries()

        assert np.asarray(out).ndim == 1
        np.testing.assert_array_equal(np.asarray(out), [0, 3, 6, 9])

    @pytest.mark.parametrize(
        ("field", "axis", "mask", "expected"),
        [
            pytest.param("group", "obs", None, ["A", "B", "A", "C"], id="obs-metadata"),
            pytest.param(
                "feature_type", "var", None, ["rna", "protein", "rna"], id="var-metadata"
            ),
            pytest.param(
                "group",
                "obs",
                np.array([True, False, True, False]),
                ["A", "A"],
                id="a-mask-narrows-the-selection",
            ),
        ],
    )
    def test_returns_metadata_for_the_requested_axis(
        self, mock_adata: AnnData, field, axis, mask, expected
    ):
        """Metadata is read from whichever axis the selection runs along.

        A supplied mask narrows the table before projecting.
        """
        out = TablesSelector(
            mock_adata, column=Query(field=field), axis=axis, mask=mask
        ).select_from_queries()

        assert np.asarray(out).tolist() == expected

    def test_multiple_columns_sit_side_by_side(self, mock_adata: AnnData):
        """Several projections make one frame, one column per field.

        Horizontal, not stacked: four cells and two fields is ``(4, 2)``, not
        a flat run of eight. The same field twice keeps both columns rather
        than collapsing on the shared name. Per-column dtypes are asserted at
        the backend, which is what builds the frame.
        """
        out = TablesSelector(
            mock_adata, column=Query(column=["score", "score"])
        ).select_from_queries()

        assert out.shape == (4, 2)
        np.testing.assert_array_equal(np.asarray(out), [[1, 1], [2, 2], [3, 3], [4, 4]])


class TestTablesFilter:
    """Group predicates resolved through public query inputs."""

    @pytest.mark.parametrize(
        ("groups", "axis", "expected"),
        [
            pytest.param({"group": "A"}, "obs", [True, False, True, False], id="obs"),
            pytest.param({"feature_type": "rna"}, "var", [True, False, True], id="var"),
            pytest.param(
                {"group": "A", "score": {"value": 2, "operator": "gt"}},
                "obs",
                [False, False, True, False],
                id="sibling-keys-must-both-hold",
            ),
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
        """With nothing to filter on, the input mask passes through unchanged."""
        initial = np.array([True, False, True, False])
        mask, ragged = TablesFilter(mock_adata).get_group_masks(initial)

        assert ragged is None
        np.testing.assert_array_equal(mask.to_numpy(), initial)
        # Nothing in, nothing out.
        assert TablesFilter(mock_adata).get_group_masks() == (None, None)

    def test_combines_query_masks_when_later_query_uses_or_join(self, mock_adata: AnnData):
        """Alternatives combine with OR rather than starting from all-true.

        Previously an OR branch began from an all-true mask, so it could only
        widen the result to everything.
        """
        groups = [{"group": "A"}, {"score": {"value": 3, "operator": "ge"}}]

        mask, _ = TablesFilter(mock_adata, groups=groups).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), [True, False, True, True])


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


class TestMaskApplicationOrder:
    """The ragged and flat masks answer different questions, in a fixed order.

    The ragged mask drops elements *within* a row and preserves the outer
    length; the flat mask drops rows. Both are built by ``TablesFilter``
    against the unrestricted table, so neither may be applied to an array
    whose outer axis has already been re-indexed.
    """

    @pytest.fixture
    def partial(self) -> AnnData:
        """A ragged table where the reduced mask drops rows.

        The existing ragged fixtures keep every row, which is exactly why the
        ordering bug below went unnoticed.
        """
        rows = [[1.0, 9.0], [2.0], [9.0, 3.0, 9.0], [4.0], [], [9.0]]
        table = AnnData(
            X=np.zeros((len(rows), 2), np.float32),
            obs=pd.DataFrame(index=pd.Index([f"c{at}" for at in range(len(rows))])),
            var=pd.DataFrame(index=["g0", "g1"]),
        )
        table.obsm["awk"] = ak.Array([[{"a": value} for value in row] for row in rows])
        return table

    @pytest.mark.parametrize(
        ("flat_mask", "expected"),
        [
            pytest.param(
                lambda flat: flat.to_numpy(),
                [[9.0], [9.0, 9.0], [9.0]],
                id="rows-are-dropped-after-elements-are-selected",
            ),
            pytest.param(
                lambda _: None,
                [[9.0], [], [9.0, 9.0], [], [], [9.0]],
                id="a-ragged-projection-stays-ragged",
            ),
        ],
    )
    def test_ragged_selection_survives_a_row_dropping_mask(
        self, partial: AnnData, flat_mask, expected
    ):
        """Element selection happens first, then rows are dropped.

        Without the flat mask the outer length is preserved, so a ragged
        predicate returns ragged values rather than a flattened array.

        Regression: the selector narrowed the table to the flat mask before
        applying the ragged one, so the ragged mask met an outer axis three
        rows long when it was built for six -- ``IndexError: cannot fit jagged
        slice``.
        """
        groups = {"field": "awk:a", "operator": "eq", "value": 9.0}
        flat, ragged = TablesFilter(partial, groups=groups).get_group_masks()

        out = TablesSelector(
            partial, column="awk:a", mask=flat_mask(flat), awkward_mask=ragged
        ).select_from_queries()

        assert isinstance(out, ak.Array)
        assert ak.to_list(out) == expected


class TestTablesFilterRagged:
    """Ragged predicates keep their element detail alongside the flat mask."""

    @pytest.mark.parametrize(
        ("initial", "expected"),
        [
            pytest.param(None, [False, False, True, False], id="unrestricted"),
            pytest.param(
                np.array([True, True, False, True]),
                [False, False, False, False],
                id="intersected-with-a-supplied-mask",
            ),
        ],
    )
    def test_returns_both_the_reduced_and_ragged_masks(
        self, mock_adata_awkward: AnnData, initial, expected
    ):
        """The pair is the reduced obs mask and the element-level mask.

        Only the reduced half combines with an existing mask; the ragged half
        keeps the detail that reduction cannot express.
        """
        mask, ragged = TablesFilter(mock_adata_awkward, groups={"awk:a": 5}).get_group_masks(
            initial
        )

        np.testing.assert_array_equal(mask.to_numpy(), expected)
        assert ak.to_list(ragged) == [[False], [False, False], [False, True, False], []]

    def test_ragged_detail_survives_combination(self, mock_adata_awkward: AnnData):
        """Two ragged predicates combine element-wise before reduction.

        Row 2 holds ``a=5`` and ``c=9`` on different elements, so no single
        element satisfies both and the reduced mask is empty. The element-wise
        semantics themselves are asserted at the backend; this is the one case
        proving the front end returns both halves of that result.
        """
        groups = {"awk:a": 5, "awk:c": 9}
        mask, ragged = TablesFilter(mock_adata_awkward, groups=groups).get_group_masks()

        assert not mask.to_numpy().any()
        assert ak.to_list(ragged) == [[False], [False, False], [False, False, False], []]


class TestTablesFilterSample:
    """Sample constraints are added only when they apply."""

    @pytest.mark.parametrize(
        ("groups", "expected"),
        [
            pytest.param(None, [True, True, True, True], id="the-sample-is-the-whole-filter"),
            pytest.param(
                {"group": "A"},
                [True, False, True, False],
                id="anded-onto-an-existing-filter",
            ),
        ],
    )
    def test_adds_a_sample_constraint(self, mock_adata: AnnData, groups, expected):
        """A sampleid the table carries becomes a constraint on the sample key.

        Every row of this single-sample table satisfies it, so the first case
        is all-True -- what it asserts is that a mask exists at all, where an
        unconstrained query would have returned ``None``. The second keeps the
        incoming filter and ANDs the sample onto it.
        """
        mask, _ = TablesFilter(mock_adata, sampleid="test", groups=groups).get_group_masks()

        assert mask is not None
        np.testing.assert_array_equal(mask.to_numpy(), expected)

    def test_ignores_an_unknown_sample(self, mock_adata: AnnData):
        """A sampleid the table does not carry adds no constraint."""
        assert TablesFilter(mock_adata, sampleid="absent").get_group_masks() == (None, None)

    def test_ignores_a_sample_when_the_table_has_no_sample_column(self, mock_adata: AnnData):
        """A table without the sample key is filtered as if none were given."""
        sample_key = mock_adata.uns["sidus_attrs"]["sampleid_key"]
        del mock_adata.obs[sample_key]

        mask, _ = TablesFilter(
            mock_adata, sampleid="test", groups={"group": "A"}
        ).get_group_masks()

        np.testing.assert_array_equal(mask.to_numpy(), [True, False, True, False])

    def test_keeps_an_explicit_sample_predicate(self, mock_adata: AnnData):
        """An existing constraint on the sample key is not duplicated."""
        sample_key = mock_adata.uns["sidus_attrs"]["sampleid_key"]
        out = TablesFilter(mock_adata, sampleid="test", groups={sample_key: "test"})

        assert len(out.query) == 1
