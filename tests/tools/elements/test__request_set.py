"""Tests for tools.elements._request_set."""

import pytest
from pydantic import ValidationError

from sidus.logging.exceptions import SidusValueError
from sidus.tools._query._query import Query, QueryNormalizer
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._request_set import (
    ElementCandidate,
    ElementRequestSet,
    ResolvedValidator,
)
from sidus.tools.elements._types import ConfigurationSource, DataElementType


class TestElementCandidate:
    """A candidate merges its levels' configs and picks the effective query."""

    @pytest.mark.parametrize(
        ("element_type", "dropped"),
        [
            ("images", ["dtype"]),
            ("labels", ["channels", "dtype", "use_autofluorescence"]),
            ("shapes", ["channels", "dtype", "scale", "use_autofluorescence"]),
            ("points", ["channels", "dtype", "scale", "use_autofluorescence"]),
            ("tables", ["channels", "coordinate_system", "scale", "use_autofluorescence"]),
        ],
        ids=["images", "labels", "shapes", "points", "tables"],
    )
    def test_merge_keeps_owned_keys_by_precedence_when_levels_set(self, element_type, dropped):
        """Levels merge sample-element first, then sample-base, element, and global.

        A property the element type does not own drops out; any other key stays.
        """
        request = ElementRequest(
            name="cells", element_id="cells", element_type="shapes", sampleid="sampleA"
        )
        sample = ElementRequest(
            name="cells",
            sampleid="sampleA",
            kwargs={"channels": "sample_element", "use_autofluorescence": True},
        )
        element = ElementRequest(
            name="cells",
            element_id="cells",
            element_type="shapes",
            kwargs={"channels": "element", "scale": 0, "cmap": "gray"},
        )
        sample_base = {"channels": "sample_base", "dtype": "protein"}
        base_config = {"channels": "global", "coordinate_system": "global"}
        #
        candidate = ElementCandidate(
            request=request,
            sample=sample,
            element=element,
            sample_base=QueryNormalizer(**sample_base),
            base_config=QueryNormalizer(**base_config),
        )
        merged = {
            "channels": "sample_element",
            "cmap": "gray",
            "dtype": "protein",
            "coordinate_system": "global",
            "scale": 0,
            "use_autofluorescence": True,
        }

        expected = {k: v for k, v in merged.items() if k not in dropped}
        assert candidate.merged_config(element_type) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0, {"channels": 0}), ("", {}), (None, {})],
        ids=["zero-kept", "empty-string-dropped", "none-dropped"],
    )
    def test_merged_config_drops_value_when_empty_or_none_and_keeps_it_otherwise(
        self, value, expected
    ):
        """``None`` and empty sized values drop out of the merge; falsy scalars stay."""
        request = ElementRequest(name="hires", element_type="images")
        base_config = QueryNormalizer(channels=value)
        candidate = ElementCandidate(request=request, base_config=base_config)

        assert candidate.merged_config(DataElementType.IMAGES) == expected

    def test_effective_query_comes_from_highest_level_when_several_set_one(self):
        """Only the highest-precedence level's query remains effective."""
        candidate = ElementCandidate(
            request=ElementRequest(element_type="shapes"),
            sample=ElementRequest(element_type="shapes", kwargs={"column": "sample"}),
            element=ElementRequest(element_type="shapes", kwargs={"column": "element"}),
        )
        query, idx = candidate.get_query_config_with_source()

        assert query.fields == ("sample",)
        assert idx == ConfigurationSource.SAMPLE_ELEMENT

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({"column": "group"}, True),
            ({"column": "absent"}, False),
            ({"column": "group", "where": {"absent": 1}}, False),
        ],
        ids=["every-column-resolves", "column-missing", "filtered-field-missing"],
    )
    def test_table_valid_when_every_column_resolves_and_invalid_otherwise(
        self, adata, config, expected
    ):
        """A table is valid only when every walked column, filtered ones included, resolves."""
        assert ElementCandidate.is_table_valid(Query(**config), "test", adata) is expected

    def test_table_valid_when_table_is_not_anndata(self):
        """A non-AnnData element carries no columns to resolve against."""
        assert ElementCandidate.is_table_valid(Query(column="group"), "test", None) is True


class TestElementRequestSet:
    """A request set expands sample and element requests into per-sample candidates."""

    def test_set_applies_configs_and_rejects_conflicts_when_built(self):
        """A set orders its samples, feeds configs to candidates, and rejects conflicts."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="b")],
            element=[ElementRequest(sampleid="a")],
            sample_base={"b": {"channels": 1}},
            base_config={"scale": 1},
        )

        request_set.requests_across_samples("images")
        (candidate,) = request_set.candidates["b"]

        assert candidate.merged_config(DataElementType.IMAGES) == {"channels": 1, "scale": 1}
        assert request_set.samples == ("a", "b")
        assert ElementRequestSet().samples == (None,)
        with pytest.raises(ValidationError, match="correspond to a requested sample"):
            ElementRequestSet(sample_base={"sampleA": {"channels": 1}})
        duplicates = [ElementRequest(sampleid="a", channels=c) for c in (1, 2)]
        with pytest.raises(ValidationError, match="Multiple sample"):
            ElementRequestSet(sample=duplicates)

    @pytest.mark.parametrize(
        ("sample", "element", "element_type", "expected"),
        [
            pytest.param(
                [(None, None, "sampleA", None, {"cmap": "s"})],
                [("shapes", "cells", None, "cells", {}), ("images", "hires", None, "hi", {})],
                None,
                [
                    ("shapes", "cells", "sampleA", "cells", {"cmap": "s"}),
                    ("images", "hires", "sampleA", "hi", {"cmap": "s"}),
                    ("labels", None, "sampleA", None, {"cmap": "s"}),
                    ("points", None, "sampleA", None, {"cmap": "s"}),
                    ("tables", None, "sampleA", None, {"cmap": "s"}),
                ],
                id="explicit-types-keep-missing-type-defaults",
            ),
            pytest.param(
                [(None, None, "sampleA", None, {})],
                [("images", "hires", None, None, {}), ("shapes", "cells", None, None, {})],
                "shapes",
                [("shapes", "cells", "sampleA", None, {})],
                id="active-type-excludes-other-elements",
            ),
            pytest.param(
                [("shapes", "nuclei", "sampleA", "cells", {"cmap": "sample"})],
                [("shapes", "cells", None, "cells", {"cmap": "element"})],
                "shapes",
                [("shapes", "nuclei", "sampleA", "cells", {"cmap": "sample"})],
                id="sample-element-overrides-matching-element",
            ),
            pytest.param(
                [(None, None, "sampleA", None, {})],
                [
                    ("shapes", "cells", None, "a", {"cmap": "a"}),
                    ("shapes", "cells", None, "b", {"cmap": "b"}),
                ],
                "shapes",
                [
                    ("shapes", "cells", "sampleA", "a", {"cmap": "a"}),
                    ("shapes", "cells", "sampleA", "b", {"cmap": "b"}),
                ],
                id="aliases-of-one-element-stay-separate",
            ),
            pytest.param(
                [(None, None, "sampleA", "cells", {})],
                [("shapes", "other_shapes", None, "other", {})],
                "shapes",
                [
                    (None, None, "sampleA", "cells", {}),
                    ("shapes", "other_shapes", "sampleA", "other", {}),
                ],
                id="unmatched-requests-stay-separate",
            ),
            pytest.param(
                [(None, None, "a", None, {}), (None, None, "b", None, {})],
                [("shapes", "cells", None, None, {})],
                "shapes",
                [("shapes", "cells", "a", None, {}), ("shapes", "cells", "b", None, {})],
                id="element-replicates-across-samples",
            ),
        ],
    )
    def test_candidates_follow_merge_rules_when_requests_overlap(
        self, sample, element, element_type, expected
    ):
        """Expansion merges by name then id, filters by type, and fills per-type defaults."""
        fields = ("element_type", "element_id", "sampleid", "name", "kwargs")
        request_set = ElementRequestSet(
            sample=[ElementRequest(**dict(zip(fields, row, strict=True))) for row in sample],
            element=[ElementRequest(**dict(zip(fields, row, strict=True))) for row in element],
        )

        request_set.requests_across_samples(element_type)

        candidates = request_set.iter_candidates()
        shapes = DataElementType.SHAPES
        out = [(*c.request.resolution_key, c.merged_config(shapes)) for _, c in candidates]
        assert out == expected

    def test_expansion_raises_when_sample_request_matches_two_elements(self):
        """A named sample request matching two element requests is ambiguous."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(name="cells", sampleid="sampleA")],
            element=[
                ElementRequest(name="cells", element_id="a", element_type="shapes"),
                ElementRequest(name="cells", element_id="b", element_type="shapes"),
            ],
        )

        with pytest.raises(SidusValueError, match="Resolution order is ambiguous"):
            request_set.requests_across_samples("shapes")

    def test_query_index_keeps_one_entry_per_candidate_and_resets_when_type_changes(self):
        """Each candidate's effective query is indexed in order and reset per type filter."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(element_type="shapes", element_id="a", column="a", where="w"),
                ElementRequest(element_type="shapes", element_id="b"),
                ElementRequest(element_type="points", element_id="c", where="w"),
            ],
            base_config={"column": "global", "where": "w"},
        )
        element, base = ConfigurationSource.ELEMENT, ConfigurationSource.GLOBAL_BASE

        request_set.requests_across_samples("shapes")
        shape_index = list(request_set.candidate_query_index.items())
        request_set.requests_across_samples("points")
        point_index = list(request_set.candidate_query_index.items())

        assert [(k[1], lv) for (lv, _), (k, _) in shape_index] == [("a", element), ("b", base)]
        assert [(k[1], lv) for (lv, _), (k, _) in point_index] == [("c", element)]


class TestResolvedValidator:
    """After resolution, every selector and every effective query must land somewhere."""

    def test_validate_passes_when_selector_resolves_in_any_sample_and_raises_otherwise(self):
        """A selector fanned out across samples needs to resolve in only one of them."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="a"), ElementRequest(sampleid="b")],
            element=[ElementRequest(element_type="shapes", element_id="cells")],
        )
        request_set.requests_across_samples("shapes")
        candidate = next(c for s, c in request_set.iter_candidates() if s == "a")

        ResolvedValidator.validate(request_set, {"a": {candidate.request.resolution_key}})
        with pytest.raises(SidusValueError, match="No elements were resolved"):
            ResolvedValidator.validate(request_set, {"a": set(), "b": set()})

    def test_validate_raises_when_one_selector_misses_and_passes_once_all_resolve(self):
        """A partly resolved selector set raises; a shared query attached once then passes."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(element_type="shapes", element_id="cells"),
                ElementRequest(element_type="shapes", element_id="nuclei"),
            ],
            base_config={"column": "phenotype"},
        )
        request_set.requests_across_samples("shapes")
        first = next(c for _, c in request_set.iter_candidates())
        (((level, _), query),) = first.candidate_query_index.items()
        first.mark_query_attached(level, query)

        with pytest.raises(SidusValueError, match="Could not find any matching elements"):
            ResolvedValidator.validate(request_set, {None: {first.request.resolution_key}})
        resolved = {None: {c.request.resolution_key for _, c in request_set.iter_candidates()}}
        ResolvedValidator.validate(request_set, resolved)

    def test_validate_raises_until_effective_query_attaches_to_a_resolved_element(self):
        """A query raises with nothing resolved, then naming its level until attached."""
        request_set = ElementRequestSet(
            element=[ElementRequest(element_type="shapes", element_id="cells")],
            base_config={"column": "phenotype", "where": {"response": "CR"}},
        )
        request_set.requests_across_samples("shapes")
        ((_, candidate),) = request_set.iter_candidates()
        (((level, _), query),) = candidate.candidate_query_index.items()
        resolved = {None: {candidate.request.resolution_key}}

        with pytest.raises(SidusValueError, match="No elements were selected"):
            ResolvedValidator.validate(request_set, {None: set()})
        with pytest.raises(SidusValueError, match="not resolved: source input level:'3'"):
            ResolvedValidator.validate(request_set, resolved)
        candidate.mark_query_attached(level, query)
        ResolvedValidator.validate(request_set, resolved)
