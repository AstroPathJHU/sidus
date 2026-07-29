"""Tests for tools.elements._request_set."""

from collections import defaultdict

import pytest
from pydantic import ValidationError

from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._request_set import (
    ElementCandidate,
    ElementRequestSet,
    ResolvedValidator,
)
from sidus.tools.elements._types import ConfigurationSource, DataElementType
from sidus.tools.query._query_config import QueryConfigNormalizer


class TestElementRequestSet:
    """Tests for request-set construction."""

    def test_init_normalizes_config_mappings(self):
        """Request-set initialization normalizes base and sample configs."""
        first = ElementRequestSet(
            sample=[ElementRequest(sampleid="sampleA")],
            element=[ElementRequest(element_type="images")],
            sample_base={"sampleA": {"foo": "one"}},
            base_config={"scale": 1},
        )
        assert isinstance(first.sample_base["sampleA"], QueryConfigNormalizer)
        assert first.sample_base["sampleA"].base_config == {"foo": "one"}
        assert len(first.sample) == 1
        assert len(first.element) == 1
        assert first.base_config.base_config["scale"] == 1

        # Empty request sets should resolve in the ``None`` samples.
        assert ElementRequestSet().samples == (None,)

        # Samples include sorted sample IDs from requests.
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="b")], element=[ElementRequest(sampleid="a")]
        )
        assert request_set.samples == ("a", "b")

        # Sample-base configs must correspond to requested samples.
        with pytest.raises(ValueError, match="must also correspond to a requested sample"):
            ElementRequestSet(sample_base={"sampleA": {"foo": "one"}})

    def test_candidate_merged_config_uses_documented_precedence(self):
        """Sample-element, sample-base, element, and global configs merge in order."""
        request = ElementRequest(
            name="cells", element_id="cells", element_type="shapes", sampleid="sampleA"
        )
        sample = ElementRequest(
            name="cells",
            sampleid="sampleA",
            kwargs={"shared": "sample_element", "sample_element": True},
        )
        element = ElementRequest(
            name="cells",
            element_id="cells",
            element_type="shapes",
            kwargs={"shared": "element", "element": True},
        )
        #
        sample_base = {"shared": "sample_base", "sample_base": True}
        base_config = {"shared": "global", "global": True}
        #
        candidate = ElementCandidate(
            request=request,
            sample=sample,
            element=element,
            sample_base=QueryConfigNormalizer(**sample_base),
            base_config=QueryConfigNormalizer(**base_config),
        )

        assert candidate.merged_config == {
            "shared": "sample_element",
            "global": True,
            "element": True,
            "sample_base": True,
            "sample_element": True,
        }

    def test_tracks_query_attachment_on_the_fresh_candidate(self):
        """Candidate attachment state is local while shared sources use one token."""
        query = QueryConfigNormalizer(column="phenotype").column[0]
        request = ElementRequest(element_type="shapes", kwargs={"column": query})
        other_request = ElementRequest(element_type="points", kwargs={"column": query})
        #
        candidate = ElementCandidate(request=request, sample=request)
        other_candidate = ElementCandidate(request=other_request, sample=other_request)
        candidate.mark_query_attached(ConfigurationSource.GLOBAL_BASE, "column", query)
        idx = (ConfigurationSource.GLOBAL_BASE, "column", query.source_token)

        assert idx in candidate.attached_query_index
        assert idx not in other_candidate.attached_query_index

    def test_get_query_config_with_source_omits_shadowed_lower_precedence_sources(self):
        """Only the highest-precedence query field remains effective."""
        candidate = ElementCandidate(
            request=ElementRequest(element_type="shapes"),
            sample=ElementRequest(element_type="shapes", kwargs={"column": "sample"}),
            element=ElementRequest(element_type="shapes", kwargs={"column": "element"}),
        )

        assert [
            query.fields for query in candidate.get_query_config_with_source("column")[0]
        ] == [["sample"]]


class TestElementRequestSetCandidates:
    """Tests for `ElementRequestSet` request candidate expansion."""

    FIELDS = ("name", "element_id", "element_type", "sampleid", "kwargs")

    def _to_requests(
        self,
        requests: list[list[str | dict[str, str] | None]] | None = None,
        *,
        candidates: bool = True,
    ) -> list[tuple[str | None, ElementRequest, dict]]:
        """Return the expected candidate tuples for a request set."""
        if not candidates:
            return [
                ElementRequest(**dict(zip(self.FIELDS, r, strict=False))) for r in requests
            ]
        return [
            (r[3], ElementRequest(**dict(zip(self.FIELDS[:4], r[:4], strict=True))), r[4])
            for r in requests
        ]

    def _request_set(
        self,
        sample: list[list[str | dict[str, str] | None]] | None = None,
        element: list[list[str | dict[str, str] | None]] | None = None,
    ) -> ElementRequestSet:
        """Build a request set from compact parameter dictionaries."""
        return ElementRequestSet(
            sample=self._to_requests(sample, candidates=False),
            element=self._to_requests(element, candidates=False),
        )

    def _candidate_results(
        self,
        request_set: ElementRequestSet,
    ) -> list[tuple[str | None, ElementRequest, dict]]:
        """Return the observable request and config for every candidate."""
        return [
            (sampleid, candidate.request, candidate.merged_config)
            for sampleid, candidate in request_set.iter_candidates()
        ]

    @pytest.mark.parametrize(
        ("sample", "element", "expected", "element_type"),
        [
            pytest.param(
                [[None, None, None, "sampleA", {}]],
                [],
                [
                    [None, None, "images", "sampleA", {}],
                    [None, None, "labels", "sampleA", {}],
                    [None, None, "shapes", "sampleA", {}],
                    [None, None, "points", "sampleA", {}],
                    [None, None, "tables", "sampleA", {}],
                ],
                None,
                id="sample default expands to every element type",
            ),
            pytest.param(
                [[None, None, None, "sampleA", {}]],
                [
                    ["cells", "cells", "shapes", None, {}],
                    ["hires", "hires", "images", None, {}],
                ],
                [
                    ["cells", "cells", "shapes", "sampleA", {}],
                    ["hires", "hires", "images", "sampleA", {}],
                    [None, None, "labels", "sampleA", {}],
                    [None, None, "points", "sampleA", {}],
                    [None, None, "tables", "sampleA", {}],
                ],
                None,
                id="explicit types retain missing type defaults",
            ),
            pytest.param(
                [[None, None, None, "sampleA", {"foo": "sample"}]],
                [],
                [[None, None, "shapes", "sampleA", {"foo": "sample"}]],
                DataElementType.SHAPES,
                id="sample config applies to a generated type default",
            ),
            pytest.param(
                [[None, None, None, "sampleA", {}]],
                [
                    [None, "hires", "images", None, {}],
                    [None, "cells", "shapes", None, {}],
                ],
                [[None, "cells", "shapes", "sampleA", {}]],
                DataElementType.SHAPES,
                id="active type excludes other element requests",
            ),
            pytest.param(
                [["cells", "nuclei", "shapes", "sampleA", {"bar": "sample_element"}]],
                [["cells", "cells", "shapes", None, {"bar": "element"}]],
                [["cells", "nuclei", "shapes", "sampleA", {"bar": "sample_element"}]],
                DataElementType.SHAPES,
                id="sample element overrides matching global element",
            ),
            pytest.param(
                [["cells", "cells", "shapes", "sampleA", {}]],
                [["cells", "cells", "shapes", None, {}]],
                [["cells", "cells", "shapes", "sampleA", {}]],
                DataElementType.SHAPES,
                id="matching names deduplicate to one candidate",
            ),
            pytest.param(
                [[None, None, None, "sampleA", {}]],
                [
                    ["alias_a", "cells", "shapes", None, {"bar": "a"}],
                    ["alias_b", "cells", "shapes", None, {"bar": "b"}],
                ],
                [
                    ["alias_a", "cells", "shapes", "sampleA", {"bar": "a"}],
                    ["alias_b", "cells", "shapes", "sampleA", {"bar": "b"}],
                ],
                DataElementType.SHAPES,
                id="aliases targeting one element remain separate",
            ),
        ],
    )
    def test_requests_for_sample_merge_expected_candidates(
        self, sample, element, expected, element_type
    ):
        """Candidate merging preserves identity, cardinality, and configuration."""
        request_set = self._request_set(sample, element)
        request_set._requests_for_sample(  # pylint: disable=protected-access
            "sampleA", element_type
        )
        assert self._candidate_results(request_set) == self._to_requests(expected)

    @pytest.mark.parametrize(
        ("sample", "element", "expected", "element_type"),
        [
            pytest.param(
                [["cells", None, None, "sampleA", {}]],
                [["other", "other_shapes", "shapes", None, {}]],
                [
                    ["cells", None, None, "sampleA", {}],
                    ["other", "other_shapes", "shapes", "sampleA", {}],
                ],
                DataElementType.SHAPES,
                id="unmatched sample and element requests remain separate",
            ),
            pytest.param(
                [
                    [None, None, None, "sampleA", {}],
                    [None, None, None, "sampleB", {}],
                ],
                [[None, "cells", "shapes", None, {}]],
                [
                    [None, "cells", "shapes", "sampleA", {}],
                    [None, "cells", "shapes", "sampleB", {}],
                ],
                DataElementType.SHAPES,
                id="global element requests replicate across samples",
            ),
        ],
    )
    def test_requests_across_samples_build_expected_candidates(
        self, element_type, sample, element, expected
    ):
        """Candidate expansion follows the requested sample and type conditions."""
        request_set = self._request_set(sample, element)
        request_set.requests_across_samples(element_type)
        assert self._candidate_results(request_set) == self._to_requests(expected)

    @pytest.mark.parametrize(
        ("sample", "element", "match"),
        [
            pytest.param(
                # name, element_id, element_type, sampleid, kwargs
                [
                    [None, None, None, "sampleA", {"foo": 1}],
                    [None, None, None, "sampleA", {"bar": 2}],
                ],
                [],
                "Multiple sample",
                id="multiple requests for one sample are invalid",
            ),
            pytest.param(
                [["cells", None, None, "sampleA", {}]],
                [
                    ["cells", "a", "shapes", None, {}],
                    ["cells", "b", "shapes", None, {}],
                ],
                "Resolution order is ambiguous",
                id="multiple global matches for one sample request are invalid",
            ),
        ],
    )
    def test_candidate_construction_rejects_invalid_conditions(self, sample, element, match):
        """Invalid request combinations raise actionable errors."""
        if match == "Multiple sample":
            with pytest.raises(ValidationError, match=match):
                self._request_set(sample, element)
        else:
            request_set = self._request_set(sample, element)
            with pytest.raises(ValueError, match=match):
                request_set.requests_across_samples(DataElementType.SHAPES)


class TestResolvedValidatorQueries:
    """Tests for effective query-source validation after resolution."""

    @staticmethod
    def _mark_all_queries_except(
        request_set: ElementRequestSet,
        missing: set[tuple[ConfigurationSource, str]],
    ) -> None:
        """Mark every effective query except the selected source-level fields."""
        for _, candidate in request_set.iter_candidates():
            for (source, name, _), query in candidate.candidate_query_index.items():
                if (source, name) not in missing:
                    candidate.mark_query_attached(source, name, query)

    def test_accepts_global_query_when_it_attaches_to_one_of_multiple_candidates(self):
        """A shared effective source needs to attach to only one final element."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(element_type="shapes", element_id="cells"),
                ElementRequest(element_type="shapes", element_id="nuclei"),
            ],
            base_config={"column": "phenotype"},
        )
        request_set.requests_across_samples("shapes")
        first_candidate = next(candidate for _, candidate in request_set.iter_candidates())
        source, name, _ = next(iter(first_candidate.candidate_query_index))
        query = first_candidate.candidate_query_index[(source, name, _)]

        first_candidate.mark_query_attached(source, name, query)

        ResolvedValidator(request_set, defaultdict(set)).validate_queries()

    def test_reports_missing_effective_sources_in_candidate_index_order(self):
        """Diagnostics retain source levels and stable order for missing queries."""
        request_1 = ElementRequest(
            name="sample_shapes",
            element_type="shapes",
            sampleid="sample_a",
            column="sample_column",
        )
        request_set = ElementRequestSet(
            sample=[request_1, ElementRequest(sampleid="sample_b")],
            element=[
                ElementRequest(
                    element_type="shapes", element_id="cells", column="element_column"
                )
            ],
            sample_base={"sample_b": {"groups": "sample_base_groups"}},
            base_config={"groups": "global_groups"},
        )
        request_set.requests_across_samples("shapes")
        missing = {
            (ConfigurationSource.ELEMENT, "column"),
            (ConfigurationSource.SAMPLE_BASE, "groups"),
        }

        self._mark_all_queries_except(request_set, missing)

        assert {(source, name) for source, name, _ in request_set.candidate_query_index} == {
            (ConfigurationSource.SAMPLE_ELEMENT, "column"),
            (ConfigurationSource.GLOBAL_BASE, "groups"),
            (ConfigurationSource.ELEMENT, "column"),
            (ConfigurationSource.SAMPLE_BASE, "groups"),
        }
        with pytest.raises(ValueError, match="source input level:'2' - category:'column'"):
            ResolvedValidator(request_set, defaultdict(set)).validate_queries()

    def test_requests_across_samples_resets_query_index_for_new_type_filter(self):
        """A second candidate expansion discards queries for the prior type filter."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(
                    element_type="shapes", element_id="cells", column="shape_column"
                ),
                ElementRequest(
                    element_type="points", element_id="spots", groups="point_groups"
                ),
            ]
        )

        request_set.requests_across_samples("shapes")
        shape_index = list(request_set.candidate_query_index.values())
        request_set.requests_across_samples("points")
        point_index = list(request_set.candidate_query_index.values())

        assert [resolution[0] for resolution, _ in shape_index] == [DataElementType.SHAPES]
        assert [query.fields for _, query in shape_index] == [["shape_column"]]
        assert [resolution[0] for resolution, _ in point_index] == [DataElementType.POINTS]
        assert [query.fields for _, query in point_index] == [["point_groups"]]

    def test_tracks_reused_source_separately_for_column_and_groups(self):
        """A reused query source requires attachment for each effective field."""
        shared_query = QueryConfigNormalizer(column="phenotype").column[0]
        request_set = ElementRequestSet(
            element=[ElementRequest(element_type="shapes", element_id="cells")],
            base_config=QueryConfigNormalizer(column=[shared_query], groups=[shared_query]),
        )
        request_set.requests_across_samples("shapes")
        candidate = next(candidate for _, candidate in request_set.iter_candidates())
        column_source, _, _ = next(
            token for token in candidate.candidate_query_index if token[1] == "column"
        )
        column_query = candidate.candidate_query_index[
            next(token for token in candidate.candidate_query_index if token[1] == "column")
        ]

        candidate.mark_query_attached(column_source, "column", column_query)

        with pytest.raises(ValueError, match="category:'groups'"):
            ResolvedValidator(request_set, defaultdict(set)).validate_queries()

        groups_source, _, _ = next(
            token for token in candidate.candidate_query_index if token[1] == "groups"
        )
        groups_query = candidate.candidate_query_index[
            next(token for token in candidate.candidate_query_index if token[1] == "groups")
        ]
        candidate.mark_query_attached(groups_source, "groups", groups_query)

        assert ResolvedValidator(request_set, defaultdict(set)).validate_queries() is None

    def test_iter_effective_queries_yields_ordered_field_query_pairs(self):
        """Effective query iteration keeps candidate, field, and query order."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(
                    element_type="shapes",
                    kwargs={"column": "element_1_columns", "groups": "element_1_groups"},
                ),
                ElementRequest(element_type="shapes"),
            ],
            base_config={"column": "global_columns", "groups": "global_groups"},
        )
        request_set.requests_across_samples("shapes")
        out = list(request_set.candidate_query_index.items())
        assert [
            (resolution[2], resolution[0], _ids[1], query.fields)
            for (_ids), (resolution, query) in out
        ] == [
            (None, DataElementType.SHAPES, "column", ["element_1_columns"]),
            (None, DataElementType.SHAPES, "groups", ["element_1_groups"]),
            (None, DataElementType.SHAPES, "column", ["global_columns"]),
            (None, DataElementType.SHAPES, "groups", ["global_groups"]),
        ]
