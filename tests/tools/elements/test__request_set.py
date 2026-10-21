"""Tests for tools.elements._request_set."""

from collections import defaultdict

import numpy as np
import pytest
from anndata import AnnData
from pydantic import ValidationError

from sidus.tools._query._query import Query, QueryNormalizer
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._request_set import (
    ElementCandidate,
    ElementRequestSet,
    ResolvedValidator,
)
from sidus.tools.elements._types import ConfigurationSource, DataElementType


class TestElementRequestSet:
    """Tests for request-set construction."""

    def test_init_normalizes_config_mappings(self):
        """Request-set initialization normalizes base and sample configs."""
        first = ElementRequestSet(
            sample=[ElementRequest(sampleid="sampleA")],
            element=[ElementRequest(element_type="images")],
            sample_base={"sampleA": {"channels": 1}},
            base_config={"scale": 1},
        )
        assert isinstance(first.sample_base["sampleA"], QueryNormalizer)
        assert first.sample_base["sampleA"].base_config == {"channels": 1}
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
            ElementRequestSet(sample_base={"sampleA": {"channels": 1}})

        # A mismatch when sample or element carries a ``None`` sampleid alongside the miss.
        with pytest.raises(ValueError, match="must also correspond to a requested sample"):
            ElementRequestSet(
                sample=[ElementRequest()],
                element=[ElementRequest(element_type="images")],
                sample_base={"sampleA": {}},
            )

    def test_samples_property_does_not_mutate_private_sampleid_cache(self):
        """Reading `samples` repeatedly must not mutate the private sampleid cache."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="a")],
            element=[ElementRequest(element_type="images", sampleid="b")],
        )

        # pylint: disable=protected-access
        assert request_set.samples == ("a", "b")
        assert request_set.samples == ("a", "b")
        assert request_set._samples_sampleids == {"a"}

    def test_candidate_merged_config_uses_documented_precedence(self):
        """Sample-element, sample-base, element, and global configs merge in order."""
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
            kwargs={"channels": "element", "scale": 0},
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

        assert candidate.merged_config == {
            "channels": "sample_element",
            "dtype": "protein",
            "coordinate_system": "global",
            "scale": 0,
            "use_autofluorescence": True,
        }

    @pytest.mark.parametrize(
        ("key", "value", "kept"),
        [
            pytest.param("channels", 0, True, id="channels-zero-kept"),
            pytest.param("scale", 0, True, id="scale-zero-kept"),
            pytest.param(
                "use_autofluorescence", False, True, id="use-autofluorescence-false-kept"
            ),
            pytest.param("channels", "", False, id="empty-string-dropped"),
            pytest.param("channels", {}, False, id="empty-dict-dropped"),
            pytest.param("channels", [], False, id="empty-list-dropped"),
            pytest.param("channels", None, False, id="none-dropped"),
        ],
    )
    def test_candidate_merged_config_keeps_falsy_non_empty_values(self, key, value, kept):
        """Falsy-but-meaningful values (``0``, ``False``) survive the merge."""
        request = ElementRequest(name="cells", element_type="shapes")
        candidate = ElementCandidate(
            request=request,
            base_config=QueryNormalizer(**{key: value}),
        )

        if kept:
            assert candidate.merged_config == {key: value}
        else:
            assert key not in candidate.merged_config

    def test_tracks_query_attachment_on_the_fresh_candidate(self):
        """Candidate attachment state is local while shared sources use one token."""
        query = QueryNormalizer(column="phenotype").query
        request = ElementRequest(element_type="shapes", kwargs={"column": query.root.column})
        other_request = ElementRequest(
            element_type="points", kwargs={"column": query.root.column}
        )
        #
        candidate = ElementCandidate(request=request, sample=request)
        other_candidate = ElementCandidate(request=other_request, sample=other_request)
        candidate.mark_query_attached(ConfigurationSource.GLOBAL_BASE, query)
        idx = (ConfigurationSource.GLOBAL_BASE, query.source_token)

        assert idx in candidate.attached_query_index
        assert idx not in other_candidate.attached_query_index

    def test_get_query_config_with_source_omits_shadowed_lower_precedence_sources(self):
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
            pytest.param({"column": "phenotype"}, True, id="every-column-resolves"),
            pytest.param({"column": "absent"}, False, id="column-missing"),
            pytest.param(
                {"column": "phenotype", "where": {"absent": 1}},
                False,
                id="filtered-field-missing",
            ),
        ],
    )
    def test_is_table_valid_requires_every_column_to_resolve(self, config, expected):
        """A query attaches to a table only when all its columns are present.

        Filtered fields count: ``where`` reaches columns the projection does
        not name, and a filter on a field the table lacks is still unresolvable.
        """
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        candidate = ElementCandidate(request=ElementRequest(element_type="tables"))

        assert candidate.is_table_valid(Query(**config), "test", table) is expected

    def test_is_table_valid_accepts_non_anndata_elements(self):
        """Other annotated element types carry no columns to resolve against."""
        candidate = ElementCandidate(request=ElementRequest(element_type="shapes"))

        assert candidate.is_table_valid(Query(column="phenotype"), "test", None) is True

    def test_column_and_where_merge_into_one_effective_query(self):
        """The two spellings are one plan, not two separately-tracked sources."""
        candidate = ElementCandidate(
            request=ElementRequest(element_type="shapes"),
            sample=ElementRequest(
                element_type="shapes",
                kwargs={"column": "phenotype", "where": {"response": "CR"}},
            ),
        )
        query, _ = candidate.get_query_config_with_source()

        assert query.fields == ("phenotype",)
        assert query.map.where.column.field == "response"
        assert len(candidate.candidate_query_index) == 1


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
                [[None, None, None, "sampleA", {"channels": "sample"}]],
                [],
                [[None, None, "shapes", "sampleA", {"channels": "sample"}]],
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
                [["cells", "nuclei", "shapes", "sampleA", {"channels": "sample_element"}]],
                [["cells", "cells", "shapes", None, {"channels": "element"}]],
                [["cells", "nuclei", "shapes", "sampleA", {"channels": "sample_element"}]],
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
                    ["alias_a", "cells", "shapes", None, {"channels": "a"}],
                    ["alias_b", "cells", "shapes", None, {"channels": "b"}],
                ],
                [
                    ["alias_a", "cells", "shapes", "sampleA", {"channels": "a"}],
                    ["alias_b", "cells", "shapes", "sampleA", {"channels": "b"}],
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
        out = self._candidate_results(request_set)
        assert out == self._to_requests(expected)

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
                    [None, None, None, "sampleA", {"channels": 1}],
                    [None, None, None, "sampleA", {"channels": 2}],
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


class TestResolvedValidatorElements:
    """Tests for requested-selector validation after resolution."""

    @staticmethod
    def _request_set_across_samples() -> ElementRequestSet:
        """Fan one explicit selector out across two samples."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="a"), ElementRequest(sampleid="b")],
            element=[ElementRequest(element_type="shapes", element_id="cells")],
        )
        request_set.requests_across_samples(DataElementType.SHAPES)
        return request_set

    def test_validate_accepts_selector_resolved_in_one_of_multiple_samples(self):
        """A fanned-out selector needs to resolve in only one sample."""
        request_set = self._request_set_across_samples()
        candidate = next(c for s, c in request_set.iter_candidates() if s == "a")
        resolved = {"a": {candidate.request.resolution_key}, "b": set()}

        ResolvedValidator.validate(request_set, resolved)

    def test_validate_raises_when_selector_resolves_in_no_sample(self):
        """A selector that resolves nowhere raises with the missing selector."""
        request_set = self._request_set_across_samples()
        with pytest.raises(
            ValueError, match="No elements were resolved for the requested element"
        ):
            ResolvedValidator.validate(request_set, {"a": set(), "b": set()})


class TestResolvedValidatorQueries:
    """Tests for effective query-source validation after resolution."""

    @staticmethod
    def _mark_all_queries_except(
        request_set: ElementRequestSet,
        missing: set[ConfigurationSource],
    ) -> None:
        """Mark every effective query except the ones from the given levels."""
        for _, candidate in request_set.iter_candidates():
            for (source, _), query in candidate.candidate_query_index.items():
                if source not in missing:
                    candidate.mark_query_attached(source, query)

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
        token = next(iter(first_candidate.candidate_query_index))

        first_candidate.mark_query_attached(
            token[0], first_candidate.candidate_query_index[token]
        )
        resolved = {None: {first_candidate.request.resolution_key}}
        with pytest.raises(
            ValueError, match="Could not find any matching elements for requested element"
        ):
            ResolvedValidator.validate(request_set, resolved)

        resolved = {None: {c.request.resolution_key for _, c in request_set.iter_candidates()}}
        ResolvedValidator.validate(request_set, resolved)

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
            sample_base={"sample_b": {"where": "sample_base_where"}},
            base_config={"where": "global_where"},
        )
        request_set.requests_across_samples("shapes")
        missing = {ConfigurationSource.ELEMENT, ConfigurationSource.SAMPLE_BASE}

        self._mark_all_queries_except(request_set, missing)
        assert {source for source, _ in request_set.candidate_query_index} == {
            ConfigurationSource.SAMPLE_ELEMENT,
            ConfigurationSource.ELEMENT,
            ConfigurationSource.SAMPLE_BASE,
        }
        with pytest.raises(ValueError, match="source input level:'2'"):
            # pylint: disable=protected-access
            ResolvedValidator(request_set, defaultdict(set))._validate_queries()

    def test_requests_across_samples_resets_query_index_for_new_type_filter(self):
        """A second candidate expansion discards queries for the prior type filter."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(
                    element_type="shapes", element_id="cells", column="shape_column"
                ),
                ElementRequest(element_type="points", element_id="spots", where="point_where"),
            ]
        )

        request_set.requests_across_samples("shapes")
        shape_index = list(request_set.candidate_query_index.values())
        request_set.requests_across_samples("points")
        point_index = list(request_set.candidate_query_index.values())

        assert [resolution[0] for resolution, _ in shape_index] == [DataElementType.SHAPES]
        assert [query.fields for _, query in shape_index] == [("shape_column",)]
        assert [resolution[0] for resolution, _ in point_index] == [DataElementType.POINTS]
        # ``where`` fills the filter, so the field is reached through ``where``.
        assert [query.map.where.column.field for _, query in point_index] == ["point_where"]

    def test_effective_query_must_attach_before_validation_passes(self):
        """One query per level, and it has to land on some element.

        ``column`` and ``where`` are one plan now, so there is a single token
        to attach rather than one per category.
        """
        request_set = ElementRequestSet(
            element=[ElementRequest(element_type="shapes", element_id="cells")],
            base_config=QueryNormalizer(column="phenotype", where={"response": "CR"}),
        )
        request_set.requests_across_samples("shapes")
        candidate = next(candidate for _, candidate in request_set.iter_candidates())
        (token,) = candidate.candidate_query_index

        with pytest.raises(ValueError, match="No elements were selected"):
            ResolvedValidator.validate(request_set, defaultdict(set))

        candidate.mark_query_attached(token[0], candidate.candidate_query_index[token])
        resolved = {None: candidate.request.resolution_key}
        # pylint: disable=protected-access
        assert ResolvedValidator(request_set, resolved)._validate_queries() is None

    def test_iter_effective_queries_yields_one_entry_per_level(self):
        """Effective query iteration keeps candidate and level order."""
        request_set = ElementRequestSet(
            element=[
                ElementRequest(
                    element_type="shapes",
                    kwargs={"column": "element_1_columns", "where": "element_1_where"},
                ),
                ElementRequest(element_type="shapes"),
            ],
            base_config={"column": "global_columns", "where": "global_where"},
        )
        request_set.requests_across_samples("shapes")
        out = list(request_set.candidate_query_index.items())
        assert [
            (resolution[2], resolution[0], query.fields, query.map.where.column.field)
            for _token, (resolution, query) in out
        ] == [
            (None, DataElementType.SHAPES, ("element_1_columns",), "element_1_where"),
            (None, DataElementType.SHAPES, ("global_columns",), "global_where"),
        ]
