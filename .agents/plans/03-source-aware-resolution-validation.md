# Source-Aware Element Resolution Validation Implementation Plan

> **For agentic workers:** Start from a clean working tree. Required skills: `superpowers:test-driven-development`, `superpowers:systematic-debugging`, `sidus-python-conventions`, and `sidus-pytest-conventions`.

**Goal:** After one complete workflow pass, validate that every selector resolves and every effective input `column`/`groups` config attaches to at least one eligible resolved element.

**Architecture:** Reuse `ElementCandidate`, `QueryConfigSet`, `ElementRequestSet`, and the existing parser/resolver route. Treat the existing `QueryConfigSet` instance as the source identity. The parser records an attachment on existing candidate state only when that exact query is stored on a final resolved element. The resolver preserves its existing selector bookkeeping, then performs one ordered validation pass over effective query objects. Do not add an intermediate provenance model or structured parser-result layer.

**Tech Stack:** Python, Pydantic request objects, SpatialData, pytest, Ruff, uv.

## Required Semantics

- Each effective input config must attach to at least one eligible element in its scope; one config may attach to multiple elements.
- Not every selected element needs a config. Element selection and annotation assignment remain decoupled.
- Each resolved element still stores at most one `column` and one `groups` config.
- Preserve first-match assignment; only the config actually stored on the element counts as attached.
- Preserve precedence: `sample-element` > `sample-level` > `element-level` > `global`.
- Completely shadowed lower-precedence configs are not effective and must not be reported missing.
- Equal-valued but separately supplied `QueryConfigSet` objects are distinct inputs and must be validated independently. Compare source identity, not Pydantic equality.
- Preserve the pre-Task-3 selector-success definition: a selector is resolved only when its normal parser route returns at least one resolved element. A successful key lookup alone is insufficient if later filtering removes every element.
- Aggregate unresolved selectors and unattached effective configs after the workflow pass, in deterministic input order.
- Repeated calls to `resolve_elements(...)` must not retain attachment state from earlier calls.

## Design Guardrails

Before implementation, write the intended data flow in three to five steps and confirm that it requires only normal candidate resolution plus one final validation pass.

Do not:

- add provenance wrappers such as `_EffectiveQueryConfig`, structured outcomes such as `_CandidateParseResult`, or equivalent aliases/dataclasses;
- add source-index strings or rescan `self.sample`/`self.element` lists to rediscover where a candidate came from;
- duplicate `_parse_candidate_request()` or create a second selector/element parsing route;
- add a resolver-level `seen_selectors` set or replace the existing `_resolved_keys`/`iter_resolution_keys()` selector validation;
- cache a second materialized hierarchy of effective configs when it can be derived from `candidate_configs` and existing precedence behavior;
- compare query configs by equality when recording attachments;
- catch broad `ValueError` exceptions to turn programming or validation errors into lookup failures;
- change public resolver inputs or successful return values;
- modify `_query_config.py` merely to support validation bookkeeping—the existing `QueryConfigSet` object should be sufficient unless a failing test proves otherwise.

---

### Task 1: Add minimal attachment bookkeeping to existing candidates

**Files:**

- Modify: `src/sidus/tools/elements/_request_set.py`
- Test: `tests/tools/elements/test__request_set.py`

**Intended interface:**

- Keep effective config selection based on the existing ordered `candidate_configs`/`get_query_config()` behavior.
- Add only small private candidate state or methods needed to record the identities of `QueryConfigSet` objects that actually attach.
- If the resolver needs config context for an error, derive `(scope, field, query)` on demand from the candidate's existing ordered configs. Do not persist a parallel provenance record.
- Prefer storing object references when practical; if integer identities are stored, keep the referenced query objects alive through the request set and never use value equality as a fallback.

- [ ] Add failing tests for the winning effective `column` and `groups` sources at all four precedence levels.
- [ ] Prove completely shadowed sources are excluded from effective validation.
- [ ] Prove candidate expansion reuses the same source `QueryConfigSet` object where one input config legitimately spans multiple candidates.
- [ ] Prove two equal-valued, separately supplied configs retain different source identities.
- [ ] Implement the smallest candidate-owned attachment ledger and explicit reset/new-candidate behavior needed for repeated resolution.
- [ ] Keep `merged_config` and the existing candidate-generation route intact.
- [ ] Run `tests/tools/elements/test__request_set.py`.

### Task 2: Record actual attachments in the single parser route

**Files:**

- Modify: `src/sidus/tools/elements/_request_parsers.py`
- Test: `tests/tools/elements/test__request_parsers.py`

**Intended interface:**

- Keep `_parse_candidate_request()` as the one selection-and-parsing route; `_parse_request_from_candidate()` should call it rather than reproduce its work.
- Keep parser return values as resolved elements. Do not introduce a result dataclass carrying selector and provenance state.
- Mark a query attached at the point where the final table or annotation element stores that exact `QueryConfigSet`.

- [ ] Add a failing test where a selector matches but an inapplicable query attaches nowhere.
- [ ] Add a test where one source query attaches to multiple eligible elements and is recorded once by identity.
- [ ] Add a test where selected elements without applicable configs remain valid.
- [ ] Add a first-match regression test with equal-valued but distinct query inputs; only the exact winning query may be marked attached.
- [ ] For tables, mark attachment only after the chosen table query passes validation and is stored on the final `TablesElement`.
- [ ] For spatial annotations, mark attachment only after `_AnnotationParser` stores the chosen query on the returned element.
- [ ] Avoid repeatedly filtering provenance/config lists inside per-element loops; select the field's effective query through the existing precedence route.
- [ ] Run `tests/tools/elements/test__request_parsers.py`.

### Task 3: Add aggregate validation without replacing selector bookkeeping

**Files:**

- Modify: `src/sidus/logging/exceptions/_element_lookup.py`
- Modify: `src/sidus/logging/exceptions/__init__.py`
- Modify: `src/sidus/tools/elements/_resolver.py`
- Test: `tests/tools/elements/test__resolver.py`

**Intended interface:**

- Preserve `_resolved_keys` and `ElementRequestSet.iter_resolution_keys()` as the selector-validation mechanism.
- Preserve `_resolve_candidate()` returning resolved elements and mark a selector resolved only when that list is nonempty.
- After all candidates are processed, iterate effective configs once in deterministic request order, deduplicate shared source objects by identity, union attached identities from candidates, and report any missing source objects.
- Use the existing exception hierarchy and project conventions for a dedicated aggregate resolution error; it must remain `ValueError`-compatible if current callers/tests expect `ValueError`.

- [ ] First add a failing resolver test where an element resolves but its effective config attaches nowhere.
- [ ] Add a failing test aggregating missing `column` and `groups` configs.
- [ ] Add a failing test aggregating an unresolved selector and an unattached config in one exception.
- [ ] Ensure non-explicit selectors—type, sample, and default/all requests—participate in aggregation through the same lookup path.
- [ ] Catch only the precise expected no-match/domain exception if aggregation requires suppressing an early lookup failure; do not catch unrelated `ValueError`s.
- [ ] Produce deterministic, actionable diagnostics containing the field, available scope context, and selector/request context. Do not invent numeric source indexes solely for the message.
- [ ] Keep `resolve_elements(...)` success behavior and return type unchanged.
- [ ] Run `tests/tools/elements/test__resolver.py`.

### Task 4: Lock boundary semantics at the lowest useful test layer

**Files:**

- Modify: `tests/tools/elements/test__resolver.py`
- Modify when ownership is lower-level: `tests/tools/elements/test__request_set.py`
- Modify when ownership is lower-level: `tests/tools/elements/test__request_parsers.py`

- [ ] A sample-scoped config applied across selected points and shapes succeeds when only a shape is eligible.
- [ ] One effective config may attach to multiple eligible elements and is reported at most once.
- [ ] Selected elements without configs do not fail.
- [ ] A completely shadowed lower-precedence config is ignored.
- [ ] Equal-valued but separately supplied effective configs are each validated; one attachment must not satisfy both.
- [ ] First-match behavior marks only the input config actually stored.
- [ ] A selector whose looked-up elements are all removed by normal dtype/query parsing retains the existing unresolved behavior.
- [ ] Repeated resolution is idempotent and does not reuse a mutable attachment ledger.
- [ ] Keep combinatorial precedence and parser cases in parameterized lower-level tests; reserve resolver tests for aggregation and end-to-end boundaries.

### Task 5: Review the implementation for accidental complexity

- [ ] Confirm the data flow is: generate candidates, resolve each candidate through the existing parser route, record exact attachments, validate selectors and unique effective sources once.
- [ ] Confirm no new nested scan over all request layers was added at candidate construction, parsing, or resolver reduction.
- [ ] Confirm there is one parser route and no parallel representation of candidates, queries, or parser results.
- [ ] Run `rg "_EffectiveQueryConfig|_CandidateParseResult|seen_selectors|source_index" src/sidus/tools/elements tests/tools/elements` and investigate any match; the stopped implementation's symbols must not return.
- [ ] Inspect the final diff and challenge every new private type or collection: retain it only if an existing class cannot own the behavior more simply.
- [ ] Confirm `_query_config.py` has no bookkeeping-only or formatting-only changes.

### Task 6: Verify integration impact

- [ ] Run `UV_CACHE_DIR=/private/tmp/sidus-uv-cache uv run pytest tests/tools/elements/test__request_set.py tests/tools/elements/test__request_parsers.py tests/tools/elements/test__resolver.py -q`.
- [ ] Run `UV_CACHE_DIR=/private/tmp/sidus-uv-cache uv run pytest tests/tools/elements -q`.
- [ ] Run resolver consumers: `UV_CACHE_DIR=/private/tmp/sidus-uv-cache uv run pytest tests/tools/handlers tests/plotting -q`.
- [ ] Run the full suite: `UV_CACHE_DIR=/private/tmp/sidus-uv-cache uv run pytest -q`.
- [ ] Run `UV_CACHE_DIR=/private/tmp/sidus-uv-cache uv run ruff check src/sidus/tools/elements src/sidus/logging/exceptions tests/tools/elements`.
- [ ] Run `UV_CACHE_DIR=/private/tmp/sidus-uv-cache uv run ruff format --check src/sidus/tools/elements src/sidus/logging/exceptions tests/tools/elements`.
- [ ] Confirm naming conventions, public wrappers, exported exception, tests, and related docstrings agree.
