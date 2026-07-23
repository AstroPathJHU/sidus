# Source-Aware Element Resolution Validation Implementation Plan

> **For agentic workers:** Start from a clean working tree. Required skills: `superpowers:test-driven-development`, `superpowers:systematic-debugging`, `sidus-python-conventions`, and `sidus-pytest-conventions`.

**Goal:** After shapes/points annotation parsing completes, validate that every effective input `column`/`groups` config attached to at least one eligible final resolved element in its intended scope.

**Architecture:** Reuse `QueryConfigSet`, `ElementCandidate`, `ElementRequestSet`, and the existing parser/resolver route. The existing parser now keeps selector-matched output tables and limits query-specific supporting-table filtering to `_AnnotationParser`; treat that behavior as an invariant, not as work in this plan. `QueryConfigSet` receives a small private, copy-stable source token because Pydantic revalidation copies nested instances. Candidates record a token only when a query is stored on a final output table, shape, or point. The resolver then performs one ordered validation pass over `iter_candidates()` after all annotation parsing has completed.

**Tech Stack:** Python, Pydantic v2, SpatialData, pytest, Ruff, uv.

## Required Semantics

- Selection is already complete before this validation: `sampleid`, element type, element ID/name, and existing selection filters choose output elements.
- A source passes when it attaches to at least one eligible final `TablesElement`, `ShapesElement`, or `PointsElement` across the candidates where it remains effective. Internal supporting-table lookup alone does not count.
- Sample-element configs must attach in their one candidate scope. Sample, element, and global configs may attach to any unshadowed candidate within their respective fan-out scope.
- Preserve field-wise precedence: sample-element > sample-level > element-level > global. Completely shadowed lower-precedence configs are not effective and are not reported.
- Preserve first-match assignment within an effective list. Only the exact `QueryConfigSet` stored on a final element counts as attached.
- Equal-valued, separately supplied query sets are distinct sources; one attachment cannot satisfy the other. One supplied set copied across Pydantic models or candidate expansion remains one source.
- Validate only after shapes/points have used direct fields, indexes, supporting-table relationships, and other existing metadata routes. A shapes/points-only call may succeed without returning any `TablesElement`.
- Preserve the current split: ordinary table output remains selector-driven, while `_AnnotationParser` filters internal supporting tables with `QueryConfigSet.is_table_valid()` before relationship ranking. A source is attached only when its query is stored on a final output element, never merely because an internal table was inspected.
- Preserve existing immediate errors for explicit selector lookup failure. Keep `_validate_requested_elements()` for keys that look up successfully but produce no final element after normal parsing.
- Do not add a provenance class, parser-result wrapper, second parser route, or parallel request hierarchy.

---

### Task 1: Give existing query and candidate classes stable source bookkeeping

**Files:**

- Modify: `src/sidus/tools/elements/_query_config.py`
- Modify: `src/sidus/tools/elements/_request_set.py`
- Test: `tests/tools/elements/test__query_config.py`
- Test: `tests/tools/elements/test__request_set.py`

**Interfaces:**

- `QueryConfigSet.source_token` is a read-only, non-serialized value retained through Pydantic revalidation.
- `ElementCandidate.mark_query_attached(query)` records a source only for its fresh, per-resolution candidate state.
- `ElementRequestSet.iter_candidates()` remains the ordered flattened candidate stream.
- `ElementRequestSet.iter_resolution_keys()` yields ordered, de-duplicated explicit keys per sample rather than an unordered set.

- [ ] **Step 1: Write focused source-token and candidate tests.**

  ```python
  def test_query_config_set_source_token_survives_pydantic_revalidation():
      """A validated copy remains accountable to its original input source."""
      query = QueryConfigSet("phenotype")

      copied = QueryConfigNormalizer(column=[query]).column[0]

      assert copied.source_token == query.source_token
      assert copied is not query
  ```

  ```python
  def test_equal_query_sets_have_distinct_source_tokens():
      """Equal independent user inputs must be validated independently."""
      first = QueryConfigSet("phenotype")
      second = QueryConfigSet("phenotype")

      assert first == second
      assert first.source_token != second.source_token
  ```

  Add request-set tests showing that a shared source token spanning candidates is observed once, a source shadowed by a higher-precedence field config is absent from effective iteration, and `iter_resolution_keys()` preserves input order.

- [ ] **Step 2: Add private source and attachment state.**

  In `QueryConfigSet`, add a `PrivateAttr` initialized with `uuid.uuid4()` and expose it through a read-only `source_token` property. It must neither accept input nor appear in `model_dump()`.

  In `ElementCandidate`, add a private token set and these narrow methods:

  ```python
  def mark_query_attached(self, query: QueryConfigSet) -> None:
      self._attached_query_tokens.add(query.source_token)

  def is_query_attached(self, query: QueryConfigSet) -> bool:
      return query.source_token in self._attached_query_tokens
  ```

  Candidate construction in `requests_across_samples()` already creates fresh candidates, so do not place mutable resolution state on `QueryConfigSet`, `QueryConfigNormalizer`, or `ElementRequestSet`.

- [ ] **Step 3: Make selector validation deterministic without changing its scope.**

  Change `iter_resolution_keys()` to yield an ordered tuple:

  ```python
  keys = tuple(
      dict.fromkeys(
          candidate.request.resolution_key
          for candidate in candidates
          if candidate.request.element_id is not None
      )
  )
  yield sampleid, keys
  ```

  Update `_validate_requested_elements()` to compute missing keys in that order, rather than using unordered set subtraction. It must still validate only explicit selectors that reached normal parser filtering.

- [ ] **Step 4: Run focused tests.**

  ```bash
  uv --cache-dir /private/tmp/sidus-source-aware-uv-cache run pytest \
    tests/tools/elements/test__query_config.py \
    tests/tools/elements/test__request_set.py -q
  ```

### Task 2: Record attachments at final-element assignment sites

**Files:**

- Modify: `src/sidus/tools/elements/_request_parsers.py`
- Test: `tests/tools/elements/test__request_parsers.py`

**Interfaces:**

- `_parse_candidate_request()` remains the single selection-and-element-construction route.
- `_AnnotationParser.parse_annotations(element, candidate)` receives the existing `ElementCandidate`, rather than a temporary `QueryConfigNormalizer`, so it can read effective queries and mark their original sources.
- A selector-matched `TablesElement` remains in the output when a query does not apply to that individual table; task 2 must not restore query-driven output-table filtering.

- [ ] **Step 1: Add parser-level attachment tests.**

  Cover a selected table, direct shapes/points match, and supporting-table annotation match. Include a shapes/points-only call so the supporting table is internal rather than an output `TablesElement`. In each case assert that only the first `QueryConfigSet` actually stored on the final element is marked attached; later unmatched sets and separate equal-valued source tokens remain unattached.

- [ ] **Step 2: Mark only final assignments.**

  In `_ElementParser._get_table_config()`, retain selected query sets in a local list while building the final table element, then mark them only after construction succeeds:

  ```python
  attached_queries: list[QueryConfigSet] = []
  for name in ("column", "groups"):
      for query in candidate.get_query_config(name):
          if query.is_table_valid(element_id, self.sdata[element_id]):
              merged[name] = QueryConfigSet(query)
              attached_queries.append(query)
              break

  table = BaseElement.from_inputs(
      element_type, element_id=element_id, request=request, **merged
  )
  for query in attached_queries:
      candidate.mark_query_attached(query)
  return table
  ```

  Do not reintroduce the removed return path for a `column`/`groups` query miss.

  Change `_AnnotationParser` so it reads and records the exact effective query from the candidate:

  ```python
  def _parse_queries(
      self,
      element: ShapesElement | PointsElement,
      candidate: ElementCandidate,
      name: str,
  ) -> ShapesElement | PointsElement:
      for query in candidate.get_query_config(name):
          if self._resolve_direct_element_matches(element, query):
              setattr(element, name, query)
              candidate.mark_query_attached(query)
              return element

          if table_name := self._get_annotation_target_from_tables(element, query, name):
              setattr(element, name, query.update_queries("table_name", table_name))
              candidate.mark_query_attached(query)
              return element
      return element

  def parse_annotations(
      self, element: ShapesElement | PointsElement, candidate: ElementCandidate
  ) -> ShapesElement | PointsElement:
      if not DataElementType.is_type(
          element.element_type, (DataElementType.SHAPES, DataElementType.POINTS)
      ):
          return element
      element = self._parse_queries(element, candidate, "column")
      element = self._parse_queries(element, candidate, "groups")
      _ = _validate_table_name_consistency([*element.column, *element.groups])
      return element
  ```

  The supporting table is still filtered and ranked inside `_get_annotation_target_from_tables()`. Its discovery does not call `mark_query_attached()`; the mark occurs only after `setattr()` stores the query on the final shape or point.

  Simplify `_parse_request_from_candidate()` to preserve that candidate through annotation parsing:

  ```python
  parser = _AnnotationParser(sdata)
  return [
      parser.parse_annotations(element, candidate)
      for element in _parse_candidate_request(
          sdata, candidate, context, element_type, strict=strict
      )
  ]
  ```

  Remove the temporary `QueryConfigNormalizer(column=..., groups=...)` construction. Update direct `_AnnotationParser` tests to construct a real `ElementCandidate` with the desired `column`/`groups` input and pass that candidate to `parse_annotations()`.

- [ ] **Step 3: Run parser coverage.**

  ```bash
  uv --cache-dir /private/tmp/sidus-source-aware-uv-cache run pytest \
    tests/tools/elements/test__request_parsers.py -q
  ```

### Task 3: Validate effective sources after the full resolver pass

**Files:**

- Modify: `src/sidus/tools/elements/_resolver.py`
- Test: `tests/tools/elements/test__resolver.py`

**Interfaces:**

- The resolver consumes the already-built candidate order from `iter_candidates()` and candidate attachment state.
- It raises one deterministic `ValueError` listing effective query sources that attached nowhere.

- [ ] **Step 1: Add public workflow tests.**

  Cover a shapes/points-only request resolved through a supporting table, a missing sample-element query, a sample-level query that attaches to one eligible sibling only, an element-level query that attaches in one unshadowed sample expansion, a global query resolved via direct metadata, shadowing, equal independent inputs, and repeated `resolve()` calls. Assert that an internal supporting table does not by itself satisfy the source; the final shape or point assignment does.

- [ ] **Step 2: Add one final source-validation pass.**

  After all candidates have resolved and after `_validate_requested_elements()`, traverse `iter_candidates()` in order. For each `("column", "groups")` field, obtain `candidate.get_query_config(field)`, deduplicate by `query.source_token`, retain the first candidate/field/query context, and report a source missing only when no candidate recorded that token attached. The diagnostic must include the field, `query.as_string()`, and request/scope context.

- [ ] **Step 3: Verify integration and commit.**

  ```bash
  uv --cache-dir /private/tmp/sidus-source-aware-uv-cache run pytest \
    tests/tools/elements/test__query_config.py \
    tests/tools/elements/test__request_set.py \
    tests/tools/elements/test__request_parsers.py \
    tests/tools/elements/test__resolver.py -q
  uv --cache-dir /private/tmp/sidus-source-aware-uv-cache run pytest \
    tests/tools/elements -q
  uv --cache-dir /private/tmp/sidus-source-aware-uv-cache run ruff check \
    src/sidus/tools/elements tests/tools/elements
  uv --cache-dir /private/tmp/sidus-source-aware-uv-cache run ruff format --check \
    src/sidus/tools/elements tests/tools/elements
  git diff --check -- src/sidus/tools/elements tests/tools/elements
  ```

  ```bash
  git add src/sidus/tools/elements/_query_config.py \
    src/sidus/tools/elements/_request_set.py \
    src/sidus/tools/elements/_request_parsers.py \
    src/sidus/tools/elements/_resolver.py \
    tests/tools/elements
  git commit -m "feat: validate effective element query configs"
  ```
