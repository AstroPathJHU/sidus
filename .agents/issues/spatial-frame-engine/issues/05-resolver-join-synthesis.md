# Resolver join synthesis seam

Type: grilling
Status: resolved
Blocked by: 01

## Question

Where and how does the resolver synthesize the implicit Join after table resolution?
The seed spec pins the pipeline (candidate ranking stays independent; inference
receives already-resolved information); this ticket places the seam in the code.

- The seam's location relative to `_AnnotationParser.parse_annotations`
  (`src/sidus/tools/elements/_request_parsers.py`) and the existing flexible
  key-matching behavior (locate it: `TablesHandler` / request parsers) that becomes
  the inference input.
- The seam's inputs and outputs, and how the synthesized Join binds
  (`Query.with_join`) onto element objects.
- Failure modes: ambiguous or unavailable key correspondence must require an explicit
  Join — which exception type and message, following the sidus log-then-raise pattern
  (`logging/exceptions/`).
- How an explicit user Join passes through validation at the same seam, so both paths
  converge on one resolved representation and downstream never branches.

## Answer

Resolved 2026-10-06 (grilling rounds 1–2). Recorded as ADR 0007
(`.agents/docs/adr/0007-resolved-joins-are-proposals.md`); glossary gained
**Annotation match** and **Binding**.

### Seam placement

- Synthesis lives in `_AnnotationParser._parse_queries`, immediately after the
  annotation table is chosen. `_check_region_table_keys` returns an **annotation
  match** — its `RegionTableMatchOrder` class plus the key pair it found — instead of
  a bare rank; `_get_annotation_target_from_tables` ranks on the class (today's
  precedence, unchanged) and returns the winner's match; `_parse_queries` then pins
  `table_name` on the table-side columns and calls `query.with_join(...)` with the
  completed Join in the same step. One pass, one owner, and the handler's
  re-derivation of the key from `get_table_keys` (`_annotated.py:83-87`) goes away.
- The "flexible key matching" the question asks to locate is that helper.
  `TablesHandler._find_table_for_keys_inference` is unrelated (project-table
  inference from sidus datatype keys).
- Ranking/inference boundary, pipeline reading: ranking keeps today's six classes;
  inference runs on the winning table only; a failure raises and never falls through
  to the next-ranked table (the seed spec's "require explicit Join" is terminal).

### What synthesizes

- Every match class proposes a binding. `instance_key` classes (`REGION`,
  `REGION_DATA_INDEX`, `INSTANCE`, `INSTANCE_DATA_INDEX`): `left_on = right_on =
  instance_key`. `*_TABLE_KEYS` classes: exactly one shared name → `left_on =
  right_on = <name>`; shared names equal to the spatial frame's two MultiIndex levels
  → the compound tuple; otherwise ambiguous → raise. Today the `*_TABLE_KEYS` classes
  resolve at the parser but crash in the handler (probe, see Comments), so this is a
  repair, not a compatibility risk.
- The match is an **estimate** that a table annotates the element: it picks the
  table and proposes a binding. Value-level row compatibility and grain uniqueness
  are verified at execution (ticket 06; ticket 04's runtime key checks).

### Inputs, outputs, and what the resolver stamps

- Inputs: the element (id, spatial index names, columns); the winning table's
  `get_table_keys` (regions, `region_key`, `instance_key`) and obs names; the user's
  Join (None, policy-only, partial, or full); the table-side columns.
- Output, bound on the element: `query.with_columns(not_in_element,
  table_name=T).with_join(Join(left, left_on, right, right_on, how))`, where a
  missing `left` is `Column(field=left_on)` and a missing `right` is
  `Column(field=right_on, table_name=T)`; a user-supplied `right` gets `table_name`
  pinned. Resolved Joins carry all four slots plus `how` (ticket 01 convergence).
- **The resolver stamps `table_name` only.** It never writes `Column.instance_key` or
  `Column.region_key`. A user-supplied `instance_key` is a grain assertion: the
  resolver uses it as the derivation source for `right_on` and verifies it against
  the table's declared `instance_key` while the table is open (mismatch raises). The
  `Column.region_key` docstring's "Set by the resolver" line is corrected in the
  handoff. Rationale (ADR 0007): plans can reach execution without the resolver and
  data can change in between, so execution re-reads `get_table_keys` regardless; a
  stamped copy would be a second, stale source of truth, and stamping `instance_key`
  would also change AnnData-engine output labeling for every table-side column
  (`_SelectEvaluator.project` indexes by the first non-None `instance_key`).

### Explicit-join convergence (same seam)

1. **Fill, never override**: any `None` among the four slots is filled from the match
   / `instance_key`; user values are kept even when they differ from what would have
   been derived (the user intentionally wants a different relationship).
2. **Existence-only validation**: a user `left_on` must name a field or index level
   of the spatial frame (checked before table targeting); a user `right_on` must name
   an obs column or obs index level of the winning table. Arity match is the node
   validator (ticket 01); uniqueness is ticket 06.
3. **Table-name consistency includes the join**: the join's right Column participates
   in `_validate_table_name_consistency` (walk the join clause explicitly there, since
   `walk_query` excludes it by default). Element-held columns carry no `table_name`,
   so one spatial column plus one table column is consistent.
4. **Projection split unchanged**: join Columns are alignment metadata and stay out of
   the element-held / table-side split.
5. **Explicit candidacy**: an explicit Join whose `right_on` exists on a table's obs
   qualifies that table at a new lowest-precedence `EXPLICIT` match class, after all
   inferred classes, so the escape hatch works for tables with no `regions` /
   `instance_key` relationship to the element. `is_table_valid` (holds the requested
   columns) still applies; several qualifying tables still raise
   `AnnotationTableLookupError`. Implementation note: table targeting must receive the
   join; today it receives only `Query(column=not_in_element)`.

### Spellings with nothing to join, and the direct-plan path

- No table-side columns → the resolved plan carries `join=None` even if a `how` was
  supplied (precedence can land a global `how` on elements that never needed a
  table). Table-side columns present → a Join is always synthesized, default `inner`.
  Downstream invariant: table-side columns ⇔ resolved Join present; "join-free plan"
  means no annotation relation.
- The coordinator accepts any plan whose Join `is_resolved` (four slots plus right
  `table_name`) regardless of who built it, re-reads `get_table_keys` for grain and
  region, and refuses a partial Join rather than completing it (ticket 04). No second
  completion seam; no new public "complete this Query's join" helper (deferrable thin
  wrapper, map Out of scope).

### Failure modes

One `JoinResolutionError(SidusValueError)` in `logging/exceptions/_element_lookup.py`
(beside `AnnotationTableLookupError`), log-then-raise, one ClassVar message per case:

- `AMBIGUOUS_KEYS`: several shared names and no `instance_key` match.
- `LEFT_KEY_MISSING`: explicit `left_on` not a field or index level of the frame.
- `RIGHT_KEY_MISSING`: explicit `right_on` not on the winning table's obs.
- `INSTANCE_KEY_MISMATCH`: user `Column.instance_key` ≠ the table's declared one.

Every message names the element, the table, the spatial frame's index and column
names, the table's `instance_key`, and the remedy spelled as join grammar
(`join={"left_on": ..., "right_on": ...}`).

### Graduated from this decision

- New ticket [Engine output labeling by binding key](10-engine-output-labeling.md):
  the AnnData engine labels output by `Column.instance_key`, which is binding
  semantics under a grain name; with the resolver no longer stamping it, the
  coordinator must label the annotation sub-plan by `right_on` some other way.
  Blocks 06 and 08.

## Comments

Fact (probe, 2026-10-06): the "flexible key matching" is `_AnnotationParser._check_region_table_keys`
(`RegionTableMatchOrder`), not `TablesHandler._find_table_for_keys_inference` (which infers a project
table from sidus datatype keys). The ranker finds a key correspondence and returns only a rank; the
handler then assumes the join key is the table's `instance_key`. For the `*_TABLE_KEYS` classes this
is a live defect: `test_should_index_key_only_match_when_available`'s scenario resolves at the parser
but `ShapesHandler.get_shape` raises a pandas `KeyError` at `_annotated.py:87` (`set_index('spot_id')`
on a frame indexed by `cell_id`). The aligned-table control succeeds.

Grilling round 1 (2026-10-06) settled:

- Seam placement: inside `_AnnotationParser._parse_queries`, right after the table is chosen; the
  per-table match helper returns the match class plus the key pair it found, ranking consumes the
  class, synthesis consumes the winner's pair.
- Ranking/inference boundary: pipeline reading — ranking keeps today's precedence classes; an
  inference failure on the winning table raises, never falls through to the next-ranked table.
- All six match classes synthesize; the set comparison is a table-to-element *estimate*, not a
  guarantee — value-level incompatibility fails at execution.
- Explicit-join convergence: fill-never-override; existence-only validation of user keys at the
  seam; the join's right Column participates in table-name consistency (element-held columns
  carry no `table_name`, so one spatial column plus one table column is fine); join Columns stay
  out of the projection split.
- An explicit Join whose keys exist on both sides qualifies a table at a new lowest-precedence
  `EXPLICIT` class.
- One `JoinResolutionError(SidusValueError)` in `logging/exceptions/_element_lookup.py`,
  log-then-raise, per-case ClassVar messages naming element, table, available fields, and the
  join-grammar remedy.
- Policy-only spelling with no table-side columns resolves to `join=None`; table-side columns
  present always yields a synthesized Join (default `inner`).
- Constraint surfaced by the user: a plan can reach execution without passing through the
  resolver, so downstream always re-reads `get_table_keys`; only `table_name` is a required
  stamp. Stamping decision reopened in round 2.

Grilling round 2 (2026-10-06) settled, after the engine read showed `Column.instance_key` is the
AnnData engine's output-labeling hook: stamp `table_name` only, `instance_key` stays user-supplied
and verified; several shared names raise (compound carve-out); coordinator requires `is_resolved`
and never completes a partial join, no new public helper; glossary terms **Annotation match** and
**Binding** adopted; ADR 0007 recorded.
