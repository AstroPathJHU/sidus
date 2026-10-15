# Grain rule enforcement

Type: grilling
Status: resolved
Blocked by: 04, 10

## Question

The seed spec requires the table-side result to carry at most one row per join key
after region/sample restrictions. Decide:

- Enforcement point: resolver (static, when inferable), coordinator (runtime), or
  engine — and whether both a static and a runtime check exist.
- Failure mode: raise with guidance to aggregate explicitly (consistent with
  ADR-0004's explicit-reduction philosophy), never silent dedup or implicit
  aggregation?
- How an aggregation that changes grain "exposes that new output key" (spec wording) —
  where that output-grain metadata lives and how the check reads it.

Note (from [Coordinator interface](04-coordinator-interface.md), 2026-08-25): every
plan shape now goes through one merge path — including the where-only semi-join case,
where the coordinator projects the join-key column as the sole annotation-side
projection — so duplicate keys on the annotation side concretely mean row
multiplication in the merged frame. The coordinator already validates that the
annotation result's index is labeled by `right_on` (V1 invariant:
`right_on` equals the output's label key; `instance_key` is never overwritten), which
gives this ticket a natural runtime checkpoint to hang uniqueness enforcement on.

Note (from [Resolver join synthesis seam](05-resolver-join-synthesis.md), 2026-10-06):
the resolver stamps `table_name` only and never writes `Column.instance_key`; grain is
re-read from the table at execution (ADR 0007). The "where output-grain metadata lives"
bullet therefore depends on [Engine output labeling by binding key](10-engine-output-labeling.md),
which this ticket is now blocked by.

Note (from [Handler conversion contract](07-handler-conversion-contract.md), 2026-10-06):
frame-side duplicate keys are **allowed** (many points per `instance_id` annotated by a
per-cell table is the motivating case), so uniqueness is a table-side rule only, and the
expected merge shape is many-to-one. The handler always passes `element.sampleid`, so a
merged project table is sample-restricted before the check runs.

Note (from [Dask merge execution strategy](09-dask-merge-execution-strategy.md),
2026-10-06; ADR 0008): on dask input the frame side is never computed, so grain
enforcement and the ADR 0007 row-compatibility checks may read annotation-side values
and frame-side metadata only. The engine's merge promotes `other`'s index to column(s)
and uses the former index name(s) as `right_on`, so the annotation container must still
arrive index-labeled by `right_on` (the ticket 04 invariant).

Note (from [Engine output labeling by binding key](10-engine-output-labeling.md),
2026-10-06; ADR 0009): correcting the previous note — the annotation relation arrives
with `right_on` as **column(s)**, never index-labeled; the engine labels nothing. The
uniqueness rule is a check on the binding (`right_on` column values of the annotation
relation after sample/region restriction), annotation-side only. Grain is read live by
the coordinator via `get_table_keys(table).instance_key`, which also verifies any user
`Column.instance_key` assertion (a `QueryCoordinationError` case); use the declared grain
in the failure message ("grained by `spot_id`, bound on `cell_id`; aggregate to
`cell_id`"). No V1 re-graining exists (`groupby` refused by both engines), so "where
output-grain metadata lives" is answered: nowhere on the plan; a future `groupby`
declares it. This ticket is left with enforcement point and failure mode.

## Answer

Resolved 2026-10-06 (grilling rounds 1–2). Recorded as ADR 0010
(`.agents/docs/adr/0010-grain-rule-is-a-property-of-the-annotation-relation.md`);
glossary gained **Grain rule**.

### Enforcement point

- **Coordinator, eager, before `merge`.** The single enforcement point. No resolver
  check (keys are checked for existence only, ADR 0007) and no engine check — pandas
  `validate="many_to_one"` inside `_merge_chunk` was rejected: it raises a pandas
  `MergeError` inside a datashader reduction, once per partition, three to four times per
  draw (ticket 11), and the engine holds no table so it cannot name the grain.
- Coordinator sequence for the annotation side: `on_sampleid` → `select_data` → normalize
  to a relation (ticket 10) → **materialize a dask relation once** (`.compute()`) →
  validate `right_on` column(s) present → **drop null-key rows** → where-only sub-plan:
  **deduplicate**; labeled sub-plan: **grain check** → `merge(other, left_on, right_on,
  how, data=None)` with `other` always a `pd.DataFrame`.

### What the rule means

- **The annotation relation is unique on its binding**: `relation[right_on]
  .duplicated().any()` over the relation the merge receives, after sample restriction and
  the user's `Where`. Compound bindings check the tuple. Applies to `inner` and `left`
  alike. Frame-independent, so pandas and dask agree; stricter than "no row
  multiplication occurs in this merge" (duplicates on keys absent from the frame also
  raise), which would need the frame's key set and is not checkable on dask (ticket 09).
- A `Where` that leaves one row per key **passes**: it is an explicit restriction, in the
  ADR 0004 sense, not a loophole.
- **The in-memory `isin` pushdown is dropped** (amends ticket 04). It narrowed the
  relation to frame keys before the check, so the pandas path would pass cases the dask
  path raises. Both frame types now run one sub-plan; the per-partition merge restricts
  anyway (ticket 09), and no benefit was ever measured.

### Exemption and null keys

- **Where-only annotation side** (the key-only relation of ticket 04): deduplicated
  before the merge, never checked. The seed spec scopes the rule to "scalar annotation
  onto a spatial query axis"; a semi-join attaches no labels, so deduplication is
  lossless set membership. The semantics are `any` ("instances with at least one matching
  sub-instance"), matching the baseline `isin`; `all` is a future explicit reduction.
- **Null binding keys on the annotation side are dropped silently** before the check and
  the merge, as a documented rule: a null key names no instance, and pandas would
  otherwise match null to null. For a compound binding, a null in any component drops the
  row. Frame-side null keys are untouched: with no null partner they drop under `inner`
  (the baseline's `index.notna()` behavior) and keep null labels under `left`.

### Failure mode

- **Raise.** Never silent dedup outside the semi-join exemption, never implicit
  aggregation, no opt-out parameter in V1 (external signatures are out of scope), no
  warning-and-continue variant.
- **Two ClassVar messages on `QueryCoordinator`, one `QueryCoordinationError` case**
  (ticket 04's one-family rule), selected by whether `right_on` equals the declared
  `instance_key` (or the compound equals `(region_key, instance_key)`). Names provisional
  until spec assembly:
  - `GRAIN_FINER_THAN_BINDING` — binding differs from the declared grain (`*_TABLE_KEYS`
    matches): "table `T` is grained by `spot_id` but bound on `cell_id`; N `cell_id`
    values repeat (e.g. `cell_7`)".
  - `GRAIN_VIOLATED` — binding equals the declared grain but keys repeat: "table `T`
    declares grain `cell_id` but carries repeated `cell_id` after restriction to sample
    `S`" (or "with no sample restriction"), remedy a compound binding on `(region_key,
    instance_key)` or a repaired table.
  - Every message names the table, the declared grain and region key, the binding, the
    sample restriction applied or "none", the repeated-key count and one example key.
- **Remedies are honest about V1**: no in-query aggregation exists (`groupby` is refused
  by both engines), so the message offers: bind on the table's grain key; restrict with a
  `where` that selects one row per instance; aggregate the table to the binding before
  loading.

### Dask annotation relation (amends ticket 09)

- The coordinator computes a dask annotation relation **once**, then runs null-drop,
  dedup or grain check, and `merge` on pandas. `SupportsMerge.merge` narrows to
  `other: pd.DataFrame`; ticket 09's dask-`other` branch (`repartition(1).to_delayed()`,
  the lazy `astype`, meta from a dask `other`) is removed, while `other` still rides into
  `map_partitions` as one `dask.delayed(other)` key. ADR 0008's requirement that the
  annotation relation fit one partition's memory is unchanged; renderer re-execution
  (ticket 11) no longer re-runs a concat.
- Acceptance of a dask relation from an annotation engine therefore stands at the
  coordinator seam, not the engine's. V1's AnnData engine returns pandas, so no compute
  happens in V1 and ticket 09's raising-scheduler guard holds as written.

### Output-grain metadata

Answered by ticket 10 and inherited here: nowhere on the plan. Grain is read live via
`get_table_keys(table).instance_key`; `get_table_keys` raises on a table without
SpatialData attrs and the resolver calls it on every candidate table, so every table
reaching the coordinator through the resolver has a declared grain to name. A future
`groupby` declares output grain on `Select`.

### Handoff test obligations (coordinator seam)

1. Duplicate binding on a labeled sub-plan raises for `inner` and `left`.
2. Compound binding checks the tuple; distinct tuples with repeated components pass.
3. A `Where` that leaves one row per key passes.
4. `GRAIN_FINER_THAN_BINDING` names table, grain, binding, repeat count, example key and
   the three remedies; `GRAIN_VIOLATED` names the sample restriction applied or "none".
5. Null annotation keys are dropped before the check and the merge; frame-side nulls drop
   under `inner` and keep null labels under `left`.
6. Where-only sub-plan on a finer-grained table deduplicates (`any`), both policies, no
   raise.
7. Dask frame plus duplicate annotation relation raises before any compute (raising
   scheduler around `execute`).
8. One end-to-end through `ShapesHandler.get_shape` on the `*_TABLE_KEYS` fixture
   scenario (the ticket 05 probe case), proving the live `get_table_keys` read.
9. A dask annotation relation is computed exactly once and the frame never is (moved from
   ticket 09's fourth test).

Frame-side many-to-one stays in ticket 09's tests. Testing every case through the handler
would re-prove ticket 07's contract rather than this rule.

### Amendments recorded

[Coordinator interface](04-coordinator-interface.md) (pushdown dropped; new error case;
annotation-side steps), [Handler conversion contract](07-handler-conversion-contract.md)
(frame-side null keys), [Dask merge execution strategy](09-dask-merge-execution-strategy.md)
(`other` pandas-only; fourth test moves), [Engine output labeling by binding
key](10-engine-output-labeling.md) (normalization step grows), [Assemble spec and handoff
tickets](08-assemble-spec-and-tickets.md) (spec section).

## Comments

Facts grounding the session (2026-10-06): pandas merges null keys to each other
(documented pandas behavior, unlike SQL); `get_table_keys` raises `ValueError` on an
AnnData without `spatialdata_attrs` and `_AnnotationParser._check_region_table_keys`
calls it on every candidate, so no attr-less table reaches the coordinator via the
resolver; the ticket 04 `isin` pushdown filters the annotation relation to frame keys
before any check would run, making a pandas/dask outcome split under a relation-only
rule.

Grilling round 1 (2026-10-06) settled all seven questions as recommended: coordinator-only
eager enforcement; the relation-unique-on-binding reading; semi-join deduplication with
`any` semantics; raise with no opt-out and no warning variant; null annotation keys
dropped; two messages selected by binding-equals-grain; the **Grain rule** glossary term.

Round 2 settled the consequences as recommended: the `isin` pushdown dropped; a dask
annotation relation materialized once in the coordinator with `merge` narrowed to pandas
`other`; ADR 0010; the nine test obligations at the coordinator seam plus one end-to-end.
