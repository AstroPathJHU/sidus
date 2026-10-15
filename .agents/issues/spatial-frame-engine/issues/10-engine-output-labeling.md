# Engine output labeling by binding key

Type: grilling
Status: resolved
Blocked by: 04

## Question

The coordinator merges on the annotation sub-plan's output label and requires it to
equal `right_on` ([Coordinator interface](04-coordinator-interface.md) V1 invariant).
Today the AnnData engine's only labeling hook is `Column.instance_key`:
`_SelectEvaluator.project` (`src/sidus/tools/query/backends/_anndata.py`) indexes the
result by the first non-`None` `instance_key` among projected columns, and
`backends/_base.py` documents that as the hook a coordinator merges on. That is binding
semantics under a grain name. [Resolver join synthesis seam](05-resolver-join-synthesis.md)
decided the resolver never writes `instance_key` (grain is re-read from the table at
execution; stamping would also change output shape for columns carrying `None` today),
so the coordinator must label the annotation sub-plan by `right_on` some other way.
Decide:

- How the coordinator makes the annotation sub-plan's output labeled by `right_on`: an
  execution-time IR rewrite that sets a label key on the projected columns (like ticket
  04's `isin` pushdown), a new `select_data` / engine parameter, or an explicit
  label-key field on the sub-plan.
- Whether the engine's `instance_key` labeling hook is renamed (a label or binding key)
  so grain and binding stop sharing one field, and what `Column.instance_key` then
  means to the engine (the ragged-array instance axis at `_anndata.py:213` and `:824`
  still reads it).
- The `TABLE_KEYS` case concretely: `right_on="cell_id"` on a table whose
  `instance_key="spot_id"` must yield a `cell_id`-labeled container; and the compound
  tuple case (MultiIndex label).
- What [Grain rule enforcement](06-grain-rule-enforcement.md) reads for grain once
  `instance_key` is no longer carried on the plan.

Note (from [Dask merge execution strategy](09-dask-merge-execution-strategy.md),
2026-10-06): the engine's merge promotes `other`'s index to column(s) via `reset_index()`
and uses the former index name(s) as `right_on` (a MultiIndex for compound keys), so
whatever labeling mechanism this ticket chooses must leave the annotation container's
index named by `right_on`, exactly the ticket 04 invariant. No new hook is needed on the
merge side.

## Answer

Resolved 2026-10-06 (grilling rounds 1–3). Recorded as ADR 0009
(`.agents/docs/adr/0009-relations-carry-their-binding-key.md`); glossary **Binding**
sharpened.

### The engine labels nothing; the binding key travels as a column

- The AnnData engine's output-labeling hook is retired. `_SelectEvaluator.project` no
  longer builds an index from `instance_key`; `_SelectEvaluator._index` and the labeling
  branch of `_project_single_column` are deleted. A projection comes back as whatever the
  engine reads — one column: the bare read; several: an unlabeled frame — exactly as
  `select_data` documents today.
- The coordinator rewrites the annotation sub-plan so the **binding key is projected**:
  `Column(field=right_on, table_name=T)` first (one Column per name for a compound key),
  then the requested labels. The add is skipped when `right_on` already appears among the
  sub-plan's output labels; an aliased key (`Alias(Column("cell_id"), "cid")`) does not
  count, so both `cid` and `cell_id` come out. This generalizes ticket 04's where-only
  projection: every annotation sub-plan now carries its key.
- The coordinator normalizes the engine result to a relation: a 1-D result (the
  one-projection case) becomes `pd.DataFrame({right_on: values})`; a `DataFrame` passes
  through. This relies on `select_data`'s documented one-projection contract, which stays
  unchanged for the analysis callers reading through `get_data`.
- **`SupportsMerge.merge(other, left_on, right_on, how, data=None)`**: `other` is
  `pd.DataFrame | dd.DataFrame` carrying `right_on` as column(s), and the engine is told
  the key rather than reading it off index names. Ticket 09's chunk function, `Delayed`
  carriage, dtype promotion, meta building and laziness guarantees are untouched; its
  annotation-side `reset_index()` step and Series acceptance go away, and the eager key
  cast targets the column. `Join` stays above the engines (rejected: passing the resolved
  `Join` node to `merge`).
- **Validation** (amending ticket 04): every `right_on` name is a column of the
  normalized annotation relation; every `left_on` name is a column or index level of the
  frame (metadata-only on dask, per ticket 09). The "join key missing at runtime"
  `QueryCoordinationError` case keeps its slot with column wording.
- **Output column order** follows pandas merge: frame columns, then the annotation key
  when names differ, then labels. Ticket 07's "both kept" holds; it never fixed order.
- `TABLE_KEYS` walk-through: `right_on="cell_id"` on a `spot_id`-grained table — the
  sub-plan projects `cell_id` plus labels, the relation carries `cell_id` as a column,
  the merge aligns `left_on="cell_id"` to it, and several spots sharing one `cell_id`
  trip ticket 06's uniqueness check on that column. Compound:
  `right_on=("regions", "cell_id")` projects both and merges with
  `left_on=[...]`/`right_on=[...]`; pandas resolves frame index level names.
- Rejected: **label by request** (`select_data(expr, on=...)` replacing the removed
  `mask=`) — keeps the index-labeled contract but the where-only sub-plan then carries
  the key twice (index and values), colliding in the merge, and ticket 07's both-keys
  rule becomes engine work; **execution-time IR rewrite** stamping `instance_key=right_on`
  on the sub-plan — writes a binding into a grain field, lies about grain on
  `TABLE_KEYS` tables, and overrides a user assertion (ADR 0007's reasoning holds at
  execution as much as at resolution).

### `instance_key` after the change

- `Column.instance_key` stays on the IR as the user's grain assertion (tickets 01, 05).
  The engine never labels by it.
- `CompiledExpr.instance_key` is kept as output-grain **tracking**: copied from the
  Column in `from_table` (so `None` unless asserted), cleared by a flat or 2-D `Agg`,
  kept by a ragged one. Nothing reads it in V1; it records the seed spec's
  "row-preserving expressions keep their source grain" through compilation. The
  `TestInstanceKeyIndex` tests become tests of tracking, not of output shape. Rejected:
  filling it from `get_table_keys` at compile time — the engine runs on plain AnnData as
  often as on SpatialData tables, so the field would mean two things.
- `backends/_base.py`'s module and protocol docstrings are rewritten: engines return
  relations; the coordinator aligns them by projected keys; there is no "labeled by the
  plan's `instance_key`" hook.

### Coordinator verification of a grain assertion (ADR 0007 at execution)

On entry, with `get_table_keys(table)` already re-read for grain and region, the
coordinator checks every table-side `Column.instance_key` that is not `None` —
projection, filter, and the join's right Column. A `str` must equal the declared
`instance_key`; a `tuple` must equal `(region_key, instance_key)` from the same call
(the compound assertion for ids repeating across regions). A mismatch raises a new
`QueryCoordinationError` case naming the table, the declared keys, and the asserted
ones. It is the resolver's `JoinResolutionError.INSTANCE_KEY_MISMATCH` check repeated at
the other layer, in that layer's own error family (ticket 04's one-family rule).

### Obs index addressable by name (AnnData compiler)

A field equal to the obs (or var) index name reads that index as a Series named by it,
symmetric with the frame engine's "index addressed by name" (ticket 02). Only a
**named** index is addressable (an unnamed `obs_names` has no name to address by,
matching `_get_index_name`). When a name is both a column and the index name, the
**column wins** (pandas `df[name]`). The change is local to `_verify_table_key` /
`_AnnDataExpr.from_table`. Needed because ticket 05 admits an obs index level as
`right_on` and the `*_TABLE_KEYS` match classes include it among shared names; today
`column_key in table.obs` sees columns only.

### What ticket 06 reads

- Uniqueness is a check on the **binding**: the `right_on` column(s) of the annotation
  relation after sample/region restriction, because row multiplication happens on
  whatever the merge aligns by. Annotation-side only (ticket 09's no-compute rule).
- **Grain** is read live via `get_table_keys(table).instance_key` by the coordinator,
  for the error message ("table `T` is grained by `spot_id` but bound on `cell_id`;
  aggregate to `cell_id`") and for the assertion check above.
- No V1 re-graining: both engines refuse `groupby`, and a scalar `Agg` is not a
  relation. When `groupby` lands, the output grain is the plan's `groupby` columns,
  declared on `Select`; no artifact field is needed. Ticket 06 is left with enforcement
  point and failure mode.

### Amendments recorded

[Frame engine interface](02-frame-engine-interface.md) (labeled-container contract and
merge signature), [Coordinator interface](04-coordinator-interface.md) (validation form,
generalized key projection, normalization, new error case), [Grain rule
enforcement](06-grain-rule-enforcement.md) (inherited note corrected), and [Dask merge
execution strategy](09-dask-merge-execution-strategy.md) (`other` contract, signature,
preparation step).

## Comments

Fact (engine read, 2026-10-06): labeling is compile-time — `compile_select` calls
`project`, which builds the index from the whole obs, and the closure slices values and
index together with the row mask. One projected column returns a bare extension array
unless aliased or keyed. Nothing in `src/` sets `Column.instance_key` except `dsl.col`;
the only readers are `project` (labeling) and `compile_agg` (clearing). The obs index
name is not resolvable as a field (`_verify_table_key` checks `column_key in table.obs`).
The frame side was already column-keyed (ticket 04 merges the filtered frame on
`left_on`), so index labeling was an annotation-side asymmetry.

Grilling round 1 (2026-10-06) settled the mechanism — binding key as a projected
column, merge column-to-column, no labeling hook — over label-by-request and the IR
rewrite; the engine ignores `Column.instance_key`; the coordinator verifies a user grain
assertion against the live table; the AnnData compiler addresses the obs index by name;
ticket 06 reads the binding for uniqueness and grain live from `get_table_keys`. One
user choice against the recommendation: `CompiledExpr.instance_key` is **kept** as
output-grain tracking rather than retired.

Round 2 settled the artifact's tracked value (copied from the Column, as today), the
coordinator's single-projection normalization, the explicit
`merge(other, left_on, right_on, how, data=None)` signature, the projection-rewrite and
validation rules, the `str`/`tuple` verification rule in a new `QueryCoordinationError`
case, and the obs-index addressing rules.

Round 3 reconciled with [Dask merge execution strategy](09-dask-merge-execution-strategy.md),
resolved concurrently with an index-labeled `other`: the key stays a column end to end
and 09's preparation step and contract are amended, rather than the coordinator
`set_index`-ing a column the engine would immediately `reset_index()`.

[Grain rule enforcement](06-grain-rule-enforcement.md) (2026-10-06; ADR 0010): the
coordinator's normalization step grows into the annotation-side sequence — normalize to
a relation; materialize a dask relation once; validate `right_on` present; drop null-key
rows; deduplicate a where-only relation or check a labeled relation for uniqueness on
`right_on`; then `merge` with a pandas `other`. The "What ticket 06 reads" section is
confirmed: uniqueness on the binding column(s), grain live from `get_table_keys` for the
message, no V1 re-graining.
