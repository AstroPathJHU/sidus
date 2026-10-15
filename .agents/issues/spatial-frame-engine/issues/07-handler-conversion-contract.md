# Handler conversion contract

Type: grilling
Status: resolved
Blocked by: 03, 04

## Question

What do `AnnotatedHandler` / `ShapesHandler` / `PointsHandler` look like after the
conversion?

- Which methods survive as thin wrappers over the coordinator (`get_annotated_table`
  delegating to coordinator execution) and which disappear
  (`_query_anno_table_where`, `get_table_annotation`).
- The behavior contract against the probe baseline: `inner` default reproduces today's
  assign-then-dropna output; `left` opt-in; index and row-order guarantees.
- The handler-to-engine handoff: who constructs engines (per element? cached?), and
  where bbox filtering (still handler-side) sits in the pipeline relative to
  engine-side predicates.

Update from [Probe current annotation behavior](03-probe-current-annotation-behavior.md)
(resolved): the baseline is **pandas-only** — the dask points path fails before the
join whenever a table resolves, so "reproduces today's assign-then-dropna output"
binds only the GeoDataFrame path, including its quirks (matched-but-NaN rows drop,
table-side duplicate keys last-write-win, annotation-side duplicates raise,
int→float label coercion, annotation row order preserved with the former index kept
as a column). The dask side has no behavior to preserve; this ticket instead decides
the new dask contract — or defers it — under one hard constraint: the table-less
early-return path must stay a lazy dask frame for datashader.

Note (from [Coordinator interface](04-coordinator-interface.md), 2026-08-25): the
handler's call surface is fixed — it constructs the two engines and calls
`QueryCoordinator(frame_engine, table_engine).execute(plan, sampleid=None)`, the
uniform entry for join-free and joined plans, receiving the merged spatial frame.
This ticket owns what wraps that call: engine construction policy (per element?
cached?), bbox ordering relative to `execute` (bbox filtering feeds the pushdown key
set, so its position has a cost interplay), and the output guarantees the coordinator
deliberately left here — final index, row order, and column naming checked against
the probe baseline, including the join-key column the where-only path now surfaces
and the `select_data` `mask=` parameter removal the conversion completes.

## Answer

Resolved 2026-10-06 (grilling round 1). Graduated ticket 11 (renderer consumption).

### Pipeline: `get_annotated_table`

`get_annotated_table(element_id, bbox=None, scope=None)` keeps its signature and becomes
the one thin wrapper over the coordinator:

1. Fetch the frame and the element object (`get_element` twice, as today).
2. `_filter_by_bb` — bbox stays handler-side and runs **first**, so the engine's `data`
   is already clipped: the in-memory `isin` pushdown sees the smaller key set and the
   dask `.loc[mask]` stays lazy. Bbox-after-execute would join the whole frame and then
   clip.
3. `table_name = _validate_table_name_consistency(element.query)` — **kept in the
   handler**. The resolver validates too, but a plan can reach the handler without the
   resolver pipeline (hand-built elements, `add_elements`), and validating here is what
   lets that seam exist (ADR 0007). The join's right Column participates (ticket 05),
   so the name comes from table-side columns or the join alike.
4. Engines, built **per call, directly, no cache, no `from_data`**:
   `SpatialFrameEngine(anno)`, and `AnnDataEngine(self.sdata[table_name])` when
   `table_name` is not `None`, else `None`. Caching is premature — the frame engine
   wraps a bbox-dependent frame and a plan runs once per plot.
5. `QueryCoordinator(frame_engine, table_engine).execute(element.query.map,
   sampleid=element.sampleid)`.
6. `return self._reset_index(anno)`.

Removed: `_query_anno_table_where` (frame-column `Where` is engine work, now with the
full operator set), `get_table_annotation` (the join is coordinator work), and the
handler's `TablesHandler` import. Unchanged: `get_shape`/`get_shapes`,
`get_points_table`/`get_points_tables`, `_filter_by_bb`, `_set_default_bounds`,
`_reset_index`. `PointsHandler` is exported from `sidus.tools.handlers` beside
`ShapesHandler`; AGENTS.md's private import path is corrected in the handoff.

### Coordinator amendments (ticket 04)

- `QueryCoordinator(frame_engine, table_engine=None)`: `None` is the spelling of "this
  plan reads one relation", keeping 04's uniform entry for join-free plans. A plan
  carrying a Join while `table_engine is None` raises `QueryCoordinationError` (a new
  case in the same family).
- `sampleid=element.sampleid` is **always passed**. Under ADR 0001 (loose sampleid) the
  AnnData side adds a sample `Where` only when the table carries that sample and the
  plan does not already constrain it, so sample-specific tables are unaffected and a
  merged project table is restricted to the element's sample before the merge — which
  is also what lets instance ids that repeat across samples pass the grain rule (06).

### `mask=` removal

Hard removal at all three depths in one handoff ticket: `QueryEngine.select_data(mask=)`
and `AnnDataEngine.select_data(mask=)`, `Query.data_from_query(mask=)`,
`TablesHandler.get_data(mask=)`. The annotated handler was the only caller of the
outermost; no deprecation cycle.

### Output contract, checked against the probe baseline

- **Index**: the `_reset_index` tail rule — a named index not already present as a
  column becomes a column, and pandas gets a fresh unnamed RangeIndex (baseline). On
  dask, `reset_index` is lazy and index values are unspecified.
- **Row order**: the pandas path preserves frame row order (`merge` preserves left-key
  order for `inner` and `left`). On dask: unspecified; partition order preserved where
  ticket 09's strategy allows. A soft (visual) guarantee, not a correctness contract.
- **Columns**: the whole filtered frame (minus annotation-wins collisions, dropped inside
  the engine's `merge`, ticket 04) followed by the requested labels, in order.
- **Key columns**: when `left_on == right_on`, exactly one key column (as today). When
  they differ (explicit joins, compound bindings), **both** key columns are kept — the
  user asked for that relationship and the annotation key is informative. The engine's
  `merge` therefore surfaces the annotation key as a column when the names differ
  rather than consuming it as the alignment index. The interplay with the renderer's
  feature-type scan is ticket 11.
- **Policies**: `inner` (default) is a relational inner on the binding; `left` keeps
  every spatial row and leaves unmatched labels missing. On a where-only annotation
  side `inner` is the semi-join filter and `left` is a no-op filter (ticket 04).
- **NaN rows and dtypes — baseline quirks dropped**: a matched row whose label is NaN is
  **kept** (true inner; the baseline `dropna` could not tell it from "no match");
  dtypes follow merge semantics — int stays int under `inner`, categorical stays
  categorical, `left` introduces NaN by ordinary pandas rules. Renderers already
  `dropna(subset=[resolved_column])`, so visual output is unchanged and categorical
  detection improves.
- **Duplicate keys**: frame-side duplicates are **allowed** — many-to-one is the
  motivating case (many points sharing an `instance_id` annotated by a per-cell table;
  a cell drawn as two polygons). The baseline raise was a `.loc` setitem artifact.
  Table-side duplicates are ticket 06's grain rule, not the handler's.

### Dask contract

In scope, with the same contract as pandas: the annotated dask path returns a lazy dask
frame, the handler never computes, `_reset_index` stays lazy, row order as above. Ticket
09 receives these as constraints and must support many-to-one merges (frame-side
duplicates) onto a lazily filtered `data`.

### Ruled out of scope (map)

Renaming `get_annotated_table` / `get_points_table(s)` to glossary-conforming names
(`table` is reserved for AnnData tables): a deprecation-cycle follow-up, not conversion
work.

### Graduated from this decision

- New ticket [Renderer consumption of annotated frames](11-renderer-consumption.md):
  whether plotting changes given preserved dtypes, surviving NaN rows, and the extra key
  column under differing-name joins. Blocks 08.

## Comments

Grilling round 1 (2026-10-06) settled every bullet in one round. Taken as recommended:
bbox-first pipeline; per-call direct engine construction with no `from_data`;
`table_engine=None` for join-free plans; `element.sampleid` always passed; the
`_reset_index` tail rule and pandas-order guarantee; true-inner NaN handling and dtype
preservation; frame-side duplicates allowed; the dask contract in scope; method renames
out of scope; `PointsHandler` exported. Two corrections from the user: the handler
**keeps** `_validate_table_name_consistency` so a non-resolver seam can exist (ADR 0007
reading), and when `left_on` ≠ `right_on` **both** key columns stay in the output
(recommendation had been to drop the annotation key because of the renderer's
feature-type scan order; that interplay became ticket 11 instead). `mask=` is
hard-removed at all three depths rather than deprecated on the public wrappers.

[Grain rule enforcement](06-grain-rule-enforcement.md) (2026-10-06; ADR 0010): one
consequence for the output contract — the annotation relation never carries a null
binding key (the coordinator drops those rows), so a frame row with a null `left_on` has
no partner: it drops under `inner` (the baseline's `index.notna()` behavior) and keeps
null labels under `left`. The where-only semi-join is deduplicated before the merge, so
`inner` stays a pure filter on a finer-grained table instead of multiplying rows.
