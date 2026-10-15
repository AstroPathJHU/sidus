# Coordinator interface

Type: grilling
Status: resolved
Blocked by: 01, 02

## Question

Design the coordinator — the module above the engines that consumes a resolved `Join`
and orchestrates `select_masks`/`select_data` across the frame engine and the AnnData
engine (`BaseQueryCompiler.refuse_join` already pins that engines receive join-free
sub-plans).

- Its interface: what a caller hands it (resolved Join plus engines? a Query plus
  resolved elements?) and what it returns (a labeled frame?).
- Where it lives (query package vs. handlers) and what it is named.
- How it splits a joined plan into per-engine sub-plans and recombines labeled results
  (the labeled-container hook documented in `backends/_base.py`).
- Error modes: an unresolved/unbound join reaching execution; join keys missing from a
  relation's output at runtime.

Note (from [Frame engine interface](02-frame-engine-interface.md), 2026-08-25): the
frame side of recombination is delegated — the coordinator type-checks the
`SupportsMerge` capability and invokes `merge(other, on, how)` on the
`SpatialFrameEngine` rather than merging labeled results itself; per-engine results
arrive index-labeled by the resolved join key.

## Answer

Resolved 2026-08-25 (grilling rounds 1–2).

### Interface

- **`QueryCoordinator`** at `src/sidus/tools/query/_coordinator.py`, exported from
  `sidus.tools.query`. It is execution machinery over the engine protocol; handlers
  are its caller, not its home.
- Constructed with the two engines — `QueryCoordinator(frame_engine, table_engine)` —
  because engines bind data at construction, so handing engines is handing data plus
  behavior, and tests hand fakes. A `from_data` convenience classmethod may be added
  during handler conversion if the handler wants it; the seam is engines-in.
- One public method: `execute(plan, sampleid=None)`, taking a resolved `Select` (join
  inside) and returning the merged spatial frame (`GeoDataFrame | dd.DataFrame`, lazy
  for dask). **Uniform entry**: a join-free plan executes on the frame engine alone; a
  joined plan splits and merges. Any resolved plan over a spatial frame crosses this
  one seam — the join/no-join branch is implementation.
- Per-engine flow: `on_sampleid(subplan, sampleid)` → `select_data(subplan)`. Each
  engine applies its own filter from the sub-plan's `where`; the coordinator never
  ferries physical masks (the `mask=` parameter on `select_data` is a holdover the
  engine already marks for removal as part of this conversion — the frame-engine
  pass-through `on_sampleid` from ticket 02 exists so this loop never branches per
  engine).
- Return-contract guarantees on index, row order, and column naming belong to the
  handler conversion contract (07).

### Side routing and plan splitting

- **Fixed side contract, validated at entry**: `left` is the spatial/frame side and
  must not be table-addressed; `right` is the annotation side and must be table-pinned
  (`Join.is_resolved`). No metadata-based swapping — silent rerouting would mask
  resolver bugs.
- **`Where` splitting**: partition top-level AND conjuncts by side (each conjunct's
  columns single-sided). Refuse any cross-relation predicate — an OR/XOR spanning
  sides, or one `Where` comparing a frame column against a table-side expression.
  Nothing today can express a cross-relation comparison, so V1 loses no behavior;
  scalar-injection support is a possible future extension, not conversion work.
- **Whole-frame semantics**: the frame side is effectively filter-only. The output
  always carries the whole filtered frame (geometry, coordinates, all columns) plus
  the table-side projected labels. A frame-side projection is validated to exist at
  split time but never narrows — plotting consumes columns it never names.
- **Where-only annotation side** (today's mask-only semi-join): the coordinator
  projects the join-key column (`right_on`) as the sole annotation-side projection —
  `select_data` with an empty projection would fall back to the primary matrix — so
  the result is a key-labeled container and the merge restricts on it. `how` applies
  uniformly: `inner` is the semi-join filter, `left` keeps all spatial rows.

### Recombination

- `SupportsMerge` extends to **`merge(other, on, how, data=None)`**, mirroring
  `execute(expr, data=None)` house style. The coordinator runs the frame sub-plan
  through `select_data` (filter applied, lazy on dask) and passes that result as
  `data`; `None` means the engine's full frame. Filter-before-merge is the only order
  matching baseline semantics.
- **Column collisions**: annotation-wins, implemented inside the engine's `merge` —
  drop the colliding frame column before merging, never suffix — preserving the
  baseline `fields_in_anno` contract and deterministic names for plotting.
- **Annotation-read pushdown**: coordinator-internal IR rewrite. When the frame side
  is in-memory (GeoDataFrame), AND a `Where(column=<right_on>, value=<frame key
  values>)` into the annotation sub-plan — the baseline `isin` cost profile expressed
  through the ordinary engine seam. Skipped for dask frames (a compute would break the
  laziness guarantee); whether a lazy variant is wanted belongs to ticket 09. The
  rewrite is interface-invisible and droppable without a seam change.

### Labeling and validation

- V1 invariant: `right_on` must equal the key the annotation relation's output is
  labeled by. The coordinator validates the returned container's index name(s) against
  `right_on` (annotation side) and `left_on` column presence (frame side) — the
  concrete form of the "join key missing at runtime" error mode. `instance_key` is
  never overwritten (ticket 01 invariant); re-graining waits for ticket 06.
- **Errors**: one new `QueryCoordinationError(SidusValueError)` in
  `logging.exceptions._query`, log-then-raise, with per-case message ClassVars on
  `QueryCoordinator`, covering: unresolved join reaching execution; side-routing
  violation; unsplittable cross-relation predicate; left engine lacking
  `SupportsMerge`; join key missing or mismatched at runtime. Engine-level
  `refuse_join` keeps its `NotImplementedError` — that violation lives at a different
  layer.

## Comments

Grilling round 1 (2026-08-25) settled the caller contract (engines-in construction,
one `execute(plan, sampleid=None)` method returning the merged frame), uniform entry
over join-free and joined plans, placement and name, the fixed validated side
contract, AND-partition splitting with cross-relation refusal, the `right_on`
index-label invariant, the single `QueryCoordinationError` family (name corrected
from `CoordinationError` by the user), and the uniform merge path for the
projection-less case.

Round 2 settled merge-onto-what (`data=None` extension, filter-before-merge),
whole-frame return semantics, in-memory pushdown as an IR rewrite with dask skip,
annotation-wins collisions inside the engine's merge, and key-column projection for
the where-only sub-plan. Facts grounding the round: `select_data`'s `mask=` parameter
is self-documented as scheduled for removal pending this conversion, and its empty
projection falls back to the primary matrix.

[Handler conversion contract](07-handler-conversion-contract.md) (2026-10-06) amended the
constructor to `QueryCoordinator(frame_engine, table_engine=None)` — `None` for a plan
reading one relation, with a plan carrying a Join while `table_engine is None` raising
`QueryCoordinationError` — and fixed that the handler always passes `element.sampleid`.
The `mask=` parameter is hard-removed at all three depths (`select_data`,
`Query.data_from_query`, `TablesHandler.get_data`).

[Dask merge execution strategy](09-dask-merge-execution-strategy.md) (2026-10-06):
`merge`'s `other` may be in-memory pandas or a dask collection; the engine carries it as
one `Delayed` key and keeps the frame side shuffle-free and uncomputed either way (ADR
0008). The in-memory `isin` pushdown stays in-memory-only; there is no lazy variant. The
coordinator's frame-side `left_on` validation is metadata-only on dask.

[Engine output labeling by binding key](10-engine-output-labeling.md) (2026-10-06; ADR
0009): the `right_on` index-label invariant is replaced. The coordinator projects
`Column(field=right_on, table_name=T)` first in **every** annotation sub-plan (not only
the where-only case), skipping the add when `right_on` is already an output label;
normalizes a one-projection result to `pd.DataFrame({right_on: values})`; validates
`right_on` as column(s) of that relation and `left_on` as column or index level of the
frame; and calls `merge(other, left_on, right_on, how, data=None)`. One new
`QueryCoordinationError` case: a user `Column.instance_key` (str, or tuple against
`(region_key, instance_key)`) that mismatches the live `get_table_keys`.

[Grain rule enforcement](06-grain-rule-enforcement.md) (2026-10-06; ADR 0010): the
"Annotation-read pushdown" bullet is **superseded** — the in-memory `isin` rewrite is
dropped so pandas and dask frames run one annotation sub-plan and the grain rule has one
outcome. The annotation side gains, after normalization and before `merge`: materialize a
dask relation once, drop null-key rows, deduplicate a where-only (key-only) relation, and
check a labeled relation for uniqueness on `right_on`. One new `QueryCoordinationError`
case with two ClassVar messages (`GRAIN_FINER_THAN_BINDING`, `GRAIN_VIOLATED`; names
provisional). `merge` receives `other` as a `pd.DataFrame` only.
