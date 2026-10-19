# Spatial frame engine: annotation as a join through the query seam

Status: done

Assembled 2026-10-06 from this effort's map (`map.md`): decision tickets 01–11 and
ADRs 0007–0010. This document is the single authoritative design; the seed spec
(`annotated-updates.md`) is provenance only. Every decision below was settled with Ben
in grilling sessions; the few names left "final at spec assembly" are fixed under
Further Notes. Vocabulary follows `.agents/CONTEXT.md`.

## Problem Statement

As a spatial-omics analyst I decorate a shapes or points element with columns and filters
from the table that annotates it (`column="phenotype"`, `where={"total_counts": ...}`) and
expect an annotated frame back. Today that decoration is unreliable:

- Points backed by a dask frame cannot be annotated at all. The moment a table resolves,
  the handler fails before any join runs, so the only lazy path is the table-less one. At
  Xenium scale (100M points) there is no working path.
- Shapes are annotated by an assign-then-drop-nulls routine that is an inner join in
  disguise: integer labels come back as floats, a matched row whose label is null vanishes
  as if unmatched, a duplicate key on the frame side raises an unrelated pandas error, a
  duplicate on the table side silently keeps the last value, and a table that annotates
  the element through a shared key other than its `instance_key` resolves at the resolver
  and then crashes in the handler.
- Frame-column filters support equality and membership only; any other operator aimed at
  the frame is skipped silently.
- I cannot say how two relations align: there is no `left` policy, no way to bind on keys
  whose names differ across sides, and no explanation when a table carrying several rows
  per instance produces a wrong picture.

As a package maintainer, join execution lives inside the handler as frame mutation; the
query engine seam documents an output-labeling hook that puts a binding under a grain
name; and the resolver finds a key correspondence it then discards.

## Solution

Annotation becomes a relational join executed through the query seam. The resolver
completes an implicit join from its annotation match and writes the binding onto the
plan. A coordinator above the engines splits a joined plan into one sub-plan per
relation, enforces the grain rule on the annotation relation, and asks a new spatial frame
engine to merge annotation labels onto the spatial relation, column to column, per
partition, lazily on dask. The shapes and points handlers become thin wrappers that clip
by bbox and hand the plan to the coordinator.

From the user's side nothing new is required. `column=` and `where=` keep working, now
with the full operator set on frame columns, preserved dtypes, true inner-join semantics,
`left` as an opt-in policy, explicit bindings through join grammar, and one row per
instance guaranteed by an error that names the table, its grain, the binding, and the
remedy.

## User Stories

1. As a spatial-omics analyst, I want `column="phenotype"` on a shapes element to annotate
   every shape from the table that annotates it, so that I color shapes by table columns
   without naming the join.
2. As a Xenium analyst, I want points backed by a dask frame annotated from a table and
   returned lazily, so that datashader renders 100M points without materializing them.
3. As a Xenium analyst, I want the annotated points frame built with no shuffle and no
   compute on the frame side, so that annotation costs one pandas merge per partition.
4. As a spatial-omics analyst, I want the default annotation to be a relational inner join
   on the binding, so that only instances the table annotates are drawn.
5. As a spatial-omics analyst, I want `how="left"`, so that every spatial row survives with
   unmatched labels missing when an overlay or count must keep the whole element.
6. As a spatial-omics analyst, I want integer and categorical labels to keep their dtypes
   after annotation, so that legends read `1` rather than `1.0` and categorical colors span
   the declared categories.
7. As a spatial-omics analyst, I want a matched row whose label is null kept under `inner`,
   so that "no match" and "missing value" stay distinguishable.
8. As a spatial-omics analyst, I want frame-column `where` filters to support the full
   operator set, so that `area > 50` on a shapes column works as it does on a table column.
9. As a spatial-omics analyst, I want a table whose instance grain is finer than the
   binding (several spots per cell) to raise an error naming the table, its grain, the
   binding, the repeated keys, and the remedies, so that rows are never silently multiplied.
10. As a spatial-omics analyst, I want a `where`-only annotation (a filter through a table
    with no projected label) to act as set membership, so that filtering shapes by a
    finer-grained table keeps each shape once.
11. As a spatial-omics analyst, I want a `where` restriction that leaves one row per
    instance to satisfy the grain rule, so that an explicit restriction is a valid remedy.
12. As a spatial-omics analyst, I want annotation rows with a null binding key dropped, so
    that unassigned table rows never match each other or a null frame key.
13. As a spatial-omics analyst, I want many points sharing one instance id annotated from a
    per-cell table, so that many-to-one annotation works.
14. As a spatial-omics analyst, I want an explicit
    `join={"left_on": "shape_id", "right_on": "cell_id"}` when key names differ, so that I
    can align relations the resolver cannot infer.
15. As a spatial-omics analyst, I want both key columns kept when their names differ, so
    that the annotation key stays inspectable in the annotated frame.
16. As a spatial-omics analyst, I want a table that annotates my element through a shared
    key other than its `instance_key` to work end to end, so that index-key matches stop
    crashing in the handler.
17. As a spatial-omics analyst, I want a `how` that lands on an element needing no table to
    be a no-op, so that a global `how` never breaks elements that do not join.
18. As a spatial-omics analyst, I want an explicit join to qualify a table that has no
    region or instance relationship to my element, so that the escape hatch works for any
    table carrying the key.
19. As a spatial-omics analyst, I want a clear error when my explicit `left_on` or
    `right_on` names nothing on its side, listing the fields available, so that typos fail
    at resolution.
20. As a spatial-omics analyst, I want a clear error when the resolver finds several shared
    key names and no instance-key match, so that an ambiguous binding is never guessed.
21. As a spatial-omics analyst, I want a user-supplied `instance_key` that contradicts the
    table's declared grain to raise, so that a wrong grain assertion is caught rather than
    overwritten.
22. As a spatial-omics analyst, I want a merged project table restricted to my element's
    sample before the merge, so that instance ids repeating across samples pass the grain
    rule.
23. As a spatial-omics analyst, I want key dtypes promoted (int32 to int64, string variants
    to one dtype) and incompatible kinds refused with a clear error, so that a dtype
    mismatch never yields a silent empty frame.
24. As a plotting user, I want a spots element joined to a per-cell table styled as spots,
    so that a key contributed by the annotation relation never changes the feature type.
25. As a plotting user, I want renderers to drop null labels as they do today, so that
    `left` with a color column draws what `inner` draws.
26. As a plotting user, I want bbox cropping applied before the join, so that a zoomed plot
    joins only the clipped selection.
27. As a downstream developer, I want one coordinator entry that executes any resolved plan
    over a spatial frame, joined or not, so that my code never branches on join presence.
28. As a downstream developer, I want a plan built as prebuilt IR, without the resolver,
    accepted by the coordinator whenever its join is resolved, so that the either-or of ADR
    0003 holds at execution.
29. As a downstream developer, I want the coordinator to re-read the table's declared keys
    at execution, so that stale metadata never decides a join.
30. As a downstream developer, I want engines to return plain relations carrying their
    binding key as columns, so that a future SQL or dask annotation engine needs no
    labeling hook.
31. As a downstream developer, I want the spatial frame engine to refuse what it cannot
    resolve instead of skipping it, so that a routing bug in a coordinator surfaces as an
    error.
32. As a downstream developer, I want `PointsHandler` exported beside `ShapesHandler`, so
    that I import it from the public handlers surface.
33. As a package maintainer, I want the AnnData engine's `instance_key` labeling hook
    retired, so that grain and binding stop sharing one field.
34. As a package maintainer, I want the `mask=` parameter removed from the engine, the
    query wrapper, and the tables handler, so that filtering has one spelling, a `where`.
35. As a package maintainer, I want the resolver to stamp `table_name` only, so that the
    plan carries no second copy of grain or region metadata that can go stale.
36. As a package maintainer, I want the merge written as an explicit per-partition map, so
    that the no-shuffle property is a code fact rather than an optimizer heuristic.
37. As a package maintainer, I want every new failure raised through one family per layer
    with messages naming element, table, keys, and remedy, so that errors are testable by
    message.
38. As a documentation reader, I want the engine seam documented as "engines return
    relations; the coordinator aligns them by projected keys", so that the docs describe
    the hook that exists.

## Implementation Decisions

Each subsection is one module's interface: what a caller must know, co-located with its
rules and error modes. Engines only ever see join-free sub-plans; the coordinator is the
only layer that holds both relations.

### Join IR (ticket 01)

- `Join` stays a serializable pydantic node and becomes five-field. Type shape from the
  ticket 01 grilling:

  ```python
  Join(
      left: Projection | None,                 # Column | Agg | Alias
      left_on: str | tuple[str, str] | None,
      right: Projection | None,
      right_on: str | tuple[str, str] | None,
      how: JoinType = JoinType.INNER,          # inner | left
  )
  ```

- Roles: `left_on`/`right_on` are the binding; `left`/`right` are how each side is
  evaluated, including the table reference (the right expression's underlying
  `Column.table_name` pins the annotation relation). The Join's own fields carry no
  SpatialData metadata. No relation nodes enter the IR: the spatial side is contextual via
  the elements spine, and no SQL node exists this effort (string keys are the
  SQL-compatibility surface).
- A join-side `Column` is an ordinary `Projection` and doubles as the plan's row-producing
  projection only when no other projection is provided.
- Implicit joins have three spellings, all completed by the resolver: no join clause (two
  projections over different relations), policy-only `Join(how=...)`, and a partial
  `Join`. Explicit means the user supplied the binding. Every resolved Join carries all
  four slots plus `how`, so downstream reads one place and never branches on provenance.
- Node validators check internal consistency only when parts are present, never presence:
  `_on` arity matches across sides; a bare `Column`'s `column_key` or an `Alias` label
  agrees with its side's `_on`; an `Agg` side's `_on` is accepted as declared. Against a
  compound `_on`, agreement means the side's name is one of the pair (a single projection
  names one column). A kind-less mapping on a side is raw column grammar and validates as
  a `Column`, so raw join grammar keeps working under the `Projection` typing.
- `is_bound` becomes `is_resolved`: all four slots present and the right side's underlying
  `Column.table_name` set, reaching through `Alias`/`Agg`. No deprecation shim (pre-release
  node); only tests and doctests move.
- `dsl.join` re-signatures to `join(left=None, left_on=None, right=None, right_on=None,
  how="inner")`. `Select.join`, `Query.with_join`, and the parser's `how=` normalization
  keep their shapes.
- `Column.instance_key` is the user's grain assertion: the derivation source for missing
  keys, verified by resolver and coordinator, written by neither. The `Column.region_key`
  docstring loses its "set by the resolver" claim.

### Resolver join synthesis (ticket 05; ADR 0007)

- Synthesis runs inside the annotation parser's query binding, immediately after the
  annotation table is chosen, in the same step that stamps `table_name`. The per-table
  match helper returns an **annotation match** carrying its precedence class plus the key
  pair it found; ranking consumes the class (today's six-class precedence, unchanged) and
  synthesis consumes the winner's pair. A synthesis failure on the winning table raises
  and never falls through to the next-ranked table.
- Every match class proposes a binding. Instance-key classes: `left_on = right_on =
  instance_key`. Table-keys classes: exactly one shared name gives `left_on = right_on =
  <name>`; shared names equal to the spatial frame's two MultiIndex levels give the
  compound tuple; several shared names and no instance-key match raise. The match is an
  estimate that the table annotates the element; row compatibility and grain are verified
  at execution.
- Inputs: the element (id, index names, columns); the winning table's declared keys
  (regions, `region_key`, `instance_key`) and obs names; the user's Join (none,
  policy-only, partial, or full); the table-side columns. Output bound on the element:
  the query with table-side columns pinned to `table_name` and a completed Join, where a
  missing `left` is `Column(field=left_on)` and a missing `right` is
  `Column(field=right_on, table_name=T)`; a user-supplied `right` gets `table_name`
  pinned.
- **The resolver stamps `table_name` only.** It never writes `instance_key` or
  `region_key`; execution re-reads the table's declared keys regardless, because plans
  reach execution without the resolver and data changes between resolution and execution.
- Explicit-join convergence at the same seam: fill, never override (user values win even
  when they differ from what would be derived); existence-only validation (a user
  `left_on` names a field or index level of the spatial frame; a user `right_on` names an
  obs column or obs index level of the winning table); the join's right Column
  participates in table-name consistency (the join clause is walked explicitly); join
  Columns stay out of the element-held/table-side projection split; an explicit Join whose
  `right_on` exists on a table's obs qualifies that table at a new lowest-precedence
  `EXPLICIT` class, after all inferred classes, with the existing column-holding check
  still applied and several qualifying tables still raising the existing ambiguity error.
  Table targeting receives the join, not only the unmatched columns.
  A one-sided explicit key is kept as it resolves today: the one key the user gives is
  mirrored to the other side and verified against both relations, so a frame lacking that
  name raises `LEFT_KEY_MISSING` (and a table lacking it `RIGHT_KEY_MISSING`).
- No table-side columns resolve to `join=None` even when a `how` was supplied. Table-side
  columns present always yield a synthesized Join, default `inner`. Invariant downstream:
  table-side columns ⇔ a resolved Join; "join-free plan" means no annotation relation.
- Failure modes: one `JoinResolutionError` (a `SidusValueError`) in the element-lookup
  exception module beside the annotation-table lookup error, log-then-raise, one message
  per case: `AMBIGUOUS_KEYS`, `LEFT_KEY_MISSING`, `RIGHT_KEY_MISSING`,
  `INSTANCE_KEY_MISMATCH`. Every message names the element, the table, the spatial
  frame's index and column names, the table's `instance_key`, and the remedy spelled as
  join grammar (`join={"left_on": ..., "right_on": ...}`).

### AnnData engine (ticket 10; ADR 0009)

- The output-labeling hook is retired: the select evaluator no longer builds an index from
  `instance_key`, and its index helper and the labeling branch of single-column projection
  are deleted. One projection returns the bare read; several return an unlabeled frame,
  exactly as `select_data` documents. The one-projection contract stays unchanged for the
  analysis callers reading through the tables handler.
- `CompiledExpr.instance_key` is kept as output-grain **tracking**: copied from the Column
  when a column compiles (so `None` unless asserted), cleared by a flat or 2-D `Agg`, kept
  by a ragged one. Nothing reads it in V1; it records the seed spec's "row-preserving
  expressions keep their source grain" through compilation. It is never filled from the
  table's declared keys at compile time, because the engine runs on plain AnnData as often
  as on SpatialData tables.
- A field equal to the obs (or var) index name reads that index as a Series named by it.
  Only a named index is addressable; when a name is both a column and the index name the
  column wins (pandas `df[name]`). Needed because a table-keys match or an explicit
  `right_on` may name an obs index level. Two readings recorded at implementation
  (ticket 13): the Series carries a fresh positional index, like every other read, so a
  projected index never relabels the frame it sits in; and without a `table_key` an index
  name resolves like an index value, so a name shared between one axis's index and the
  other axis's column is ambiguous and needs a `table_key`, as any shared name does.
- `mask=` is hard-removed at all three depths: the engine protocol's and AnnData engine's
  `select_data`, `Query.data_from_query`, and `TablesHandler.get_data`. The annotated
  handler was the only caller of the outermost; no deprecation cycle. Filtering has one
  spelling, a `where`.
- `on_region(expr, region=None)` (ticket 21; amends ADR 0010) is the sibling of
  `on_sampleid`: it returns the plan constrained by a `Where` on the table's declared
  `region_key` equal to `region`, read live from the table's attrs. It stands down,
  returning the plan unchanged, when the table carries no region key, when `region` is
  not among the table's declared regions (every INSTANCE and EXPLICIT match, where a
  restriction would empty the relation), or when the plan already filters the region
  column, a different region included (fill, never override). Membership decides, never
  the match class, which the engine does not see.
- The seam module's docstrings are rewritten: engines return relations; the coordinator
  aligns them by projected keys; there is no "labeled by the plan's `instance_key`" hook.
  `refuse_join` and `refuse_groupby` keep their `NotImplementedError` at the engine layer.

### Spatial frame engine (tickets 02, 09; ADR 0008)

- One `SpatialFrameEngine` spans GeoDataFrame and dask DataFrame through the shared pandas
  API: no per-frame adapters, no dask-geopandas dependency (the engine touches no geometry
  this effort). Its `SpatialFrameCompiler` extends the base compiler and produces frozen
  closure artifacts, mirroring the AnnData pattern. It lives in the query backends beside
  the AnnData engine and, like it, is not re-exported from the query package.
- **Laziness is an interface guarantee.** Compiled closures use only operations that stay
  lazy on dask input; masks, projections, and merge results come back lazy for dask
  frames; materialization is the caller's choice.
- The engine protocol keeps `axis: Literal["obs", "var"]`; the spatial frame engine pins
  `axis="obs"` (the row/instance axis, the cross-engine alignment axis) and raises
  `SidusValueError` at construction on `"var"`.
- Supported nodes: `Column` (frame columns, plus the index addressed by name), `Alias`,
  `Where` with the full operator set, `Logical`, `Agg`, `Select` (projection plus filter).
  Refused: `groupby` (as the AnnData engine refuses it) and `Join` through the inherited
  refusal. `Agg` mirrors AnnData: a reduction over the row axis yields a scalar that
  broadcasts in `Where` comparisons and mixed projections; a projection of only scalars
  yields a one-row result. Frame columns are never ragged. Recorded at implementation
  (ticket 14): a plan filters before it projects, so a projected reduction summarizes
  the selected rows, and a filter-only plan returns the whole filtered frame, matching
  the coordinator's whole-frame semantics.
- Geometry passes through projections untouched as data. A `Where` addressing the geometry
  column refuses with a `CompileError` message naming the handler-side bbox path.
- **Strict** error posture: the compiler raises through the existing `CompileError` /
  `CompileLookUpError` family on unknown fields, AnnData-only facets (`layer_name`,
  `id_column`, a non-frame `table_key`), and table-addressed columns (`table_name` set).
  No silent skips; tolerant routing is the coordinator's job.
- `on_sampleid` and `on_region` are pass-throughs returning the plan unchanged. Spatial
  frames carry no single-sample invariant and are their own region; a sampleid-like frame
  column is filterable through an ordinary `Where`.
- Join execution is a separate narrow capability protocol, `SupportsMerge`, defined in the
  seam module beside the engine protocol, with one method:

  ```python
  merge(other: pd.DataFrame, left_on, right_on, how, data=None)
  ```

  `other` is the annotation relation carrying `right_on` as column(s); `left_on` and
  `right_on` are `str | tuple` matching the resolved Join; `how` is `inner` or `left`;
  `data=None` means the engine's full frame, and the coordinator passes the filtered frame
  sub-plan result. Only the spatial frame engine implements it; the coordinator
  type-checks the capability. This is the precise meaning of "the spatial frame engine
  owns join execution": merge mechanics over its frame, with `refuse_join` still
  load-bearing for every engine.
- Merge semantics, identical on both frame types: always column-wise (both keys are
  columns at merge time; the frame index is promoted to a column when `left_on` names it;
  never `set_index`, never index flags); annotation-wins column collisions (the colliding
  frame column is dropped before merging, never suffixed); many-to-one supported
  (frame-side duplicate keys are allowed); pandas `merge` in method form so a GeoDataFrame
  keeps its class. Output columns follow pandas: frame columns, then the annotation key
  when the names differ, then labels. Exactly one key column when `left_on == right_on`,
  both when they differ; compound keys pass as lists.
- Key dtypes are promoted to a common dtype inside `merge`: int32/int64 to int64, string
  variants to one string dtype, a non-categorical annotation key to the frame's known
  categorical dtype. The annotation side is cast eagerly, the frame side lazily inside the
  chunk. Recorded at implementation (ticket 14): the frame's dtype is the common one for
  string variants and a known categorical (annotation keys outside its categories can
  match nothing and are dropped before the cast, so no null key is manufactured); the
  frame side is cast only to widen an integer (nullable `Int64` when either side is) or
  to resolve a dask categorical with unknown categories, which takes a string annotation
  key's dtype (a string categorical key's categories dtype) per chunk and refuses any
  other kind; unsigned 64-bit keys have no signed
  promotion. A pair with no promotion (int against str) raises
  `MergeKeyTypeError`, a `SidusTypeError` family in the query exception module beside
  `CompileError`, with incompatible key dtypes as its single V1 case. The implementation
  pins the promotion table with tests, including the unknown-categories dask case.

#### Dask execution (ticket 09; ADR 0008)

- `merge` is a two-branch dispatcher over one pure pandas chunk function
  `_merge_chunk(frame, other, left_on, right_on, how)`. An in-memory frame calls the chunk
  directly; a dask frame maps it with an explicit `map_partitions` and explicit meta, so
  the no-shuffle property is a code fact rather than an optimizer heuristic. The compiled
  `Where` and projection closures stay single-path pandas API.
- `other` rides into the graph as **one `Delayed` key** (`dask.delayed(other)`), never a
  literal argument (a literal is embedded in every partition task and serialized per task
  under the distributed scheduler). Explicit meta is mandatory (inference raises with a
  `Delayed` argument) and is built by running the chunk on the frame's meta against an
  empty `other` with the prepared dtypes.
- **No-compute rule.** On dask input neither the coordinator nor the engine triggers a
  compute on the frame side: `left_on` presence is validated from metadata, and every
  value-level check runs on the annotation side only.
- The annotation side is the broadcast side. There is no lazy pushdown (any pushdown scans
  the frame key set), and a large annotation relation is the annotation engine's problem
  to reduce; it must fit one partition's memory.
- Output shape: npartitions preserved, divisions unknown, per-partition RangeIndex (index
  unspecified), left row order kept within partitions, no repartition inside the engine.
  No partition or division assumptions: Xenium parquet frames have unknown divisions and
  `from_pandas` frames known ones; neither matters.
- Re-execution is cheap by construction. The renderer re-executes the handler graph three
  to four times per draw with no `persist()` (column validation, bounds plus count, scheme
  fit, datashader aggregation), and each pass costs one per-partition pandas merge with
  `other` as one graph key.
- No benchmark gate; a scale probe on real 100M-point data is an optional follow-up.

### Coordinator (tickets 04, 07, 10; ADRs 0007, 0009)

- `QueryCoordinator(frame_engine, table_engine=None)` lives in its own module and is
  exported from the query package. Engines-in construction: engines bind data at
  construction, so handing engines is handing data plus behavior, and tests hand fakes.
  `table_engine=None` spells "this plan reads one relation"; a plan carrying a Join while
  `table_engine is None` raises.
- One public method, `execute(plan, sampleid=None, region=None)`, takes a resolved
  `Select` (join inside) and returns the merged spatial frame (`GeoDataFrame | dd.DataFrame`, lazy for
  dask). **Uniform entry**: a join-free plan executes on the spatial frame engine alone; a
  joined plan splits, checks, and merges. The join/no-join branch is implementation.
- Per-engine flow: `on_sampleid(subplan, sampleid)`, then `on_region(subplan, region)`,
  then `select_data(subplan)`. Each engine applies its own filter from its sub-plan's
  `where`; the coordinator never ferries physical masks. `sampleid` and `region` are
  always passed by the handler (the element's sample and its element id); under ADR 0001
  the AnnData side adds a sample `Where` only when the table carries that sample and the
  plan does not already constrain it, which restricts a merged project table to the
  element's sample before the merge, and (ticket 20) a region `Where` only when the table
  declares the element as a region and the plan does not already constrain the region
  column, so a table annotating several regions of one sample contributes the element's
  rows alone. A region passed with a join-free plan is ignored, as the sample is.
- **Side contract**, validated at entry: `left` is the spatial side and must not be
  table-addressed; `right` is the annotation side and must be table-pinned
  (`is_resolved`). No metadata-based swapping. A partial Join is refused, never completed
  (no second completion seam).
  Recorded at implementation (ticket 15): every table-side column of the plan must name
  the join's table; another `table_name` raises `SIDE_CONTRACT`. A plan without a Join
  reaches the spatial frame engine whole, so a table-addressed column there raises its
  `CompileError`.
- **`Where` splitting**: top-level AND conjuncts partition by side (each conjunct's
  columns single-sided). Any cross-relation predicate is refused: an OR/XOR spanning
  sides, or one `Where` comparing a frame column against a table-side expression.
- **Whole-frame semantics**: the frame side is filter-only. The output carries the whole
  filtered frame (geometry, coordinates, all columns) plus the table-side projected labels.
  A frame-side projection is validated to exist at split time but never narrows.
- **Binding key projection**: the coordinator rewrites every annotation sub-plan so
  `Column(field=right_on, table_name=T)` is projected first (one Column per name for a
  compound key), then the requested labels. The add is skipped when `right_on` already
  appears among the sub-plan's output labels; an aliased key does not count, so both the
  alias and the key come out. A where-only annotation side therefore projects the key as
  its sole projection.
  Recorded at implementation (ticket 15): "output label" is read literally, so a
  projection aliased *to* `right_on` (`alias(col("other", table_name=T), right_on)`) is
  the key by declaration and the key Column is not added, mirroring the Join validator's
  reading of an alias label as its side's binding (Ben, 2026-10-15).
- **Annotation-side sequence**: `on_sampleid` → `on_region` → `select_data` → normalize to
  a relation (a
  1-D result becomes `pd.DataFrame({right_on: values})`; a frame passes through) →
  materialize a dask relation once → validate `right_on` column(s) present → drop null-key
  rows → where-only: deduplicate; labeled: grain check → `merge(other, left_on, right_on,
  how, data=<filtered frame>)` with `other` always pandas.
- **Validation**: every `left_on` name is a column or index level of the frame
  (metadata-only on dask). `right_on` is not checked: the coordinator projects every
  binding name into the annotation sub-plan, and engines name a relation's columns by
  their projection labels.
- **Grain assertion verification** (ADR 0007 at execution): with the table's declared
  keys re-read, every table-side `Column.instance_key` that is not `None` (projection,
  filter, and the join's right Column) is checked. A `str` must equal the declared
  `instance_key`; a `tuple` must equal `(region_key, instance_key)`. A mismatch raises,
  naming the table, the declared keys, and the asserted ones.
- `how` applies uniformly: on a where-only side `inner` is the semi-join filter and `left`
  keeps all spatial rows.
- **Errors**: one `QueryCoordinationError` (a `SidusValueError`) in the query exception
  module, log-then-raise, with per-case message constants on `QueryCoordinator`:
  `UNRESOLVED_JOIN`, `SIDE_CONTRACT`, `CROSS_RELATION_PREDICATE`, `MERGE_UNSUPPORTED`
  (the spatial frame engine lacks `SupportsMerge`), `TABLE_ENGINE_MISSING`, `KEY_MISSING` (a
  frame-side binding key missing from the frame at runtime), `INSTANCE_KEY_MISMATCH`, and the two
  grain messages below.

#### Grain rule (ticket 06; ADR 0010)

- **The annotation relation is unique on its binding**: the `right_on` column(s) of the
  relation the merge receives, after the sample and region restrictions and the user's
  `Where`, carry no
  duplicates. Compound bindings check the tuple. `inner` and `left` alike. The rule is
  frame-independent, so pandas and dask agree; it is stricter than "no row multiplication
  in this merge", which would need the frame's key set the no-compute rule forbids.
- **Enforcement point**: the coordinator, eagerly, before `merge`, and nowhere else. The
  resolver checks keys for existence only; the engine's chunk function never validates
  (a pandas error inside a datashader reduction, once per partition, several times per
  draw, with no grain to name).
- **Exemption**: a where-only annotation side is deduplicated instead of checked. A
  semi-join attaches no labels, so deduplication is lossless set membership with `any`
  semantics ("instances with at least one matching sub-instance"), matching the baseline.
- **Null binding keys** on the annotation side are dropped silently before the check and
  the merge, as a documented rule: a null names no instance, and pandas would otherwise
  match null to null. For a compound binding, a null in any component drops the row.
  Frame-side null keys are untouched: with no null partner they drop under `inner` and
  keep null labels under `left`.
- A `Where` that leaves one row per key passes: it is an explicit restriction in the ADR
  0004 sense.
- The in-memory `isin` pushdown is gone. Both frame types run one annotation sub-plan, so
  the rule has one outcome; the per-partition merge restricts anyway.
- **Failure mode**: raise. Never silent deduplication outside the exemption, never
  implicit aggregation, no opt-out parameter, no warning-and-continue. Two messages in the
  one coordination family, selected by whether the binding equals the declared grain (or
  the compound equals `(region_key, instance_key)`):
  - `GRAIN_FINER_THAN_BINDING`: the binding differs from the declared grain. "Table `T` is
    grained by `spot_id` but bound on `cell_id`; N `cell_id` values repeat (e.g.
    `cell_7`)."
  - `GRAIN_VIOLATED`: the binding equals the declared grain and keys still repeat. "Table
    `T` declares grain `cell_id` but carries repeated `cell_id` with restriction to
    sample `S` and region `R`" (or to one of them, or "with no restriction").
  - Every message names the table, the declared grain and region key, the binding, the
    restrictions applied (sample, region, both, or "none"), the repeated-key count, and
    one example key.
    Remedies are honest about V1 (no in-query aggregation exists; `groupby` is refused by
    both engines): bind on the table's grain key; restrict with a `where` that selects one
    row per instance; aggregate the table to the binding before loading.
- A dask annotation relation is computed **once** by the coordinator, so `merge` always
  sees a pandas `other` and the relation is read once for the null drop, the check, and
  the merge. V1's AnnData engine returns pandas, so no compute is introduced in V1 and the
  no-compute guard holds.
- Output-grain metadata lives nowhere on the plan. Grain is read live from the table's
  declared keys for the message and the assertion check; a future `groupby` declares
  output grain on `Select`.
  Recorded at implementation (ticket 16): a dask relation is computed before the 1-D
  normalization, since a dask Series cannot be wrapped as a pandas column; the declared
  keys are read only when a table-side column asserts an `instance_key` or a labeled
  relation repeats a binding, so an assertion-free plan over a unique relation never reads
  `spatialdata_attrs`; the grain and `INSTANCE_KEY_MISMATCH` formats sit on
  `QueryCoordinationError` beside ticket 15's cases, the two grain formats sharing one
  argument order and a `GRAIN_REMEDIES` suffix; the sample restriction named is the one
  the table engine applied (`on_sampleid` returned a changed sub-plan), "with restriction
  to sample 'S'" or "with no sample restriction". Amended (ticket 20, 2026-10-16): the
  clause names exactly what the engine applied, sample, region, both, or none, each
  detected as its hook returning a changed sub-plan; a user-constrained column counts as
  none.

### Handler conversion (ticket 07)

- `get_annotated_table(element_id, bbox=None, scope=None)` keeps its signature and is the
  one thin wrapper over the coordinator:
  1. fetch the frame and the element object;
  2. bbox filtering, handler-side and **first**, so the engine's `data` is already clipped
     and the dask selection stays lazy;
  3. table-name consistency validation, **kept in the handler**: a plan can reach the
     handler without the resolver (hand-built elements, direct additions), and validating
     here is what lets that seam exist; the join's right Column participates;
  4. engines built per call, directly, with no cache and no convenience constructor: the
     spatial frame engine over the clipped frame, and the AnnData engine over the named
     table when one resolved, else `None`;
  5. `QueryCoordinator(frame_engine, table_engine).execute(plan, sampleid=element.sampleid,
     region=element.element_id)` (the region since ticket 20);
  6. the existing `_reset_index` tail.
- Removed: the handler's frame-column `where` helper (engine work now, with the full
  operator set), the table-annotation method (coordinator work), and the tables-handler
  import. Unchanged: `get_shape`/`get_shapes`, `get_points_table`/`get_points_tables`,
  bbox filtering, default bounds, `_reset_index`.
- `PointsHandler` is exported from the handlers package beside `ShapesHandler`; the agent
  docs' private import path is corrected.
- Output contract of the annotated frame:
  - **Index**: the `_reset_index` tail rule (a named index not already a column becomes a
    column; pandas gets a fresh unnamed RangeIndex). On dask, `reset_index` is lazy and
    index values are unspecified.
  - **Row order**: the pandas path preserves frame row order (`merge` preserves left-key
    order under both policies). On dask: unspecified, partition order preserved. A soft
    visual guarantee, never a correctness contract.
  - **Columns**: the whole filtered frame (minus annotation-wins collisions) followed by
    the requested labels, in order. One key column when the names match, both when they
    differ.
  - **Policies**: `inner` (default) is a relational inner on the binding; `left` keeps
    every spatial row with unmatched labels missing. On a where-only side `inner` filters
    and `left` is a no-op filter.
  - **NaN rows and dtypes**: a matched row whose label is NaN is kept; dtypes follow merge
    semantics (int stays int under `inner`, categorical stays categorical, `left`
    introduces NaN by ordinary pandas rules).
  - **Duplicate keys**: frame-side duplicates are allowed (many-to-one is the motivating
    case). Table-side duplicates are the grain rule's.
  - **Null frame keys**: no annotation partner exists, so they drop under `inner` and keep
    null labels under `left`.
- Dask contract: in scope with the same contract as pandas. The annotated dask path
  returns a lazy dask frame; the handler never computes; `_reset_index` stays lazy.

### Renderer (ticket 11)

- One code change: the annotated renderer factory's feature-type scan drops the
  annotation-only key names (every `right_on` name of the element's resolved Join that is
  not also in `left_on`) before its unchanged `(Annotation, Cell, Spot)` scan over index
  names and columns. The renderer resolver fetches the element once and hands the Join to
  the scan. Join-free plans and unresolved joins scan exactly as today. Elements carry no
  feature type, so the scan stays the only source of the style class and the rule lives
  there.
- Three recorded non-changes: a joined label keeps its table dtype and lands in a branch
  the renderer already exercises for frame columns, with no normalization (a joined
  categorical keeps its declared categories; integer legend labels read `1`; under `left`
  integer labels become float by merge rules); renderer-side `dropna` stays the only NaN
  handling, so with a color column `left` draws exactly what `inner` draws and `left` is
  visible only on a where-only side; no renderer path computes the dask frame and nothing
  gains a `persist()`.

### Behavior changes against the baseline (ticket 03)

| Behavior | Baseline (pandas path) | After |
|---|---|---|
| Dask points with a resolved table | fails before the join | lazy annotated frame |
| Matched row with a NaN label | dropped | kept (true inner) |
| Integer label dtype | float64 | int under `inner`; float under `left` |
| Frame-side duplicate key | raises a pandas setitem error | allowed (many-to-one) |
| Table-side duplicate key | silent last-write-wins | raises (grain rule) |
| Shared-key match other than `instance_key` | crashes in the handler | works end to end |
| Frame-column `where` operators | equality and membership only | full operator set |
| Join policy | inner only, implicit | `inner` default, `left` opt-in |
| Key names differ across sides | impossible | explicit join, both key columns kept |
| Null annotation key | matched null to null | dropped before the merge |
| Key dtype mismatch | silent empty frame | promoted, or refused with an error |
| `mask=` on engine, query, and tables handler | accepted | removed |
| `Join.is_bound` | property | renamed `is_resolved` |

### Error families

| Family | Base | Home | Cases |
|---|---|---|---|
| `JoinResolutionError` | `SidusValueError` | element-lookup exceptions | `AMBIGUOUS_KEYS`, `LEFT_KEY_MISSING`, `RIGHT_KEY_MISSING`, `INSTANCE_KEY_MISMATCH` |
| `QueryCoordinationError` | `SidusValueError` | query exceptions | `UNRESOLVED_JOIN`, `SIDE_CONTRACT`, `CROSS_RELATION_PREDICATE`, `MERGE_UNSUPPORTED`, `TABLE_ENGINE_MISSING`, `KEY_MISSING`, `INSTANCE_KEY_MISMATCH`, `GRAIN_FINER_THAN_BINDING`, `GRAIN_VIOLATED` |
| `MergeKeyTypeError` | `SidusTypeError` | query exceptions | incompatible key dtypes |
| `CompileError` (existing) | `SidusValueError` | query exceptions | gains the geometry-predicate refusal |

All follow the log-then-raise pattern; each new family is exported from the exceptions
package beside its siblings.

## Testing Decisions

A good test asserts externally observable behavior through the seam that owns it: the
frame or relation that comes back, its columns, dtypes, and row count, laziness as a
property of the returned object, and the exception plus a distinctive part of its message
(`pytest.raises(<Error>, match=...)`). Expected values come from a worked example, never
from re-running the code's own arithmetic. Each entry point is tested for its own delta
only: the coordinator's matrix is not re-proved through the handler, and the handler's
contract is not re-proved through plotting.

Seams under test, in dependency order (each pre-agreed in the ticket named):

1. **Join IR** (ticket 01): node construction, validators, serialization round-trip,
   `is_resolved`, the `dsl.join` factory. Prior art: the expression and DSL test modules.
2. **AnnData engine** (ticket 10): `execute`/`select_data` through the engine. The
   instance-key index tests become tests of `CompiledExpr.instance_key` tracking, not of
   output shape; obs index addressed by name, column-wins collision; `mask=` tests
   removed. Ticket 21: `on_region` applies a region `Where` read from the table's declared
   keys, and stands down for a table without a region key, a region the table does not
   declare, and a plan already filtering the region column. Prior art: the AnnData backend
   test module and its `adata` fixtures, and the `on_sampleid` tests.
3. **Spatial frame engine** (tickets 02, 09): a new backend test module over a
   GeoDataFrame and a multi-partition dask frame from the points factory. Obligations:
   node support and refusals (groupby, join, geometry `Where`, AnnData-only facets,
   table-addressed columns); `Agg` broadcast and one-row shapes; `axis="var"` refusal;
   `merge` column-wise semantics (one or both key columns, compound keys, annotation-wins
   collision, many-to-one); the dtype promotion table including the unknown-categories
   dask case and the `MergeKeyTypeError` refusal; laziness: a no-`Shuffle` expression walk
   over the optimized merged graph, a raising dask scheduler around `merge`, output
   npartitions preserved.
4. **Coordinator** (tickets 04, 06, 10): a new coordinator test module with real engines
   over small frames and tables. Obligations: uniform entry (join-free and joined); side
   contract, cross-relation refusal, `table_engine=None` with a Join, missing
   `SupportsMerge`, missing key at runtime, unresolved join; binding-key projection and
   the alias case; grain assertion verification (`str` and `tuple`); and the nine grain
   obligations: duplicate binding raises for `inner` and `left`; compound bindings check
   the tuple; a one-row-per-key `Where` passes; `GRAIN_FINER_THAN_BINDING` names table,
   grain, binding, count, example key and the three remedies while `GRAIN_VIOLATED` names
   the sample restriction or "none"; null annotation keys drop before check and merge
   while frame-side nulls drop under `inner` and keep null labels under `left`; a
   where-only side on a finer-grained table deduplicates under both policies; a dask frame
   plus a duplicate relation raises before any compute (raising scheduler around
   `execute`); a dask annotation relation is computed exactly once and the frame never.
   Ticket 21: the region restriction precedes the null drop and the grain check; the
   message clause for each combination of sample and region applied; a region passed with
   a join-free plan is ignored.
5. **Resolver** (ticket 05): through element resolution on the annotated-parser test
   classes, including the misaligned fixture whose table and shapes do not line up.
   Obligations: every match class proposes its binding; the compound carve-out; the
   `EXPLICIT` class; fill-never-override; table-side columns ⇔ Join and `how` without a
   table resolving to `join=None`; the four `JoinResolutionError` cases by message.
6. **Handler** (tickets 06, 07, 09): the annotated handler test module, end to end through
   `ShapesHandler.get_shape` and `PointsHandler.get_points_table`. Obligations: the output
   contract deltas (NaN rows kept, dtypes preserved, key columns, row order, frame-side
   duplicates); one end-to-end on the shared-key fixture scenario proving the live
   declared-keys read; end-to-end laziness on the multi-partition points factory with a
   resolved table under a raising scheduler. Ticket 21: a two-region table from the
   factories, pinning that disjoint ids overlapping the element's own leave the other
   region's cells unmatched, and that ids reused across regions annotate cleanly.
7. **Renderer** (ticket 11): the shapes renderer factory tests. Obligations: a frame keyed
   `spot_id` joined to `cell_id` under a differing-name Join resolves the spots style; a
   where-only joined `lname` does not trigger the annotation default column.

Fixtures and doubles: real SpatialData built by the test factories and the shared `sdata`
fixture; the misaligned-table fixture from the request-parser tests for shared-key
scenarios; `create_points` with `npartitions > 1` for dask paths; fakes handed to the
coordinator only where an engine protocol is the subject. Laziness is asserted with a
raising dask scheduler or a spy on `compute`, per the pytest conventions' mocking guide.
Warnings are errors throughout.

## Out of Scope

- `join=`/`how=` parameters on external module signatures (handlers, plotting, analysis
  entry points); a post-effort follow-up.
- A SQL adapter (a real SQL-backed engine and parser-hook wiring); the design keeps the
  seam open descriptively only.
- Bbox or spatial-predicate compilation into the spatial frame engine; bbox filtering stays
  handler-side.
- Cross-relation predicates (a `Where` comparing a frame column against a table-side
  expression); refused in V1 splitting.
- A public helper that completes a prebuilt Query's join against an sdata without running
  the elements resolver.
- Renaming `get_annotated_table` / `get_points_table(s)` to glossary-conforming names; a
  deprecation-cycle follow-up.
- Drawing unmatched rows of a `left` join in a missing color.
- An `all`-semantics reduction for a where-only side on a finer-grained table, in-query
  re-graining via `groupby`, and a lazy grain check for a future dask annotation engine.
- A benchmark gate or a 100M-point scale probe.

## Further Notes

- Names fixed at assembly: the capability protocol is `SupportsMerge`; the engine-level
  merge-input family is `MergeKeyTypeError`; the grain messages are
  `GRAIN_FINER_THAN_BINDING` and `GRAIN_VIOLATED`; the resolver's match artifact is named
  for the glossary term, `AnnotationMatch` (class plus key pair).
- Glossary conformance: the glossary avoids "frame engine" in favor of "spatial frame
  engine"; earlier tickets use the short form, this spec does not. "Elements spine" was
  adopted during ticket 01 and is used here.
- ADRs: 0007 (resolved joins are proposals), 0008 (the annotation side is the broadcast
  side), 0009 (relations carry their binding key; engines label nothing), 0010 (the grain
  rule is a property of the annotation relation). ADRs 0001–0004 continue to constrain
  query semantics.
- Breaking changes, all pre-release: `Join.is_bound` → `is_resolved`; `dsl.join`
  parameter order; `mask=` removed from `TablesHandler.get_data`.
- Baseline facts (ticket 03) were probed at commit 83e2889 with pandas 3.0.5, dask
  2026.7.1, geopandas 1.1.4, spatialdata 0.8.0.
- Decision tickets 01–11 occupy the issues directory; implementation tickets continue
  the numbering.

## Comments
