# Dask merge execution strategy

Type: grilling
Status: resolved
Blocked by: 04

## Question

How does `SpatialFrameEngine.merge` execute against dask frames at 100M-cell scale?
The frame engine interface fixes the constraints — column-wise merges, index labeling
without global shuffles, results lazy for dask input — and this ticket decides the
execution strategy under them:

- Shuffle vs broadcast joins when the annotation side is in-memory (AnnData-derived)
  versus large; partition/divisions assumptions on the frame side.
- What the coordinator materializes when crossing engines (mask labels, key columns)
  and what stays lazy end to end.
- Where the guarantees are stated in the spec, and what the implementation tickets
  must verify (probe or benchmark, per `fixture-backed-probe-runs`).

Note (from [Coordinator interface](04-coordinator-interface.md), 2026-08-25): the
capability is now `merge(other, on, how, data=None)` — the coordinator passes the
filtered frame sub-plan result as `data`, so the dask strategy must handle merging
onto a lazily filtered frame, not only the engine's raw frame. The coordinator's
annotation-read pushdown (an `isin` `Where` rewrite from frame key values) is
**skipped for dask frames** to preserve the laziness guarantee; whether a lazy
pushdown variant is worth having is this ticket's call.

Note (from [Handler conversion contract](07-handler-conversion-contract.md), 2026-10-06):
the annotated dask path is in scope with the handler contract fixed — the merged result
is a lazy dask frame, the handler never computes, `_reset_index` stays lazy, and row
order is unspecified (partition order preserved where the strategy allows). The
strategy must support many-to-one merges (frame-side duplicate keys) onto a lazily
filtered `data`, and must surface both key columns when `left_on` ≠ `right_on`.

## Answer

Resolved 2026-10-06 (grilling rounds 1–2). ADR 0008.

### Execution

- `SpatialFrameEngine.merge(other, on, how, data=None)` is a two-branch dispatcher over
  **one pure pandas chunk function** `_merge_chunk(frame, other, left_on, right_on, how)`.
  An in-memory frame calls the chunk directly; a dask frame runs
  `data.map_partitions(_merge_chunk, <other key>, ..., meta=<explicit>)`. The explicit
  `map_partitions` makes the no-shuffle property a code fact rather than an optimizer
  heuristic (the probe confirmed `dd.merge` with a pandas right side also lowers
  shuffle-free, but that path was not chosen). Still one engine, no per-frame adapters;
  compiled `Where`/projection closures stay single-path pandas API.
- Chunk responsibilities (frame side, all pandas): promote the frame index to a column
  when `left_on` names it; drop annotation-wins collisions (ticket 04); cast the frame
  key to the promoted dtype; `frame.merge(other, left_on=, right_on=, how=)` in method
  form so a GeoDataFrame keeps its class (probed). Annotation-side preparation runs once
  outside the chunk: Series → one-column frame, `reset_index()` so `right_on` is the
  former index name(s), cast to the promoted dtype.
- **Always column-wise.** Both keys are columns at merge time; never `set_index`, never
  `left_index`/`right_index` flags. Ticket 07's key-column rule (one column when names
  match, both when they differ; compound keys as lists) falls out of pandas with no
  special casing. Ticket 02's frame-side "results index-labeled by the join key" is
  softened to "key addressable by name (column or index name)"; physical index labeling
  is the AnnData engine's convention only. The handler's `_reset_index` tail stays for
  the join-free path.
- **`other` contract**: `pd.Series | pd.DataFrame | dd.Series | dd.DataFrame`,
  index-labeled by `right_on`. Carried into the graph as **one `Delayed` key**:
  `dask.delayed(other)` for pandas, `other.repartition(npartitions=1).to_delayed()[0]`
  for dask (lazy concat of the annotation side, computed once at graph execution). Never
  a literal argument (embedded per partition task; serialized per task under the
  distributed scheduler). Explicit meta is mandatory (inference raises with a `Delayed`
  arg), built by running the chunk on `data._meta` and an empty prepared `other`.
- **In-memory frame + dask `other`**: the pandas branch computes `other` and calls the
  chunk; output type follows `data`.
- **Key dtype alignment**: promote both keys to their common dtype (int32/int64 → int64;
  string variants → one string dtype; a non-categorical annotation key → the frame's
  known categorical dtype). Annotation side cast eagerly (a lazy `astype` for a dask
  `other`, dtype read from `other._meta`), frame side cast lazily inside the chunk. No
  promotion (int vs str) → refuse. Rationale: dask warns on *any* key dtype difference,
  int32/int64 included, which is an error under the warnings policy; the baseline pandas
  path yielded a silent empty frame on a mismatch. The implementation ticket pins the
  promotion table with tests, including the unknown-categories dask case.
- **Errors**: one engine-level `SidusTypeError` family for merge-input violations in
  `logging.exceptions._query`, sibling to `CompileError`, log-then-raise with ClassVar
  messages on the engine. Single V1 case: incompatible key dtypes. Name final at spec
  assembly.
- **Output shape (dask)**: npartitions preserved, divisions unknown, per-partition
  RangeIndex (index unspecified, per ticket 07), left row order kept within partitions,
  no repartition inside the engine. No partition/division assumptions: Xenium parquet
  frames have unknown divisions, `from_pandas` frames known; neither matters.

### Laziness and the no-compute rule

- On dask input neither the coordinator nor the engine ever triggers a compute on the
  frame side: `left_on` presence is validated from metadata (`columns` / `index.name`);
  value-level checks under ADR 0007 (row compatibility, grain uniqueness) run on the
  annotation side only. [Grain rule enforcement](06-grain-rule-enforcement.md) inherits
  this: it cannot inspect frame key values on dask.
- **No lazy pushdown variant.** Any pushdown materializes the frame key set (a full
  column scan). The in-memory `isin` rewrite (ticket 04) stays in-memory-only; the
  annotation side is already in memory and sample-restricted, and the per-partition
  merge restricts it anyway.
- ADR 0008 records the stance: the annotation side is the broadcast side of a frame
  merge; a large annotation relation is the annotation engine's problem to reduce.
- **Re-execution cost** ([Renderer consumption of annotated
  frames](11-renderer-consumption.md), resolved concurrently 2026-10-06): the renderer
  re-executes the handler graph three to four times per draw with no `persist()`. The
  strategy is cheap to re-execute by construction: no shuffle, one per-partition pandas
  merge, and `other` as one graph key (a pandas `other` costs nothing to re-run; a dask
  `other` re-runs its one-partition concat, bounded by cell count).

### Spec placement and verification

- Spec: a "Dask execution" subsection under the frame engine holding the above plus the
  output-shape facts; ticket 02's wording amendment; ADR 0008 referenced.
- Implementation-ticket obligations: (1) no-`Shuffle` expr-walk test over
  `merged.optimize().expr`; (2) a raising dask scheduler installed around the handler
  call (the no-compute guard); (3) end-to-end laziness through
  `PointsHandler.get_points_table` on the multi-partition points factory with a resolved
  table; (4) a dask-`other` laziness test for both policies. **No benchmark gate**: the
  microbench shows per-partition cost is trivial; a scale probe on real 100M-point data
  is an optional follow-up.

### Facts grounding the decision

Probed 2026-10-06 (dask 2026.7.1, pandas 3.0.5, geopandas 1.1.4), scratch scripts under
the session scratchpad:

- `dd.merge(dask, pandas, how=inner|left)` lowers to a fused blockwise op; no shuffle.
  Output: npartitions preserved, divisions unknown, per-partition RangeIndex, left order
  kept within partitions; `left_on != right_on` keeps both columns; many-to-one works;
  `reset_index`/`.loc[mask]`/`drop` all lazy.
- dask-dask `merge` shuffles by default; `broadcast=True` is shuffle-free for `inner`
  and shuffles only the small side for `left`.
- Literal pandas arg to `map_partitions`: referenced by every partition task;
  `dask.delayed(other)`: one graph key; `repartition(1).to_delayed()[0]` on a dask
  `other`: one lazy key, no frame shuffle, both policies. Meta inference with a
  `Delayed` arg raises `NotImplementedError`.
- Key dtype mismatch (int/str, category/str, int32/int64) → dask `UserWarning`;
  matching dtypes (int/int, str/str, category/same category dtype) merge cleanly.
- Per-partition cost: 8 partitions × 125k rows against a 2M-row annotation, 0.34 s
  total; `merge(on)`, `join(on, indexed other)`, and `merge(right_index)` tie.
- Real loaders: Xenium `cell_id` comes straight from parquet (string-like), AstroPath
  `cellid` is object; `PointsModel.parse` categorizes only `feature_key`.

## Comments

Grilling round 1 (2026-10-06) settled column-wise promotion (Q3), dtype promotion with
cross-kind refusal (Q4), no lazy pushdown (Q5), the no-compute rule and its reach into
ticket 06 (Q6), and spec placement plus the three laziness tests with no benchmark gate
(Q7). Two user choices against the recommendation: an explicit `map_partitions` branch
over relying on `dd.merge`'s blockwise lowering (Q1b), and accepting a dask `other`
rather than refusing it (Q2).

Round 2 followed from those: `other` rides as one `Delayed` key for pandas and dask
alike (Q8), an in-memory frame computes a dask `other` and keeps its output type (Q9),
one pure pandas chunk function with the dask branch as carriage plus explicit meta
(Q10), the merge-input error family kept with one V1 case (Q11), and ADR 0008 (Q12).

[Engine output labeling by binding key](10-engine-output-labeling.md) (2026-10-06; ADR
0009) amends the handoff, not the execution: `other` arrives as a
`pd.DataFrame | dd.DataFrame` already carrying `right_on` as column(s), and the
signature is `merge(other, left_on, right_on, how, data=None)`. The annotation-side
preparation drops its `reset_index()` step and Series acceptance (the coordinator hands
a frame); the eager key-dtype cast targets the `right_on` column(s). The chunk function,
`Delayed` carriage, explicit meta, dtype promotion, and every laziness guarantee stand.

[Grain rule enforcement](06-grain-rule-enforcement.md) (2026-10-06; ADR 0010): the grain
check needs annotation key values, so the coordinator **materializes a dask annotation
relation once** and `SupportsMerge.merge` narrows to `other: pd.DataFrame`. The dask-`other`
branch (`repartition(npartitions=1).to_delayed()[0]`, the lazy `astype` from `other._meta`,
meta built from a dask `other`) is removed; `other` still rides into `map_partitions` as
one `dask.delayed(other)` key, and the eager key cast targets the pandas column. Test (4)
moves to the coordinator as "a dask annotation relation is computed exactly once and the
frame never is". Tests (1)–(3), the chunk function, explicit meta, dtype promotion, the
no-compute rule on the frame side and ADR 0008 are untouched. V1's AnnData engine returns
pandas, so no compute is introduced in V1.
