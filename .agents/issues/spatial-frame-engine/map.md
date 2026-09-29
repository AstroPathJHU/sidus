# Map: Spatial Frame Engine

Label: wayfinder:map

## Destination

A locked design for converting `AnnotatedHandler` to run through the query-engine seam:
the relation-bearing `Join` IR (per the seed spec), resolver join synthesis, a
coordinator above the engines, and a spatial frame engine for GeoDataFrame / dask
DataFrame relations owning join execution and frame-column `Where` filtering. Done
means: an updated authoritative spec plus implementation tickets ready to hand to build
sessions — no execution happens in this map.

## Notes

- Seed spec: `.agents/issues/spatial-frame-engine/annotated-updates.md`. It is **authoritative** over the landed
  `Join` expr (`src/sidus/tools/query/_expr.py`): the landed node keeps Column-valued
  `left`/`right` (no relation nodes — the spatial side stays contextual, attached via
  the elements spine) and gains `left_on`/`right_on` alignment keys. Policy-only
  `Join(how=...)` is the durable implicit-join spelling the resolver completes in
  place (corrected during ticket 01; earlier "user grammar the resolver replaces"
  wording was wrong).
- Standing decisions from charting (2026-08-25):
  - Frame engine owns join execution plus frame-column `Where` filtering (replacing
    `_query_anno_table_where`); bbox filtering stays handler-side.
  - V1 join policies: `inner` (default, preserving today's assign-then-dropna
    semantics) and `left`. Both are the minimum of the initial version.
  - SQL appears in the design descriptively only; no SQL adapter in this effort.
- Skills: HITL tickets call `grilling` + `domain-modeling`; consult `codebase-design`
  for seam/interface decisions; `fixture-backed-probe-runs` for probe tasks;
  `sidus-dataflow-management` and `writing-for-agents` when assembling the final spec.
- Key code: `src/sidus/tools/query/` (IR, parser, compiler, engine protocol under
  `backends/`), `src/sidus/tools/handlers/_annotated.py`,
  `src/sidus/tools/handlers/_tables.py`, `src/sidus/tools/elements/_request_parsers.py`
  (table resolution / key matching).
- ADRs 0001–0004 (`.agents/docs/adr/`) constrain query semantics: loose sampleid,
  scalar/2-D mask contract, either-or raw-grammar-vs-prebuilt-IR, ragged option types
  with explicit reductions.
- Glossary: `.agents/CONTEXT.md` (seeded by this effort's charting session).

## Decisions so far

- [Join relation vocabulary](issues/01-join-relation-vocabulary.md): `Join` stays a
  serializable five-field pydantic node — `Projection`-valued `left`/`right`
  (evaluation + table reference), `str | tuple` `left_on`/`right_on` (explicit
  binding), `how` — with the spatial side contextual via the elements spine. The
  resolver derives missing keys from `instance_key` and writes them into `_on`, so
  implicit (including joinless two-projection queries) and explicit joins converge;
  `is_bound` → `is_resolved`.
- [Probe current annotation behavior](issues/03-probe-current-annotation-behavior.md):
  the compatibility baseline is pandas-only — the dask points path fails before any
  join whenever a table resolves (`Index.notna`, dask-expr `isin`, and `.loc` setitem
  all unsupported), leaving only the table-less lazy path to keep lazy. The pandas
  path is inner-join-on-annotation plus drop-null-labels (matched-but-NaN rows also
  drop), preserves annotation row order and the former index as a column (fresh
  RangeIndex out, int→float label coercion), raises on annotation-side duplicate
  keys but silently last-write-wins on table-side duplicates; plotting consumes the
  result by column name only.
- [Frame engine interface](issues/02-frame-engine-interface.md): one
  `SpatialFrameEngine` over both frame types (pandas API; laziness on dask is an
  interface guarantee), pinning `axis="obs"` as the row/instance axis;
  `CompiledExpr`-closure compiler supporting every node but `groupby`/`Join`, with
  strict compile errors (no silent skips) and geometry refused in `Where`; join
  execution via a narrow `SupportsMerge.merge(other, on, how)` capability the
  coordinator invokes; results index-labeled by join key, merges column-wise;
  `on_sampleid` pass-through with no single-sample invariant.
- [Coordinator interface](issues/04-coordinator-interface.md): `QueryCoordinator`
  (`tools/query/_coordinator.py`, exported) built with the two engines, one
  `execute(plan, sampleid=None)` method returning the merged spatial frame — the
  uniform entry for join-free and joined plans. Fixed validated side contract
  (left=frame, right=annotation), AND-partition `Where` splitting with cross-relation
  refusal, whole-frame return semantics, key-column projection for where-only
  annotation sides, in-memory `isin` pushdown as an IR rewrite (dask skips it),
  `SupportsMerge` extended to `merge(other, on, how, data=None)` with annotation-wins
  collisions inside the engine, `right_on`-label validation, and one
  `QueryCoordinationError` family for the five contract violations.

## Not yet specified

- Downstream plotting integration: how `SpatialPlot`/`SubPlots` layers consume the
  converted handler output — sharpens after the handler conversion contract.

## Out of scope

- Adding `join=` / `how=` parameters to external module signatures (handlers,
  plotting, analysis entry points) — post-effort follow-up (ticket 01 decision,
  2026-08-25).
- SQL adapter implementation (a real SQL-backed engine and parser-hook wiring, e.g.
  `astropathpy-db`). The design keeps the seam open descriptively only (charting
  decision, 2026-08-25).
- Bbox / spatial-predicate compilation into the frame engine; bbox filtering stays
  handler-side this effort (charting decision, 2026-08-25).
- Cross-relation predicates (a `Where` comparing a frame column against a table-side
  expression, e.g. scalar injection of a table aggregate) — refused in V1 splitting;
  a future extension, not conversion work ([Coordinator
  interface](issues/04-coordinator-interface.md) decision, 2026-08-25).
- Executing the conversion itself — build work happens from the handoff tickets this
  map produces.
