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

- Seed spec: `.agents/annotated-updates.md`. It is **authoritative** over the landed
  `Join` expr (`src/sidus/tools/query/_expr.py`): the landed key-Column node migrates
  to the four-field relation form (`left`/`left_on`/`right`/`right_on`/`how`), with
  `how=` / policy-only joins surviving only as user grammar the resolver replaces.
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

(none yet)

## Not yet specified

- Performance semantics of dask-side joins at 100M-cell scale (shuffle vs broadcast,
  index strategy, laziness guarantees) — sharpens after the frame-engine interface
  settles.
- Execution ordering between handler-side bbox filtering and engine-side predicates
  (correctness and cost interplay) — sharpens with the handler conversion contract.
- Downstream plotting integration: how `SpatialPlot`/`SubPlots` layers consume the
  converted handler output — sharpens after the handler conversion contract.

## Out of scope

- SQL adapter implementation (a real SQL-backed engine and parser-hook wiring, e.g.
  `astropathpy-db`). The design keeps the seam open descriptively only (charting
  decision, 2026-08-25).
- Bbox / spatial-predicate compilation into the frame engine; bbox filtering stays
  handler-side this effort (charting decision, 2026-08-25).
- Executing the conversion itself — build work happens from the handoff tickets this
  map produces.
