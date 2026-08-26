# Spatial plotting review triage — map

Label: wayfinder:map

## Destination

Every proposed change from the 2026-08-25 three-axis review of
`src/sidus/plotting/_spatial/` and `spatial_plots.py` is either (a) verified as a real
defect against the current code with its root cause located, ready to implement, or
(b) explicitly dropped as superfluous — each recorded as a closed decision ticket.
Implementation of the accepted fixes is a hand-off beyond this map.

## Notes

- Decisions are made with Ben (HITL); verification probes inside a ticket session run
  AFK first, then the decision is discussed with the evidence in hand.
- Root causes only: locate the seam a defect originates at; no downstream guards or
  compensating checks for upstream problems.
- Absence of behaviour is presumed intentional; only behaviours verified defective
  against the current working tree count as defects.
- Do not consult or cite the deleted spatial-plots ledger; all evidence is re-derived
  live against the working tree.
- Skills to consult per ticket: `diagnosing-bugs`, `fixture-backed-probe-runs`
  (probes without committing files), `sidus-spatial-coordinate-systems`
  (bbox/transform tickets), `sidus-exception` (exception-style ticket).
- Every verification command goes through `uv run`; warnings are errors in pytest.
- Exception to plan-only (Ben, 2026-08-25): ticket 09 items 5 and 6 are implemented
  inside the ticket session rather than handed off.

## Decisions so far

- [Eager entry validation of backend kwargs](issues/10-entry-validation.md): not
  wanted — backends raise their own errors; findings premised on entry validation are
  superfluous.
- [Repeated-show stability](issues/01-repeated-show-stability.md): fix is CoW-pure
  buffering — `set_markersize` returns the frame instead of mutating the renderer's
  cached clone; `render()` becomes idempotent. Full renderer clear on ehandler
  rebuild and transform-first were considered and declined; renderer caches
  deliberately survive plain re-show (repr/schema-preview feature).
- [Auto-bbox lifecycle](issues/02-bbox-lifecycle.md): `resolve()` returns a fresh
  `SpatialContext` per call (confirmed). Fix is a targeted bbox-delta clear of the
  viewport-dependent layers (images/labels) in `SpatialPlot._resolve()`; granular
  per-layer clears are intentional and retained. Shapes are exempt only while the
  "bbox only widens" invariant holds — recorded caveat in the ticket.
- [Boundary colours agree with fill colours](issues/03-boundary-colour-agreement.md):
  real defect, confirmed live — `_column_boundaries` re-codes with
  `sorted(set(...))` over boundary-bearing geometries instead of reusing the fill's
  categorical codes; pre-ordered categoricals permute outline colours. Fix is
  reuse-the-fill's-codes plus pinning the norm to the full range; the `+0.1`
  edge-alpha nudge is dropped. Hand-off batched into a future colour-fixes effort
  with 04–06 outcomes.
- [Datashader alpha unit semantics](issues/04-datashader-alpha-units.md): real
  defect, confirmed live (`alpha=1.0` → 255, `alpha=1` → 1). Contract is value-based
  dual-unit: any value ≤ 1.0 is a fraction scaled to 0–255, values in (1, 255] are
  raw datashader units (floats cast to int); `min_alpha` follows the same rule on
  both datashader styles; outside [0, 255] raises `SidusValueError`, no clamping.
  Hand-off joins the colour-fixes effort.
- [`scheme` and discrete-column coupling](issues/06-scheme-discrete-coupling.md):
  scheme is fundamental and is redesigned, not dropped — sidus runs
  `mapclassify.classify` itself and swaps in a derived categorical class column
  before backend dispatch, so the discrete pipeline (and dask/datashader) handle it
  with no special cases. Today's path always crashes (stringified values reach
  mapclassify); left as-is until the redesign lands. Specced at
  `.agents/issues/scheme-classification/spec.md`.
- [Points element skipped when its first partition is empty](issues/11-points-empty-first-partition-skip.md):
  real defect, confirmed live — `head(n=1)` inspects only partition 0, so a
  `where`/bbox-filtered multi-partition element with an empty first partition is
  silently dropped from rendering. Fix is deleting the layer pre-check; the
  datashader render path short-circuits zero-point selections (with a sidus
  warning) at the seam where partition counts are already computed. Repaired
  predicate and threaded count declined. Hand-off joins renderer-lifecycle-fixes.
- [Structural cleanups worth doing](issues/09-structural-smells.md): items 5 and 6
  implemented in-session — `_rendered` split from a new `_resolved_consumed` flag
  (post-show repr no longer re-resolves each print), and external-axes viewport
  changes now clear image/labels renderers via `PlotContext.viewport_differs`;
  four pinning tests added. Items 1–4 ruled out of scope.
- [Per-show dask cost](issues/07-per-show-dask-cost.md): restructure accepted —
  canvas semantics (element extent, density sizing) are deliberate, recorded as
  ADR 0006; the fix is a fused first-render compute cached on the renderer plus a
  single-pass colour-column build, handed off at
  `.agents/issues/points-render-cost/` (colour ticket implemented together with
  colour-fixes). The handler's draw-order `len` is being fixed elsewhere; the
  `head(1)` empty-check defect found en route is split out as
  [ticket 11](issues/11-points-empty-first-partition-skip.md); resolve-time bounds
  evidence and a cached-bounds work item recorded on `renderer-lifecycle-fixes` 02.

## Post-implementation state (2026-08-26)

The 01/02/11 and 03 hand-offs were implemented, then reworked by Ben's bbox-lifecycle
refactor (commit `1ba6826` and follow-ups `9067f57`, `37f1669`). Each affected ticket
above carries a dated comment; the ones that change a decision recorded on this map:

- **Ticket 02's ruling is superseded.** The bbox-delta clear was a misread and never
  landed. The shipped design makes the resolved `SpatialContext` the sole owner of a
  plot's spatial extent, managed by the element handler and only read by
  `SpatialPlot`. Standing ruling recorded on
  `../renderer-lifecycle-fixes/spec.md`.
- **Ticket 01's `_resolve_renderers` reference is stale** — that entry point was
  removed, so the repr/schema-preview workflow is now post-show only.
- **Ticket 07 landed partially and early**, inside the refactor rather than through
  `points-render-cost`; the fused single-pass compute and the "repr reports the
  rendered frame" ruling are still outstanding there.
- **Structural item 2 landed after being ruled out of scope.** `bounds_to_extent`
  now takes a `BBox` argument object rather than four floats — one of the four
  structural cleanups Ben ruled beyond this effort. Recorded, not objected to; the
  Out-of-scope entry below is amended accordingly.

### Regressions found post-implementation

Verified against the working tree on 2026-08-26 (targeted pytest + fixture-backed
probes). None of these are triage decisions — they are defects the refactor
introduced, listed here because they block the pinning tests this map handed off:

1. `GeomStyle.to_edge_kwargs()` reads `self.style.edgealpha` / `.lw` / `.color` /
   `.cmap` on the style itself, which has no `.style`. Every polygon shapes render
   without a colour column raises `AttributeError`. Fix: drop the `.style`.
   Owning ticket: `../colour-fixes/issues/01-boundary-colours-reuse-fill-coding.md`.
2. `PlotContext.update_spatial_context()` reads `self._plot_context.context` on a
   `PlotContext`, which has no `_plot_context`. `show(bbox=...)` and
   `show(coordinate_system=...)` — both newly accepted kwargs — raise
   `AttributeError`. Fix: `self.context`. Owning ticket:
   `../renderer-lifecycle-fixes/issues/02-bbox-delta-viewport-invalidation.md`.
3. `tests/plotting/_spatial/test__shapes_render.py::TestShapesGeomRender::test_skips_boundaries_when_all_geometries_are_points`
   still calls `_column_boundaries(data)`; the method now takes `(data, groups, span)`.
4. `test_draws_nothing_and_warns_when_points_selection_is_empty` lost its `caplog`
   assertion but kept "and warns" in its name — vacuous. `WARN.EMPTY_SELECTION` has
   no caller in `src/`.
5. Coverage lost, not replaced: `test_should_place_canvas_row_zero_at_ymin_for_origin`
   was deleted with `compute_canvas_size`. Nothing now pins that the datashader canvas
   aggregates over ascending y while the imshow extent honours `origin` — the ADR 0006
   origin contract. `DatashaderRender._get_canvas` still implements it.
6. Dead code: `SpatialPlot._clear_renderers()` has no caller;
   `DatashaderRender._get_canvas`'s `n_points == 0` branch is unreachable from the
   layer path.

Undecided behaviour change worth a ruling, not a defect: element parsing now calls
`_validate_coordinate_system` for every non-table element
(`tools/elements/_request_parsers.py`), so a requested coordinate system missing from
an element raises at parse time. No ticket covers it and no test exercises it,
though the existing element/handler suites (276 tests) stay green.

## Not yet specified

- No outstanding fog. All identified pinning tests are specified in their tickets
  (01/02 re-show idempotence, 03 colour agreement, 04 alpha semantics, 11
  empty-selection rendering), owned by
  `tests/plotting/test_spatial_plots.py` in the hand-offs.

## Out of scope

- Implementing the accepted fixes — this map ends at decisions; execution is a
  follow-on effort (amend Notes if Ben wants fixes made inside ticket sessions).
  The 01/02/11 hand-off is ticketed at `.agents/issues/renderer-lifecycle-fixes/`; the
  03/04 fixes are specced at `.agents/issues/colour-fixes/spec.md` (06 resolved into
  its own spec, so colour-fixes covers 03/04 only). The scheme redesign is specced
  at `.agents/issues/scheme-classification/spec.md`.
- [Deterministic channel colour palettes](issues/05-channel-palette-determinism.md):
  closed out of scope — the `PYTHONHASHSEED`-dependent palette ordering originates
  upstream in shared `tools/_colors.py`, beyond this map's plotting-review
  destination; pursue as a fresh upstream effort if wanted.
- [Exception style for plotting raises](issues/08-exception-pattern.md): closed out
  of scope — migrating bare stdlib raises to the Sidus log-then-raise pattern is a
  repo-standards cleanup, not a review defect to verify; pursue as a fresh effort
  if wanted.
- Structural cleanup items 1–4 of
  [Structural cleanups worth doing](issues/09-structural-smells.md) (factory branch
  hoist, `BBox` argument object, layer dict dispatch, backend `Literal`
  deduplication): ruled beyond this effort by Ben; a fresh cleanup effort if ever
  wanted. Amended 2026-08-26: the `BBox` argument object landed anyway inside the
  bbox-lifecycle refactor (`SpatialAxes.bounds_to_extent(bbox)`); the other three
  remain out of scope.
- Labels rendering — has its own spec at `.agents/issues/labels-rendering/spec.md`.
- Tutorial/notebook and docs updates.
