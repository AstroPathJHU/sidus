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

### Post-refactor defect sweep (2026-08-26)

Verified against the working tree with targeted pytest and fixture-backed probes.

**Fixed since.** Two `self.<attr>` typos left by the refactor —
`GeomStyle.to_edge_kwargs` (broke every polygon render without a colour column) and
`PlotContext.update_spatial_context` (broke `show(bbox=...)` and
`show(coordinate_system=...)`) — were fixed by Ben in `94d5ed2`, which also removed the
dead `SpatialPlot._clear_renderers`. The stale private-seam test
`test_skips_boundaries_when_all_geometries_are_points` was updated to the new
`_column_boundaries(data, groups, span)` signature. `tests/plotting` is green (241).

**Withdrawn, not a defect.** The points empty-selection warning is deliberately gone
(Ben, 2026-08-26) — one renderer contract, not two; see ticket 11's comment. Its test
was renamed to drop the "and warns" claim and `WARN.EMPTY_SELECTION` was deleted from
`src/sidus/logging/_log_constants.py`.

**Open defects**, all on the resolved-context lifecycle and all recorded with probe
evidence and fix seams on
`../renderer-lifecycle-fixes/issues/02-bbox-delta-viewport-invalidation.md`:
clearing `context.bbox` restores the stale cached bounds; clearing
`context.coordinate_system` leaves it `None` permanently and then crashes shapes and
points rendering; clearing `plot_context.context` is order-dependent; a first
`show(bbox=...)` discards the constructor's coordinate system and scale; and deliberate
bbox / coordinate-system updates never invalidate the viewport-dependent image and
labels renderers.

**Coverage restored and widened.** `test_should_place_canvas_row_zero_at_ymin_for_origin`
had been deleted with `compute_canvas_size`. ADR 0006 is now pinned as a whole by
`tests/plotting/_spatial/test__shapes_render.py::TestDatashaderCanvasDerivesFromElement`:
the canvas aggregates over the element's extent and is sized from the element's aspect,
the raster is placed into the viewport through its imshow extent, row 0 is ymin for both
origins, the cached element extent never becomes the plot bbox, and the repr's
canvas-size line stays a viewport estimate. Each test gives the element a `0..256`
extent inside a `x 0..8` by `y 0..2` viewport so element-derived and viewport-derived
canvases cannot be confused; all seven fail if `_get_canvas` is made viewport-derived.

**Dead branch.** `DatashaderRender._get_canvas`'s `n_points == 0` short-circuit is
unreachable from the layer path now that `PointsLayer._get_renderers` gates on the
same count.

**Undecided behaviour change.** Element parsing now calls `_validate_coordinate_system`
for every non-table element (`tools/elements/_request_parsers.py`). The user-visible
effect — an element absent from the requested coordinate system is rejected — is
pinned as of 2026-08-26 in
`tests/plotting/test_spatial_plots.py::TestSpatialPlotResolvedContext`, but the error
surfaced is the resolver's generic "could not find any matching elements", which does
not name the coordinate system as the cause.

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
