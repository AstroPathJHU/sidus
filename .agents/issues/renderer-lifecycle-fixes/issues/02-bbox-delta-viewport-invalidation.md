# 02: Bbox lifecycle owned by the element handler

**What to build:** The resolved `SpatialContext` is the one place a plot's spatial
extent lives, and the element handler is what manages it. `SpatialPlot` reads that
context; it does not compute, cache, or reconcile spatial state of its own. Concretely:
the plot resolves once, hands its `PlotContext.context` back to the resolver on every
later resolve, and constructs each `ElementHandler` against that same context object,
so bounds computed by `ElementHandler.get_global_bounds()` are cached on the context
and reused by every later resolution without a plot-side cache. Coordinate-system
changes invalidate the extent through `SpatialContext.coordinate_system`'s setter
(which clears `bbox` and `bounds`), not through plot-side bookkeeping. The only
renderer invalidation that stays in `SpatialPlot` is the viewport check
(`PlotContext.viewport_differs`, figsize/dpi/external-axes) clearing images and labels,
plus the granular per-layer clears in `_add_layer` / `update_*_style` — a designed
feature of the schema-preview workflow.

**Blocked by:** None.

**Skills:** `sidus-spatial-coordinate-systems`

**Status:** done (2026-08-26, redesigned — see Comments)

- [x] A plain re-show with an unchanged element set reuses cached renderers and
      recomputes no element bounds; pinned in the spatial-plots test suite.
- [x] Element bounds are cached on the shared resolved context, never on
      `SpatialPlot`; adding an element recomputes nothing plot-side.
- [x] Shapes and points renderers are not cleared by extent changes; the existing
      clear-spy tests pass unchanged.
- [x] The viewport (figsize / dpi / external axes) clear of images and labels is the
      only extent-adjacent invalidation `SpatialPlot` performs.
- [x] Targeted pytest and ruff pass warnings-clean.

## Contract (settled 2026-08-26)

`SpatialPlot._resolve`'s docstring is the live statement of this contract: the resolved
spatial context is *carried*, not re-resolved. The bbox is not recomputed from spatial
elements on later resolutions and the coordinate system is not re-derived for elements
already in it; re-resolving when a layer is added would be ambiguous and create
diverging paths. Changing the coordinate system or bbox after the first resolution is a
deliberate act through the update-styles path, and the context is reset by clearing
`plot_context.context` (or its `bbox` / `coordinate_system`). Elements absent from the
requested coordinate system are rejected by the resolver.

Pinned in `tests/plotting/test_spatial_plots.py::TestSpatialPlotResolvedContext`
(2026-08-26): the bbox survives `add_*`; `show(bbox=...)` replaces the extent;
`show(coordinate_system=...)` re-resolves the extent in the new system; re-requesting
the resolved system is a no-op; a missing coordinate system raises; clearing
`plot_context.context` resolves the extent again.

`.agents/CONTEXT.md`'s *Auto bbox* entry still reads "It only ever widens as elements
are added" — false under this contract. Update it to say the auto bbox is resolved once
and then carried, and that widening it is a deliberate update or a context reset.

## Bugs in the shipped workflow (found 2026-08-26, fixture-backed probes)

Each of these is a documented path that does not behave as the contract states. All are
in the plotting module or the shared context, none are pinned by a test.

1. **`context.bbox = None` does not reset the extent.** `SpatialContext.bounds` caches
   the auto union in `_bounds`, which nothing clears when `bbox` is set to `None`.
   `get_global_bounds()` returns the cached `bounds` before computing anything, so
   `_resolve` writes the *stale* union straight back into `bbox`. Probe: extent stayed
   at the original `x 0..128` after clearing `bbox` with a far-off element added.
   Fix seam: clearing `bbox` must clear `_bounds` too — the same coupling
   `coordinate_system`'s setter already implements.
2. **`context.coordinate_system = None` leaves the coordinate system `None` forever.**
   The setter correctly clears `bbox` and `bounds`, and the resolver re-derives a
   coordinate system — but `_resolve` only adopts `resolved_context` when the plot has
   no context, so the resolver's answer is discarded and the plot keeps its `None`.
   Rendering then raises `ValueError: Could not find transformation for the given
   coordinate system` from `_validate_transforms` for any shapes or points layer
   (images do not transform, which is why the failure looks intermittent).
   Fix seam: `_resolve` should take the re-derived coordinate system back from
   `resolved_context` when the carried context has none.
3. **Clearing `plot_context.context` is order-dependent.** On the first resolve the
   plot has no context, so `_resolver.context` keeps its own object; from the second
   resolve on, `_resolve` assigns the plot's context onto the resolver and the two
   alias one object. Setting `plot_context.context = None` after that leaves the
   resolver holding the old context, whose `bbox` is copied into the new resolved
   context — so the reset silently does nothing. Probe: reset works after one `show()`,
   no-ops after two. The pin added today covers the working case only.
4. **`show(bbox=...)` as the *first* show discards the constructor's context.**
   `_update_styles` runs before `_resolve`; with no context yet,
   `update_spatial_context` builds a bare `SpatialContext()`, and `_resolve` then
   assigns it over `_resolver.context` — dropping the `coordinate_system`, `scale`, and
   any bbox that `ElementResolver.from_inputs` had resolved. Probe:
   `SpatialPlot(..., coordinate_system="zoomed").show(bbox=...)` resolves with
   `coordinate_system=None`, silently plotting in the wrong system.
5. **Deliberate extent updates do not invalidate viewport-dependent renderers.**
   Image and labels renderers capture their crop and multiscale scale choice at
   construction. `viewport_differs` keys only on figsize/dpi/external axes, so
   `show(bbox=...)` and `show(coordinate_system=...)` reuse them. Probe: after
   `show(bbox=(0, 32, 0, 16))` the axes limits narrow to `x 0..16` while the image is
   still drawn at its original `-0.5..127.5` extent — the old raster, merely clipped,
   at the old scale level. This is the bbox-delta clear the superseded triage ruling
   asked for, now needed on the *deliberate update* path rather than on `add_*`.

## Comments

- 2026-08-25 (Reviewed by Ben): This ticket was hijacked by the ticket 07
  agent updates. The SpatialPlot should never cache bounds on itself. It does not manage
  coordinate systems it reads them. The element handler manages coordiante systems
  do not add context managers for the plotting axis to anything in the plotting
  module. This was an agent failure, I explicitly told the agent not to add this
  langugage to the ticket and it was added anyway. It took my acceptance of the
  bounds being recomputed as an action item to change what existed vs. an acceptance
  that the behavior was in fact desired.
- 2026-08-26 (Ben, refactor): the ticket above is rewritten to the design that
  actually landed. The previous text — a bbox-delta clear in `SpatialPlot._resolve()`
  plus a `SpatialPlot`-owned bounds cache keyed by `(element_id, coordinate_system)` —
  was the misread ruling and is withdrawn, not merely reworded. Context ownership
  moved to the shared `SpatialContext` instead: `_resolve()` pushes
  `PlotContext.context` back into the resolver and builds the handler against it, so
  caching and coordinate-system invalidation live on the context object. The triage
  ticket's premise that `resolve()` returns a fresh context per call no longer
  describes the plot path — the plot deliberately reuses one.
- 2026-08-26 (review): `SpatialPlot._clear_renderers()` is dead code — it replaced
  the removed `_resolve_renderers()` but nothing calls it. Either wire it to a real
  invalidation seam or delete it.
