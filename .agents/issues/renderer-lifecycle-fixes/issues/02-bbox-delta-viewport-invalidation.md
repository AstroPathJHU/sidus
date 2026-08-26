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

## Open decisions (2026-08-26)

1. **Does the auto bbox still widen after `add_*`?** It does not. Once the first
   `show()` writes the auto union into `context.bbox`, `get_global_bounds()` returns
   it by precedence forever, so an element added afterwards is drawn outside the
   view and `ehandler.get_global_bounds()` reports the old union (probe, 2026-08-26:
   image plot at `x 0..128`, `add_shapes` of geometries at `x 500..620`, extent
   unchanged). `test_does_not_rebuild_image_renderers_when_added_element_is_not_the_same`
   pins this as intended. Ben to rule: is a frozen viewport the contract, or should
   the union recompute? If it should recompute, the natural seam stays handler-side —
   the auto union belongs in `context.bounds` (the auto slot) rather than
   `context.bbox` (the user slot), with `PlotContext.set_axes_extent` reading
   `context.bounds`, and `_add_layer` dropping the cached auto bounds so the handler
   recomputes them. That keeps the invalidation on the context, not in `SpatialPlot`.
2. **`.agents/CONTEXT.md` "Auto bbox" is stale either way.** It reads "It only ever
   widens as elements are added"; today it never widens. Update the entry once
   decision 1 lands.
3. **The bbox-delta clear was dropped.** No previous-bbox comparison exists in
   `_resolve()`. It is unnecessary while the bbox is frozen (image renderers can
   never go stale), so this is consistent — but it becomes required again if
   decision 1 restores widening.

4. **`show(bbox=...)` / `show(coordinate_system=...)` are broken.**
   `_update_styles` now forwards both to `PlotContext.update_spatial_context`, which
   reads `self._plot_context.context` — but `self` *is* the `PlotContext` and has no
   `_plot_context`. Both calls raise `AttributeError` (probe, 2026-08-26). Fix is
   `self.context`; the guard `if bbox is None and coordinate_system is None: return`
   is why no existing test catches it. Once fixed, the coordinate-system path is
   already correct by design: `SpatialContext.coordinate_system`'s setter clears
   `bbox` and `bounds`, so the next resolve recomputes the extent from the handler —
   the invalidation lives on the context, as the standing ruling requires.
5. **The new `show()` kwargs are undocumented.** `bbox` and `coordinate_system` are
   now accepted by `show()` via `**kwargs`, but neither `show()`'s docstring nor the
   class docstring says they can be updated after construction. They are the public
   face of this whole redesign — document them with the rest of the fix.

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
