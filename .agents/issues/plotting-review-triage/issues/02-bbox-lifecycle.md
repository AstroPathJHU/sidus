# Auto-bbox lifecycle and renderer-cache invalidation

Type: grilling
Status: resolved

## Question

Ben's position to test: the auto bbox is owned by the element-handler context, and a
reset of the resolver + element handler is what controls it. The preliminary read
agrees for the context itself: after `add_*`, re-resolution recomputes the union bbox
correctly (probe saw the bbox widen to the new union). What did not reset: other
layers' cached renderers — `_add_layer` clears only the added layer's renderers
(`spatial_plots.py:344-358`), so an `ImageRenderer` built under the old bbox keeps its
crop and multiscale scale choice (probe: identical renderer object before/after the
bbox widened).

Decide: is a bbox change part of the context reset that should invalidate all
context-derived renderer caches (one invalidation seam at the layer/context boundary),
or is the current per-layer clearing intentional? Confirm first, in the current code,
whether `ElementResolver.resolve()` returns a fresh `SpatialContext` per call or
mutates one persistent object (`_resolver.py:88-198`) — the answer determines where
the invalidation naturally belongs.

## Answer

Confirmed fact: `ElementResolver.resolve()` returns a **fresh** `SpatialContext` per
call (`from_resolved_elements` constructs a new object, `_elements.py:615-619`,
copying only the user-supplied bbox from the resolver's persistent context). The
auto-computed union bbox lives on the resolved copy handed to `plot_context` and
never leaks back into the resolver.

Decision (Ben, 2026-08-25): **not** a full context-derived invalidation — a targeted
bbox-delta clear of the viewport-dependent layers only. In `SpatialPlot._resolve()`,
where the fresh union is computed (the only seam where a bbox change is observable),
compare the previous resolved bbox to the new one and clear the images and labels
layers on change. Same invalidation family as the figsize/dpi viewport check in
`_update_styles`, second seam location. Per-layer clearing in `_add_layer` and
`update_*_style` is intentional and retained — granular invalidation is a designed
feature of the repr/schema-preview workflow (edit the plot schema, re-inspect, then
show, without recomputing untouched layers). Historical note from Ben: shapes/points
`show` once performed the lookup itself (bbox-idempotent by default) while images
resolved through `get_image` using the bbox; the renderer-ownership move made image
caches capture the bbox, which is the real origin of this defect.

Why only images/labels — the bbox-dependency census against the current tree:

- images/labels capture crop + multiscale scale choice at construction
  (`_images.py:82-107,253`) → genuinely stale on bbox change (the probe's finding).
- shapes clones are bbox-cropped at lookup (`_annotated.py:152-164` via context-scope
  bounds precedence, `_handler_base.py:546-576`), but every reachable transition
  keeps them valid: the union bbox only widens (`add_*`), and a user-supplied bbox is
  immutable after construction — a clone cropped against the old union already holds
  everything its own elements have.
- points: the base `_filter_by_bb` is a no-op filter (`_annotated.py:38-49`), and the
  datashader canvas reads `plot_context.context.bbox` live at render
  (`_shapes_render.py:187-188`). Renderers hold the stable `plot_context` object, so
  the context swap propagates without invalidation.

Latent caveat, recorded deliberately: the shapes exemption rests on the
"bbox only widens" invariant. If a bbox-narrowing API ever appears (`set_bbox`,
zoom), shapes joins the bbox-delta set that day.

Pin for the hand-off: `add_*` widening the union bbox clears image renderers and the
re-shown extent reflects the new union.

## Comments

- 2026-08-26 (Ben, superseded): this ruling was a misread of Ben's position and the
  bbox-delta clear it specifies was never implemented. The shipped design instead
  makes the resolved `SpatialContext` the single owner of a plot's spatial extent,
  managed by the element handler: `SpatialPlot._resolve()` pushes its
  `PlotContext.context` back into the resolver and builds every `ElementHandler`
  against that same object, so bounds caching and coordinate-system invalidation live
  on the context rather than in the plotting module. The confirmed fact recorded above
  — that `resolve()` returns a fresh `SpatialContext` per call — is still true of the
  resolver, but no longer describes the plot path, which deliberately reuses one.
  Consequence to note when reading this ticket's census: with the context reused, the
  auto bbox is frozen after the first `show()`, so the images/labels staleness this
  ruling was written to fix cannot occur — and neither can the widening it assumed.
  Live design, criteria, and open decisions:
  `../../renderer-lifecycle-fixes/issues/02-bbox-delta-viewport-invalidation.md`.
