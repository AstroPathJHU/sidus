# Auto-bbox lifecycle and renderer-cache invalidation

Type: grilling
Status: open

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

## Comments
