# Repeated-show stability of shapes rendering

Type: grilling
Status: open

## Question

Plain `show()` → `show()` on the same `SpatialPlot` compounds spot geometry buffering.
Mechanism to confirm live, then decide the owning seam:

- `SpatialLayer.get_renderers` caches renderers across shows
  (`_spatial_layers.py:73-76`); a plain re-show clears nothing (resets run only on
  `update_*_style`, `add_*`, figsize/dpi changes, or a new `ax`).
- Each `render()` calls `ShapesGeomRender.resolve_geometries`
  (`_shapes_render.py:82-88`), which calls `style.set_markersize(self.data)`; with
  `use_radius=True` and `markersize=None` this buffers the renderer's stored frame
  **in place** (`_shapes_styles.py:418-424`), so a second render buffers
  already-buffered polygons.
- The stored frame is a clone (`_get_shape_key` returns `ganno.copy()`,
  `_shapes_render.py:372-373`) — original handler/sdata frames are NOT modified;
  the coordinate transform half is already pure (returns a new frame).
- Probe evidence (2026-08-25 session): `mock_sdata_spots` spot areas
  4.90 → 19.62 → 44.15 over three shows.

Ben's position to test: the `_resolve` / `_resolve_renderers` touch points make
iteration stable, and internal seams must not modify original data. The open decision:
the buffering half of `resolve_geometries` mutates the renderer's cached input, so
`render()` is not idempotent — should the fix make the per-render pipeline pure
(buffer the per-render frame the way the transform half already does), or buffer once
at renderer construction? Root cause only; no per-call guards downstream.

## Comments
