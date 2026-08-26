# Repeated-show stability of shapes rendering

Type: grilling
Status: resolved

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

## Answer

Decision (Ben, 2026-08-25): make the per-render pipeline pure. The buffer half of
`resolve_geometries` becomes CoW-pure: `set_markersize` across the three-style
hierarchy (`_shapes_styles.py:323/426/462`, single production caller
`_shapes_render.py:84`) returns the frame — unchanged, or a shallow copy carrying the
buffered geometry (`data.set_geometry(...)`) — and `resolve_geometries` feeds that
return into the transform. Under pandas 3 (CoW mandatory) this duplicates no bulk
data: non-geometry columns are shared blocks, and the buffered polygon array is
allocated by `.buffer()` in either version. Steady-state memory *drops*: the
renderer's stored clone keeps compact point geometries instead of buffered polygons.
`render()` becomes idempotent; repeated `show()` is stable with no lifecycle changes.

Rejected alternatives, with reasons:

- **Full renderer clear on ehandler rebuild in `_resolve()`** — blanket invalidation
  covering two specific defects (this compounding, and 02's stale viewport caches).
  Renderer caches deliberately survive plain re-show: they are a designed feature of
  the repr/schema-preview workflow (`_SpatialPlotPrettify` reads `layer.renderers`;
  `_resolve_renderers` is the intended builder entry point for extending that).
- **Transform-first (transform points, then buffer by a scaled radius)** — the
  patched nonlinear transforms raise `NotImplementedError` on `to_affine_matrix`
  (`_spatialdata_patch.py:238,406`), forcing an affine-gated dual path; affine
  transforms are vectorized-cheap so the win only exists where the path cannot apply,
  and a scalar radius loses anisotropic fidelity. Considered and declined.
- **Buffer once at renderer construction** — superseded by purity; retains fat
  polygons on the renderer between shows.

Adjacent facts recorded: the `use_radius=False` branch mutates the *style*
(`self.markersize` ← Series) and stays as-is — render-idempotent via the
`markersize is not None` early return, and load-bearing for `to_kwargs`. Contract to
document in `show()`'s docstring at implementation: renderers snapshot element data
when first built; direct `sdata` mutation between shows is not reflected — refresh
goes through `add_*` / `update_*_style`.

Pins for the implementation hand-off (owned by `tests/plotting/test_spatial_plots.py`):
spot geometry areas stable across `show()` → `show()` (formalizing the 4.90 → 19.62 →
44.15 probe); plain re-show reuses the same renderer objects (protects the cache
feature); the ~12 `set_markersize` call sites in `test__shapes_styles.py` switch to
the returned frame. Existing clear-spy tests stand unchanged.

## Comments

- 2026-08-26 (post-implementation): the CoW-purity decision holds in the shipped
  tree and was extended to `tools.spatial._geom_to_point` (now `inplace=False` by
  default), so the datashader path no longer centroid-mutates the renderer's stored
  frame either. Two details in this ruling are now stale:
  - `_resolve_renderers` — cited here as "the intended builder entry point" for
    extending the repr/schema-preview workflow — was removed in the 2026-08-26
    refactor and replaced by an uncalled `SpatialPlot._clear_renderers`. Nothing
    builds renderers before a `show()` any more, and
    `test_pretty_repr_resolves_without_loading_image_data` now pins that a repr
    builds none. The schema-preview workflow is therefore post-show only. The
    cache-preservation argument for *not* clearing on rebuild is unaffected.
  - The `show()` snapshot-contract docstring this ruling asked for was never
    written; re-opened on `renderer-lifecycle-fixes/issues/01`.
