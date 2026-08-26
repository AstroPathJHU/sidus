# 01: CoW-pure geometry buffering

**What to build:** Calling `show()` repeatedly on the same `SpatialPlot` renders
identical spot geometry every time. The marker-size resolution step becomes pure: it
returns the frame — unchanged, or a copy-on-write shallow copy carrying the buffered
geometry — instead of mutating the renderer's stored clone, and the geometry
resolution pipeline consumes that return. Buffering stays before the coordinate
transform (radius is in data-space units). The renderer's stored data keeps its
compact point geometries between shows. The `show()` docstring documents the snapshot
contract: renderers snapshot element data when first built; refresh goes through
`add_*` / `update_*_style`, not direct `sdata` mutation. Full decision record,
including declined alternatives, in the spec's first linked ticket.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-dataflow-management`, `sidus-documentation`

**Status:** in-progress (2026-08-26 — one criterion re-opened, see Comments)

- [x] Spot geometry areas are identical across `show()` → `show()` → `show()` on one
      `SpatialPlot` (the triage probe saw 4.90 → 19.62 → 44.15; pin it flat), pinned
      in the spatial-plots test suite.
- [x] The marker-size resolution methods across the style hierarchy return the frame;
      no style method mutates a renderer's stored frame, and the `use_radius=False`
      style-attribute branch keeps its current behavior.
- [x] A plain re-show reuses the same renderer objects — a cache-preservation pin
      protecting the repr/schema-preview feature.
- [ ] The `show()` docstring states the snapshot contract. **Not delivered** —
      re-opened 2026-08-26: no `snapshot` wording exists anywhere in
      `src/sidus/plotting/`, and the pre-refactor tree never had it either, so
      this was checked without landing rather than lost in the refactor.
- [x] Existing style tests consume the returned frame; targeted pytest and ruff pass
      warnings-clean.

## Comments

- 2026-08-26 (review of the 2026-08-26 refactor): the purity contract survived the
  refactor intact. `set_markersize` returns the frame across `GeomStyle`,
  `PointsGeomStyle`, and `CellsPointsGeomStyle`; `resolve_geometries` consumes the
  return; the renderer's stored frame keeps point geometries between shows; the
  cache-preservation pin passes. The refactor extended the same purity ruling one
  seam further, which this ticket did not ask for but is consistent with it:
  `tools.spatial._geom_to_point` flipped its default to `inplace=False` and returns
  `data.set_geometry(centroid)`, so `DatashaderRender.resolve_data_values` no longer
  centroid-mutates the renderer's stored GeoDataFrame either (pinned by
  `test_keeps_stored_polygons_when_resolving_data_values`). That edit sits in
  `src/sidus/tools/`, outside this effort's plotting seam — recorded, not objected to.
- 2026-08-26 (review): the docstring criterion above was checked but never
  implemented; it is the only outstanding item on this ticket.
