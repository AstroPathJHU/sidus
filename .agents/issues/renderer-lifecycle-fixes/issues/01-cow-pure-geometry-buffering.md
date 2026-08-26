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

**Status:** done (2026-08-25)

- [x] Spot geometry areas are identical across `show()` → `show()` → `show()` on one
      `SpatialPlot` (the triage probe saw 4.90 → 19.62 → 44.15; pin it flat), pinned
      in the spatial-plots test suite.
- [x] The marker-size resolution methods across the style hierarchy return the frame;
      no style method mutates a renderer's stored frame, and the `use_radius=False`
      style-attribute branch keeps its current behavior.
- [x] A plain re-show reuses the same renderer objects — a cache-preservation pin
      protecting the repr/schema-preview feature.
- [x] The `show()` docstring states the snapshot contract.
- [x] Existing style tests consume the returned frame; targeted pytest and ruff pass
      warnings-clean.
