# `ElementHandler.query` dispatches per element and assembles a `SpatialData`

Type: build
Status: done
Blocked by: 02, 03
Skills: sidus-dataflow-management, sidus-documentation, sidus-exceptions, sidus-pytest-conventions, sidus-spatial-coordinate-systems, sidus-uv-commands

## What to build

A caller with a resolved element handler asks `handler.query()` and receives each
resolved element's query result keyed by element id, in element order: the annotated
frame for a shapes element, the lazy annotated frame for a points element, the projected
values for a table on the requested axis (the boolean mask when `as_mask=True`), and
the transformed raster
for an image or label element (its channels, scale, bounding box, and coordinate system
applied, with an identity transform returning the element or a slice). Asking
`handler.query(element_id)` returns that one element's result alone. Asking with
`as_sdata=True` returns a `SpatialData` built from the same results, in which shapes keep
their transformations, points keep their source element's attrs, and each table is the
subset table from `TablesHandler.query(as_table=True)`. Setting `as_sdata` and `as_mask`
together raises a `QueryReturnFormError` naming both flags.

This is the one new handler method; the public `query()` function (ticket 05) builds the
handler and calls it. Dispatch reuses the existing per-type handler lookup and calls each typed
handler's `query(element_id)` (ticket 02); no new per-type classes.

## Acceptance criteria

- [ ] `ElementHandler.query(element_id=None, *, axis="obs", as_mask=False, as_sdata=False)`
      exists with a Google-style docstring describing the three return shapes.
- [ ] Without `element_id`, the result is a dict with one entry per resolved element in
      element order; with `element_id`, the result is that element's value alone, and an
      id outside the resolved elements raises through the existing element lookup.
- [ ] Shapes return the annotated frame, points the lazy annotated frame with no compute
      triggered, tables the values for the given axis or the mask when `as_mask` is set,
      images and labels the transformed raster through the image handler's `query`;
      `as_mask` only affects tables.
- [ ] With `as_sdata=True`, the returned `SpatialData` holds every queried element under
      its element id; shapes transformations are preserved, a points frame carries its
      source element's attrs re-attached after annotation, and each table is the subset
      table, so the result is a valid `SpatialData`.
- [ ] `as_sdata=True` with `as_mask=True` raises a `QueryReturnFormError` through the
      package log-then-raise pattern before any element is executed.
- [ ] Each element is executed once per call.
- [ ] Tests at the element-handler seam, on the synthetic `sdata` fixture with an image,
      cover: dict shape and order, single-element return, the per-kind results, points
      laziness under the `refuse_compute` scheduler, and the `SpatialData` form keeping
      shapes transforms, points attrs, and subset tables; they pass under `uv run pytest`
      on the narrowest node.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on the touched paths.
