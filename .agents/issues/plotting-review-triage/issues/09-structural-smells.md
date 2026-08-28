# Structural cleanups worth doing

Type: grilling
Status: resolved

## Question

Six judgement-call cleanups surfaced by the review; decide each: implement now,
later, or superfluous.

1. The `ElementRequest`-vs-`handler.get_element` branch repeats in three renderer
   factories (`_images.py:222-234`, `_shapes_render.py:375-390,498-511`) — hoist onto
   `AnnotatedRendererFactory`?
2. `SpatialPlot._layer_for_element_type` if/elif cascade (`spatial_plots.py:219-232`)
   vs a dict keyed on each layer's declared `ELEMENT_TYPE`.
3. `SpatialObjectStyle.backend: Literal["geopandas","datashader","auto"]` duplicates
   `plotconst.PlotBackend` (`_shapes_styles.py:42`).

## Answer

- Items 1–3 (factory branch hoist, backend `Literal` vs `PlotBackend`): ruled
  beyond this effort by Ben; returnable only as a fresh cleanup effort.

## Comments
