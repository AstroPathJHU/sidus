# Structural cleanups worth doing

Type: grilling
Status: open

## Question

Four judgement-call cleanups surfaced by the review; decide each: implement now,
later, or superfluous.

1. The `ElementRequest`-vs-`handler.get_element` branch repeats in three renderer
   factories (`_images.py:222-234`, `_shapes_render.py:375-390,498-511`) — hoist onto
   `AnnotatedRendererFactory`?
2. `xmin/xmax/ymin/ymax` travel as four floats (`_base_styles.py:405-407`,
   `_images.py:160-179`, `_shapes_render.py:227-236`) though call sites hold a `BBox`
   — accept the bbox object instead?
3. `SpatialPlot._layer_for_element_type` if/elif cascade (`spatial_plots.py:219-232`)
   vs a dict keyed on each layer's declared `ELEMENT_TYPE`.
4. `SpatialObjectStyle.backend: Literal["geopandas","datashader","auto"]` duplicates
   `plotconst.PlotBackend` (`_shapes_styles.py:42`).

## Comments
