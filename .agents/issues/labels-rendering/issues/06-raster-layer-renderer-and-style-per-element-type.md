# Raster layer, renderer, and style per element type

Type: grilling
Status: resolved
Blocked by: 02, 04

## Question

The raster layer is one class parameterized by element type (carried from the old
spec). Decide how the parameterization reaches the renderer factory and the style:
whether the factory takes the typed handler and element type so it stops building an
images element and querying with channels; whether labels get their own style class
derived from the image style or the image style grows a mode; whether labels get their
own renderer or one raster renderer branches on style; and how `SpatialPlot` constructs
the labels layer so `labels_kwargs` and `update_labels_style()` keep their lifecycle.

Scale choice is shared with images and is not re-decided here.

## Answer

Resolved 2026-11-09 with Ben, grilled in two rounds against the layer module, the image
style, renderer, and factory, the shapes factory hierarchy, and the answers of [Shape of
the labels handler](02-shape-of-the-labels-handler.md), [Default colouring, override
forms, background, and alpha](04-default-colouring-overrides-background-and-alpha.md),
and [Where categorical label colouring lives in the colour
seam](05-where-categorical-label-colouring-lives.md).

- **Shape: a raster base with two thin leaves, at every level.** Style, renderer,
  factory, and layer each get a private raster base holding what images and label images
  share, with the image class and a new labels class as siblings over it. This mirrors
  ticket 02's handler hierarchy, the element hierarchy, and the shapes side, where
  `AnnotatedRendererFactory` already sits under `ShapesRendererFactory` and
  `PointsRendererFactory`. "One raster layer class parameterized by element type" is
  satisfied the way `SpatialLayer` already satisfies it: the parameter is a class
  attribute the leaf pins, not a constructor argument.
- **Style.** `RasterStyle` carries `scale`, the scale-choice method, and the `imshow`
  passthrough `kwargs`. `ImageStyle(RasterStyle)` keeps its intensity fields unchanged.
  `LabelsStyle(RasterStyle)` carries `cmap=None`, `alpha=0.5`, `color=None` and the
  `__post_init__` validation from ticket 05. The two `cmap` fields are siblings with
  their own docstrings, not one inherited field, because an intensity colormap and a
  categorical table are different things. `from_element` therefore merges only `scale`
  from a `LabelsElement`, the one field it has.
- **Renderer.** `RasterRenderer` owns the extent from centre coordinates, the repr
  detail, and a template `render()`: compute the extent, call an abstract display-image
  hook, draw with `imshow` at the extent and origin using the style's `to_kwargs()`.
  `ImageRenderer` builds `ColorTransform` in the hook; `LabelsRenderer` builds the labels
  colour transform from `cmap`, `color`, and `alpha`, passing no `alpha` keyword. The
  renderer's crop guard is removed, as ticket 02 decided.
- **Factory.** `RasterRendererFactory` holds the shared body (`update_style`,
  `get_scale`, `resolve_renderer`) and three class attributes each leaf pins: the element
  type, the style class, and the renderer class. The `ElementRequest` path builds its
  element through the element registry by that element type, so no element class is named
  in a factory. A factory-subclass hook supplies the query keywords: images pass
  `channels` and `scale`, label images pass `scale`. Styles stay ignorant of the handler
  contract; the factory is the piece that knows a handler's query signature.
- **Layer.** `RasterLayer` holds the shared renderer loop and `_show`; the loop iterates
  the typed handler returned by `handler_for_element_type(self.ELEMENT_TYPE)`, replacing
  the hard-coded images handler that made the labels layer draw images. `ImageLayer` and
  `LabelsLayer` pin the element type, the factory, and the style class;
  `LabelsLayer(labels_kwargs=...)` names its keyword the way the other layers do.
- **Nearest-neighbour `imshow` default.** `LabelsStyle.to_kwargs()` lays a constant from
  `SpatialPlotDefaults` under the user kwargs, so a user `interpolation` wins. The renderer
  base draws with `to_kwargs()`; for images that returns `kwargs` unchanged, so image
  drawing does not move. A `kwargs` default was rejected because `from_inputs` replaces
  that dict wholesale when any `imshow` keyword is passed.
- **Placement.** New private `_rasters.py` for the three bases; `_images.py` keeps the
  image classes and imports its bases; new private `_labels.py` for the labels classes.
  The layer module imports the two leaves. Nothing is re-exported: `sidus.plotting`
  exports only the plot classes, as today.
- **`SpatialPlot`.** Constructs `LabelsLayer(labels_kwargs=labels_kwargs)`; the layer
  union hints on `_layer_for_element_type` and friends grow by one class. The
  `labels_kwargs` and `update_labels_style()` lifecycle (forward, clear renderers,
  new-figure-per-show) is unchanged, and the permissive `imshow` passthrough stays:
  strict key validation would be a cross-layer change outside this effort.

Test seams, for the spec's testing section. Layer seam, `test__spatial_layers.py`, a
`TestLabelsLayer` on the `sdata_labels` fixture: the lookup error reads "No 'labels'
found"; one renderer and one `imshow` artist per selected label image; `labels_kwargs`
and `update_style` land on the `LabelsStyle` fields, observed on the layer's style.
Renderer and factory seam, new `test__labels.py` mirroring `test__images.py`: the factory
returns a `LabelsRenderer` carrying a `LabelsStyle` with `scale` set only for multiscale
input; the resolved data is the 2-D integer raster (the observable form of "queried
without channels"); `render()` draws one artist, nearest by default and following a user
`interpolation`; the artist's extent equals the image renderer's for the same grid. No
base-class test module: the bases are tested through their leaves, and the existing
`ImageStyle` scale tests stay in `test__images.py`. The renderer crop-error test moves to
the handler module (ticket 02). Public seam, `test_spatial_plots.py`: a labels-only plot
shows without the images lookup error, and a labels-plus-sample plot leaves exactly two
artists, one image and one label image. The existing spies on `update_labels_style()` and
viewport changes clearing the labels renderers stay. Label images come from the
`create_labels` factory.

## Comments

**2026-11-09, grilling round 1 settled with Ben.** All eight recommendations accepted.

- Style: a `RasterStyle` base (scale, scale choice, the `imshow` passthrough); `ImageStyle`
  and `LabelsStyle` as siblings over it; `LabelsStyle` carries `cmap`, `alpha`, `color`
  from ticket 05. The two `cmap` fields are siblings, not one inherited field.
- Renderer: a `RasterRenderer` base owning the extent and a template `render()` that
  calls an abstract display-image hook; `ImageRenderer` and `LabelsRenderer` each build
  their colour transform in that hook. The renderer's crop guard goes (ticket 02).
- Factory: a `RasterRendererFactory` base with the shared body and three class
  attributes pinned per subclass (element type, style class, renderer class); the request
  path builds its element through the element registry by that element type.
- Query keywords: a factory-subclass hook; images pass `channels` and `scale`, label
  images pass `scale`. Styles stay ignorant of the handler contract.
- Layer: `RasterLayer` base with the shared renderer loop over the typed handler from
  `handler_for_element_type`; `ImageLayer` and `LabelsLayer` pin the class attributes.
- Nearest-neighbour `imshow` default: `LabelsStyle.to_kwargs()` lays a constant from
  `SpatialPlotDefaults` under the user kwargs; the renderer base draws with
  `to_kwargs()`; images unchanged.
- Placement: new `_rasters.py` for the three bases, `_images.py` keeps the image
  classes, new `_labels.py` for the labels classes.
- `SpatialPlot`: `LabelsLayer(labels_kwargs=...)`; union hints grow; the update and
  clear lifecycle is unchanged and the permissive passthrough stays.

**2026-11-09, grilling round 2 settled with Ben.** Test seams accepted as recommended:
the layer seam in `test__spatial_layers.py` (lookup error, fan-out, fields reached), the
renderer and factory seam in a new `test__labels.py` (renderer and style class, scale
only for multiscale, 2-D integer data, nearest default and override, extent parity), and
the public seam in `test_spatial_plots.py` (labels-only show, two artists for
labels-plus-sample). No base-class tests; the scale tests stay with `ImageStyle`; the
crop-error test moves to the handler.

**2026-11-09, reconciliation with [Resolver default for Xenium
labels](07-resolver-default-for-xenium-labels.md), resolved concurrently.** Its standing
decision for this ticket, that a sample-only selection yields every label image of the
sample and the raster layer draws each as its own renderer entry in resolution order, is
met by the answer as written: `RasterLayer` iterates the typed handler's element ids with
no sort, exactly as the image loop does. The layer seam's fan-out case uses a sample
holding two label images so it pins that delta; the resolver test owns the one-to-many
pin.

**2026-11-19, amended after a design review with Ben.**

- **Crop guard stays.** The renderer's crop guard is not removed: it lives in
  `RasterRenderer`'s extent computation and both leaves raise the existing error. Ticket
  02's handler-level check is reversed (see its comment). The renderer crop-error test
  stays in `test__images.py`; `test__labels.py` does not repeat it, since the guard is the
  shared base's.
- **Draw order, new.** `show()` draws layers in element-type order (images, label images,
  shapes, points) whatever order the element types were requested or added in, as its
  docstring already states. A request by sample id appends images last, so a plot requested
  by sample id and `labels` alone drew the label image first and the image over it. The
  public seam's two-artist pin asserts the order on that request: the image first and the
  label image second.
- **Placement.** Unchanged, restated because the spec had lost it: the three bases in
  `_rasters.py` are the style, renderer, and factory; the layer classes stay in the layer
  module.
- **Extent parity.** `create_image` builds integer-origin coordinates and the labels model
  builds pixel-centre coordinates, so the extent pin assigns the label image's `y` and `x`
  coordinates to its image.
- **Repr.** The public seam gains one pin: printing a labels plot resolves its elements
  without querying the label image.
