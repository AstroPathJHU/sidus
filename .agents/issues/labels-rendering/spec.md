# Labels rendering for `SpatialPlot`

Status: ready-for-agent

Extracted 2026-08-24 from the spatial plotting review (`.agents/issues/spatial-plots/spec.md`,
defect B5). Revised in place 2026-11-10 by `to-spec` from the resolved wayfinder map
[map.md](map.md) and its eight decision tickets under [issues/](issues/); every "review me"
default of the first draft is now a decision. Test seams confirmed with Ben 2026-11-10.
Amended 2026-11-19 after a design review with Ben; the amendments are listed under Comments
and recorded on tickets 02, 05, and 06.

## Problem Statement

As a spatial-omics analyst I cannot visualize a segmentation with `sidus`. Passing a label
image to `SpatialPlot` draws the sample's image in its place or fails with "No images found"
when no image is selected, because the labels layer is an images layer in disguise: it is
bound to the images element type and queries with channels a label image does not have.
Even if the ids reached the screen, a 2-D raster skips the image colour transform and
`imshow` would draw the ids through a continuous colormap, which is meaningless for
instance ids. A plot requested by sample id and `labels` alone would also draw the image
last, over the label image: layers draw in the order their element types were requested,
and the image is appended after them. Underneath, the handler resamples a label
image under a non-axis-aligned transform with linear interpolation in float and casts back,
so a label image holding ids 1 and 9 comes back holding every id from 0 to 9: invented
instances no analyst segmented.

## Solution

`SpatialPlot(data, labels="…").show()` renders label images as first-class layers, drawn
above the sample's image however the plot was requested. Each
instance id draws in one colour that is the same on every show, in every crop, and in every
sample; unlabeled pixels (id `0`) are never drawn, so the tissue image shows through; a
single layer opacity balances the overlay against the image; boundaries stay crisp at any
zoom; and bbox cropping, coordinate systems, multiscale scale choice, and the style-update
lifecycle behave exactly as they do for images. An analyst can swap the palette by name,
flood every instance with one colour, or hand-pick a few ids to highlight. A sample holding
several label images (cells and nuclei) draws them all. Downstream, the labels handler
samples nearest neighbour so a queried label image holds the ids it started with, and the
typed accessor returns a labels handler rather than an image handler wearing a hat.

## User Stories

1. As a spatial-omics analyst, I want to plot a label image by name, so that I can inspect a
   sample's segmentation without leaving sidus.
2. As a spatial-omics analyst, I want label images rendered over the sample's tissue image,
   so that I can judge segmentation quality against the underlying morphology.
3. As a spatial-omics analyst, I want each instance id drawn in a distinct colour, so that
   neighbouring objects are visually separable.
4. As a spatial-omics analyst, I want an id's colour to be deterministic across repeated
   shows, crops, and samples, so that the same object keeps its colour while I iterate.
5. As a spatial-omics analyst, I want unlabeled pixels (id `0`) never drawn, so that the
   image underneath remains visible wherever nothing was segmented.
6. As a spatial-omics analyst, I want to supply my own colours as a colormap name, a
   `Colormap`, a list of colours, or an id-to-colour mapping, so that figures match my
   publication palette.
7. As a spatial-omics analyst, I want a partial id-to-colour mapping to draw only the ids it
   names, so that I can highlight a handful of cells against an otherwise undrawn
   segmentation.
8. As a spatial-omics analyst, I want a single flat colour for every labeled pixel, so that
   I can show segmentation coverage without distinguishing instances.
9. As a spatial-omics analyst, I want to control the opacity of the labels layer with one
   number, so that I can balance the overlay against the image.
10. As a spatial-omics analyst, I want label boundaries to stay crisp rather than smoothed,
    so that object outlines are not blurred by interpolation.
11. As a spatial-omics analyst, I want to select label images via a sample id the same way I
    select other element types, so that the loose-selector conventions stay uniform.
12. As a spatial-omics analyst, I want a sample-only selection to draw every label image of
    the sample (cells and nuclei), so that I do not have to know the loader's element labels
    to see the whole segmentation.
13. As a spatial-omics analyst, I want bbox cropping to apply to label images, so that I can
    zoom into a region of the segmentation.
14. As a spatial-omics analyst, I want label images drawn in the requested coordinate system,
    so that they stay registered with the other layers under transforms.
15. As a spatial-omics analyst, I want a label image resampled under a transform to hold
    only the ids it started with, so that no instance is invented or blended away.
16. As a spatial-omics analyst, I want multiscale label images to pick a rendering scale the
    same way images do, so that large segmentations stay responsive.
17. As a spatial-omics analyst, I want a plot without an explicit bbox to compute its extent
    from a 2-D label image, so that labels-only plots work out of the box.
18. As a spatial-omics analyst, I want `labels_kwargs` at construction and
    `update_labels_style()` between shows, so that labels styling follows the same
    lifecycle as every other layer.
19. As a spatial-omics analyst, I want a labels plot inside `SubPlots`, so that segmentation
    panels compose into figure grids.
20. As a spatial-omics analyst, I want a clear error when I request a label image that does
    not exist, so that typos fail fast instead of rendering nothing.
21. As a spatial-omics analyst, I want a clear error when my bbox crops a raster to fewer
    than two pixels, so that degenerate crops do not surface as cryptic internal failures.
22. As a spatial-omics analyst, I want a clear error when my mapping names id `0`, when a
    mapping key is not an integer, when `alpha` is outside `[0, 1]`, or when I pass a
    `DataFrame` as `cmap`, so that a mis-specified style fails before any raster is read.
23. As a spatial-omics analyst, I want printing the plot object to describe the labels layer
    without loading raster data, so that notebook reprs stay fast.
24. As a package maintainer, I want one raster hierarchy with image and labels leaves at
    every level, so that images and label images do not drift apart as duplicated code.
25. As a package maintainer, I want colour decisions for label images to live in the colour
    seam, so that renderers stay free of colour logic as they are for images and shapes.
26. As a documentation reader, I want the labels arguments documented alongside the other
    layer kwargs, so that I can discover the feature from the API reference.
27. As a downstream developer, I want a `LabelsHandler` exported beside `ImageHandler` and
    returned by the typed accessors, so that my extensions can rely on one access pattern
    and on label-preserving sampling.
28. As a downstream developer, I want a `LabelsConfig` and `create_labels` builder in
    `sidus.testing`, so that dependent packages build label-image tests from the same
    factories as everything else.
29. As a spatial-omics analyst, I want a label image drawn above the sample's image however
    I requested the plot, so that the segmentation is never hidden under the image it
    annotates.

## Implementation Decisions

Decisions are grouped by the layer they land in. Each group names the ticket that settled
it; the ticket carries the reasoning.

### Fixed by standing preference

- The query and handler contracts on this branch are fixed; label images fit them and do
  not reshape them. The datashader path is untouched. Scale choice is the coarsest scale
  covering the viewport and `show()` is new-figure-per-show, as the spatial-plots review
  decided.
- Images keep their linear interpolation default (order 1). Only the labels handler changes
  its sampling.
- Docstring wording is build work under the `sidus-documentation` skill. This spec records
  the facts public docs must state, not the sentences.

### Labels handler ([ticket 02](issues/02-shape-of-the-labels-handler.md))

- A private raster handler base holds what images and label images share: scale lookup,
  raster properties, bounds inference from the raster's own extent, the transform-and-crop
  step, and the multiscale query loop. `ImageHandler` and `LabelsHandler` are thin
  subclasses: images add channel selection and the autofluorescence rule; label images add
  the sampling default. This mirrors the element hierarchy, `RasterElement` over
  `ImagesElement` and `LabelsElement`. Image behaviour is unchanged through the refactor.
- Placement mirrors the plotting side ([ticket 06](issues/06-raster-layer-renderer-and-style-per-element-type.md)):
  a private raster handler module with the image and labels handler modules as leaves, so
  the two hierarchies read alike.
- `LabelsHandler.query` takes element id, scale, coordinate system, bbox, and the forwarded
  transform keywords: the images signature with `channels` removed, and the same returns:
  one raster; a multiscale tree with every scale transformed when no scale is given or set;
  a dict keyed by element id when no element is named. Callers that pass only the element
  id, such as the `as_sdata` crop that restricts annotation tables to the ids in a crop,
  are unaffected. Every argument after the element id is keyword-only: the second
  positional argument of the images `query` is `channels`, so a positional scale would
  mean a different thing on each handler. The images signature is not changed.
- Sampling default: a labels interpolation constant beside the images one, order 0,
  `grid-constant` mode, fill 0, no prefilter. The raster base reads its interpolation
  default from a class attribute each subclass sets, so the two handlers differ only in
  that constant. A caller overrides per call through `image_interp`, merged over the
  default, the contract images already have; no new named argument. The transform step
  merges what it is given over the images constant, so the raster base passes it the
  complete merged mapping (the class default, then the caller's `image_interp`) and the
  labels constant names all four keys. Displacement-field interpolation is untouched for
  both kinds: the field is continuous, the ids are not.
- Boundary mode: `grid-constant` ends the source raster at its pixel edges, which is the
  package's pixel-centre convention and the footprint the output domain is computed from.
  `constant`, the images mode, ends it at the outermost pixel centres and returns the fill
  value for the outer half pixel, so a label image would lose the outer half of every
  border pixel under any transform that is not grid-aligned. The images constant keeps
  `constant`; changing it is not part of this effort.
- Fill outside the source extent after a transform is 0, the unlabeled id, stated in the
  constant and the docstring. The transform path casts through float64 and back to the
  raster's integer dtype, which round-trips every id exactly under order 0, so no dtype
  check is added; the SpatialData labels model owns integer-ness.
- Degenerate crop: not the handler's. The handlers raise nothing new, and the
  crop-too-small error and its guard stay with the renderer (see Plotting), which is where
  the two-pixel rule comes from: the renderer derives pixel spacing from neighbouring
  centres. A handler-level check was decided in ticket 02 and reversed on review for three
  reasons. The multiscale loop transforms every scale, so the check would fire at the
  coarsest level and refuse a crop whose finest level is intact. On the identity path the
  output-domain shape is not the shape of the raster returned when a bbox reaches past the
  raster. And it would add a raise to the images `query`, against the fixed handler
  contract. What a raster handler returns for a crop under two pixels is unchanged and out
  of scope.
- Accessors and exports: `ElementHandler.labels` is a `LabelsHandler`;
  `handler_for_element_type` returns it for the labels type and the union hints name it;
  `LabelsHandler` is exported from `sidus.tools.handlers` beside `ImageHandler`;
  `LabelsHandler.from_inputs` resolves through the typed-handler path because
  `element_type` is set on the class. The raster base stays unexported, as
  `AnnotatedHandler` is.

### Colour seam ([ticket 04](issues/04-default-colouring-overrides-background-and-alpha.md), [ticket 05](issues/05-where-categorical-label-colouring-lives.md))

Two pieces mirror the images path inside the private colour module; nothing is re-exported.

- **One name lookup.** The seam resolves a colormap name in one place. The
  matplotlib-then-colorcet lookup that `ColorSelector` holds comes out as a module
  function, and the two places `ColorMapNormalizer` resolves a string call it in place of
  matplotlib's own lookup; the labels normaliser reaches it by delegating. Every name that
  resolves today resolves to the same colormap, since matplotlib's registry is still read
  first. A bare colorcet name such as `glasbey` now resolves for shapes and images as well
  as label images, and an unknown name raises the seam's unknown-colormap error on every
  path, in place of matplotlib's error with its suggestions. The holoviews plots keep
  their own lookups.
- **Labels colormap normaliser**, beside the `DataFrame` and `Image` normalisers, with a
  thin module function in the pattern of the existing validate functions. It takes `cmap`
  and `color`, never a raster, and returns a `NormalizedColorMap`:
  - `cmap is None` resolves to glasbey through a labels constant in `ColorCONST` beside the
    shapes fallback (`DEFAULT_LABELS_CMAP`, value `cet_glasbey`), reached through the
    seam's name lookup; no new import.
  - Accepted `cmap` forms: a colormap name, a `Colormap`, a list of colours, or an
    integer-keyed mapping from id to colour. A `DataFrame` raises the package type error
    (a label image has no category column). An unknown name raises the seam's existing
    unknown-colormap error. A continuous name such as `viridis` is accepted and indexed
    modularly over its entries like a listed colormap; no categorical-or-continuous
    heuristic.
  - Cyclic forms (name, `Colormap`, list, `color`) return `values=None` and are indexed
    `(id - 1) % n` on the raw id, so an id keeps its colour across samples, crops, and
    shows. Rank-among-present-ids is rejected.
  - A mapping returns `values=sorted keys`. Keys must be Python or numpy integers (type
    error otherwise). Key `0` raises the package value error stating that `0` is unlabeled
    and never drawn. An id present in the raster but absent from the mapping draws as
    unlabeled: the highlight idiom, deliberately unlike the shapes normaliser, which raises
    on a missing category. No dense table is expanded, so a sparse mapping with a very
    large key costs nothing.
  - `color` is a flat fill: one colour for every labeled pixel, a one-entry table under the
    same modular rule. When both `color` and `cmap` are given, `color` wins with no
    warning, as the shapes renderer does.
  - All colour parsing delegates to the existing `ColorMapNormalizer` with no categories
    declared; per-colour alpha carried by an RGBA tuple or eight-digit hex is dropped by the
    existing `Color` parsing, so the layer alpha is the only opacity.
  - Not validated: integer-ness and sign of the ids (the labels model owns integer-ness; a
    negative id indexes modularly without error) and invalid colour values inside a list or
    mapping, which raise matplotlib's own error through the existing colour parsing.
- **Labels colour transform**, beside `ColorTransform`, which stays about intensity mixing
  and gains no categorical branch. It takes the queried 2-D label image (dask-backed or
  not) plus the raw `cmap`, `color`, and `alpha`, normalises internally through the same
  module function, and returns a float32 RGBA array shaped `(y, x, 4)`: RGB from the
  lookup; alpha equal to `alpha` on labeled, mapped pixels; alpha `0` with zeroed RGB on
  unlabeled (id `0`) and unmapped pixels. Transparency and alpha live wholly in the seam.
  Lazy input stays lazy: the lookup runs per block (modular index into the table for the
  cyclic forms; sorted-key search plus an equality check for a mapping) and `imshow`
  triggers the compute as it does for images. No shape or dtype guard.
- **`alpha`** is one float in `[0, 1]`, default 0.5, applied to every labeled pixel, and is
  range-checked at the style boundary with the package value error. The existing
  `AlphaRangeError` message speaks of datashader's dual scale, so the implementer
  parametrises its message or adds a sibling.
- **Validation flow.** The labels style's `__post_init__` calls the module function and
  discards the result, so a bad `cmap` or `color` fails at `from_inputs`, before any query
  runs. Render time normalises again through the same path, and no seam object crosses the
  style boundary. The cyclic forms parse at most a few hundred colours each time, which is
  invisible beside the raster work. A mapping parses one colour per key each time the
  style is built (at layer construction, at each style update, and once per label image
  resolved) and again at render, so the mapping form is for highlight sets, not for a
  colour per cell; colouring every cell is the annotation-column follow-up.

### Plotting: style, renderer, factory, layer ([ticket 06](issues/06-raster-layer-renderer-and-style-per-element-type.md))

- **Shape.** Style, renderer, factory, and layer each get a private raster base holding
  what images and label images share, with the image class and a new labels class as
  siblings over it. "One raster layer parameterized by element type" is satisfied the way
  `SpatialLayer` already satisfies it: the parameter is a class attribute the leaf pins, not
  a constructor argument. The style, renderer, and factory bases live in a new private
  `_rasters.py`; the image style, renderer, and factory stay in `_images.py` and import
  their bases; the labels style, renderer, and factory go in a new private `_labels.py`.
  The three layer classes stay in the layer module, which imports the two leaves: a layer
  base in `_rasters.py` would import the layer module that imports it. Nothing is
  re-exported: `sidus.plotting` exports only the plot classes.
- **Style.** `RasterStyle` carries `scale`, the scale-choice method, and the `imshow`
  passthrough `kwargs`. `ImageStyle(RasterStyle)` keeps its intensity fields unchanged.
  `LabelsStyle(RasterStyle)` carries `cmap=None`, `alpha=0.5`, `color=None` and the
  `__post_init__` validation above. The two `cmap` fields are siblings with their own
  docstrings, not one inherited field: an intensity colormap and a categorical table are
  different things. `from_element` merges only `scale` from a `LabelsElement`, the one
  field it has.
- **Nearest-neighbour `imshow` default.** `LabelsStyle.to_kwargs()` lays a constant from
  `SpatialPlotDefaults` under the user kwargs, so a user `interpolation` wins. The renderer
  base draws with `to_kwargs()`; for images that returns `kwargs` unchanged, so image
  drawing does not move. A `kwargs` field default was rejected because `from_inputs`
  replaces that dict wholesale when any `imshow` keyword is passed.
- **Renderer.** `RasterRenderer` owns the extent from centre coordinates, the repr detail,
  and a template `render()`: compute the extent, call an abstract display-image hook, draw
  with `imshow` at that extent and the axes origin using the style's `to_kwargs()`.
  `ImageRenderer` builds `ColorTransform` in the hook; `LabelsRenderer` builds the labels
  colour transform from `cmap`, `color`, and `alpha` and passes no `alpha` keyword to
  `imshow`. The crop guard stays where it is, in the base's extent computation, so both
  leaves raise the existing crop-too-small error for a raster under two pixels on an axis.
- **Factory.** `RasterRendererFactory` holds the shared body (`update_style`, `get_scale`,
  `resolve_renderer`) and three class attributes each leaf pins: the element type, the
  style class, and the renderer class. The `ElementRequest` path builds its element through
  the element registry by that element type, so no element class is named in a factory. A
  factory-subclass hook supplies the query keywords: images pass `channels` and `scale`;
  label images pass `scale`. Styles stay ignorant of the handler contract; the factory is
  the piece that knows a handler's query signature.
- **Layer.** `RasterLayer` holds the shared renderer loop and `_show`; the loop iterates
  the typed handler returned by `handler_for_element_type(self.ELEMENT_TYPE)` in resolution
  order with no sort, replacing the hard-coded images handler that made the labels layer
  draw images. `ImageLayer` and `LabelsLayer` pin the element type, the factory, and the
  style class; `LabelsLayer(labels_kwargs=...)` names its keyword the way the other layers
  do.
- **`SpatialPlot`.** Constructs `LabelsLayer(labels_kwargs=labels_kwargs)`; the layer union
  hints grow by one class. The `labels_kwargs` and `update_labels_style()` lifecycle
  (forward, clear renderers, new-figure-per-show) is unchanged, and the permissive `imshow`
  passthrough stays: strict key validation would be a cross-layer change outside this
  effort.
- **Draw order.** `show()` draws the layers in element-type order (images, label images,
  shapes, points) whatever order the element types were requested or added in, which is
  what its docstring already states. Today it draws in request order, and a request by
  sample id appends images last, so a plot requested by sample id and `labels` alone draws
  the label image first and the image over it: both are `imshow` artists at one z-order,
  and the later one covers the earlier. Which element types a plot draws is unchanged, and
  no z-order is set on any artist. A datashaded shapes or points layer also draws through
  `imshow` at the default z-order, so the same change orders it (read, not probed).

### Selection ([ticket 07](issues/07-resolver-default-for-xenium-labels.md))

- No resolver, loader, or lookup change. The default label `labels` is matched as a label
  suffix, so a sample-only typed selection already reaches a Xenium sample's `cells_labels`
  and `nucleus_labels`, a sample holding only cell labels resolves exactly that one, and an
  explicit label narrows to one. Loader element labels, the `sampleid_<id>_<label>`
  convention, explicit-label selection, and the defaults table are unchanged.
- A sample-only selection yields every label image of the sample; the raster layer draws
  each as its own renderer entry, stacked in resolution order (insertion order in memory,
  alphabetical after a zarr round trip, so cell labels sit under nucleus labels on every
  loader path). A caller who wants one names it. Accepted visual consequence: a nucleus
  pixel over the same-id cell draws the same hue twice at alpha 0.5 and reads darker.

### Constants, exceptions, exports

- New constants: a labels interpolation default beside `DCONST.IMAGE_INTERP`;
  `ColorCONST.DEFAULT_LABELS_CMAP = "cet_glasbey"`; a nearest-neighbour `imshow`
  interpolation default on `SpatialPlotDefaults`.
- The crop-too-small error is unchanged: it keeps its name, its message, and its place in
  the plotting exceptions. The alpha range error gains a labels-appropriate message
  (parametrised or a sibling), following the log-then-raise pattern.
- New public exports: `LabelsHandler` from `sidus.tools.handlers`; `LabelsConfig` and
  `create_labels` from `sidus.testing`. No plotting exports change.

### Test builders (decided at charting, amended 2026-11-10)

- `LabelsConfig` and `create_labels` sit in `sidus.testing` beside `ImageConfig` and
  `create_image`. Options: shape; the set of label ids to place as blocks; `multiscale`;
  `transform`; `chunks`; an explicit raster passthrough mirroring `ImageConfig.image_data`,
  so a hand-drawn raster (the ring with a hole the `label_bounds` tests rely on) is built
  through the factory; and `as_spatialdata` keyed `test_labels`. Output parses through the
  SpatialData labels model: 2-D, no channel dimension, integer dtype.
- Coordinates: `create_labels` keeps the pixel-centre coordinates the labels model assigns
  (`0.5, 1.5, ...`), the package convention. `create_image` builds integer-origin
  coordinates (`0, 1, ...`), so default outputs of the two builders sit half a pixel apart.
  A test that compares an image and a label image on one grid assigns the label image's
  `y` and `x` coordinates to its image; no pin in this spec depends on the two registering
  in a mixed fixture. `create_image` is not changed here.
- Fixtures in the root conftest: the existing `labels` fixture is rebuilt on
  `create_labels`, keeping its raster values and its three-chunking parametrization so the
  `label_bounds` tests are unchanged; `labels_multiscale` and `sdata_labels` are new and
  unparametrized, built from block-placed ids chosen for colouring pins (non-consecutive,
  such as 1 and 9). The `ElementHandler` test's private raster helper migrates to the
  factory.

### Public documentation facts ([ticket 08](issues/08-public-docs-for-the-labels-arguments.md))

The implementer writes the sentences under the `sidus-documentation` skill; the ticket
holds reference drafts. The docs must state:

- The shared `labels` argument text (interpolated by `SpatialPlot`, `query()`, and the
  resolver) speaks of selection, never drawing; drops the channels example in favour of
  `scale`, the one element variable a label image has; and states that a sample-only
  selection selects every label image of the sample. Substitution placeholders stay intact.
- `labels_kwargs` on `SpatialPlot` and `show()` names `cmap`, `alpha`, `color`, and the
  `imshow` passthrough, points at `LabelsStyle`, and states that each label image of a
  sample-only selection draws as its own layer in resolution order. The `SpatialPlot` class
  docstring gains a `labels_kwargs` line and the missing sibling `*_kwargs` lines in the
  same pass. `update_labels_style()` keeps its siblings' shape and carries the one
  `Examples` block: a palette name, a flat `color` with `alpha`, and a partial mapping
  highlighting ids.
- `LabelsStyle` states once that a label image (segmentation mask) is an integer raster of
  instance ids, that id `0` is unlabeled and never drawn, and that label images draw
  nearest-neighbour unless `interpolation` is given. `cmap` states the accepted forms, the
  `(id - 1) % n` cycle, that a mapping leaves unnamed ids unlabeled and may not name `0`,
  and that `None` is glasbey. `alpha` states the `[0, 1]` range and that per-colour opacity
  is ignored. `color` states it is one colour for every labeled pixel and wins over `cmap`.
  A `Raises` section lives on the class only.
- Vocabulary in all public prose: *label image*, with *segmentation mask* once as a bridge;
  never "labels raster" or "labels layer"; no loader names.

### Vocabulary

The glossary already carries **Label image**, **Unlabeled**, and **Default label**, added
by tickets 02 and 07. The pixels holding id `0` are *unlabeled*, never *background*:
background names an image's signal floor, dark in fluorescence and bright in brightfield,
and the package already supports brightfield. No glossary terms for the two colouring
representations (Ben declined).

### Adversarial inputs the probes tried

- Handler sampling: a label image holding ids 1 and 9 under a non-axis-aligned rotation.
  Linear sampling returned every id from 0 through 9; nearest neighbour returned exactly
  {0, 1, 9}. Non-consecutive ids are what make blending visible.
- Degenerate crop: a bbox narrowing a raster to under two pixels on one axis, on the
  identity path and under a transform.
- Palette: a Voronoi segmentation of about 12 px cells with the one-pixel unlabeled gap a
  segmenter leaves, over H&E and over a dark-floor stand-in, with consecutive ids on
  neighbouring cells (where a 20-colour cycle visibly fails) and at alpha 0.4, 0.7, 1.0.
  Touching cells with no gap are not a case this version must read well on.
- Draw order (review, 2026-11-19): a plot requested by sample id and `labels` alone showed
  the labels layer first and the images layer second; two `imshow` artists at one z-order
  rendered the later one over the earlier.
- Handler-level crop check (review): a multiscale image queried with a small bbox and no
  scale returned levels of 4, 2, and 1 pixels; on the identity path a bbox reaching past
  the raster gave an output-domain shape of (11, 30) against a returned raster of (1, 31),
  and (8, 30) against (0, 31) for a bbox that missed the raster.
- Boundary mode (review): an 8x8 label image holding one id on every pixel, under a
  quarter-pixel translation with a bbox equal to its own footprint, kept 49 labeled pixels
  under `constant` (one edge row and one edge column took the fill value) and all 64 under
  `grid-constant`; rotated 30 degrees it kept 48 and 64. Under `grid-constant`, tiled and
  single-tile outputs were identical for even chunks, ragged chunks, and a coarse scale.
- Name lookup (review): `glasbey` resolved through the matplotlib-then-colorcet lookup and
  not through matplotlib's own; an unknown name raised a different error on each.
- Builder coordinates (review): `create_image` gave `0, 1, 2, 3` and the labels model gave
  `0.5, 1.5, 2.5, 3.5` for the same four-pixel axis.

## Testing Decisions

A good test here asserts externally observable behaviour at the seam that owns it: the ids
a queried raster holds, the RGBA a transform returns, the artists on the axes, the errors
raised. Never private call sequences. Exhaustive matrices sit at the owning seam; every
higher entry point pins only its delta. No base-class test modules: the raster bases are
tested through their leaves. Label images come from `create_labels` in every seam; real
handlers and styles throughout; `mocker` only to spy. Warnings are errors.

Seams, confirmed with Ben 2026-11-10:

1. **Labels handler**, a new test module beside the image handler tests, through
   `LabelsHandler` and `LabelsHandler.query`: nearest-neighbour sampling under a rotation
   (the set of ids out equals the set of ids in, with ids 1 and 9); the fill value outside
   the source extent is `0`; the outer half pixel keeps its id (a label image holding one
   id on every pixel, under a sub-pixel translation with a bbox equal to its own footprint,
   comes back with no unlabeled pixel); a multiscale input returns the tree with every
   scale transformed; `image_interp` overrides the default. No crop-too-small case: the
   handlers do not raise it. The `ElementHandler` test pins only its delta: the labels
   accessor and `handler_for_element_type` return a `LabelsHandler`; its `as_sdata` crop
   test is unchanged and runs on the factory raster.
2. **Colour seam**, the existing colour test module. Name lookup: the existing
   unknown-name pin stays; `ColorMapNormalizer` gains one case for its delta, that a string
   `cmap` reaches the lookup (a bare colorcet name resolves and an unknown name raises the
   same error); the labels normaliser pins nothing further on names. Normaliser: the
   `DataFrame`, the non-integer key, and the key `0` errors; `color` winning over `cmap`;
   the glasbey default when `cmap` is `None`; the cyclic representation for a name, a
   `Colormap`, a list, and `color`, and the sorted-keys representation for a mapping.
   Transform, at its display method: id `0` transparent; an unmapped id transparent with
   zeroed RGB; `alpha` applied to every labeled pixel; per-colour alpha dropped; a
   continuous name indexed `(id - 1) % n`; output float32 shaped `(y, x, 4)`; laziness for
   dask input with a compute spy, as the `ColorTransform` tests do.
3. **Labels style, renderer, and factory**, a new plotting test module mirroring the image
   one. Style delta: `from_inputs` reaches the normaliser (one boundary error surfacing
   through it) and `alpha` outside `[0, 1]` raises. Factory: returns a `LabelsRenderer`
   carrying a `LabelsStyle` with `scale` set only for multiscale input; the resolved data is
   the 2-D integer raster (the observable form of "queried without channels"). Renderer:
   `render()` draws one artist, nearest-neighbour by default and following a user
   `interpolation`; the artist's extent equals the image renderer's for one grid, the test
   assigning the label image's `y` and `x` coordinates to its image (see Test builders).
   The existing `ImageStyle` scale tests and the crop-too-small test stay in the image
   module: the guard is the shared base's and the image leaf already pins it, so the labels
   module does not repeat it.
4. **Layer**, a labels layer class in the existing layers test module on `sdata_labels`: the
   lookup error reads "No 'labels' found" when nothing is selected; a sample holding two
   label images (built in the test from the factory) yields one renderer and one `imshow`
   artist per label image; `labels_kwargs` and `update_style` land on the `LabelsStyle`
   fields, observed on the layer's style.
5. **Public plot**, the existing `SpatialPlot` test module: a labels-only plot shows without
   the images lookup error; a plot requested by sample id and `labels` alone, the request
   that appends images last, leaves exactly two artists in draw order, the image first and
   the label image second; printing a labels plot resolves its elements without querying
   the label image, beside the existing image repr test. The existing spies on
   `update_labels_style()` and on viewport changes clearing the labels renderers stay.
6. **Resolver**, the existing resolver test module, through `resolve_elements` on a
   `SpatialData` built from two `create_labels` elements for one sample and one for another:
   a sample-only typed selection yields both of the first sample's label images and the
   second's single one; an explicit label yields exactly one.

Prior art: the image handler tests under the tools handlers tree; the `ColorTransform` and
`validate_image_cmap` classes in the colour test module; the image style, renderer, and
layer tests under the plotting spatial tree; the `SpatialPlot` tests on the `sdata_*`
fixtures; the resolver tests. Not tested: the builders directly (pinned through the seams
above), docstring wording, the glossary, and a labels plot inside `SubPlots`, which adds
nothing label-specific to the pins on `show()`.

## Out of Scope

- Unknown keywords on the identity path: a raster handler's `query` forwards extra keywords
  to the transform step only when the transform is not identity, so a misspelled keyword is
  swallowed under identity and raises under a transform. Inherited from images; validating
  forwarded keywords at the raster base is handler-contract work for a later effort.
- Colouring label images by an annotation-table column (phenotype per segmented cell). The
  named follow-up: it rides on the annotation join the `as_sdata` crop already uses and is
  one join away once this lands.
- The cells table's annotation target pointing at nucleus labels in the Xenium loader (one
  cell holds several nuclei, so the instance key would be a list). Nucleus labels already
  load; the target is table work.
- A legend for label ids; interactive holoviews labels; contour or boundary outlines as a
  separate style; tutorial and notebook updates (the spatial-plots review owns the notebook
  pass; a labels example belongs there once this lands).
- Strict validation of `imshow` passthrough keys; a cross-layer change.
- What a raster handler returns for a crop under two pixels: a one-pixel or empty raster,
  and the degenerate coarse levels of a multiscale tree. Unchanged here; deciding it is
  handler-contract work.
- The images interpolation constant's `constant` boundary mode, which loses the same outer
  half pixel for images.
- `create_image`'s integer-origin coordinates; aligning the image builder with the
  pixel-centre convention touches every image test.
- The holoviews plots' colormap name lookups.
- Everything else in the spatial-plots review stages; this spec is independent of them.

## Further Notes

- Provenance: spatial-plots review ledger defect B5 (probes Q1/Q1b); the wayfinder map
  [map.md](map.md) charted 2026-11-04 and resolved 2026-11-09; the prototype figures live
  on the throwaway branch `prototype/labels-palettes-03`, never merged.
- The channel-less raster-properties fix the first draft listed as upstream work has
  landed; bounds inference from a 2-D label image already works on this branch.
- Rendering caveat worth a docstring note: coarse multiscale levels of a label image can
  drop small objects; a display concern only.
- Prior art the defaults were judged against (ticket 01): all three established viewers
  keep `0` transparent, require integer ids, and apply one alpha to the whole layer; their
  default opacities are 0.4, 0.7, and 1.0; napari alone is modular on the raw id, which is
  the rule adopted here.
- Deferred on review (Ben, 2026-11-19): the labels colour transform returns float32 RGBA,
  as the images path returns float32 RGB. An 8-bit RGBA array would hold the same colours
  in a quarter of the memory, which matters only for a single-scale label image, since a
  multiscale one is drawn at the scale that covers the viewport. Left as specified.

## Comments

- 2026-11-04: a wayfinder map now charts the decisions this spec waits on; see
  [map.md](map.md). The implementation section is stale against the current handler
  and query code and is rewritten by `to-spec` from the resolved map; the user stories
  and test seams stand.
- 2026-11-10: revised in place by `to-spec` from the resolved map. Every "review me"
  default is decided; user stories 7, 8, 12, 15, 22, 24, 25, 27, 28 added; the upstream
  raster-properties story dropped as landed. One amendment to the charting decision: the
  root conftest already held a chunk-parametrized `labels` fixture, so it is rebuilt on
  `create_labels` (which therefore takes an explicit raster and chunks) rather than
  shadowed; Ben, 2026-11-10. Status moves to `ready-for-agent`; `to-tickets` is next.
- 2026-11-19: amended after a design review with Ben; the findings behind (1) to (5) were
  probed against this branch (the review entries under Adversarial inputs), and (6) and
  (7) are decisions. (1) Layers draw in element-type order; the change lands in this
  effort and the public-plot pin asserts the order; user story 29 added. (2) The
  crop-too-small guard stays with the renderer and the handlers raise nothing new,
  reversing ticket 02's degenerate-crop decision. (3) The labels sampling default uses
  `grid-constant`. (4) One colormap name lookup for the colour seam, `ColorMapNormalizer`
  included. (5) `create_labels` keeps pixel-centre coordinates and the extent-parity pin
  states its grid. (6) Every argument after the element id is keyword-only on
  `LabelsHandler.query`. (7) A repr pin for user story 23; `SubPlots` left unpinned.
  Wording corrected: the layer classes' module, the problem statement's sentence on the
  colour transform, where the interpolation default is merged, and the scale the mapping
  form is meant for. The float32 display array is left as specified. Amendments are
  recorded on tickets 02, 05, and 06 and on the map. Status stays `ready-for-agent`.
