# Labels as a first-class raster element

Status: open
Label: wayfinder:map
Charted: 2026-11-04 with Ben, from the stale `labels-rendering` spec and a current-state
probe run the same day. The probe directory was removed after charting; every fact a
decision depends on is carried in Notes.

## Destination

The existing [labels-rendering spec](spec.md) revised in place against today's code and
marked `ready-for-agent`, so `to-tickets` can decompose it: a labels element that
resolves through the elements spine, is read by its own handler with label-preserving
sampling, and renders as a categorical raster layer in `SpatialPlot`. Reaching it means
every ticket below is resolved and nothing about labels is left for an implementer to
guess.

## Notes

- **Domain.** Labels are integer rasters parsed by the SpatialData labels model: 2-D,
  no channel dimension, ids are instances, `0` is background. A labels element follows
  the `sampleid_<id>_<label>` convention like every other element.
- **Skills every session loads:** `sidus-dataflow-management`,
  `sidus-spatial-coordinate-systems`, `fixture-backed-probe-runs` for any probe,
  `sidus-pytest-conventions` when a decision names its test seam, `domain-modeling`.
- **Vocabulary.** Use the glossary's Renderer, Resolved state, Viewport, Spatial extent,
  Selection, Elements spine, and Default label. A label image is an element; its ids
  are instances.
- **Current state (probed 2026-11-04).** The resolver resolves labels by sample, by
  explicit label, and by multiscale name, and raises the standard lookup error on a
  miss. `ElementHandler.labels` is an `ImageHandler`; its `query` returns the integer
  raster, crops by bbox, picks scales, infers bounds from a channel-less raster, and the
  `as_sdata` form already restricts annotation tables to the ids in a crop. The
  channel-less raster-properties fix the old spec listed as upstream work has landed.
  Two defects remain. (1) Under a non-axis-aligned transform the handler resamples with
  the image default, linear order 1, in float and casts back to int: a raster holding
  ids 1 and 9 came back holding 0 through 9. Nearest neighbour (`order=0`) returns the
  true ids. (2) The plot's labels layer is an `ImageLayer` whose element type is
  hard-coded to images, and `ImageRendererFactory.update_style` builds an images
  element and queries with channels: a labels-only plot raises "No images found", a
  labels-plus-sample plot draws the image twice, and ids would pass through the asinh
  intensity transform. No labels fixture or factory exists; the handler test builds its
  own raster helper.
- **Standing preferences (Ben, 2026-11-04).**
  - The query and handler contracts landed on this branch are fixed; labels fit them,
    they do not reshape them.
  - The datashader path is untouched.
  - The spatial-plots review decisions stand: scale choice is the coarsest scale
    covering the viewport; `show()` is new-figure-per-show.
- **Decided at charting (2026-11-04).**
  - Images keep their linear interpolation default (`DCONST.IMAGE_INTERP`, order 1).
    Labels get nearest neighbour, order 0, as their own default; a caller may override
    per call. Only the labels handler changes.
  - A distinct labels handler class exists. Ticket 02 decides its shape, not whether.
  - Carried from the old spec without re-deciding: labels draw with nearest-neighbour
    `imshow` interpolation; multiscale labels use the same scale rule as images; the
    raster layer is one class parameterized by element type; labels styling follows the
    `labels_kwargs` and `update_labels_style()` lifecycle of the other layers.
  - Test builders, no ticket: `LabelsConfig` and `create_labels` in `sidus.testing`
    beside `ImageConfig`, with shape, the set of label ids placed as blocks, multiscale,
    transform, and `as_spatialdata` keyed `test_labels`; conftest gains `labels`,
    `labels_multiscale`, and `sdata_labels`; the handler test's private raster helper
    migrates to the factory. The revised spec's testing section records this.
- **Standing decision (ticket 02, 2026-11-08).** For ticket 04: the pixels holding id
  `0` are the *unlabeled* pixels, not the background, in the question and its answer.
  Background names an image's signal floor, dark in fluorescence and bright in
  brightfield, and the package already carries brightfield support, so the word is
  not overloaded onto label images. Say *label image* for the element, not labels
  raster; segmentation mask is acceptable in prose.
- **Standing decision (ticket 03, 2026-11-08).** For ticket 04: the default palette,
  alpha, mapping, and transparency are settled (glasbey, 0.5, modular on raw id, `0`
  transparent); ticket 04 decides only the override forms and their validation, whether
  `0` transparency and the whole-layer alpha are fixed or overridable, and the final
  argument names. Glasbey resolves through the existing `_resolve_colormap` as
  `cet_glasbey`; the shapes fallback is `cet_glasbey_dark`, so a labels constant sits
  beside it in `ColorCONST`.
- **Standing decision (ticket 05, 2026-11-09).** For ticket 06: the labels style
  carries `cmap=None`, `alpha=0.5`, and `color=None`, calls the colour seam's labels
  normaliser in `__post_init__` to fail early, and the labels `render()` is the image
  renderer's body with the labels colour transform in place of `ColorTransform`, passing
  no `alpha` keyword to `imshow`. Ticket 06 decides which class carries those fields and
  how the factory reaches it, not the fields or the render body.
- **Standing decision (ticket 07, 2026-11-09).** For ticket 06: a sample-only selection
  resolves every label image of the sample, and the raster layer draws each as its own
  renderer entry in resolution order, as the image layer's loop already does; the
  layer's test pins only that delta, the resolver test owns the one-to-many pin.
- **Standing decision (ticket 06, 2026-11-09).** For `to-spec`: the plotting side puts
  its raster bases in a private `_rasters.py` with `_images.py` and `_labels.py` as
  leaves; the handler build from ticket 02 mirrors that placement, a private raster
  handler module with the image and labels handler modules as leaves, so the two
  hierarchies read alike.
- **Standing preference (Ben, 2026-11-09).** Docstring wording is build work under the
  `sidus-documentation` skill, not a wayfinder decision. A spec records the facts public
  docs must state (what an argument selects, what is never drawn, which forms are
  accepted); it does not script the sentences, and no ticket is opened for them.
- **Plan, don't do.** Tickets here resolve decisions; the revised spec and its build
  tickets carry the work.

## Decisions so far

<!-- one line per resolved ticket: name, then the gist; the detail lives in the ticket -->

- [Prior art for default label colouring](issues/01-prior-art-for-label-colouring.md): all three viewers keep `0` transparent, require integer ids, and apply one alpha to the whole layer; the no-colour default differs (seeded random RGB, a 49-colour LAB cycle modular on the raw id, or opaque black) and none uses a named colormap or glasbey; coarsest-level-that-fits is the shared multiscale rule; only scanpy palettes are a direct sidus dependency.

- [Shape of the labels handler](issues/02-shape-of-the-labels-handler.md): a private
  raster base with `ImageHandler` and `LabelsHandler` as thin subclasses, mirroring the
  element hierarchy; the labels `query` drops `channels`, is keyword-only after the
  element id, and samples nearest neighbour by a labels interpolation constant
  (`grid-constant` mode) a caller overrides through `image_interp`; fill 0 is unlabeled;
  the handlers raise no crop error and the renderer keeps its guard; `LabelsHandler`
  exported, base private; glossary gains label image and unlabeled. Amended 2026-11-19.

- [Prototype label palettes over an image](issues/03-prototype-label-palettes-over-an-image.md):
  default palette is glasbey indexed modularly on the raw id, alpha 0.5 on every
  labeled pixel, id `0` transparent, judged under the one-pixel unlabeled gap a segmenter
  leaves; the throwaway branch `prototype/labels-palettes-03` holds the figures.

- [Default colouring, override forms, background, and alpha](issues/04-default-colouring-overrides-background-and-alpha.md):
  fields are `cmap`, `alpha`, `color`; `cmap` takes a name, a `Colormap`, a list, or an
  integer-keyed mapping, never a `DataFrame`, indexed `(id - 1) % n` on the raw id; an id
  missing from a mapping draws as unlabeled (the highlight idiom), key `0` raises, id `0`
  is fixed transparent; `alpha` is one float in `[0, 1]` validated at the style boundary
  and per-colour alpha is dropped; `color` is a flat fill that wins over `cmap`.

- [Where categorical label colouring lives in the colour seam](issues/05-where-categorical-label-colouring-lives.md):
  two pieces mirroring images, a labels colormap normaliser (takes `cmap` and `color`,
  owns the glasbey default, refuses `DataFrame`, non-integer keys, and key `0`, returns
  a `NormalizedColorMap` that is cyclic or an id mapping) and a labels colour transform
  (label image in, float32 RGBA out with alpha and `0`/unmapped transparency applied
  inside the seam, lazy per block); the style validates at `from_inputs` through the
  same function and render normalises again; the pixel contract is pinned at the
  transform's display method; one colormap name lookup serves the whole colour seam; no
  glossary terms. Amended 2026-11-19.

- [Resolver default for Xenium labels](issues/07-resolver-default-for-xenium-labels.md):
  premise corrected, the default `labels` is a suffix that already reaches `cells_labels`
  and `nucleus_labels`, so loader names, the element-label convention, explicit-label
  selection, and the defaults table are unchanged; a sample holding several label
  images yields them all and the plot draws each in resolution order, no sort; glossary
  gains Default label; the nucleus annotation target is table work, out of scope.

- [Raster layer, renderer, and style per element type](issues/06-raster-layer-renderer-and-style-per-element-type.md):
  a private raster base with image and labels leaves at every level (style, renderer,
  factory, layer), parameterized by class attributes the leaf pins; `LabelsStyle` carries
  `cmap`, `alpha`, `color` over a `RasterStyle` that owns `scale` and the `imshow`
  passthrough; the renderer base's template `render()` calls a display-image hook; the
  factory base builds elements through the registry and a subclass hook supplies query
  keywords (no `channels` for labels); the layer loop iterates the typed handler in
  resolution order; the nearest `imshow` default lives in `LabelsStyle.to_kwargs()`;
  style, renderer, and factory bases in `_rasters.py`, their labels classes in
  `_labels.py`, layer classes in the layer module; `SpatialPlot` builds
  `LabelsLayer(labels_kwargs=...)` with the update lifecycle unchanged; `show()` draws
  layers in element-type order and the renderer base keeps the crop guard. Amended
  2026-11-19.

- [Public docs for the labels arguments](issues/08-public-docs-for-the-labels-arguments.md):
  the shared `labels` text speaks of selection, drops the channels example, and states
  that a sample-only selection selects every label image of the sample; `labels_kwargs`
  names the three fields and the `imshow` passthrough and states that each selected label
  image draws as its own layer; `LabelsStyle` states once that id `0` is unlabeled and
  never drawn, the `(id - 1) % n` cycle, and the mapping highlight idiom; three examples
  on `update_labels_style()`; *label image* in all public prose; wording itself is the
  implementer's, so the drafts are reference only.

- [Labels rendering spec](spec.md) (`to-spec`, 2026-11-10): the stale spec revised in place and
  marked `ready-for-agent`, carrying every decision above; one amendment at writing, the
  root conftest already held a chunk-parametrized `labels` fixture, so it is rebuilt on
  `create_labels` (which takes an explicit raster and chunks) rather than shadowed.

- [Design review amendments](spec.md) (2026-11-19, with Ben): layers draw in element-type
  order, so a label image is never under the image; the crop-too-small guard stays with
  the renderer, reversing ticket 02; the labels sampling default uses `grid-constant`; one
  colormap name lookup for the colour seam; `create_labels` keeps pixel-centre coordinates
  and the extent-parity pin states its grid; `LabelsHandler.query` is keyword-only after
  the element id; a repr pin for the labels plot. Recorded as comments on tickets 02, 05,
  and 06 and listed under the spec's Comments.

## Not yet specified

- None. The spec is published; `to-tickets` is next.

## Out of scope

- Unknown keywords on the identity path: a raster handler's `query` forwards extra
  keywords to the transform step only when the transform is not identity, so a
  misspelled keyword is swallowed under identity and raises under a transform. Label
  images inherit it from images ([Shape of the labels
  handler](issues/02-shape-of-the-labels-handler.md)); validating forwarded keywords
  at the raster base is handler-contract work for a later effort.
- Colouring labels by an annotation-table column (phenotype per segmented cell). The
  named follow-up: it rides on the annotation join that the `as_sdata` crop already uses
  and is one join away once this lands.
- The cells table's annotation target pointing at nucleus labels in the Xenium loader
  (one cell holds several nuclei, so the instance key would be a list). Nucleus labels
  themselves already load; the target is table work, ruled out by
  [Resolver default for Xenium labels](issues/07-resolver-default-for-xenium-labels.md).
- A legend for label ids; interactive holoviews labels; contour or boundary outlines as
  a separate style; tutorial and notebook updates. Carried from the old spec.
- Named by the 2026-11-19 review and left alone: what a raster handler returns for a crop
  under two pixels; the images interpolation constant's boundary mode; `create_image`'s
  integer-origin coordinates; the holoviews plots' colormap name lookups. The spec's Out
  of Scope carries each.
