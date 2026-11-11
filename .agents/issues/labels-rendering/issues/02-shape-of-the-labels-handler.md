# Shape of the labels handler

Type: grilling
Status: resolved
Blocked by: None

## Question

A distinct labels handler class exists (decided at charting). What is its shape? Decide:
whether it subclasses the image handler or both sit as thin subclasses over a raster
base; what its `query` accepts, given that channels and autofluorescence do not apply
and nearest neighbour is its sampling default; what fill value stands for background
outside the source extent after a transform; whether the handler, and not only the
renderer, raises the package's standard value error when a bbox crops a raster under
two pixels; and what `ElementHandler.labels` and `handler_for_element_type` return.

The `as_sdata` crop, which reads label ids at the finest returned scale to restrict
annotation tables, must keep working unchanged; the query and handler contracts on this
branch are fixed.

## Answer

Resolved 2026-11-08 with Ben, grilled in one round against the image handler, the
element hierarchy, and the image renderer as they stand on this branch.

- **Shape.** A private raster handler base holds what images and label images share:
  scale lookup, raster properties, bounds inference from the raster's own extent, the
  transform-and-crop step, and the multiscale query loop. `ImageHandler` and
  `LabelsHandler` are thin subclasses: images add channel selection and the
  autofluorescence rule, label images add the sampling default. This mirrors the
  element hierarchy, `RasterElement` over `ImagesElement` and `LabelsElement`. Images
  keep their behaviour unchanged through the refactor.
- **Query.** `LabelsHandler.query` takes element id, scale, coordinate system, bbox, and
  the forwarded transform keywords: the images signature with `channels` removed, with
  the same returns: one raster; a multiscale tree with every scale transformed when no
  scale is given or set; a dict keyed by element id when no element is named. Callers
  that pass only the element id, such as the `as_sdata` crop, are unaffected.
- **Sampling default.** A labels interpolation constant beside the images one: order 0,
  constant mode, fill 0, no prefilter. The raster base reads its interpolation default
  from a class attribute each subclass sets, so the two handlers differ only in that
  constant. A caller overrides per call through `image_interp`, merged over the
  default, the contract images already have; no new named argument. Displacement-field
  interpolation is untouched for both kinds: the field is continuous, the ids are not.
- **Fill outside the source extent.** 0, the unlabeled id, stated in the constant and
  the docstring; a caller may override it through `image_interp` but nothing beyond
  "0 is unlabeled" is documented. The transform path casts through float64 and back to
  the raster's integer dtype, which round-trips every id exactly under order 0, so no
  dtype check is added; the SpatialData labels model owns integer-ness.
- **Degenerate crop.** The raster base raises the existing crop-too-small value error
  after computing the output domain, on both the identity and the transform paths, for
  images and label images alike. The error moves from the plotting exceptions to the
  handlers' exceptions, keeping its name and message; the renderer's own guard is dead
  code on the handler path and is removed. Consequence accepted: an `as_sdata` crop of
  a label image to under two pixels raises instead of returning a degenerate raster.
- **Accessors and exports.** `ElementHandler.labels` is a `LabelsHandler`;
  `handler_for_element_type` returns it for the labels type and the union hints name
  it; `LabelsHandler` is exported from `sidus.tools.handlers` beside `ImageHandler`;
  `LabelsHandler.from_inputs` resolves through the typed-handler path because
  `element_type` is set on the class. The raster base stays unexported, as
  `AnnotatedHandler` is.
- **Left out on purpose.** Keywords unknown to the transform step are swallowed on the
  identity path and raise only on the transform path, for images and label images
  alike. Inherited from images, not fixed here; recorded on the map as fog.
- **Vocabulary.** The glossary gains **Label image** (segmentation mask acceptable in
  prose) and **Unlabeled** for the zero id. "Background" is not label-image vocabulary:
  it names an image's signal floor, dark in fluorescence and bright in brightfield, and
  means something else.

Test seams, for the spec's testing section: the handler test module pins, through
`LabelsHandler`, nearest-neighbour sampling under a rotation (the ids in are the ids
out), the fill value outside the source extent, the multiscale tree, and the crop error
on both paths for both raster handlers; the renderer test that pins the crop error today
moves to the handler. Label images come from the `create_labels` factory the map already
decided.
