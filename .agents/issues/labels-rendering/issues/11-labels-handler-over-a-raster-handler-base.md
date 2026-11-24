# 11: `LabelsHandler` samples nearest neighbour over a shared raster handler base

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. Its section "Labels
handler", the constants and exports under "Constants, exceptions, exports", and seam 1 of
"Testing Decisions" hold the decisions this ticket implements.

## What to build

A label image queried under a transform holds the ids it started with, to the edge of the
raster, and a downstream developer reaches it through a `LabelsHandler`.

Today `ElementHandler.labels` is an `ImageHandler`. Under a transform that is not
axis-aligned it resamples with the images default, linear interpolation in float cast back
to integer, so a label image holding ids 1 and 9 comes back holding every id from 0 to 9.

After the change:

- A private raster handler base holds what images and label images share: scale lookup,
  raster properties, bounds inference from the raster's own extent, the transform-and-crop
  step, and the multiscale query loop. It lives in a private raster handler module with
  the image and labels handler modules as leaves, and is not exported.
- `ImageHandler` is a thin subclass that adds channel selection and the autofluorescence
  rule. Its `query` signature and its behaviour do not change.
- `LabelsHandler` is the other leaf. Its `query` takes the element id, then scale,
  coordinate system, bbox, and the forwarded transform keywords, all keyword-only: the
  second positional argument of the images `query` is `channels`, so a positional scale
  would mean a different thing on each handler. The returns are the images returns: one
  raster; a multiscale tree with every scale transformed when no scale is given or set; a
  dict keyed by element id when no element is named. The shared loop therefore passes
  nothing positionally past the element id.
- The sampling default is a labels interpolation constant beside the images one: order 0,
  `grid-constant` mode, fill 0, no prefilter. The base reads its default from a class
  attribute each leaf sets. A caller overrides per call through `image_interp`, merged
  over the default. The transform step merges what it is given over the images constant,
  so the base passes it the complete merged mapping and the labels constant names all four
  keys. Displacement-field interpolation is untouched.
- Fill outside the source extent is 0, the unlabeled id, stated in the constant and the
  docstring.
- `ElementHandler.labels` is a `LabelsHandler`; `handler_for_element_type` returns it for
  the labels type and the union hints name it; `LabelsHandler` is exported from the
  handlers package beside `ImageHandler`.

Why `grid-constant`: it ends the source raster at its pixel edges, the package's
pixel-centre convention. `constant`, the images mode, ends it at the outermost pixel
centres and fills the outer half pixel. A probe during the spec review gave the numbers for
the test below: an 8x8 label image holding one id on every pixel, under a quarter-pixel
translation with a bbox equal to its own footprint, kept 49 labeled pixels under `constant`
and all 64 under `grid-constant`. Every output pixel centre lies inside the source
footprint, so the expected result is no unlabeled pixel.

The handlers raise nothing new. The crop-too-small error and its guard stay with the
renderer, no dtype check is added, and what a handler returns for a crop under two pixels
is unchanged.

## Blocked by

- 09: Label images are built by `create_labels` in `sidus.testing`. The tests here build
  their label images from that factory.

## Prior art

`ImageHandler`, the class this ticket splits. `AnnotatedHandler`, the private base under
the shapes and points handlers. The element hierarchy, `RasterElement` over `ImagesElement`
and `LabelsElement`, which the handler hierarchy mirrors.

## Acceptance criteria

- [ ] A new test module beside the image handler tests pins, through `LabelsHandler.query`,
      that a label image holding ids 1 and 9 under a rotation that is not axis-aligned
      comes back holding only 0, 1, and 9
- [ ] The fill value outside the source extent is 0
- [ ] A label image holding one id on every pixel, under a sub-pixel translation with a bbox
      equal to its own footprint, comes back with no unlabeled pixel
- [ ] A multiscale label image queried with no scale returns the tree with every scale
      transformed
- [ ] A caller's `image_interp` overrides the keys it names and keeps the rest of the
      default
- [ ] Each expected value in those tests is worked from the fixture and the transform, not
      read from the code's output
- [ ] `LabelsHandler.query` takes only the element id positionally, and the images `query`
      signature is unchanged
- [ ] `ElementHandler.labels` and `handler_for_element_type` return a `LabelsHandler`,
      pinned once in the `ElementHandler` tests; `LabelsHandler` is exported and the base
      is not
- [ ] The image handler tests and the `ElementHandler` `as_sdata` crop test pass unchanged
- [ ] No handler raises the crop-too-small error and no dtype check is added
- [ ] The docstrings of `LabelsHandler` and its `query` state nearest-neighbour sampling,
      that 0 is unlabeled and fills outside the source, and the `image_interp` override

## Skills

tdd, sidus-pytest-conventions, sidus-dataflow-management, sidus-spatial-coordinate-systems,
codebase-design, sidus-documentation
