# 14: A label image renders from its style, renderer, and factory

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. The Style, Nearest-neighbour
`imshow` default, Renderer, and Factory decisions under "Plotting: style, renderer,
factory, layer"; the `alpha` and "Validation flow" decisions under "Colour seam"; the
`LabelsStyle` facts under "Public documentation facts"; and seam 3 of "Testing Decisions"
hold the decisions this ticket implements.

## What to build

Given a labels handler and a plot context, the labels factory returns a renderer that draws
one label image on the axes: one colour per id, unlabeled pixels not drawn, boundaries
crisp at any zoom, at the extent an image on the same grid would take.

After the change, in a new private labels module in the spatial plotting package, with
nothing re-exported:

- `LabelsStyle` sits over `RasterStyle` and carries `cmap` (default `None`), `alpha`
  (default 0.5), and `color` (default `None`). Its `cmap` is a sibling of the image style's
  with its own docstring, not one inherited field: an intensity colormap and a categorical
  table are different things. From a labels element it takes only `scale`, the one field
  that element has.
- Validation happens when the style is built. Its `__post_init__` calls the colour seam's
  labels function and discards the result, so a bad `cmap` or `color` fails before any
  raster is read. `alpha` is one float in `[0, 1]`, checked there with the package value
  error. The existing alpha range error's message speaks of datashader's dual scale, so
  give it a parametrised message or add a sibling, following the log-then-raise pattern.
- `to_kwargs()` lays a nearest-neighbour `imshow` interpolation constant from
  `SpatialPlotDefaults` under the user's keywords, so a user `interpolation` wins. A
  default on the `kwargs` field was rejected: building a style from inputs replaces that
  dict wholesale when any `imshow` keyword is passed.
- `LabelsRenderer` builds the labels colour transform from the style's `cmap`, `color`, and
  `alpha` in the display-image hook and passes no `alpha` keyword to `imshow`: opacity
  lives in the colour seam.
- `LabelsRendererFactory` pins the labels element type, `LabelsStyle`, and
  `LabelsRenderer`, and its query-keyword hook passes `scale` alone.

The `LabelsStyle` docstrings carry the facts the spec lists, written under the
documentation skill; the reference drafts are in decision ticket 08 of this directory. The
class states once that a label image (segmentation mask) is an integer raster of instance
ids, that id `0` is unlabeled and never drawn, and that label images draw nearest-neighbour
unless `interpolation` is given, and it notes that a coarse scale of a multiscale label
image can drop small objects. A `Raises` section lives on the class only.

For the extent test: the image builder assigns integer-origin coordinates and the labels
builder assigns pixel-centre coordinates, so default outputs sit half a pixel apart. The
test assigns the label image's `y` and `x` coordinates to its image before comparing the
two renderers. The image builder is not changed.

The crop-too-small test is not repeated here. The guard belongs to the shared renderer
base and the image leaf already pins it.

## Blocked by

- 11: `LabelsHandler` samples nearest neighbour over a shared raster handler base. The
  factory holds a `LabelsHandler` and calls its `query`.
- 12: Label ids map to colours in the colour seam. The style validates through that
  ticket's function and the renderer draws that ticket's transform.
- 13: Raster bases sit under the image style, renderer, factory, and layer. The three
  classes here are leaves over those bases.

## Prior art

`ImageStyle`, `ImageRenderer`, and `ImageRendererFactory`, and the image plotting test
module, which the new test module mirrors.

## Acceptance criteria

- [ ] A new plotting test module pins that building a `LabelsStyle` from inputs reaches the
      colour seam's validation, with one boundary error surfacing through it, and that
      `alpha` outside `[0, 1]` raises the package value error with a message that fits a
      label image
- [ ] The factory returns a `LabelsRenderer` carrying a `LabelsStyle`, with `scale` set only
      for a multiscale label image
- [ ] The renderer's data is the 2-D integer label image, which is the observable form of a
      query without channels
- [ ] `render()` draws exactly one artist, nearest-neighbour by default and with the user's
      `interpolation` when one is given
- [ ] The artist's extent equals the image renderer's for one grid, the test assigning the
      label image's coordinates to its image
- [ ] No `alpha` keyword reaches `imshow` from the labels renderer
- [ ] The image plotting tests pass unchanged, the crop-too-small test among them, and the
      new module does not repeat it
- [ ] The nearest-neighbour default is a constant on `SpatialPlotDefaults`, and
      `sidus.plotting` exports what it did
- [ ] The `LabelsStyle` class and field docstrings state the facts listed in the spec, in
      the vocabulary it sets: *label image*, with *segmentation mask* once

## Skills

tdd, sidus-pytest-conventions, sidus-dataflow-management, sidus-exceptions,
sidus-spatial-coordinate-systems, sidus-documentation
