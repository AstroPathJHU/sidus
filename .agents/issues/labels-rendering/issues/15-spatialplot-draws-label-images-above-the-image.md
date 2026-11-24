# 15: `SpatialPlot` draws label images above the image

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. The Layer, `SpatialPlot`,
and "Draw order" decisions under "Plotting: style, renderer, factory, layer"; the
"Selection" section; the shared `labels`, `labels_kwargs`, and `update_labels_style()`
facts under "Public documentation facts"; and seams 4 and 5 of "Testing Decisions" hold the
decisions this ticket implements.

## What to build

`SpatialPlot(data, labels=...).show()` draws a sample's label images over its image,
however the plot was requested, and an analyst styles them through `labels_kwargs` and
`update_labels_style()` like every other layer.

Today the plot's labels layer is an image layer. A labels-only plot fails with the images
lookup error, and a plot of a sample with its labels draws the image twice. Layers also
draw in the order their element types were requested, and a request by sample id appends
images last. A probe during the spec review showed the consequence: a plot requested by
sample id and `labels` alone shows the labels layer first and the images layer second, and
of two `imshow` artists at one z-order the later covers the earlier.

After the change:

- `LabelsLayer` sits over `RasterLayer`, pins the labels element type, the labels factory,
  and `LabelsStyle`, and takes its style through a `labels_kwargs` keyword, named as the
  other layers name theirs.
- `SpatialPlot` builds a `LabelsLayer` from `labels_kwargs`, and its layer hints grow by
  that class. The `labels_kwargs` and `update_labels_style()` lifecycle is unchanged:
  forward to the layer, clear its renderers, draw a new figure on the next show. The
  permissive `imshow` passthrough stays.
- A sample-only selection draws every label image of the sample, each as its own renderer
  entry in resolution order, with no sort. A caller who wants one names it.
- `show()` draws the layers in element-type order (images, label images, shapes, points)
  whatever order the element types were requested or added in, which is what its docstring
  already states. Which element types a plot draws does not change, and no z-order is set
  on any artist.
- The public docs state the facts the spec lists, written under the documentation skill;
  the reference drafts are in decision ticket 08 of this directory. The shared `labels`
  argument text speaks of selection, uses `scale` in its example, and says a sample-only
  selection selects every label image of the sample, with its substitution placeholders
  intact. `labels_kwargs` on `SpatialPlot` and `show()` names `cmap`, `alpha`, `color`, and
  the `imshow` passthrough and points at `LabelsStyle`. The `SpatialPlot` class docstring
  gains its `labels_kwargs` line and the missing sibling `*_kwargs` lines.
  `update_labels_style()` carries the one `Examples` block: a palette name, a flat `color`
  with `alpha`, and a partial mapping that highlights ids.

A datashaded shapes or points layer also draws through `imshow` at the default z-order, so
the draw-order change orders it as well. That was read from the code and not run. If an
existing test changes because of it, record what it showed in a comment on this ticket.

The plot tests need an image and a label image in one sample. Default outputs of the two
builders sit half a pixel apart; no test here depends on the two registering.

## Blocked by

- 14: A label image renders from its style, renderer, and factory. The layer builds its
  renderers through that ticket's factory and style.

## Prior art

`ImageLayer` and the shapes and points layers, for a leaf layer and its `*_kwargs`
constructor. `SpatialPlot`'s `update_*_style` methods. The existing image repr test, for
asserting that printing a plot queries nothing.

## Acceptance criteria

- [ ] A labels layer class in the layers test module pins, on `sdata_labels`, that the
      lookup error reads "No 'labels' found" when no label image is selected
- [ ] A sample holding two label images, built in the test from the factory, yields one
      renderer and one `imshow` artist for each
- [ ] `labels_kwargs` at construction and `update_style` land on the `LabelsStyle` fields,
      observed on the layer's style
- [ ] In the `SpatialPlot` test module, a labels-only plot shows without the images lookup
      error
- [ ] A plot requested by sample id and `labels` alone leaves exactly two artists on the
      axes in draw order, the image first and the label image second, and that test fails
      on the order before `show()` is changed
- [ ] Printing a labels plot resolves its elements without querying the label image, pinned
      beside the image repr test
- [ ] The existing spies on `update_labels_style()` and on viewport changes clearing the
      labels renderers pass unchanged, as do the rest of the plotting tests
- [ ] `SpatialPlot` builds a `LabelsLayer`, no labels request reaches an image layer, and
      `sidus.plotting` exports what it did
- [ ] The shared `labels` text, both `labels_kwargs` entries, the class docstring's
      `*_kwargs` lines, and `update_labels_style()` with its examples state the facts in
      the spec, saying *label image* and naming no loader

## Skills

tdd, sidus-pytest-conventions, sidus-dataflow-management, sidus-documentation
