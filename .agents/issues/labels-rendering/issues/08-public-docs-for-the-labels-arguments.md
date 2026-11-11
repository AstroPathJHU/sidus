# Public docs for the labels arguments

Type: grilling
Status: resolved
Blocked by: None

## Question

The labels style fields are settled (`cmap`, `alpha`, `color` on `LabelsStyle`, ticket
06) and so are their semantics (tickets 04 and 05) and what a sample-only selection
draws (every label image of the sample, ticket 07). Decide what the public docstrings
say: the shared `%{labels}s` argument text that `SpatialPlot` and the other entry points
interpolate, which today shows a channels example that does not apply to a label image
and must state that a sample-only selection draws every label image of the sample; the
`labels_kwargs` text on `SpatialPlot.__init__` and `show()`; the `update_labels_style()`
docstring; and the `LabelsStyle` field docstrings a reader meets through the API
reference. Decide which override forms the examples show (a palette name, a flat
`color`, a partial id mapping as the highlight idiom), whether the docs state that id
`0` is unlabeled and never drawn, and how the text names the element (label image, per
the glossary). The docstring substitution placeholders stay intact.

## Answer

Resolved 2026-11-09 with Ben, one grilling round against the shared argument
substitutions, the `SpatialPlot` and `show()` docstrings, the image and shapes style
fields, and the glossary. Ben accepted the recommendations and then ruled on the
ticket's granularity: docstring wording is build work under the `sidus-documentation`
skill, not a wayfinder decision. The spec therefore records only the facts the public
docs must state; the drafts below are reference for the implementer, not contract.

- **Shared `labels` argument text.** The substitution is interpolated by `SpatialPlot`,
  `query()`, and the resolver, so it speaks of selection, never drawing. It drops the
  channels example in favour of the one element variable a label image has (`scale`),
  and states that a sample-only selection selects every label image of the sample.
- **Plot-side text.** `labels_kwargs` on `SpatialPlot` and `show()` names the three
  style fields plus the `imshow` passthrough, points at `LabelsStyle`, and states that
  every label image of a sample-only selection is drawn as its own layer in resolution
  order. The `SpatialPlot` class docstring gains a `labels_kwargs` line, and the
  implementer adds the missing sibling `*_kwargs` lines in the same pass, one line each.
  `update_labels_style()` keeps its siblings' shape, says *label image*, and carries the
  examples.
- **`LabelsStyle` docstrings.** The class states, once, that a label image (segmentation
  mask) is an integer raster of instance ids, that id `0` is unlabeled and never drawn,
  and that label images draw nearest-neighbour unless `interpolation` is given. `cmap`
  states the accepted forms, the `(id - 1) % n` cycle, that a mapping leaves unnamed ids
  unlabeled (the highlight idiom) and may not name `0`, and that `None` is glasbey.
  `alpha` states the `[0, 1]` range and that per-colour opacity is ignored. `color`
  states it is one colour for every labeled pixel and wins over `cmap`. A `Raises`
  section lives on the class only.
- **Examples.** One `Examples` block on `update_labels_style()` with the three forms:
  a palette name, a flat `color` with `alpha`, and a partial mapping highlighting ids.
  None elsewhere.
- **Vocabulary.** *Label image* in all public prose, *segmentation mask* once as a
  bridge, never "labels raster" or "labels layer". No loader names in public text.

### Draft text (reference, not contract)

Shared argument:

> labels: Label image to select in the SpatialData object. Allows an element name, an
> element suffix, sequence of names/suffixes, direct DataArray/DataTree objects, or a
> mapping of a name to specific element variables (e.g. ``{"labels": {"scale":
> "scale0"}}``). When only ``sampleid`` is given, every label image of the sample is
> selected. See the note below ...

`labels_kwargs`:

> Keyword arguments for the label image style: ``cmap``, ``alpha``, ``color``, and any
> ``imshow`` keyword; see `LabelsStyle`. With a sample-only selection, every label
> image of the sample is drawn as its own layer in resolution order.

`LabelsStyle` class:

> Style for label image display in spatial plots. A label image (segmentation mask) is
> an integer raster whose pixel values are instance ids. Each id is drawn in one colour
> over the image beneath it; pixels with id ``0`` are unlabeled and are never drawn.
> Label images draw with nearest-neighbour interpolation unless an ``interpolation``
> keyword is given.

`cmap`:

> Colours for the label ids. Accepts the name of a matplotlib or colorcet colormap, a
> ``Colormap``, a list of colours, or a mapping from integer id to colour. A name,
> colormap, or list of ``n`` colours is cycled over the ids, so id ``k`` takes colour
> ``(k - 1) % n`` and the same id takes the same colour on every show and in every
> sample. A mapping draws only the ids it names and leaves every other id unlabeled,
> which highlights a chosen set of ids; it may not name ``0``. ``None`` uses the
> glasbey palette.

`alpha`: Opacity of every labeled pixel, in ``[0, 1]``. Opacity carried by individual
colours in ``cmap`` or ``color`` is ignored.

`color`: One colour for every labeled pixel. Takes precedence over ``cmap``.

Examples on `update_labels_style()`: ``cmap="tab20"``; ``color="red", alpha=0.3``;
``cmap={12: "yellow", 40: "cyan"}``.

## Comments

**2026-11-09, grilling round 1 settled with Ben.** All eight recommendations accepted
(shared text speaks of selection and drops the channels example; `labels_kwargs` on
both plot sites with sibling lines added; `update_labels_style()` carries the examples;
`LabelsStyle` states the `0` rule once and the cycle formula; `Raises` on the class
only). Ben then ruled that this granularity does not belong on the map: the spec
carries the facts the docs must state, and wording is the implementer's under the
documentation skill. Recorded as a standing preference on the map.
