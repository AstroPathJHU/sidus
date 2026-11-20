# 12: Label ids map to colours in the colour seam

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. The "Labels colormap
normaliser", "Labels colour transform", and "Validation flow" decisions under "Colour
seam", and seam 2 of "Testing Decisions", hold the decisions this ticket implements.

## What to build

The colour seam turns a label image into the array a renderer draws: one colour per
instance id, the same colour for an id on every show, in every crop, and in every sample,
with unlabeled pixels never drawn.

Today nothing in the colour module colours integer ids. `ColorTransform` mixes channel
intensities and stays that way: it gains no categorical branch.

After the change two pieces sit beside their image counterparts in the private colour
module, and nothing is re-exported.

The labels colormap normaliser, with a thin module function in the pattern of the existing
validate functions, takes `cmap` and `color`, never a raster, and returns a
`NormalizedColorMap`:

- `cmap` of `None` resolves to glasbey through a labels constant in `ColorCONST` beside
  the shapes fallback, `DEFAULT_LABELS_CMAP` with the value `cet_glasbey`.
- The accepted forms are a colormap name, a `Colormap`, a list of colours, and an
  integer-keyed mapping from id to colour. A `DataFrame` raises the package type error. A
  continuous name such as `viridis` is accepted and indexed over its entries like a listed
  colormap; there is no categorical-or-continuous heuristic.
- The cyclic forms (a name, a `Colormap`, a list, `color`) return no values and are indexed
  `(id - 1) % n` on the raw id.
- A mapping returns its sorted keys as values. Keys must be Python or numpy integers, a
  type error otherwise. Key `0` raises the package value error stating that `0` is
  unlabeled and never drawn. An id present in the raster and absent from the mapping draws
  as unlabeled, which is how a caller highlights a few ids; this differs on purpose from
  the shapes normaliser, which raises on a missing category. No dense table is expanded.
- `color` is one colour for every labeled pixel, a one-entry table under the same rule, and
  wins over `cmap` with no warning.
- Colour parsing delegates to `ColorMapNormalizer` with no categories declared, so
  per-colour alpha is dropped by the existing parsing and an invalid colour raises
  matplotlib's own error. The sign and integer-ness of the ids are not validated.

The labels colour transform takes the queried 2-D label image, dask-backed or not, and the
raw `cmap`, `color`, and `alpha`, normalises through the same module function, and returns
a float32 RGBA array shaped `(y, x, 4)`:

- RGB comes from the lookup, and alpha equals `alpha` on labeled, mapped pixels.
- Unlabeled pixels and unmapped ids have alpha 0 and zeroed RGB.
- Lazy input stays lazy. The lookup runs per block: a modular index into the table for the
  cyclic forms, a sorted-key search with an equality check for a mapping.
- There is no shape or dtype guard, and `alpha` is not range-checked here; the labels style
  checks it in a later ticket.

The name lookup is pinned where it lives (ticket 10); these tests pin nothing further on
names.

## Blocked by

- 09: Label images are built by `create_labels` in `sidus.testing`. The transform tests
  take their label images from that factory.
- 10: One colormap name lookup serves the colour seam. The normaliser here delegates its
  names to the class that ticket changes, and the names it is documented to accept are
  true only once that lands.

## Prior art

The image colormap normaliser and `validate_image_cmap`, for the normaliser and its module
function. `ColorTransform` and its test class, for the display method and for asserting
laziness with a compute spy.

## Acceptance criteria

- [ ] The normaliser raises the package type error for a `DataFrame` and for a non-integer
      mapping key, and the package value error for key `0`
- [ ] `color` wins over `cmap`, and `cmap` of `None` resolves to glasbey through the new
      `ColorCONST` constant
- [ ] A name, a `Colormap`, a list, and `color` each normalise to a cyclic table with no
      values; a mapping normalises to its sorted keys
- [ ] At the transform's display method: id `0` is transparent; an id absent from a mapping
      is transparent with zeroed RGB; `alpha` is applied to every labeled pixel; per-colour
      alpha in a list or mapping entry is dropped
- [ ] A continuous colormap name is indexed `(id - 1) % n`, pinned with an id past the end
      of the table
- [ ] The output is float32 shaped `(y, x, 4)`, and a dask-backed label image is not
      computed by building the display array, asserted with a compute spy
- [ ] Each expected colour is read from the colormap's own entry at the index the rule
      gives, worked by hand, not from the transform's output
- [ ] `ColorTransform` is unchanged and its tests pass unchanged
- [ ] The normaliser, its module function, and the transform have docstrings stating the
      accepted forms, the index rule, and what is never drawn

## Skills

tdd, sidus-pytest-conventions, sidus-dataflow-management, sidus-exceptions,
sidus-documentation
