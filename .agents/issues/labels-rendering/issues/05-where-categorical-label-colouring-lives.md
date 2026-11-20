# Where categorical label colouring lives in the colour seam

Type: grilling
Status: resolved
Blocked by: 04

## Question

`tools._colors` owns colour resolution for plotting, and renderers stay free of colour
decisions. Categorical colouring of integer ids is new there. Decide where it lives,
given the override forms ticket 04 settled: a categorical normalizer beside the
existing `ColorMapNormalizer` subclasses, a branch inside `ColorTransform`, or a new
class; what it takes in (the raster or the ids) and returns (an RGBA array the renderer
passes to `imshow`); and how background transparency and alpha are applied inside the
seam rather than in the renderer.

## Answer

Resolved 2026-11-09 with Ben, grilled in two rounds against the colour seam, the image
and shapes colour paths, and the answer of [Default colouring, override forms,
background, and alpha](04-default-colouring-overrides-background-and-alpha.md).

- **Two pieces, mirroring the images path.** A labels colormap normaliser sits beside the
  `DataFrame` and `Image` normalisers, with a thin module function in the pattern of
  `validate_image_cmap` and `validate_dataframe_cmap`; a labels colour transform sits
  beside `ColorTransform`. `ColorTransform` stays about intensity mixing and gains no
  categorical branch, and the style never carries a seam object.
- **Normaliser contract.** Takes `cmap` and `color`, no raster. A `DataFrame` is refused
  with the package type error. A mapping's keys must be Python or numpy integers (type
  error otherwise) and may not name key `0` (value error stating that `0` is unlabeled
  and never drawn). `color` wins over `cmap` and becomes a one-entry table inside the
  seam, so the renderer passes style fields through untouched. `cmap is None` resolves
  to glasbey through a labels constant in `ColorCONST` beside the shapes fallback
  (recommended name `DEFAULT_LABELS_CMAP`, value `cet_glasbey`); the style field defaults
  to `None`. All colour parsing delegates to the existing `ColorMapNormalizer` with no
  categories declared: a name resolves through the matplotlib-then-colorcet lookup, a
  list parses colour by colour, a mapping sorts by key, and per-colour alpha is dropped by
  the existing `Color` parsing with no new code. It returns a `NormalizedColorMap`:
  `values=None` for the cyclic forms (name, `Colormap`, list, `color`), indexed
  `(id - 1) % n` on the raw id; `values=sorted keys` for an integer-keyed mapping, where
  an id absent from the keys draws as unlabeled. No dense table is ever expanded, so a
  sparse mapping with a very large key costs nothing.
- **Transform contract.** Takes the queried label image as a 2-D `DataArray` (dask-backed
  or not) plus the raw `cmap`, `color`, and `alpha`, and normalises internally through
  the same module function. Returns a float32 RGBA array shaped `(y, x, 4)`: RGB from the
  lookup; alpha equal to `alpha` on labeled, mapped pixels and `0` with zeroed RGB on
  unlabeled (id `0`) and unmapped pixels. Transparency and alpha therefore live wholly in
  the seam, and the renderer passes no `alpha` keyword. Lazy input stays lazy: the lookup
  runs per block (modular index into the table for the cyclic forms; sorted-key search
  plus an equality check for a mapping) and `imshow` triggers the compute as it does for
  images. No shape or dtype guard: the SpatialData labels model and the labels handler
  own 2-D integer-ness (tickets 02 and 04).
- **Validation flow.** The style's `__post_init__` calls the thin module function and
  discards the result, so a bad `cmap` or `color` fails at `from_inputs`, before any
  query runs; `alpha` is range-checked on the style since it is a plain field. Render
  time normalises again through the same path. Parsing at most a few hundred colours
  twice is invisible beside the raster work, and no state crosses the style boundary.
- **Renderer.** The labels `render()` is the image renderer's body with the transform
  class swapped: build the transform from the style fields, take its display image, draw
  with `imshow` at the extent and origin the image layer uses, nearest-neighbour
  interpolation as carried from the old spec. Which class carries these fields and how
  the factory reaches it is ticket 06's.
- **Placement and exposure.** The normaliser and its function go below the image
  normaliser; the transform below `ColorTransform`. The colour module is private and
  nothing re-exports it, so no public export changes.
- **No glossary terms** for the two colouring forms; Ben declined the proposal.

Test seams, for the spec's testing section, amending ticket 04's placement: the colour
test module owns the normaliser's boundary errors (`DataFrame`, non-integer key, key
`0`), `color` winning over `cmap`, the glasbey default, and the two representations; it
also pins the pixel contract at the transform's display method (id `0` transparent, an
unmapped id transparent, `alpha` applied to every labeled pixel, per-colour alpha
dropped, a continuous name indexed modularly) and laziness for dask input with a compute
spy, as the `ColorTransform` tests do. The labels style test pins only its delta: that
`from_inputs` reaches the normaliser (one boundary error surfacing through it) and the
`alpha` range check. The layer test pins that `labels_kwargs` and `update_labels_style()`
reach the fields, unchanged from ticket 04. Label images come from the `create_labels`
factory.

## Comments

**2026-11-09, grilling round 1 settled with Ben.**

- Two pieces mirroring the images path: a labels colormap normaliser beside the
  `DataFrame` and `Image` normalisers, callable from the style with no raster, and a
  labels colour transform beside `ColorTransform` that takes the queried label image and
  returns what the renderer draws. Not a branch inside `ColorTransform`; not one class the
  style carries across its lifecycle.
- Internal representation reuses `NormalizedColorMap`: `values=None` for the cyclic forms
  (name, `Colormap`, list, `color`) indexed `(id - 1) % n`; `values=sorted keys` for an
  integer-keyed mapping, where an unmapped id is transparent. No dense table expansion.
- The normaliser owns the glasbey default when `cmap is None`, through a labels constant
  in `ColorCONST`; the style field defaults to `None`. `alpha=0.5` sits on the style field.
- The normaliser takes both `cmap` and `color` and resolves `color` winning inside the
  seam; the renderer passes the style fields through and the transform never sees
  `color`.
- Transform input is the label image `DataArray`; output is float32 RGBA `(y, x, 4)` with
  alpha applied inside the seam: `alpha` on labeled mapped pixels, `0` with zeroed RGB on
  unlabeled and unmapped pixels. Lazy input stays lazy via a per-block lookup; `imshow`
  triggers the compute as for images.
- Test placement amends ticket 04: the normaliser's tests own the `cmap`/`color` boundary
  errors; the style test pins its delta (`from_inputs` reaches the normaliser; `alpha`
  range-checked on the style); the pixel contract is pinned at the transform's display
  method in the colour test module.
- No glossary terms for the two colouring forms (Ben, overriding the recommendation).

**2026-11-19, amended after a design review with Ben.**

- **One name lookup.** The answer says a name resolves through the matplotlib-then-colorcet
  lookup and also that colour parsing delegates to `ColorMapNormalizer`. On this branch
  those were two lookups, since `ColorMapNormalizer` resolved strings through matplotlib
  alone: `glasbey` resolved through the first and not the second, and an unknown name
  raised a different error on each. The matplotlib-then-colorcet lookup comes out as a
  module function and `ColorMapNormalizer` uses it for both of its string lookups, so the
  answer holds as written. Names that resolved before resolve to the same colormap; a bare
  colorcet name now resolves for shapes and images too; an unknown name raises the seam's
  unknown-colormap error on every path. The holoviews plots keep their own lookups.
- **Validation cost.** "A few hundred colours twice" bounds the cyclic forms. A mapping
  parses one colour per key each time the style is built and again at render, so the
  mapping form is for highlight sets, not a colour per cell.
- **`color` and the transform.** The round-1 note that the transform never sees `color` is
  superseded by the answer: the transform takes `cmap`, `color`, and `alpha` and normalises
  internally.

Test seams, amended: the existing unknown-name pin stays; `ColorMapNormalizer` gains one
case for its delta, that a string `cmap` reaches the lookup.
