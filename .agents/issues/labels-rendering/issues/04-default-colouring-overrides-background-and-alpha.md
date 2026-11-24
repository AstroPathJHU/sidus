# Default colouring, override forms, background, and alpha

Type: grilling
Status: resolved
Blocked by: 03

## Question

Settle the labels style defaults the old spec marked "review me", after reacting to
the prototype. Decide: the default palette and how a label id maps to a colour so the
mapping is deterministic across shows and across samples; the override forms a user may
pass through `labels_kwargs` (a colormap name, a list of colours, an explicit
id-to-colour mapping) and how each is validated; whether background `0` is always
transparent or only by default; and whether alpha applies to non-background labels only
and what its default is.

These fields become the labels style's public surface, so name them with the final
argument names.

## Answer

Resolved 2026-11-08 with Ben, grilled in one round against the colour seam, the shapes
and image styles, and the prior-art and prototype answers. The palette, alpha value,
id-to-colour mapping, and `0` transparency were settled by [Prototype label palettes
over an image](03-prototype-label-palettes-over-an-image.md); this ticket settles the
override forms, their validation, what is fixed, and the final names.

- **Argument names.** `cmap`, `alpha`, and `color`, the names the shapes style already
  teaches and the image style shares for `cmap`. Categorical intent lives in the field
  docstrings ("indexed modularly on the raw id"), not in the name. Which style class
  carries these fields and which image fields it drops is ticket 06's decision.
- **`cmap` override forms.** A colormap name, a `Colormap` object, a list of colours,
  or an integer-keyed mapping from id to colour. A `DataFrame` is refused: it needs a
  category column name and a label image has none. A name resolves through the seam's
  existing matplotlib-then-colorcet lookup, so `cet_glasbey` and `tab20` both work and
  an unknown name raises the seam's existing unknown-colormap error. A continuous name
  such as `viridis` is accepted and indexed modularly over its entries, as a listed
  colormap is; no categorical-or-continuous heuristic is added. A name, object, or list
  of `n` colours is indexed `(id - 1) % n` on the raw id, the rule the prototype settled
  for glasbey.
- **Mapping semantics: partial is the highlight idiom.** An id present in the raster but
  absent from the mapping draws as unlabeled, transparent, and the docstring says so.
  This differs on purpose from the shapes normaliser, which raises on a missing
  category: a label image's ids are instances by the thousand and vary per crop, so
  naming every id by hand is not a thing an analyst does, whereas a shapes category set
  is small and known. napari and spatialdata-plot behave the same way. Keys must be
  Python or numpy integers; any other key type raises the package's type error at the
  style boundary.
- **Id `0` is fixed transparent.** Never drawn, under every form. A mapping that names
  key `0` raises the package's value error stating that `0` is unlabeled and never
  drawn; a silent ignore would hide a typo in the one key that matters, and painting
  unlabeled pixels is the images layer's job.
- **`alpha`.** One float in `[0, 1]`, default 0.5 (settled), applied to every labeled
  pixel, overridable per call. Validated at the style boundary with the package's value
  error. Per-colour alpha carried by a list or mapping entry (an RGBA tuple, an
  eight-digit hex) is dropped: colours are read as RGB and the layer alpha is the only
  opacity, matching the prior-art agreement that alpha is one scalar on the layer. The
  existing `AlphaRangeError` message speaks of datashader's dual scale, so the
  implementer parametrises its message or adds a sibling; a build detail.
- **`color`: a flat fill.** `labels_kwargs={"color": "red"}` draws every labeled pixel
  in one colour, the shapes idiom. Internally a one-entry table under the same modular
  rule. When both `color` and `cmap` are given, `color` wins, as the shapes renderer
  prefers it today; no warning, matching shapes.
- **Not validated here.** Integer-ness and sign of the ids: the SpatialData labels model
  owns integer-ness (ticket 02), and a negative id indexes modularly without error.
  Invalid colour values inside a list or mapping raise matplotlib's own error through
  the seam's existing colour parsing.

Test seams, for the spec's testing section: the labels style test module pins the
boundary errors (a mapping key `0`, a non-integer mapping key, `alpha` outside `[0, 1]`,
a `DataFrame` `cmap`) through `from_inputs`; the rendered-pixel contract (an unmapped
id transparent, `color` winning over `cmap`, per-colour alpha dropped, a continuous
name indexed modularly) is pinned once at the colour-seam interface ticket 05 names,
and the layer test pins only its delta, that `labels_kwargs` and `update_labels_style()`
reach those fields. Label images come from the `create_labels` factory.

## Comments

**2026-11-09, amended by [Where categorical label colouring lives in the colour
seam](05-where-categorical-label-colouring-lives.md).** The test placement above moves:
the `cmap` and `color` boundary errors (a `DataFrame`, a non-integer mapping key, key
`0`) are owned by the colour seam's normaliser tests, since the normaliser is where
those rules live; the labels style test pins only its delta, that `from_inputs` reaches
the normaliser and that `alpha` is range-checked. The pixel contract is pinned at the
labels colour transform's display method in the colour test module. The decisions above
are unchanged.
