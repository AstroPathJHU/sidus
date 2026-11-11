# Resolver default for Xenium labels

Type: grilling
Status: resolved
Blocked by: None

## Question

The resolver's default labels name is `labels`, but the Xenium loader stores a sample's
labels as `cells_labels`, so a sample-only selection finds the image and misses the
labels. Decide how a sample-only selection reaches a Xenium sample's labels: the loader
registers labels under the default name; the resolver falls back to the sample's only
labels element when the default is absent; or the defaults table gains the Xenium
names. Account for a sample that holds both cell and nucleus labels, and keep the
`sampleid_<id>_<label>` convention and explicit-label selection unchanged.

## Answer

Resolved 2026-11-09 with Ben, grilled in two rounds against the resolver, the lookup
helper, the handlers, the image layer, and the Xenium loader as they stand on this
branch, with a probe through the real resolver.

- **Premise corrected.** The resolver's default labels name is a *label suffix*, not a
  literal name: a sample-only typed selection matches every element of the sample whose
  label ends in `labels`. A Xenium sample's `cells_labels` and `nucleus_labels` are both
  reached today, a sample holding only cell labels resolves exactly that one, and an
  explicit label narrows to one. None of the three remedies the question named is
  needed: the loader keeps `cells_labels` and `nucleus_labels`, the
  `sampleid_<id>_<label>` convention and explicit-label selection are unchanged, and the
  resolver gains no Xenium names and no fallback.
- **Several label images in one sample.** A sample-only selection yields every label
  image of the sample and the plot draws each as its own renderer entry, stacked in
  resolution order, which is the order the `SpatialData` holds them: insertion order in
  memory, alphabetical after a zarr round trip, so every loader path puts cell labels
  under nucleus labels. No sort is added. This mirrors the shapes layer drawing both
  boundary elements and the labels handler's no-id `query()` returning a dict keyed by
  element id (ticket 02). A caller who wants one label image names it. Accepted visual
  consequence: a nucleus pixel over the same-id cell draws the same hue twice at alpha
  0.5 and reads darker.
- **Nucleus labels in the loader.** Already load whenever requested. The commented-out
  path is the cells table's annotation target pointing at nucleus labels, because one
  cell holds several nuclei; that is table work and out of scope for this map.
- **Vocabulary.** The glossary gains **Default label**: the label a typed selection looks
  up when the caller names no element, `image` for images and `labels` for label images,
  matched as a suffix; shapes, points, and tables have none and yield every element of
  the sample.
- **Public text.** The shared `labels` argument text states that a sample-only selection
  draws every label image of the sample and drops the channels example; carried on the
  map's "Public docs for the labels arguments" fog item, written once after ticket 06.

Test seam, for the spec's testing section: the resolver test module pins, through
`resolve_elements` on a `SpatialData` built from two `create_labels` elements for one
sample and one for another, that a sample-only typed selection yields both of the first
sample's label images and the second's single one, and that an explicit label yields
exactly one. The raster layer's test pins only its delta, that two resolved label images
become two renderer entries.

## Comments

**2026-11-09, facts established before round 1 (probe through the real resolver, no
fixture).** The ticket's premise does not hold on this branch. The resolver's default
labels name is matched as a label suffix, not a literal name, so a sample-only selection
of a sample holding `cells_labels` and `nucleus_labels` resolves both label images, and
a sample holding only `cells_labels` resolves exactly that one. An explicit label narrows
to one. Images resolve the same way through the `image` suffix. With two label images in
one sample the resolver returns two elements; the image layer's loop would draw each,
while the handler's single-element accessor with no id raises the existing
multiple-elements error. The Xenium loader loads nucleus labels whenever they are
requested; what is commented out is only the cells table's annotation target pointing
at nucleus labels, because a cell holds several nuclei. Xenium is the only loader that
produces label images.

**2026-11-09, round 1 settled with Ben.** (1) The ticket's premise is corrected: the
suffix rule already reaches Xenium labels; loader names, the element-label convention,
and explicit-label selection stay unchanged. (2) A sample holding both cell and nucleus
label images draws every resolved label image, one renderer entry each, mirroring the
shapes layer with both boundary elements; a caller who wants one names it. (3) The
"nucleus labels in the Xenium loader" fog item is struck; the cells table's nucleus
annotation target is table work, out of scope for this map. (4) The glossary gains
**Default label**.

**2026-11-09, round 2 settled with Ben.** (5) Draw order is resolution order, no sort.
(6) The public-text constraint folds into the existing docs fog item. (7) The resolver
test module owns the one-to-many pin; the layer test pins only its delta.
