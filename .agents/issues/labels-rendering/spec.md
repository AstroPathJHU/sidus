# Labels rendering for `SpatialPlot`

Status: needs-triage

Extracted 2026-08-24 from the spatial plotting review (`.agents/issues/spatial-plots/spec.md`,
defect B5 and its upstream items) per that review's §5 decision 1. Test seams confirmed with
Ben 2026-08-24. Design defaults below are synthesized and awaiting Ben's review — hence
`needs-triage` rather than `ready-for-agent`.

## Problem Statement

As a spatial-omics analyst I cannot visualize segmentation labels with `sidus`. Passing a
labels element to `SpatialPlot` either re-renders the sample's images instead of the labels
(with an explicit bbox) or crashes while computing bounds (without one), because the labels
layer is an images layer in disguise and the underlying image utilities assume a channel
dimension that 2-D label rasters do not have. Even if the data reached the screen, integer
label ids would be pushed through the images' intensity colour transform, which is meaningless
for categorical ids.

## Solution

`SpatialPlot(data, labels="…").show()` renders label rasters as first-class layers: each
label id gets a distinct, deterministic colour, the background is transparent so labels
compose naturally over tissue images, boundaries stay crisp at any zoom, and bbox cropping,
coordinate systems, multiscale selection, and style updates behave exactly as they do for the
other layers. Selecting labels alone, or together with images, shapes, and points, just works.

## User Stories

1. As a spatial-omics analyst, I want to plot a segmentation labels element by name, so that
   I can inspect a sample's segmentation without leaving sidus.
2. As a spatial-omics analyst, I want labels rendered over the sample's tissue image, so that
   I can judge segmentation quality against the underlying morphology.
3. As a spatial-omics analyst, I want each label id drawn in a distinct colour, so that
   neighbouring objects are visually separable.
4. As a spatial-omics analyst, I want label colours to be deterministic across repeated shows
   and across samples, so that the same object keeps its colour while I iterate.
5. As a spatial-omics analyst, I want the background label to be transparent, so that the
   image underneath remains visible wherever nothing was segmented.
6. As a spatial-omics analyst, I want to supply my own colour mapping (a colormap name, a
   list of colours, or an explicit label→colour mapping), so that figures match my
   publication palette.
7. As a spatial-omics analyst, I want to control the opacity of the labels layer, so that I
   can balance the overlay against the image.
8. As a spatial-omics analyst, I want label boundaries to stay crisp rather than smoothed,
   so that object outlines are not blurred by interpolation.
9. As a spatial-omics analyst, I want to select labels via a sample id the same way I select
   other element types, so that the loose-selector conventions stay uniform.
10. As a spatial-omics analyst, I want bbox cropping to apply to labels, so that I can zoom
    into a region of the segmentation.
11. As a spatial-omics analyst, I want labels drawn in the requested coordinate system, so
    that they stay registered with the other layers under transforms.
12. As a spatial-omics analyst, I want multiscale label rasters to pick a rendering scale the
    same way images do, so that large segmentations stay responsive.
13. As a spatial-omics analyst, I want a plot without an explicit bbox to compute its extent
    from 2-D label rasters, so that labels-only plots work out of the box.
14. As a spatial-omics analyst, I want `labels_kwargs` at construction and
    `update_labels_style()` between shows, so that labels styling follows the same lifecycle
    as every other layer.
15. As a spatial-omics analyst, I want a labels plot inside `SubPlots`, so that segmentation
    panels compose into figure grids.
16. As a spatial-omics analyst, I want a clear error when I request a labels element that
    does not exist, so that typos fail fast instead of rendering nothing.
17. As a spatial-omics analyst, I want a clear error when my bbox crops a raster to fewer
    than two pixels, so that degenerate crops do not surface as cryptic internal failures.
18. As a spatial-omics analyst, I want printing the plot object to describe the labels layer
    without loading raster data, so that notebook reprs stay fast.
19. As a package maintainer, I want one raster layer implementation parameterized by element
    type, so that images and labels do not drift apart as duplicated code.
20. As a package maintainer, I want the upstream image utilities to handle channel-less
    rasters, so that every bounds consumer works with labels, not only plotting.
21. As a documentation reader, I want the labels parameters documented alongside the other
    layer kwargs, so that I can discover the feature from the API reference.
22. As a downstream developer, I want the labels layer to resolve through the same typed
    handler accessors as other layers, so that my extensions can rely on one access pattern.

## Implementation Decisions

- The raster layer class is parameterized by element type; the labels layer is the same class
  bound to the labels element type and resolves its elements through the typed
  handler-accessor seam (`ElementHandler.labels`, an `ImageHandler`), not through the images
  handler.
- A labels style derives from the image style with: no intensity colour transform,
  nearest-neighbour interpolation, and a categorical colour mapping. These defaults are what
  make a raster "labels" rather than "image".
- Default colouring (synthesized, review me): a listed categorical palette keyed
  deterministically by label id (stable across shows and samples). User overrides accepted as
  a colormap name, a list of colours, or an explicit label→colour mapping via `labels_kwargs`,
  validated through the existing image-cmap validation seam.
- Background label `0` (synthesized, review me): fully transparent by default; opacity of
  non-background labels follows the style's alpha (default opaque), adjustable via
  `labels_kwargs`.
- Multiscale label rasters use the same scale-choice rule as images (coarsest scale covering
  the viewport, per the spatial-plots review decision 4).
- Upstream: the image-properties utility derives dimensionality from the raster's dims so
  channel-less 2-D rasters work for bounds and extents everywhere, not only in plotting.
- Upstream: the image handler raises the package's standard value-error style when a bbox
  crops a raster to fewer than two pixels in either axis, matching the render-side guard the
  spatial-plots stage adds.
- `update_labels_style()` forwards labels-style keys and clears the layer's renderers, the
  same contract as the other `update_*_style` methods; `show()` follows the
  new-figure-per-show contract from the spatial-plots review decision 3.
- Element naming, sidus table attrs, and loose-selector normalization are unchanged; labels
  selection flows through the existing resolver.

## Testing Decisions

- A good test asserts externally observable behavior at the confirmed seams — which elements
  ended up rendered, colours/extents/transparency on the axes, errors raised — never private
  call sequences.
- Seams (confirmed with Ben): (1) the public `SpatialPlot(labels=…).show()` entry for all
  behavior pins; (2) the typed handler accessor for layer-level tests with real handlers;
  (3) the existing upstream test modules for the image-properties and image-handler fixes;
  (4) the raster layer's new element-type parameter is the only new seam, and the labels
  style is tested through seams 1–2 rather than directly.
- Real fixtures and factories only: a labels fixture parsed through the SpatialData labels
  model with non-zero label ids (an all-zero raster cannot pin colouring), added to the
  existing image fixture; no mocks for sidus handlers or styles; `mocker` only to spy.
- Prior art: the plotting test suites against `mock_sdata*` fixtures, the handler tests under
  the tools test tree, and the utils image tests; warnings are errors throughout.
- Behaviours pinned: labels render as labels (images untouched), distinct deterministic
  colours per id, transparent background, crisp interpolation, bbox crop, 2-D auto-bounds,
  multiscale scale choice, style-update lifecycle, missing-element error, degenerate-crop
  error, repr without data loading.

## Out of Scope

- A legend for label ids (the legend path is being rebuilt for shapes in the spatial-plots
  stages; labels legends are a follow-up).
- Colouring labels by annotation-table columns (e.g. phenotype per segmented cell) — a
  future feature that will ride on the annotation-join machinery.
- Interactive (holoviews) labels rendering.
- Label boundary/contour outlines as a separate style.
- Tutorial/notebook updates (the spatial-plots review §6 owns the notebook pass; a labels
  example belongs there once this lands).
- Everything else in the spatial-plots review stages — this spec is independent of them and
  they do not block on it.

## Further Notes

- Provenance: spatial-plots review ledger defect B5 (probes Q1/Q1b) plus its §6 upstream
  items; that ledger records the reproduction evidence.
- The spatial-plots docs stage intentionally keeps `update_labels_style` documentation
  honest ("no labels colouring yet") until this spec lands.
- Rendering caveat to confirm during implementation: coarse multiscale levels of a labels
  raster can drop small objects; this is a display concern only, but worth a docstring note.
- Synthesized defaults above are marked "review me"; Ben reviews them before this moves to
  `ready-for-agent`.

## Comments

- 2026-11-04: a wayfinder map now charts the decisions this spec waits on; see
  [map.md](map.md). The implementation section is stale against the current handler
  and query code and is rewritten by `to-spec` from the resolved map; the user stories
  and test seams stand.
