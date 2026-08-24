# Labels rendering for `SpatialPlot` — spec (draft for review)

Status: needs-triage

Extracted 2026-08-24 from `.agents/issues/spatial-plots/spec.md` (defect B5 and its §6
upstream items) per §5 decision 1: *build labels rendering, but as its own spec, reviewed
separately*. Evidence probes Q1/Q1b live in that review's ledger. Blocked on Ben's review of
the design and open questions below; the spatial-plots stages do not depend on this work.

## Problem (B5 + upstream)

Labels cannot be plotted today:

1. `spatial_plots.py:134` builds `self._labels = ImageLayer(...)` — the same class as the
   images layer, hard-wired to `ehandler.images` (`_spatial_layers.py:84-105`). With an
   explicit bbox, the labels layer re-renders the *images* (`_labels.renderers ==
   ['test_hires_image', 'test_lowres_image']`, probe Q1).
2. Without a bbox it never gets that far: `ImageProperties.from_spatial_image`
   (`utils/_images.py:167`) assumes a channel dimension (`ndim = image.ndim - 1`) and raises on
   2-D label rasters during `get_global_bounds` (probe Q1b).
3. There is no label-appropriate colouring — integer label ids would go through the images'
   asinh `ColorTransform`.

Related upstream (bundled here per the review's §6): `ImageHandler.get_image` crops that
produce 0/1-pixel results fail deep inside `ColorTransform` (spatial-plots B20 keeps a
render-side guard; the handler-side fix belongs with this work).

## Proposed design (for review)

1. **Layer plumbing:** parametrize the raster layer by element type —
   `ImageLayer.__init__(self, imshow_kwargs=..., *, element_type: str =
   DataElementType.IMAGES)` storing `self.ELEMENT_TYPE`, with `_get_renderers` iterating
   `ehandler.handler_for_element_type(self.ELEMENT_TYPE).element_ids()` (`get_renderer` already
   uses `handler_for_element_type`). `ImageRendererFactory` then receives the labels
   `ImageHandler` (`ElementHandler.labels`).
2. **Upstream 2-D fix:** `ndim = len(dims)` in `ImageProperties.from_spatial_image`
   (`utils/_images.py:167`), pinned in `tests/utils/test__images.py` (channel-less rasters).
3. **Colouring:** a `LabelsStyle(ImageStyle)` with `ctransform=None`,
   `interpolation="nearest"`, and a categorical colour mapping (listed cmap or label→colour
   dict via `validate_image_cmap`). This is the real design choice — see open questions.
4. **Handler empty crops:** guard/raise clearly in `ImageHandler.get_image`
   (`tools/handlers/_images.py`) for bboxes cropping to fewer than 2 pixels, matching the
   render-side `SidusValueError` added by spatial-plots Stage 1 Task 12.

## Open questions for Ben's review

- Colour mapping API: cmap name, listed cmap, or an explicit label→colour dict on
  `labels_kwargs`? Should colours be deterministic per label id across samples/plots?
- Background label `0`: transparent (so labels overlay images) or coloured?
- Default alpha/compositing when both an image layer and a labels layer are plotted?
- Does `update_labels_style` gain labels-specific keys, and what does Stage 2 of the
  spatial-plots review document for it in the meantime?

## Test plan (sketch)

- Fixture `mock_sdata_labels`: `Labels2DModel.parse` raster added to `mock_sdata_image` —
  use non-zero label ids (the old draft's `np.zeros((64, 128), dtype=np.int32)` is all
  background and cannot pin colouring).
- Pins: `test_spatial_plots.py::test_renders_labels_layer_when_labels_selected`
  (`labels="test_labels"` → `_labels.renderers == ["test_labels"]`, one image on the axis,
  `_images.renderers` empty); `test__spatial_layers.py` — layer built with
  `element_type="labels"` resolves against `ehandler.labels`; upstream pin for the 2-D
  `ImageProperties` fix; handler pin for the empty-crop error.

## Comments
