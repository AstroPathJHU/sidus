# 24: Cells and nucleus label images

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Label images" and
"Coordinate systems" hold the decisions this ticket implements, with the writer's part under
"Test builders" and the tests under "Testing Decisions" (the *Rasters and raster store*
class and the laziness claims). Ticket numbers below 18 that the spec cites are the map's
decision tickets.

## What to build

`io.load_xenium` returns the cells and nucleus label images on request, as
`sampleid_<id>_cells_labels` and `sampleid_<id>_nucleus_labels`. This ticket covers the
unstored label images; ticket 25 adds the raster store.

- Both masks live in the cell segmentation zarr, a zarr v2 zip store: one key holds the
  nuclei and the other the cells. The store is opened read-only through an explicit zip
  store, since a path string does not open under zarr 3.
- Each label image goes through the labels model parse with two sidus defaults: `chunks`
  taken from the zarr array's native chunking, and `scale_factors` of `[2, 2, 2, 2]`.
- `labels_models_kwargs`, a keyword of the sample class and `load_xenium`, is laid over
  those two defaults key by key and applies to both label images.
- Both map into `sampleid_<id>` by identity.
- The Scaler deprecation the parse emits is covered by the warning filter already in the
  project configuration. The filter list does not grow.

The writer creates the cell segmentation zarr as a zarr v2 zip store holding both masks,
painted from the grid rectangles with value row + 1, in chunks that do not divide the shape
evenly. It honours `multinucleate` (two nucleus regions for the known cell) and
`nucleus_free` (no region for the known cell). Ticket 27 adds the table's arrays to the same
store.

## Blocked by

- 18: Shared element labels and the sample-prefixed table name. The element labels come from
  the shared constants.
- 20: Sample construction, the version gate, and the writer's foundation. The grid, the
  fixture, and the sample's coordinate system come from it.

## Prior art

The labels model parse as the old loader called it, and the read-only zip-store open in that
loader's cell-metadata helper; both are in the history before ticket 20. Decision ticket 03
records the zip store's lifetime: it pickles by path and drops its handle without a warning.

## Acceptance criteria

- [ ] A load with `cells_labels` on holds `sampleid_<id>_cells_labels`, and with
      `nucleus_labels` on holds `sampleid_<id>_nucleus_labels`; each is absent with its flag
      off
- [ ] Each label image is a 2-D integer multiscale with five levels
- [ ] The `scale0` chunks of each equal the writer's native chunks
- [ ] A small crop computed from each holds the instance ids the grid puts there
- [ ] Both map into `sampleid_<id>` by identity and not to `global`
- [ ] `labels_models_kwargs` is accepted by `load_xenium` and laid over the two defaults key
      by key. Its override is pinned on the written store by ticket 25
- [ ] The laziness test turns both label images on: a load with the raster store, the table,
      and the boundaries off runs under the compute-refusing scheduler. Create that test if
      it does not exist yet
- [ ] The writer's masks honour `multinucleate` and `nucleus_free`
- [ ] The `load_xenium` docstring states both keywords and `labels_models_kwargs` with its
      two defaults

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems
