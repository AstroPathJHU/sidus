# 21: Cell and nucleus boundaries

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Shapes" and
"Coordinate systems" hold the decisions this ticket implements, with the writer's part under
"Test builders" and the tests under "Testing Decisions" (the *Shapes* class). Ticket numbers
below 18 that the spec cites are the map's decision tickets.

## What to build

`io.load_xenium` returns the cell boundaries by default and the nucleus boundaries on
request, as shapes elements named `sampleid_<id>_cells_boundaries` and
`sampleid_<id>_nucleus_boundaries`.

- Each boundary file is read once and its polygons assembled from the ragged vertex arrays,
  the method the old loader used. Ticket 20 removed it with the rest of that body; recover
  it from history.
- Cell boundaries hold one polygon per `cell_id`, indexed by the string `cell_id`, the index
  named `cell_id`.
- Nucleus boundaries hold one polygon per `label_id`, indexed by that integer, the index
  named `label_index`, with `cell_id` as a column. A multinucleate cell therefore has one
  row per nucleus and a nucleus-free cell has none.
- Both map into `sampleid_<id>` by the sample's scale.

The writer gains both boundary parquets, drawn from the grid rectangles converted to microns
by the stamped pixel size, each with a string `cell_id`, the two vertex columns, and an
integer `label_id`. Two `XeniumConfig` booleans, off by default, each alter one known cell
in the nucleus file: `multinucleate` gives it two nuclei (two `label_id` values for one
`cell_id`), and `nucleus_free` gives it none. Later tickets honour the same two booleans in
the files they write.

## Blocked by

- 18: Shared element labels and the sample-prefixed table name. The element labels come from
  the shared constants.
- 20: Sample construction, the version gate, and the writer's foundation. The grid, the cell
  ids, the fixture, and the sample's scale come from it.

## Prior art

The old loader's ragged-array polygon build, in the history before ticket 20, which this
ticket restores and corrects: it grouped nuclei by cell. The AstroPath loader's
`cells_boundaries` element for the element label and the coordinate system it maps into.

## Acceptance criteria

- [ ] A load with `cells_boundaries` on holds `sampleid_<id>_cells_boundaries`, one polygon
      per cell, indexed by a string index named `cell_id`
- [ ] A load with `nucleus_boundaries` on holds `sampleid_<id>_nucleus_boundaries`, indexed
      by an integer index named `label_index`, with a `cell_id` column
- [ ] With either flag off, that element is absent
- [ ] Under `multinucleate` the known cell has two nucleus rows sharing its `cell_id`; under
      `nucleus_free` the known cell has none
- [ ] Both elements map into `sampleid_<id>` by `Scale(1/pixel_size)` on x and y, and
      neither maps to `global`
- [ ] The writer's two boundary files derive from the grid rectangles and carry `label_id`
- [ ] The tests sit in a shapes class of the loader test module and go through
      `io.load_xenium` on the `xenium_sample` fixture, each case a `XeniumConfig` value
- [ ] The `load_xenium` docstring states both keywords and each element's index

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems
