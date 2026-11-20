# 26: Transcripts

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Transcripts" and
"Coordinate systems" hold the decisions this ticket implements, with the writer's part under
"Test builders" and the tests under "Testing Decisions" (the *Transcripts* class and the
laziness claims). Ticket numbers below 18 that the spec cites are the map's decision
tickets; decision ticket 04 holds the measurements.

## What to build

`io.load_xenium` returns the transcripts on request as a points element named
`sampleid_<id>_transcripts`, without computing anything at load.

- The element is the whole transcripts file: all thirteen columns with the file's dtypes, no
  row filtering and no filter keyword. Column order is the coordinates, then `feature_name`,
  then `cell_id`, then the rest in file order.
- `z` is a coordinate axis, so the element is 3D under the sample's 2D x/y scale.
- `feature_name` is categorical with the file's own category set, obtained by one pyarrow
  pass over that column read row group at a time through dictionary decoding, and sorted
  lexicographically. There is no bytes-decode fallback.
- `cell_id` is a pandas string column. Unassigned transcripts stay, under their `UNASSIGNED`
  marker.
- Partitioning is dask's default, with no keyword and no index change.
- The points model parse is the sole writer of attrs and transform. It is called once on the
  dask frame after the categorical is applied, with the coordinate rename done by the parse,
  the feature key `feature_name`, the instance key `cell_id`, `sort=True`, and the scale
  into `sampleid_<id>`. Nothing edits the frame after the parse.

The writer gains the transcripts file: the thirteen XOA columns in the file's dtypes, about
four transcripts inside each cell's rectangle plus a handful of unassigned transcripts
outside every cell, control-codeword features that the table's `var` will not hold under
`gex_only=True`, `feature_name` values written out of sorted order, and one row group. The
column names and dtypes follow the XOA 3.0.0 Ileum output kept locally as the probes'
reference; read its schema and commit nothing from it.

## Blocked by

- 18: Shared element labels and the sample-prefixed table name. The element label comes from
  the shared constants.
- 20: Sample construction, the version gate, and the writer's foundation. The grid, the cell
  ids, the fixture, and the sample's scale come from it.

## Prior art

The points model parse. The AstroPath loader's cell positions element is a dask-backed
points element in the sample's coordinate system.

## Acceptance criteria

- [ ] A load with `transcripts` on holds `sampleid_<id>_transcripts`; with the flag off it
      is absent
- [ ] The element's spatialdata attrs name `feature_name` as the feature key and `cell_id`
      as the instance key
- [ ] It maps into `sampleid_<id>` by `Scale(1/pixel_size)` on x and y, and not to `global`
- [ ] `feature_name` is categorical with known categories, sorted, equal to the file's set
- [ ] `cell_id` is a string column that still holds `UNASSIGNED`
- [ ] The axes are x, y, z and the thirteen columns come in the decided order
- [ ] The element has one partition
- [ ] The laziness test turns the transcripts on: a load with the raster store, the table,
      and the boundaries off runs under the compute-refusing scheduler. Create that test if
      it does not exist yet
- [ ] The value assertions compute the element, so a warning raised at compute is seen
- [ ] Nothing asserts on the index, the divisions, or the single pyarrow pass
- [ ] The `load_xenium` docstring states the keyword, that no rows are filtered, and that
      `cell_id` is the only link to the table

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems
