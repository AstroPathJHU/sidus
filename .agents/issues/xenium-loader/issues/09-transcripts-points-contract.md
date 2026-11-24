# Transcripts points contract

Type: grilling
Status: resolved
Blocked by: 04, 06

## Question

What is the `<sampleid>_transcripts` points element: which columns, what dtypes, how
partitioned, and how it links to the table?

Ticket 04 reports the costs. Decide:

- The column set: coordinates plus `feature_name` and `cell_id` only, or all thirteen
  parquet columns (`qv`, `overlaps_nucleus`, `nucleus_distance`, `codeword_*`,
  `fov_name`, `transcript_id`, `is_gene`), or a default with an opt-in.
- `feature_name` categories: the route from ticket 04, and whether the category set is
  the transcript file's own, the panel's, or the table's `var_names`.
- `cell_id` dtype and the unassigned-transcript marker (`UNASSIGNED`): string, category,
  or missing.
- Partitioning and sort: the partition count rule and whether the element is sorted or
  indexed, given what the points handler and the datashader canvas expect.
- The spatialdata attrs: `feature_key`, `instance_key`, and the transform from
  `pixel_size`, set through the supported model API.

The recommendation in play is all columns with `feature_name` categorical from a single
dictionary read, `cell_id` as string, partitions from parquet row groups, no sort, and
`PointsModel.parse` as the only writer of attrs.

## Comments

**2026-11-09, round 1 settled (Ben agreed to every recommendation).**

- Columns: all thirteen, file dtypes kept, ordered coordinates, `feature_name`,
  `cell_id`, then the rest in file order. No row filtering and no filter kwarg; `qv`
  or `is_gene` filtering is a query the user writes.
- `z` stays a coordinate axis (3D element, as upstream and spatialdata model it) under
  a 2D x/y transform; any trip in sidus's 2D helpers is a Downstream readiness seam.
- `feature_name`: categorical with the file's own category set from one pyarrow column
  pass (row group at a time, dictionary decoded), sorted lexicographically so codes
  are deterministic. Sidus owns the points build: upstream's route is private and
  reads the column twice.
- `cell_id`: pandas string, literal `UNASSIGNED` kept as the file and XOA docs define
  it; matches the table's `cell_id` dtype and survives a store round trip.
- Partitioning: dask's default (one partition per file until row groups exceed
  512 MiB, then adaptive packing), no kwarg, no index change, `parse(sort=True)`.
- Attrs and transform: `PointsModel.parse` is the sole writer, with `coordinates=`
  doing the rename, `feature_key="feature_name"`, `instance_key="cell_id"`, and
  `Scale(1/pixel_size)` on x and y into `global`; nothing edits the frame after parse.
- Table link: `cell_id` only; no derived `cells_labels` column on transcripts.

**2026-11-09, round 2 settled (Ben agreed to every recommendation).**

- No bytes-decode fallback for `feature_name`; the 2.0.0 floor retires that branch,
  and a binary column fails loudly at the categorical build.
- Standing decision for the Test dataset strategy ticket: the writer's
  `transcripts.parquet` carries all thirteen columns with the file dtypes, `UNASSIGNED`
  rows, control-codeword features absent from `var` under `gex_only=True`,
  `feature_name` values written out of sorted order, and one row group.
- Standing decision for the Test seams and fixtures ticket: the transcripts tests
  assert attrs and transform, known sorted categories equal to the file's set,
  `cell_id` string with `UNASSIGNED` present, axes x, y, z, the thirteen columns in
  order, one partition built without a compute, and an empty sidus log; nothing on
  the index or divisions.
- Vocabulary: *unassigned transcript* fixed in `CONTEXT.md` under *Loading*.

**2026-11-11, amended by [Test seams and fixtures](13-test-seams-and-fixtures.md).**
The transcripts tests do not assert an empty sidus log. Warnings are already errors
in the suite, and the value assertions compute the element, so a warning raised at
compute is seen. Every other assertion in the list stands.

**2026-11-11, corrected by [Downstream readiness of loaded elements](14-downstream-readiness-of-loaded-elements.md).**
The answer's "a join is always possible" holds through sidus's resolver only when the
table's annotation target is `cells_boundaries`. A probe on an object shaped to this
contract found that a table targeting `cells_labels` is reached from transcripts only
through an explicit `cell_id` binding, and an unannotated table is not reached at
all. The contract is unchanged: `cell_id` stays the only link and the loader
guarantees the column and its dtype, nothing about the join, which is out of scope
for this map.

**2026-11-11, amended by [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md).**
The `Scale(1/pixel_size)` transform targets `sampleid_<id>`, the sample's coordinate
system as AstroPath names it, not `global`; no xenium element maps to `global`.
Nothing else in this ticket changes.

## Answer

Resolved 2026-11-09 with Ben, two grilling rounds; every recommendation accepted.

- **The element.** `sampleid_<id>_transcripts` is the whole `transcripts.parquet`:
  all thirteen columns with the file's dtypes, no row filtering and no filter kwarg,
  ordered coordinates first, then `feature_name`, `cell_id`, then the rest in file
  order. `z` is a coordinate axis, so the element is 3D as upstream and the
  spatialdata points model have it, under the loader's 2D x/y transform.
- **`feature_name`.** Categorical with the file's own category set, obtained by one
  pyarrow column pass read row group at a time through dictionary decoding, and
  sorted lexicographically so codes are deterministic whatever the row order. Not
  the table's `var` (a superset that breaks under `gex_only=True`) and not the gene
  panel (lacks the control codewords). No bytes-decode fallback: the 2.0.0 floor
  retires that branch.
- **`cell_id`.** A pandas string column, the literal `UNASSIGNED` marker kept as the
  file and the XOA documentation define it. String matches the table's `cell_id`
  dtype so the join needs no cast, survives a raster-store-style write and read
  unchanged, and the categorical saving (5.6 B against 18 B per row) matters only
  once the column is materialised, which the plotting path never does.
- **Partitioning, index, sort.** dask's default partitioning (one partition per file
  until uncompressed row groups exceed 512 MiB, then adaptive packing), no kwarg, no
  index change, `PointsModel.parse(sort=True)` so nothing is read or shuffled at load.
  The 10x full-run row-group layout is unverified, so no per-row-group rule.
- **Attrs and transform.** `PointsModel.parse` is the sole writer: called once on the
  dask frame after the categorical is applied, with `coordinates=` renaming
  `x_location`, `y_location`, `z_location` to `x`, `y`, `z`, `feature_key="feature_name"`,
  `instance_key="cell_id"`, and `transformations={"global": Scale(1/pixel_size)}` on
  x and y, the same scale the polygons carry. Nothing edits the frame after parse, so
  the attrs-dropping `rename` and the private transformation helper in the current
  loader go.
- **Link to the table.** `cell_id` only. The table carries `cell_id` as a column and
  as `obs_names` whatever its annotation target, so a join is always possible; no
  derived `cells_labels` column on transcripts. Transcripts are never an annotation
  target, so their spatialdata instance key is informational.
- **Reuse boundary.** Sidus owns the points build. Upstream's `_get_points` is
  private, reads `feature_name` twice (`head(1)` evaluates the first partition, then
  `drop_duplicates`), and keeps the retired decode branch; the public `xenium()`
  route cannot load transcripts alone.
- **Vocabulary.** *Unassigned transcript* fixed in `CONTEXT.md` under *Loading*.
