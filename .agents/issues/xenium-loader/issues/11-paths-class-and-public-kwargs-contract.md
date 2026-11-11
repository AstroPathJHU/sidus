# Paths class and public kwargs contract

Type: grilling
Status: resolved
Blocked by: 06, 08, 09

## Question

What does `XeniumSpatialPaths` accept and resolve, and what does `load_xenium` pass
through to upstream versus own itself?

Today the class takes bool-or-path flags for three parquet files, bare bools for
labels, table, focus, and aligned images, a `create_image_backing` bool, and three
kwargs mappings it forwards to `spatialdata_io.xenium` under `spatial_io_kwargs`;
`LOADERS_ALLOWED_KWARGS` in `sidus_io` mirrors that list for `samples.csv`. Tickets 06,
08, and 09 change what exists. Decide:

- The argument list and defaults, one per element decided in 06, plus whatever 08 adds
  for the backing store.
- Which kwargs mappings survive (`imread_kwargs`, `image_models_kwargs`,
  `labels_models_kwargs`) now that rasters may not go through upstream, and whether
  `spatial_io_kwargs` remains a public attribute.
- Validation at construction: which paths are checked to exist (today the three
  parquet flags raise `FileNotFoundError` through `_validate_element_args`), and
  whether `experiment.xenium` and `cells.zarr.zip` are checked the same way.
- Constants: the `XeniumCONST` entries that stay, go, or are corrected (`NUCLEUS_LABELS_SPEC`).
- The `samples.csv` allow-list and the deprecation path for any renamed kwarg
  (`sidus-deprecation-decorator`), given the loader has not worked for some time.

The recommendation in play is one flag per element, bool-or-path for file-backed
elements and bool for the zarr-backed ones, no `spatial_io_kwargs` attribute, and
renames without a deprecation shim because no caller can have a working one.

## Answer

Resolved 2026-11-10 with Ben, four grilling rounds. Ben kept `labels_models_kwargs`
(round 1) and redirected the cells-table files to a load-what-is-there shape (rounds
3 and 4, amending ticket 07); every other recommendation accepted.

- **Ownership split.** The paths class resolves only what lives on disk: `spatial_rna`,
  the element flags, `raster_store`, and the cells table files. Behavioural options
  are `XeniumSample` / `load_xenium` kwargs beside `datatype` and `merged_key`:
  `gex_only` (default `True`) and `labels_models_kwargs`.
- **Signature.** `spatial_rna` (path, default `sample/spatial_rna`); `cells_boundaries`
  (bool or path, `True`), `nucleus_boundaries` (bool or path, `False`), `transcripts`
  (bool or path, `False`); `cells_labels` and `nucleus_labels` (bool, `False`);
  `cells_table` (bool or path, `True`) with `cells_table_kwargs_io` (mapping, empty);
  `morphology_focus` (bool, `True`); `aligned_images` (bool, `False`); `raster_store`
  (bool or path, `True`). Every resolved attribute is `Path | None`, so the loader
  tests presence uniformly and never re-derives a file name: the three parquet paths;
  `cells_labels` and `nucleus_labels` both the `cells.zarr.zip` under `spatial_rna`;
  `morphology_focus` the directory, validated to exist, its per-version layout the
  loader's to read; `xenium_specs` the manifest, validated unconditionally so a
  non-XOA directory fails before anything is opened. `aligned_images` stays a plain
  bool; ticket 15 decides what `True` resolves to and validates.
- **Cells table files: load what is there.** Three attributes, named by role after
  10x's terms: `cells_table` (the feature matrix h5), `cells_summary`
  (`cells.parquet`), `cells_segmentation` (`cells.zarr.zip`). `cells_table=True`
  searches `spatial_rna` for the three default names; a directory path searches that
  directory only; a file path is the h5, and its two companions are searched in the
  file's directory, then `spatial_rna`; `False` sets all three to `None`.
  `cells_table_kwargs_io`, keyed by the three attribute names, pins any file to an
  explicit path and replaces the search for that key; it applies only while the flag
  is on. Any subset of the three builds the table. Two refusals, both the existing
  `FileNotFoundError` at construction: an explicit path that does not exist, and a
  search that finds none of the three. A default-searched file that is absent is
  `None`, never an error. (Probed: each file's unique contribution is the h5's
  counts and `var`, the parquet's seven QC counts and `segmentation_method` string,
  the zarr's `z_level` and the cell-id check; centroids, areas, and `nucleus_count`
  sit in both parquet and zarr.)
- **Table shape under the files present (amends ticket 07).** The h5 gives `X`,
  `var`, `cell_id`; the parquet gives the QC counts, `segmentation_method`, the
  areas, `nucleus_count`, and the centroids into `obsm["spatial"]`; the zarr gives
  `z_level` and the `cells_labels` column, and supplies areas, `nucleus_count`, and
  centroids when the parquet is absent. Without the h5 the table is obs-only (`X`
  `None`, empty `var`; probed to pass `TableModel.parse`, enter a `SpatialData`, and
  round-trip a zarr write with no output), with `obs_names` from the parquet's
  `cell_id`, else the zarr's. `gex_only` and the protein-scaling correction apply only
  with the h5. The identity check runs pairwise across the files present. The
  annotation-target fall-through is unchanged except that `cells_labels` is a target
  only when the table carries the `cells_labels` column, which needs the zarr. Each
  column has one source file, so the file list predicts the table.
- **`raster_store`.** `True` is `spatial_rna/spatial_data.zarr`; a relative path
  resolves against `spatial_rna`, an absolute path stands; `False` is `None`. No
  existence or parent-directory check (the writer creates it and reports a bad path).
  The attribute replaces the `xenium_sdata` property.
- **Kwargs mappings.** `imread_kwargs`, `image_models_kwargs`, and the
  `spatial_io_kwargs` attribute go: the image is hand-built from stored levels and
  nothing reaches a parse. `labels_models_kwargs` stays (Ben: `chunks` and
  `scale_factors` are `Labels2DModel.parse` arguments, the write is spatialdata's,
  and the store is the caller's), moves to the sample class, applies to both label
  elements, and is laid key by key over sidus's two defaults: `chunks` derived from
  the zarr array's native chunking (ticket 03 measured upstream's 4096 as unaligned
  to the 441 × 724 masks) and `scale_factors=[2, 2, 2, 2]`, matching the focus
  image's five levels. Upstream's private `_initialize_raster_models_kwargs` goes.
- **Removed kwargs.** `create_image_backing`, the two image mappings, and
  `spatial_io_kwargs` vanish with no shim and no explicit rejection. The base class's
  `**_` swallows unknown kwargs silently; that is base behaviour and out of scope. A
  release note names the removed kwargs; nothing in production depends on them.
- **`samples.csv` allow-list.** `spatial_rna`, `cells_boundaries`,
  `nucleus_boundaries`, `transcripts`, `cells_labels`, `nucleus_labels`,
  `cells_table`, `cells_table_kwargs_io`, `morphology_focus`, `aligned_images`,
  `raster_store`, `labels_models_kwargs`, `gex_only`, `datatype`, `merged_key`, and
  the common kwargs. Today's list lacks `datatype` and `merged_key` though the sample
  class accepts them. How the two mapping kwargs are expressed in a csv is the
  project-loading ticket's.
- **Constants.** `XeniumCONST` keeps file names (`experiment.xenium`, the three
  parquets, `cells.zarr.zip` under a neutral name since it backs the table too,
  `cells.parquet`, `cell_feature_matrix.h5`, the `morphology_focus` directory,
  `spatial_data.zarr`) and the XOA keys read inside those files (`masks/0`,
  `masks/1`, `polygon_sets`, the `cell_summary` column names, `pixel_size`,
  `UNASSIGNED`), widening ticket 06's "file names only". It drops
  `NUCLEUS_LABELS_SPEC` and the five element labels, which move to `SIDUSCONST`
  beside `CELLS_BOUNDARIES`.
- **Version gate.** The paths class resolves the manifest path only;
  `XeniumSample.__init__` parses it and runs ticket 01's gate, so constructing the
  sample is where every refusal happens (missing files from the paths class, then
  the version) and `load_xenium()` only reads. Sidus parses the `xenium-<ver>` form
  and the rerun entry itself; upstream's parser is private.
- **Pass-through.** `spatialdata_io.xenium` is never called; the `_load_images`
  wrapper and its `algined_images` typo go. Upstream is reached for the cell-id
  encoder and, once ticket 15 decides, `xenium_aligned_image`.
- **Not in the h5 slot.** A re-saved AnnData (`write_h5ad`) is a different format
  from 10x's matrix; it is the base class's existing `h5ad_file` route, and whether
  the xenium loader honours that route is the project-loading ticket's.
- **Vocabulary.** *Cells table files* fixed in `CONTEXT.md` under *Loading*.

## Comments

**2026-11-10, round 1 settled (Ben).**

- Ownership split: the paths class resolves only what lives on disk (`spatial_rna`,
  the element flags, `raster_store`); behavioural options (`gex_only`, `datatype`,
  `merged_key`, and `labels_models_kwargs`, see round 2) are `XeniumSample` /
  `load_xenium` kwargs.
- Signature: `spatial_rna` (path, default `sample/spatial_rna`); `cells_boundaries`
  (bool or path, `True`), `nucleus_boundaries` (bool or path, `False`), `transcripts`
  (bool or path, `False`); `cells_labels` and `nucleus_labels` (bool, `False`,
  resolve to `cells.zarr.zip`); `cells_table` (bool, `True`, resolves to the h5);
  `morphology_focus` (bool, `True`, resolves to the `morphology_focus` directory);
  `aligned_images` (bool, `False`, stays a bool until ticket 15 decides what `True`
  resolves to); `raster_store` (bool or path, `True`). Every flag's attribute is
  `Path | None`.
- Co-required files: Ben asked whether the table needs the h5, `cells.parquet`, and
  the zarr every time. Checked: ticket 07's build reads all three (h5 for `X` and
  `var`, `cells.parquet` for obs, the zarr for `cell_summary` and
  `polygon_sets/1/cell_index`), and upstream's helper does the same, so the paths
  class validates all three at construction when the table is on, and the zarr when
  either label is on, with the manifest (`experiment.xenium`) validated
  unconditionally; one `FileNotFoundError` shape throughout.
- `raster_store`: `True` is `spatial_rna/spatial_data.zarr`, a relative path resolves
  against `spatial_rna`, `False` is `None`; no existence or parent-directory check;
  the attribute replaces the `xenium_sdata` property.
- Kwargs mappings: `imread_kwargs`, `image_models_kwargs`, and the
  `spatial_io_kwargs` attribute go. `labels_models_kwargs` stays (Ben overrode the
  recommendation to drop it): `chunks` and `scale_factors` are
  `Labels2DModel.parse` arguments, the write is spatialdata's, and the store is the
  caller's, so a caller's parse kwargs are the caller's choice.
- Removed kwargs: no shim and no explicit rejection; the base `**_` swallow is out of
  scope; a release note names the removed kwargs.
- Allow-list: mirrors the signature plus `gex_only`, `datatype`, `merged_key`, and the
  common kwargs.
- Constants: `XeniumCONST` keeps file names and the XOA keys read inside those files
  (widening ticket 06's "file names only"); `NUCLEUS_LABELS_SPEC` and the five
  element labels go, the labels to `SIDUSCONST`.
- Version gate: the paths class resolves the manifest path; `XeniumSample.__init__`
  parses it and runs the gate, so constructing the sample is where every refusal
  happens and `load_xenium()` only reads.
- Pass-through: `spatialdata_io.xenium` is never called; upstream is reached for the
  cell-id encoder and, once ticket 15 decides, `xenium_aligned_image`.

**2026-11-10, round 2 facts (Fable), nothing settled yet.** Ben questioned a single
`cells_table` path when three files are read, asked why sidus holds label parse
defaults, and asked whether the Q13 principle recurs. Probed on the Ileum output:
`cells.parquet` holds `cell_id`, the centroids, seven count columns, the two areas,
`nucleus_count`, `segmentation_method`; the zarr `cell_summary` holds the cell and
nucleus centroids, the two areas, `z_level`, `nucleus_count`; the h5 is the only
source of counts and `var`. Unique to the parquet: the count columns and the
`segmentation_method` string; unique to the zarr: `z_level` and the cell-id identity
check. Sidus has no label defaults of its own today: it calls upstream's private
`_initialize_raster_models_kwargs` (`chunks=(4096, 4096)`, `scale_factors=[2, 2, 2, 2]`),
and ticket 03 found 4096 unaligned to the native 441 × 724 mask chunks. The Q13
principle recurs once, in ticket 15 (aligned images through a parse or through
upstream's `xenium_aligned_image`, which takes `image_models_kwargs`).

**2026-11-10, round 3 settled (Ben).**

- Table files, Ben's shape (overriding the fixed-table recommendation): the three
  files are never accepted or rejected together. `cells_table` accepts a bool, a
  directory (the three default names are looked up there), a file (the h5; the
  companions are looked up in the h5's directory first, then `spatial_rna`), or a
  mapping naming each file. Each file lands in its own attribute. The loader takes
  what is there and refuses only when nothing is found. Principle stated: a missing
  file should not stop analysis of the rest (a shipped output without the masks, a
  re-saved matrix with extra metadata, QC columns nobody filters on). Ben was not
  aware the information was coupled this way when tickets 06 and 07 were decided;
  ticket 07's obs contract is amended at resolution.
- Label defaults: sidus owns two, `chunks` derived from the zarr array's native
  chunking (ticket 03's alignment finding) and `scale_factors=[2, 2, 2, 2]` matching
  the focus image's five levels; the caller's `labels_models_kwargs` is laid over
  them key by key; upstream's private initializer goes.
- Q13: no general preference recorded; a dated standing decision for ticket 15 says
  aligned images take parse kwargs on the same footing as `labels_models_kwargs` if
  they go through a parse.

**2026-11-10, round 4 settled (Ben).**

- Any of the three table files suffices (option b): an h5-less table is obs-only.
- The mapping is a separate `cells_table_kwargs_io` kwarg; `cells_table` is bool or
  path, a file path being the h5; a directory is searched alone and never falls back
  to `spatial_rna`; a file's companions are searched in its directory, then
  `spatial_rna`.
- A re-saved AnnData is the existing `h5ad_file` route, not the h5 slot.
- Principle recorded on the map in Ben's words: "Load what is there. An element built
  from several files reads what it can from a directory, a missing explicit path is an
  error and finding nothing is an error."
- Probed before resolving: an obs-only table passes `TableModel.parse`, enters a
  `SpatialData`, and round-trips a zarr write with no output beyond the filtered
  Scaler deprecation.

**2026-11-11, amended by [Project-level loading of xenium samples](16-project-level-loading-of-xenium-samples.md).**
A relative path inside `cells_table_kwargs_io` resolves against the sample path, as
every relative path flag does. In a `samples.csv` the two mapping kwargs are JSON
cells, and the allow-list also carries `aligned_images_kwargs_io` from ticket 15.
`datatype` and `merged_key` were already on the xenium list through
`COMMON_ALLOWED_KWARGS`, so this ticket's note that they were missing is off. The
`h5ad_file` route is out of scope for now: the xenium loader does not read it and it
stays off the allow-list.
