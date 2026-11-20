# Xenium loader: working, tested, efficient

Status: open
Label: wayfinder:map
Charted: 2026-11-04 from Ben's brief and a probe of the current loader against the
10x `Xenium_Prime_Mouse_Ileum_tiny_outs` bundle (XOA 3.0.0) in `~/code/data`. The
destination is taken from the brief as written; charting ran without an interview, so
the first grilling ticket re-confirms scope before anything downstream is decided.

## Destination

`sidus.io.load_xenium` loads an XOA output into a `SpatialData` that follows the sidus
conventions (`sampleid_<id>_<label>` elements, a `sampleid_<id>_rna` table carrying the
sidus attrs), lazily and without a full pass over data it does not need, emitting no
warnings or stray log lines, and is pinned by tests that build a small XOA output on the fly in
a temporary directory through a writer in `sidus.testing.test_io`, as the Visium and
AstroPath tests do (reworded 2026-11-05 by ticket 01; nothing is committed under
`tests/data`). Reaching it means every decision below is made and the loader, its
paths class, its test writer, its tests, and its example notebook are landed (the
notebook added 2026-11-19 by ticket 17), via `to-spec` and `to-tickets` once the
frontier clears.

## Notes

- **Domain.** The loader wraps `spatialdata_io.xenium` for images and re-implements
  labels, table, polygons, and transcripts. Today it fails on the first element it
  touches. Root causes found 2026-11-04, each a seam with upstream rather than a logic
  slip:
  - Labels: `dask.array.from_zarr` on a `cells.zarr.zip` path; zarr 3 needs an explicit
    `ZipStore`. Both masks live in `cells.zarr.zip` (`masks/0` nuclei, `masks/1` cells);
    the `nucleus.zarr.zip` constant names a file that does not exist.
  - Table: calls the private upstream `_get_tables_and_circles` with
    `cells_zarr_ctx=None`; spatialdata-io 0.7 requires its `_XeniumCells` context. The
    old `_get_cell_metadata` then writes a list-valued `nucleus_labels` obs column.
  - Images: `"algined_images"` typo raises `KeyError` whenever `morphology_focus=False`.
  - Transcripts: the `rename` of the coordinate columns drops the frame's `attrs`
    (ticket 04 corrected the charting note that blamed the column reindex), so the
    points carry a transform but no `spatialdata_attrs`; `feature_name` is decoded
    row-wise and read twice; the transform is set through a private model helper.
  - Polygons: works on the tiny bundle but ignores `label_id`, so nuclei of a
    multinucleate cell would share an index value.
- **Upstream on the same bundle (spatialdata-io 0.7.1, spatialdata 0.8.0, zarr 3.3.0):**
  reads every element in 0.27 s with no warnings once the `ome_zarr` Scaler deprecation
  (already filtered in `pyproject.toml`) is ignored. Its table is 23 × 13780 with
  `gex_only=False`; nuclei are indexed by `label_index` with `cell_id` as a column;
  cells by `cell_id` string; `cell_labels` int column on obs; `instance_key` stays
  `cell_id` when the region is `cell_circles`, becomes `cell_labels` otherwise.
- **The bundle.** XOA 3.0.0, 23 cells, 1985 transcripts, 3522 × 5789 px, one DAPI
  `morphology_focus` file with 5 pyramid levels in the OME-TIFF, an 11-plane
  `morphology.ome.tif`, `polygon_sets` present and a 1:1 nucleus bijection (no
  multinucleate or nucleus-free cells to exercise), `label_id` in both boundary
  parquets, `cells.zarr.zip` is zarr v2 format. The eight files a 2.0.0+ reader
  touches total 0.45 MB of the 18 MB unpacked; the rest is `morphology.ome.tif`,
  `analysis_summary.html`, `gene_panel.json`, `aux_outputs.tar.gz`, the Explorer
  `.zarr.zip` files, and `.csv.gz` duplicates (ticket 05 has the manifest). CC BY 4.0
  per spatialdata-io's workflow and attribution file; 10x's own page was unreadable
  (HTTP 429), so its attribution wording is unverified.
- **Skills every session loads:** `sidus-dataflow-management`, `domain-modeling`,
  `fixture-backed-probe-runs` for any probe, `sidus-pytest-conventions` when a decision
  names its test seam, `sidus-spatial-coordinate-systems` for any raster or transform
  decision, `sidus-exceptions` when a decision names a refusal.
- **Standing preferences from the brief (2026-11-04).** Readers must be highly efficient
  and emit no warning or error output. Reuse spatialdata-io where its method is current
  and scales; prefer a sidus method where upstream is outdated, does a full pass it need
  not, or a cheaper route exists. Each ticket that picks between the two records which
  and why.
- **Standing preference (ticket 01, 2026-11-05): no on-disk test data.** This effort
  commits and stores nothing; loader tests build their XOA output in a temporary
  directory through a `sidus.testing.test_io` writer, as `make_visium_sample` and
  `create_astropath_sample` do. The real Ileum output in `~/code/data` is a local
  reference for probes only. The preference binds tests and this map, not the
  loader's raster backing store, which ticket 08 still decides.
- **Standing preference (ticket 01, 2026-11-05): exception shape.** One exception
  class per failure domain with one message constant per condition, as the AstroPath
  image errors do, rather than one class per condition.
- **Standing decision (ticket 01, 2026-11-05) for ticket 10.** The form is decided:
  a synthetic writer, no committed tree. Ticket 10 decides what the writer emits
  (which files, how small), how it covers the gap cases (multinucleate, nucleus-free,
  protein features, the 4.0 focus naming), and which XOA versions it can stamp into
  `experiment.xenium` so the floor, ceiling, and invalid-version paths are testable.
- **Standing decision (ticket 01, 2026-11-05) for tickets 06 and 11.** The supported
  range is XOA 2.0.0 through major 4, so `morphology_mip` is never an element and
  `gex_only` is a public kwarg defaulting to `True`. The version gate fires once
  before any element is read; ticket 11 decides which object holds the parsed
  version.
- **Standing decision (ticket 01, 2026-11-05) for ticket 13.** The above-ceiling
  warning is asserted with `caplog` on the sidus logger; the two version errors are
  asserted with `pytest.raises(..., match=<fragment>)`.
- **Standing preference (ticket 08, 2026-11-09): reuse spatialdata's parse.** Hand-build
  what `Image2DModel.parse` or `Labels2DModel.parse` would produce only for a
  significant measured speed-up, a trivially short routine, or an existing sidus
  method. The focus image qualifies (stored OME-TIFF levels); labels do not and go
  through parse, with the ome-zarr Scaler deprecation covered by the existing
  `pyproject.toml` filter. "Silence by construction, not by filter" binds emitters
  with no filter already in place.
- **Standing decision (ticket 08, 2026-11-09) for ticket 10.** The writer must emit a
  focus image as a tiled, multi-level OME-TIFF so the stored-level route is exercised;
  the compression need not be JPEG2000. A store round trip needs no extra files: the
  loader writes `spatial_data.zarr` into the writer's temporary output.
- **Standing decision (ticket 08, 2026-11-09) for ticket 11.** `raster_store` (bool or
  path, default `True`) replaces `create_image_backing` outright, with no deprecation
  shim; `True` resolves to `spatial_data.zarr` inside the XOA output, a path redirects
  it, and the paths class resolves it with the other bool-or-path flags. The
  `xenium_sdata` property becomes that resolved path and `LOADERS_ALLOWED_KWARGS`
  follows.
- **Standing decision (ticket 08, 2026-11-09) for ticket 13.** The store is a seam the
  loader tests cover in a temporary directory: first load writes the requested rasters,
  second load reads them back and returns only the elements that call asked for, and
  `raster_store=False` loads with nothing written.
- **Standing decision (ticket 08, 2026-11-09) for ticket 14.** Two behaviours to check
  downstream: the unstored image (`raster_store=False`) closes its tifffile handle
  with the element and pickles by path, so `deepcopy` and distributed schedulers work;
  and reading a store with labels back emits ome-zarr's `no parent found for <Label
  ...>` logger line, which never reaches the sidus logger and is left in place.
- **Standing decision (ticket 06, 2026-11-08) for ticket 07.** The default annotation
  target is `cells_boundaries`, the only region element on by default. The table is
  named `sampleid_<id>_rna` through a `sample_label` keyword added to
  `rename_table_with_sampleid`, whose default keeps Visium's unprefixed name.
- **Standing decision (ticket 06, 2026-11-08) for ticket 08.** The focus image is the
  `image` element; both labels are off by default and bool-only. The backing store
  design must silence by construction, not by filter: the ome-zarr Scaler deprecation
  on computed pyramids, the `no parent found for <Label ...>` stderr line on reading
  back a written label store, the tifffile log filter upstream never removes, and the
  `ResourceWarning` from an unclosed tifffile zarr store. (Amended by ticket 08 on
  2026-11-09: the Scaler filter already in place stands, and the ome-zarr logger line
  is left for ticket 14.)
- **Standing decision (ticket 06, 2026-11-08) for ticket 09.** The points element is
  `sampleid_<id>_transcripts`, off by default, with a bool-or-path flag.
- **Standing decision (ticket 06, 2026-11-08) for ticket 11.** Kwargs: `cells_boundaries`,
  `nucleus_boundaries`, `transcripts` accept bool or path; `cells_labels`,
  `nucleus_labels`, `cells_table`, `morphology_focus`, `aligned_images` are bool only;
  defaults are table, `cells_boundaries`, `morphology_focus` on and the rest off.
  Every `True` flag resolves through `SampleSpatialPaths._validate_element_args`, so a
  missing file is one `FileNotFoundError` at construction; `cells_as_circles` and the
  z-stack have no kwarg. Shared element labels move to `SIDUSCONST`; `XeniumCONST`
  keeps file names only and drops `NUCLEUS_LABELS_SPEC`.
- **Standing decision (ticket 07, 2026-11-08) for ticket 10.** The writer must emit,
  per sample, `cells.parquet` with the fourteen XOA 3.0.0 columns (ticket 10
  corrected the count from thirteen), `cells.zarr.zip`
  with `cell_id`, the eight-column `cell_summary`, both `polygon_sets/*/cell_index`
  arrays and both masks, and an h5 with a `feature_type` per feature. Multinucleate
  and nucleus-free cells are expressed through `polygon_sets/0/cell_index` (a repeated
  row, a missing row) with matching `label_id` values in `nucleus_boundaries.parquet`;
  the protein case sets `protein_scaling_factor` on the h5 attrs and tags protein
  features in `feature_type`. The h5 barcodes, `cells.parquet`, and the zarr cell ids
  must agree, since the loader checks them in full.
- **Standing decision (ticket 07, 2026-11-08) for ticket 11.** `cells_table` documents
  the annotation-target fall-through (`cells_boundaries`, then `cells_labels`, else
  unannotated); no kwarg selects the target. Ticket 01's version error class is now
  the XOA output error class with three messages, so the paths class and loader share
  one class for every refusal about the output's content.
- **Standing decision (ticket 07, 2026-11-08) for ticket 13.** The identity-mismatch
  refusal is asserted like the two version errors, with
  `pytest.raises(..., match=<fragment>)`. The unannotated table (table on, both cell
  elements off) and the raster-targeted table (`cells_labels` on, `cells_boundaries`
  off) are seams the loader tests cover, each by the table's spatialdata attrs and
  instance-key dtype.
- **Standing decision (ticket 09, 2026-11-09) for ticket 10.** The writer's
  `transcripts.parquet` carries all thirteen XOA columns with the file dtypes,
  `UNASSIGNED` rows, control-codeword features absent from `var` under
  `gex_only=True`, `feature_name` values written out of sorted order, and one row
  group; no multi-row-group case, since partitioning is dask's default.
- **Standing decision (ticket 09, 2026-11-09) for ticket 13.** The transcripts tests
  assert, through the loader on the writer's output: the spatialdata attrs
  (`feature_key`, `instance_key`) and the `global` scale; `feature_name` categorical
  with known, sorted categories equal to the file's set; `cell_id` a string column
  still holding `UNASSIGNED`; axes x, y, z; the thirteen columns in the decided
  order; one partition built without a compute; an empty sidus log. Nothing on the
  index or divisions. (Amended by ticket 13 on 2026-11-11: the empty sidus log is
  not asserted. Amended by ticket 15 on 2026-11-11: the scale targets
  `sampleid_<id>`, not `global`.)
- **Standing decision (ticket 09, 2026-11-09) for ticket 14.** The transcripts
  element is 3D (x, y, z) under a 2D x/y transform, as upstream builds it; check
  that sidus's bbox, transform-application, and datashader paths accept the third
  axis on a fresh `load_xenium` result.
- **Standing decision (ticket 10, 2026-11-09) for ticket 11.** The `create_xenium_tree`
  touch-only stub stays for the paths tests; its file list follows whatever set the
  paths class validates at construction, so ticket 11 names that set. The writer
  stamps `analysis_sw_version` and `xenium_ranger_version` as raw strings (`None`
  omits the key), so the version gate must parse 10x's `xenium-<ver>` form and the
  rerun entry from the manifest dict as written.
- **Standing decision (ticket 10, 2026-11-09) for ticket 13.** Every writer option is a
  `XeniumConfig` field (`multinucleate`, `nucleus_free`, `protein`,
  `analysis_sw_version`, `xenium_ranger_version`, `focus_channels`), so a test case
  is a config value passed through a parametrized or indirect fixture, never a copy
  of the written tree edited by hand, except the identity-mismatch case, which
  edits one file after writing. The writer is sidus source with no tests of its own
  today, as the Visium and AstroPath builders have none; ticket 13 decides whether
  the loader tests pin it indirectly or it gets a seam of its own.
- **Standing decision (ticket 10, 2026-11-09) for ticket 15.** The writer emits no
  aligned image until ticket 15 decides discovery and naming; that decision adds a
  `XeniumConfig` option and names the files it writes.
- **Standing preference (ticket 11, 2026-11-10): load what is there.** In Ben's
  words: "An element built from several files reads what it can from a directory, a
  missing explicit path is an error and finding nothing is an error." Stated for the
  cells table (any subset of the h5, `cells.parquet`, `cells.zarr.zip`), binding for
  every element that reads more than one file.
- **Standing decision (ticket 11, 2026-11-10) for ticket 13.** The `create_xenium_tree`
  stub writes `experiment.xenium`, `cell_feature_matrix.h5`, `cells.parquet`,
  `cells.zarr.zip`, a `morphology_focus/` directory with one file, and the three
  parquets. Paths-class seams: the four `cells_table` forms (`True`, directory,
  file, `False`) plus `cells_table_kwargs_io`; an absent companion resolving to
  `None`; an explicit missing path and an empty search each raising
  `FileNotFoundError`; `raster_store` in its three forms; a missing manifest raising.
  Loader seams: the table built from each subset of its three files, so ticket 13
  names the `XeniumConfig` fields that omit each (ticket 10 amended by comment);
  `labels_models_kwargs` overriding `chunks` and `scale_factors` on the written store.
- **Standing decision (ticket 11, 2026-11-10) for ticket 14.** The table may be
  obs-only (`X` `None`) or lack `z_level`, `cells_labels`, or the QC columns; check
  `TablesHandler`, the query engines, and the plotters on those shapes from a fresh
  load, alongside the checks tickets 08 and 09 already named.
- **Standing decision (ticket 11, 2026-11-10) for ticket 15.** `aligned_images` is a
  plain bool on the paths class until ticket 15 decides what `True` resolves to and
  validates. If aligned images go through a spatialdata parse, they take parse
  kwargs on the same footing as `labels_models_kwargs` (caller mapping laid over
  sidus defaults key by key); if through upstream's `xenium_aligned_image`, ticket 15
  decides what its `imread_kwargs` and `image_models_kwargs` become.
- **Standing decision (ticket 11, 2026-11-10) for ticket 16.** The two mapping kwargs
  (`labels_models_kwargs`, `cells_table_kwargs_io`) have no `samples.csv`
  representation yet, and whether the xenium loader honours the base class's
  `h5ad_file` route for a re-saved AnnData is undecided; both are ticket 16's.
- **Standing preference (ticket 13, 2026-11-11): tests and test data are not
  tested.** In Ben's words: "Tests and test data do not need to be tested." The
  writer and the stub get no test module and no fidelity check against upstream;
  the loader and paths tests are their only pin. Binds any writer option a later
  ticket adds.
- **Standing preference (ticket 13, 2026-11-11): the error filter proves silence.**
  No test asserts an empty log, because warnings are already errors in the suite.
  A test that reads a lazy element computes a small read from it, so a warning
  raised at compute is seen. The one logger assertion is the above-ceiling notice.
- **Standing decision (ticket 13, 2026-11-11) for ticket 14.** Loader tests go
  through `io.load_xenium` on a per-test `xenium_sample` fixture in
  `tests/io/conftest.py`, which moves to the root conftest when a downstream test
  needs it. Nothing asserts on a third-party logger, so the ome-zarr label line
  ticket 08 left here fails no test either way.
- **Standing decision (ticket 13, 2026-11-11) for ticket 15.** An aligned-image case
  is a `XeniumConfig` field loaded through `io.load_xenium` in the rasters class of
  `tests/io/loaders/test_xenium.py`; the writer option itself gets no test.
- **Standing decision (ticket 13, 2026-11-11) for ticket 16.** One `load_project`
  test is fixed: a xenium row dispatches to the loader and a csv column reaches it,
  with the csv written inline. Ticket 16 names every other project-level test and
  decides whether a project builder is warranted.
- **Standing decision (ticket 15, 2026-11-11): coordinate systems.** The xenium
  sample's coordinate system is `sampleid_<id>`, as AstroPath's is, and no xenium
  element maps to `global`: the focus image and label images map there by identity,
  boundaries and transcripts by `Scale(1/pixel_size)`. An aligned image adds
  `sampleid_<id>_<kind>`. Every earlier note or ticket that says `global` for a
  xenium element reads `sampleid_<id>` (tickets 06, 08, 09, 10, and 13 amended by
  comment).
- **Standing decision (ticket 15, 2026-11-11) for ticket 14.** The facts on
  coordinate systems changed while ticket 14 was in progress: bboxes and transforms
  are in `sampleid_<id>`, not `global`. Check on a fresh load: an aligned image is
  RGB or multi-channel under an affine that may mirror and swap axes; a lone aligned
  image has two coordinate systems and no `global`, where
  `_validate_coordinate_system` falls back to the first listed (the sample's, by
  ticket 15's ordering), so judge whether that fallback is a contract; an
  unregistered image requested with the cells shares no system and must raise
  `CoordinateSystemError`; two xenium samples in one `SpatialData` no longer share a
  coordinate system.
- **Standing decision (ticket 15, 2026-11-11) for ticket 16.** `aligned_images` (bool
  or a directory path) is expressible as a csv column like the other bool-or-path
  flags; `aligned_images_kwargs_io` is a third mapping kwarg for the mapping
  question, and the allow-list follows that answer; each xenium sample sits in its
  own `sampleid_<id>` coordinate system, which bears on concatenation.
- **Standing decision (ticket 15, 2026-11-11) for ticket 17.** Showing an aligned
  image needs real files: the tiny Ileum output has none, and 10x's public
  `Xenium_FFPE_Human_Breast_Cancer_Rep1` H&E is 1.43 GB beside a 126-byte alignment
  file. Ticket 17 decides whether the notebook shows one.
- **Standing preference (ticket 14, 2026-11-11): the loader is the scope.** In Ben's
  words: "The task is fixing the xenium loader, anything outside of the loader is
  out of scope." A loaded element is ready when it is present with the expected
  datatype and shape; nothing downstream of the loader is changed, pinned, or tested
  on this map. Binds `to-spec` and every remaining ticket.
- **Standing decision (ticket 14, 2026-11-11) for `to-spec`.** Two loader items no
  earlier ticket stated: the hand-built focus image carries the level names, `image`
  variable, and `y`/`x` coordinates `Image2DModel.parse` would give it; and the
  loader quiets the `ome_zarr.reader` logger for the duration of its raster-store
  read-back (tickets 06, 08, and 13 amended by comment).
- **Standing decision (ticket 14, 2026-11-11) for ticket 17.** Ticket 14's comments
  record what a contract-shaped object does downstream today, for choosing what the
  notebook shows: the default load colours `cells_boundaries` and
  `nucleus_boundaries` by a table column and draws transcripts with no extra
  argument; a table column asked of transcripts keeps only the assigned ones unless
  `how="left"`; a bbox is in the sample's pixel units, not the boundaries' microns;
  the limits under Out of scope apply to the non-default table forms and to an
  all-zero crop.
- **Standing preference (ticket 16, 2026-11-11): the project loader is in reach
  within reason.** In Ben's words: "the project level load is in reach within reason
  and this is within reason", said of the csv cell rules. Qualifies ticket 14's
  loader-only preference for `to-spec`: `BaseProject`'s reading of `samples.csv`
  cells is in; `concat_tables` and everything downstream of the loader stay out.
- **Standing preference (ticket 16, 2026-11-11): a sample holds its own data.** In
  Ben's words: "the entire premise of the project and sample is that every sample
  contains all the data for itself. Project level files can be stored for
  configuration across samples." Anything that differs by sample is a value in that
  sample's `samples.csv` row, and a relative path lands at
  `project/<sampleid>/<file>`. No project-wide data mapping, `<sampleid>`
  substitution, or project-level store is offered.
- **Standing decision (ticket 16, 2026-11-11) for `to-spec`.** The csv cell rules
  land in `BaseProject` and so reach every modality and any subclass; whether
  circuss or zenix subclass `BaseProject` was not checked and must be before they
  land. `SamplesCsvError` is the one new exception class.
- **Standing decision (ticket 16, 2026-11-11) for ticket 17.** A project of xenium
  samples is expressible in `samples.csv`: a bool-or-path column may mix paths,
  bools, and empty cells, and the three mapping kwargs are JSON cells. A read-only
  project loads with `raster_store=False` or a column of store paths. `h5ad_file`
  is not read, and `merge_tables` is supported for samples that share their flags.
  Whether the notebook shows a project load is ticket 17's.
- **Standing decision (ticket 17, 2026-11-19) for `to-spec`.** The Sphinx build does
  not execute notebooks (`nb_execution_mode = "off"`), so the notebook is run once and
  committed with its outputs. The docs work in scope is four pieces: the rewrite of
  `technology_focus/xenium.ipynb`; one markdown sentence in `core/loading_data.ipynb`
  pointing to it; the public `spatial_rna` glossary entry widened to name the XOA
  output; the new URLs in `docs/defs/external_refs.txt`. The notebook is one build
  ticket, last in line and blocked by every loader ticket, with two manual steps for
  Ben: the Ileum copy placed at `~/data.dir/ileum/spatial_rna/` beforehand, and the
  attribution wording and plots checked before it closes. As of this date no ticket
  is open and nothing is unspecified.
- **Vocabulary (domain-modeling).** Fixed 2026-11-05 in `CONTEXT.md` under *Loading*:
  *XOA output* (the per-sample folder XOA writes; "dataset" acceptable, "bundle"
  avoided) and *XOA version* (the parsed analysis software version, rerun entry
  first); *element label* fixed 2026-11-08 by ticket 06; *annotation target* and
  *unannotated table* fixed 2026-11-08 by ticket 07; *raster store* fixed 2026-11-09
  by ticket 08 (the caller-owned zarr of a sample's raster pyramids; "backing" and
  "cache" avoided); *unassigned transcript* fixed 2026-11-09 by ticket 09 ("orphan"
  and "extracellular" avoided); *sample tree* fixed 2026-11-09 by ticket 10 (the
  on-disk per-sample directory a paths class resolves; "sample folder" avoided);
  *cells table files* fixed 2026-11-10 by ticket 11 (the h5, `cells.parquet`, and
  `cells.zarr.zip`, any subset of which builds the table; "companion" and "sidecar"
  avoided).
- **Plan, don't do.** Tickets here resolve decisions; nothing is built on this map.
  The former `task` ticket that derived a committed dataset was ruled out of scope on
  2026-11-05, so the test writer is build work for `to-tickets`. Build tickets come
  from `to-spec` and `to-tickets`.

## Decisions so far

<!-- one line per resolved ticket: name, then the gist; the detail lives in the ticket -->

- [Upstream reader inventory and reuse boundary](issues/02-upstream-reader-inventory-and-reuse-boundary.md): only `xenium`, `xenium_aligned_image`, and the cell-id encoder are stable; every per-element reader is private and the table helper needs a private context, so `xenium()` is the only public table route; on a 2.0.0+ bundle upstream emits nothing but makes one full pass over `feature_name`, each boundary parquet, `cells.parquet`, and the h5, and rebuilds both pyramids from level 0.
- [Test dataset provenance, manifest, and coverage gaps](issues/05-test-dataset-provenance-manifest-and-coverage-gaps.md): CC BY 4.0 on secondary evidence (10x pages returned 429); the local zip is byte-identical to the CDN object (sha256 recorded); a 2.0.0+ reader needs eight files totalling 0.45 MB; the bundle has no multinucleate, nucleus-free, aligned-image, protein, or multi-channel case, and no primary source names a zarr-backed bundle for the first three; upstream attributes derived fixtures with one `ATTRIBUTION.md` above them.
- [Transcripts at scale](issues/04-transcripts-at-scale.md): one pyarrow column read gives the exact `feature_name` set (footer statistics cannot; `var` is a superset that breaks under `gex_only`), and a missing category is an error not a NaN; dask partitions by file unless row groups exceed 512 MiB; `parse(sort=True)` never sorts or computes and keeps columns in input order; attrs drop at `rename`/`assign`/`astype`, not at `ddf[cols]`; `cell_id` costs 18 B as string, 5.6 B as known categorical.
- [Lazy raster reads: OME-TIFF pyramids and zip-store masks](issues/03-lazy-raster-reads-ome-tiff-pyramids-and-zip-store-masks.md): the stored OME-TIFF levels open lazily through tifffile `aszarr` into a hand-built `DataTree` that validates and writes with no output, at 73 vs 418 tasks and 10× faster coarse reads than upstream (a full slide: 0.2 s vs about 39 s), but `ZarrTiffStore` cannot pickle and breaks spatialdata's path introspection, and vendor levels 1+ differ in value from any computed pyramid; labels need an explicit `ZipStore`, an aligned chunk, and a lazy pyramid that costs about 15 s per coarse read on a full slide versus 25 s once to write.
- [Supported XOA versions and input formats](issues/01-supported-xoa-versions-and-input-formats.md): scope re-confirmed as decisions only, with no on-disk test data (tests build an XOA output on the fly through a `sidus.testing.test_io` writer); supported range XOA 2.0.0 through major 4, read once from `experiment.xenium` with a xeniumranger rerun's version first; one `SidusValueError` class with two messages for a missing/unparsable version and a below-floor version, a sidus warning above the ceiling; `gex_only` exposed defaulting to `True`; parquet, zarr, h5, and OME-TIFF are the inputs, `.csv.gz` copies never read, `morphology_mip` never an element.
- [Element set, defaults, and sidus labels](issues/06-element-set-defaults-and-sidus-labels.md): seven elements plus an `aligned_images` flag, no circles or z-stack; defaults are the table, `cells_boundaries`, and the focus image; labels are the sidus plurals from `SIDUSCONST` with the focus image as `image`, every element `sampleid_<id>_<label>` and the table `sampleid_<id>_rna`; bool-or-path flags for the three single-file elements and bool-only for the rest, all resolved through `_validate_element_args` so a missing file is one `FileNotFoundError` at construction; third-party warnings are fixed at their seam, never filtered, and tests assert an empty sidus log.
- [Cells table contract](issues/07-cells-table-contract.md): the table annotates `cells_boundaries`, else `cells_labels`, else nothing, and the instance key follows the target (`cell_id` string or `cells_labels` int64, the column always present); obs keeps every `cells.parquet` column but the centroids, which sit in `obsm["spatial"]`, plus `z_level` and `cells_labels`, `var` keeps scanpy's feature columns, `uns` carries no XOA payload; nuclei are indexed by `label_index` with `cell_id` beside them and are never a target; the build is sidus-owned, undoes the protein scaling factor, and its full identity check raises the XOA output error (ticket 01's class widened to three messages).
- [Raster backing store policy](issues/08-raster-backing-store-policy.md): the raster store stays, explicit and on by default as `raster_store` (bool or path, `spatial_data.zarr` inside the XOA output, no deprecation of the old flag), because the focus image is JPEG2000 and a zarr chunk reads 2× to 11× faster than a TIFF tile; it holds every raster the caller turned on, the image built from the five stored OME-TIFF levels and labels through `Labels2DModel.parse` under the existing Scaler filter; read-back returns only the requested elements and trusts presence, the caller owns and never loses the store, the unstored image closes its handle with the element and pickles by path; no ADR.
- [Transcripts points contract](issues/09-transcripts-points-contract.md): the element is the whole `transcripts.parquet` (thirteen columns, file dtypes, no filtering) with `z` a coordinate axis under the 2D `Scale(1/pixel_size)` transform; `feature_name` categorical from one pyarrow column pass with the file's own set sorted, no decode fallback; `cell_id` string with the literal `UNASSIGNED`; dask's default partitioning and `parse(sort=True)`, no index; `PointsModel.parse` the sole writer of attrs and transform; `cell_id` the only table link; sidus owns the build because upstream's route is private and reads the column twice.
- [Test dataset strategy](issues/10-test-dataset-strategy.md): a `XeniumConfig` dataclass plus `create_xenium_sample` in `sidus.testing.test_io`, with `XeniumData` defaults and the touch-only tree stub kept for paths tests, no attribution file; a deterministic output coherent by construction (grid rectangles drive both masks, both boundary parquets, `polygon_sets`, centroids, transcripts, and a mask-derived focus image) at 8 cells, 512 × 768 px, 256-px tiles, three stored levels, unaligned 200 × 300 mask chunks, 6 genes plus non-gene feature types; `multinucleate`, `nucleus_free`, and `protein` booleans each alter one known cell; raw `analysis_sw_version` and `xenium_ranger_version` strings with the focus layout following the stamped major; `focus_channels` 1 or 4 with the OME-XML-linked four-file layout included; cell ids through the public upstream encoder; aligned images wait on ticket 15; `cells.parquet` has fourteen columns, not thirteen.
- [Paths class and public kwargs contract](issues/11-paths-class-and-public-kwargs-contract.md): the paths class resolves only what lives on disk and every flag's attribute is `Path | None`, with `gex_only` and `labels_models_kwargs` on the sample class; the cells table loads what is there from any subset of its three files (`cells_table` bool or path for the h5 or a directory, `cells_table_kwargs_io` to pin files, companions `None` when absent, an explicit missing path or an empty search the one `FileNotFoundError`), amending ticket 07 so each obs column keeps one source file and an h5-less table is obs-only; `raster_store` resolves unchecked and replaces `xenium_sdata`; `imread_kwargs`, `image_models_kwargs`, `spatial_io_kwargs`, and `create_image_backing` go with no shim; `labels_models_kwargs` lays over sidus's native-chunk and `[2, 2, 2, 2]` defaults; `XeniumCONST` keeps file names and in-file keys while the element labels move to `SIDUSCONST`; the manifest is validated at construction and `XeniumSample.__init__` runs the version gate; `spatialdata_io.xenium` is never called.
- [Test seams and fixtures](issues/13-test-seams-and-fixtures.md): every loader test goes through `io.load_xenium` in a new `tests/io/loaders/test_xenium.py` with classes by element, the paths tests are rewritten on the touch-only stub (which gains `omit`), and `load_project` gets one dispatch-and-allow-list test; a per-test `xenium_sample` fixture in a new `tests/io/conftest.py` takes `XeniumConfig` overrides by indirection, never a shared tree, because the default raster store writes into the XOA output; `XeniumConfig` gains `cells_table`, `cells_summary`, and `cells_segmentation` booleans and the writer stamps each stored focus level so a recomputed pyramid shows by value; the tested scale claims are a lazy load and a lazy read-back under `refuse_compute`, stored levels by value, native label chunks, and one transcripts partition, with task counts, timings, and the single pyarrow pass documented only; amending tickets 06 and 09, no test asserts an empty log, since warnings are already errors and the value assertions compute each lazy element; the writer and stub get no tests of their own.
- [Aligned images discovery and transform contract](issues/15-aligned-images-discovery-and-transform-contract.md): `aligned_images` is bool or a directory path (amending ticket 06), searching the root of the XOA output for `*_he_image`, `*_if_image`, and `*_ihc_image` OME-TIFFs, with `aligned_images_kwargs_io` pinning an image and its alignment file per kind and no image found the one `FileNotFoundError`; the element is `sampleid_<id>_image_<kind>`, always the identity into `sampleid_<id>_<kind>` as AstroPath's H&E is, plus the alignment file's affine into `sampleid_<id>` when one exists, so an image with no alignment file loads unregistered and silent; the whole xenium sample lives in `sampleid_<id>` and nothing maps to `global` (amending ticket 09); the matrix is stored as written, aligned-image pixels to focus-image pixels (checked on 10x's public files: scale 1.71252 against a pixel-size ratio of 1.71194, with a reflection), with no half-pixel correction; the image is read from its stored levels with the file's own axes and channel names, never through upstream and with no parse kwargs, and a single-level file loads as it is; the raster store holds pixels while transforms come from the files on every load and are rewritten in the store when they differ (amending ticket 08); one new exception class with three messages (malformed matrix, unsupported axes, two images of one kind); `XeniumConfig` gains `aligned_images`, `alignment_files`, and `aligned_levels` around one exact axis-swapping matrix, with malformed inputs made by the test; no glossary term, no ADR.
- [Downstream readiness of loaded elements](issues/14-downstream-readiness-of-loaded-elements.md): Ben redirected the ticket to the loader alone: a loaded element is ready when it is present with the expected datatype and shape, and nothing downstream of the loader (resolver, handlers, query engines, plotters) is changed, pinned, or tested on this map; the hand-built focus image's level names, `image` variable, and `y`/`x` coordinates count as its shape and match what `Image2DModel.parse` builds (amending tickets 08 and 13); the loader quiets ome-zarr's `no parent found for <Label ...>` logger line for the duration of its raster-store read-back, the one loader-side exception to "never a loader-side filter" (amending tickets 06 and 08); the two-label-images rule is the labels-rendering map's, element order is not guaranteed, and the unstored image's pickling keeps no test; a probe of a contract-shaped object found the default load works downstream and recorded the failures in the non-default table forms, the bbox z range, and the all-zero image crop, all out of scope; ticket 09's "a join is always possible" corrected; the coordinate-system checks ticket 15 handed over were not made; no glossary term, no ADR.
- [Project-level loading of xenium samples](issues/16-project-level-loading-of-xenium-samples.md): Ben ruled the project loader in reach within reason and stated the premise that every sample holds its own data, so nothing project-wide is added: `raster_store` is a csv column or `False` for a read-only project, with no placeholder, store keyword, or fallback; `samples.csv` cells are fixed in `BaseProject` for every modality (an empty cell drops the key, a `_kwargs` or `_kwargs_io` column holds a JSON object, `true`/`false` text becomes a bool, `0`/`1` stay integers), so a bool-or-path column may mix forms and the three mapping kwargs are JSON cells; a relative path inside a mapping resolves against the sample path (amending tickets 11 and 15); a JSON cell that does not parse raises the one new `SamplesCsvError`; the allow-list is ticket 11's plus `aligned_images_kwargs_io`; `h5ad_file` is out of scope for now; `merge_tables` follows what is there, supported for samples sharing their flags, with the `concat_tables` failures and the zero-filled counts recorded and left; three tests in a `TestLoadXeniumProject` class with no project builder (amending ticket 13); the cell rules are documented on the `samples.csv` page and the premise in the samples argument description; no glossary term, no ADR.
- [Example notebook content](issues/17-example-notebook-content.md): the Sphinx build does not execute notebooks, so the synthetic-output recommendation lost its reason and was dropped; a loading notebook titled "Loading and Plotting Xenium Data" loads the public 10x tiny Ileum output from `~/data.dir/ileum` in the data-organization layout, with the download URL and the 10x attribution in a markdown cell and no download cell; it executes the default load, a load with nuclei, transcripts, and both label images, and the raster store round trip with a `raster_store=False` cell, then draws the focus image, cells and nuclei by a table column, transcripts, and one bbox crop with sidus static plotting; aligned images and the project load are prose only, label images are printed but not drawn, and the stripped output and the mapping kwargs stay in the docstring; committed outputs carry no warning text; three edits sit outside the notebook (a pointer in `loading_data.ipynb`, the `spatial_rna` glossary entry widened to the XOA output, the URLs in `external_refs.txt`); one build ticket, last in line, executed by the agent with Ben placing the data and checking the attribution wording and the plots; the destination gains the notebook; no glossary term, no ADR.
- [Xenium loader spec](spec.md) (`to-spec`, 2026-11-19): every decision above synthesized in its amended form and marked `ready-for-agent`; test seams confirmed with Ben (the paths class on the touch-only stub, `io.load_xenium` on the per-test `xenium_sample` fixture, `io.load_project` on an inline csv); two points decided at that step: the `sample_label` keyword is pinned by one case at the table-rename utility's existing tests, and the aligned-image paths tests touch their files inline, so `create_xenium_tree` gains nothing for them (the point ticket 15 left to the spec).

## Not yet specified

<!-- empty since 2026-11-10: project-level loading graduated to ticket 16, the example
notebook to ticket 17 -->

- None. The spec is published and its fifteen build tickets are in `issues/` as 18 to 32
  (`to-tickets`, 2026-11-19), numbered after the decision tickets so no number is shared.

## Out of scope

- Rendering labels or transcripts in `SpatialPlot` / `hv_plot`: the labels-rendering
  spec owns labels; points plotting is its own effort.
- Xenium Explorer selection import and xeniumranger resegmentation outputs beyond
  reading the version they record in `experiment.xenium`.
- Changes to the Visium or AstroPath loaders, except a shared utility a xenium decision
  has to touch.
- A project-wide cache of loaded `SpatialData` objects; only the per-sample raster
  backing store is decided here.
- [Derive the test dataset into the repo](issues/12-derive-the-test-dataset-into-the-repo.md):
  closed 2026-11-05 by ticket 01. No test data is committed or stored; the tests build
  an XOA output on the fly, so a derived tree under `tests/data` sits past the
  destination.
- The Visium loader's unprefixed `<id>_<label>` elements and `<id>_rna` table: drift from
  the `sampleid_<id>_<label>` convention, noted by ticket 06 and left in place; the
  `sample_label` keyword on `rename_table_with_sampleid` defaults to Visium's behaviour.
- Dependency floors for the packages the loader imports directly (`zarr`, `tifffile`,
  `h5py`) and the lowest-direct CI pass: raised while resolving ticket 13 and ruled
  out by Ben on 2026-11-11; nothing about them needs deciding to reach the
  destination.
- Reading XOA outputs below 2.0.0 (integer cell ids, `morphology_mip`, the single
  focus file) and csv-only outputs with the parquet and zarr copies stripped; ticket 01
  refuses the first by version and lets the second fail on its missing files.
- Downstream behaviour on a loaded xenium object, ruled out by Ben on 2026-11-11 while
  resolving [Downstream readiness of loaded elements](issues/14-downstream-readiness-of-loaded-elements.md):
  the destination is the loader, and these live in the element resolver, the AnnData
  store, the handler base, and the colour seam. Found by probe and left unfixed: the
  resolver raises spatialdata's `ValueError` when an unannotated table is asked for a
  column, even through an explicit binding; a table read with no column raises
  `TypeError` on an obs-only table, and `hv_plot.scatter_plot` raises `IndexError`
  on one; a z range in a bbox is ignored under a scale transform; the image colour
  transform warns on an all-zero crop. Not probed: the coordinate-system checks
  ticket 15 handed over (the first-listed fallback for a lone aligned image, an
  unregistered image requested with the cells, rendering under a mirroring affine).
- The `h5ad_file` route for a re-saved AnnData on a xenium sample: ruled out for now
  by Ben on 2026-11-11 while resolving
  [Project-level loading of xenium samples](issues/16-project-level-loading-of-xenium-samples.md).
  The base paths class still resolves the kwarg, the xenium loader does not read it,
  and it stays off the xenium allow-list.
- `concat_tables` behaviour under `merge_tables=True`, ruled out by Ben on 2026-11-11
  while resolving the same ticket. Found by probe and left unfixed: mixed annotation
  targets raise `KeyError: 'instance_key'`; unannotated tables raise `KeyError:
  'spatialdata_attrs'`; two `merged_key` values raise `KeyError: 'merged_key'` for
  every modality, since `load_project` merges by datatype; an obs-only table merged
  with a full one takes zeros for its counts.
