# Upstream reader inventory and reuse boundary

Type: research
Status: resolved
Blocked by: None

## Question

For each element spatialdata-io 0.7.1 reads from a Xenium bundle (table, cell and
nucleus polygons, cell and nucleus label rasters, transcripts, morphology focus,
aligned images), what does its reader do, and which parts may sidus call?

Record, element by element, against the installed source in
`.venv/lib/python3.12/site-packages/spatialdata_io/readers/xenium.py` and the
spatialdata 0.8.0 models it calls:

- The function that reads it, whether it is in `__all__` or private, and its
  signature and version-gated branches.
- Whether the read is lazy, and every full pass it makes over the data (for example
  the `drop_duplicates().compute()` over `feature_name`, the sampled cell-id
  cross-checks, the pyramid recomputed from level 0 by `scale_factors`).
- Every warning, `logging.info`, or `assert` it can emit on a well-formed 2.0.0+ bundle,
  and under what condition.
- What the model parse adds (chunking, `scale_factors`, `sort`, categorical handling)
  and what it costs on a dask input.
- Which upstream helpers are stable enough to import (`xenium`,
  `xenium_aligned_image`, `cell_id_str_from_prefix_suffix_uint32`) and which are
  private, with the spatialdata-io changelog entries that changed them since the
  version the sidus loader was written against (it imported
  `_get_tables_and_circles`, `_decode_cell_id_column`,
  `_initialize_raster_models_kwargs`, `_parse_version_of_xenium_analyzer`).

The answer feeds ticket 06 (which elements and defaults) and every per-element ticket
that chooses between reusing upstream and writing a sidus method.

## Answer

Resolved 2026-11-04 by a research agent. Versions read: spatialdata-io 0.7.1 and
spatialdata 0.8.0, installed in the repo `.venv`, probed against the
`Xenium_Prime_Mouse_Ileum_tiny_outs` bundle (XOA 3.0.0, 23 cells, 1985 transcripts).

- **Public surface.** Only `xenium`, `xenium_aligned_image`, and
  `xenium_explorer_selection` are exported; `cell_id_str_from_prefix_suffix_uint32` is
  public-named but outside `__all__`. Every per-element reader is private
  (`_get_tables_and_circles`, `_get_polygons`, `_get_labels`, `_get_points`,
  `_get_morphology_focus`, `_add_aligned_images`) along with the `_XeniumCells`
  context. The sidus loader's four private imports are therefore all unstable, and
  the table helper now requires a `_XeniumCells` (added in the 0.7 refactor), which
  is the break sidus hit. `xenium()` itself is the only public route to the table.
- **Full passes on a 2.0.0+ bundle.** Transcripts: one `head(1)` plus one
  `drop_duplicates().compute()` over `feature_name` across all partitions. Each
  boundary parquet: three columns read whole plus `count_distinct` on the id. Whole
  `cells.parquet`, whole h5 matrix, and the zarr `cell_id` and `cell_summary`. Labels
  and images are lazy at read time, but both pyramids are rebuilt from level 0 with
  `scale_factors=[2,2,2,2]` and 4096 chunks; the OME-TIFF's stored levels are never
  used.
- **Output on a well-formed bundle.** No warning and no log line from any helper on
  the tiny bundle; `xenium()` ran in 0.08 s with two dask executions, both from the
  transcripts. Conditional output: a `UserWarning` and silent nucleus drop on 2.0.0
  early builds without `label_id`; `DeprecationWarning` only if `n_jobs` is passed;
  a version warning only if `analysis_sw_version` fails to parse; `logging.info` from
  aligned images only when `dims` is passed. Four sampled cell-id cross-checks (1000
  rows, fixed seed): three surface as `UserWarning`, the h5 versus `cells.parquet`
  check raises `AssertionError`.
- **Model-parse costs (spatialdata 0.8.0).** `TableModel.parse` runs a pandas
  `groupby().nunique()` over obs; `PointsModel.parse(sort=True)` skips the
  monotonic-index compute and known categories skip a second compute; `ShapesModel`
  validates only the first geometry; labels take the ome-zarr-py multiscale route and
  images the coarsening route, both lazy.
- **Behaviour switches.** `xenium()` forces the table on for circles or boundaries
  but not for labels, so the `cell_labels` obs column and the instance-key rewrite
  exist only when the table is read. `_get_morphology_focus` asserts `c_coords` is
  absent from `image_models_kwargs`, and its tifffile log filter is not removed if the
  parse raises. `_initialize_raster_models_kwargs` lives in `readers/_utils/_utils.py`.
- **Release landmarks.** v0.1.4 moved the table target to labels; v0.2.0 added
  xeniumranger version handling; v0.4.0 added XOA 4.0 focus naming; v0.6.0 added
  dask-loaded labels and ragged-array polygons; v0.7.0 refactored the reader (zip
  store, vectorised cell ids, faster points); v0.7.1 named the shapes index `cell_id`;
  unreleased `main` adds csv-only and pre-1.3.0 reading. The agent took release notes
  from the GitHub releases API through a summarising fetch, so quotes there are as
  extracted, not byte-verified, and the exact release that added `cells_zarr_ctx`
  is not pinned beyond v0.7.0/v0.7.1.

### Sources

Installed source (under `.venv/lib/python3.12/site-packages/`)

- spatialdata-io 0.7.1: `spatialdata_io/readers/xenium.py` (`xenium()` orchestration,
  `_XeniumCells`, every per-element reader, `cell_id_str_from_prefix_suffix_uint32` and
  its inverse, `_parse_version_of_xenium_analyzer`), `spatialdata_io/readers/_utils/_utils.py`
  (`_initialize_raster_models_kwargs`, `_set_reader_metadata`),
  `spatialdata_io/_constants/_constants.py` (`XeniumKeys`), `spatialdata_io/__init__.py`
  (`__all__`).
- spatialdata 0.8.0: `spatialdata/models/models.py` (what each model parse adds and costs).

Release history

- spatialdata-io GitHub releases page (where `CHANGELOG.md` says releases `<= v0.7.1` are
  recorded) and `CHANGELOG.md` on `main` for unreleased changes, read through a
  summarising fetch of the releases API; quotes are as extracted, PR bodies not opened.

Probe

- Each private helper called on its own against the tiny bundle, warnings captured under
  `simplefilter("always")`, dask graph executions counted with a `dask.callbacks.Callback`,
  logging at INFO (no helper emitted a log line).
