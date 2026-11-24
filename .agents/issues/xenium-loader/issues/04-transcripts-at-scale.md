# Transcripts at scale

Type: research
Status: resolved
Blocked by: None

## Question

How should `transcripts.parquet` become a sidus points element when a full run holds
hundreds of millions of rows?

Answer against pyarrow, dask, pandas 3, and spatialdata 0.8 source and docs, probing
on the tiny bundle under `fixture-backed-probe-runs`:

- **Categories without a second pass.** `feature_name` must be categorical with known
  categories. Routes to compare: upstream's `drop_duplicates().compute()`; a pyarrow
  dictionary read of the one column; parquet row-group statistics or dictionary pages;
  deriving the category set from the cell feature matrix `var` plus the control
  codeword names (`gene_panel.json`). State what each reads from disk.
- **Partitioning.** How dask partitions the file (row groups, `blocksize`), what the
  10x files look like (the tiny one has a single row group written by fastparquet),
  and what partition count serves the downstream points handler.
- **Index and sort.** What `PointsModel.parse(sort=True)` does for a dask input in
  spatialdata 0.8, whether it forces a shuffle, and whether divisions matter to sidus.
- **Column dtypes.** The cost of `cell_id` as a pandas 3 string column versus
  categorical versus the raw uint32 pair; which of the thirteen columns sidus needs.
- **Attrs.** Why a column reindex drops `attrs` on a dask frame and the supported way
  to set `spatialdata_attrs` and the transform (the current loader uses a private
  helper).

The answer feeds ticket 09.

## Answer

Resolved 2026-11-04 by a research agent. Measured on the tiny file and on 2M-row
synthetic files with the same thirteen columns, against pyarrow 25, pandas 3, dask
2026.7.1, spatialdata 0.8.0, and spatialdata-io 0.7.1.

- **Categories.** The tiny file has 1024 distinct `feature_name` values. Footer
  statistics and dictionary pages cannot yield the set on any layout (strings carry
  only lexicographic min/max, `distinct_count` is `None`). A single pyarrow column read
  (`read_dictionary`, `iter_batches`, or `read_table(columns=).unique()`) returns
  exactly the file's set for one column pass; the row-group-at-a-time dictionary
  variant peaks at 10 MiB against 44 to 170 MiB for the others. Upstream pays the
  column twice (`head(1)` evaluates the whole first partition, then
  `drop_duplicates`). The cell feature matrix `var` (13,780 names with
  `gex_only=False`) is a strict superset of the file's categories, but carries unused
  categories and with `gex_only=True` would miss every control name;
  `gene_panel.json` lacks all `UnassignedCodeword_*` and `NegControlCodeword_*`
  names. A category set missing a value in the data raises `Pandas4Warning` (an error
  under the project filters), never a silent NaN.
- **Partitioning.** dask makes one partition per file unless uncompressed row-group
  bytes exceed 512 MiB, then packs row groups adaptively; `split_row_groups=True` is
  one per row group; a single row group is never split. Each partition carries its
  own `RangeIndex` from 0 with unknown divisions; sidus clears or ignores divisions.
  The tiny file is fastparquet-written with one row group and no string statistics;
  10x full-run layout is unverified (10x pages returned HTTP 429).
- **`PointsModel.parse(sort=True)`** on a dask frame does no sort, shuffle, or
  compute; `sort` only skips the monotonic-index check. Omitting it reads the whole
  file and warns; unknown categories cost one extra scheduler run and a
  `logger.warning`; `npartitions` is ignored for dask input. `parse` keeps every
  non-coordinate column in input order and applies `coordinates` as a rename, so no
  prior `rename` or reindex is needed.
- **`cell_id` cost per row** (2M rows, 60k ids, 40% `UNASSIGNED`): object 59 B,
  pandas 3 `str` 18 B, known categorical 5.6 B, `uint32`+`uint8` pair 5 B. dask reads
  strings as pyarrow-backed `StringDtype` with `pd.NA`. The zarr `(N, 2) uint32` pair
  decodes to the string ids exactly (verified 23/23); `UNASSIGNED` has no pair.
- **attrs.** The map's diagnosis was imprecise: dask has no `attrs`; spatialdata's
  accessor stores `ddf._attrs` and carries it through `__getitem__`, `compute`,
  `copy`, `drop`, `map_partitions`, `set_index`, `loc`, `iloc`; `rename`, `assign`,
  `astype`, `repartition`, and `dd.concat` drop it. The current loader loses attrs at
  its `rename`. The public route is `PointsModel.parse(..., feature_key=,
  instance_key=, transformations=)`, with `set_transformation` for later changes;
  `parse` raises if both the frame and the argument carry a transform. After a
  spatialdata write and read, categories come back unknown while attrs and partitions
  survive.
- **Downstream.** Sidus's per-partition frame/annotation merge casts the frame key to
  the annotation key's dtype and drops annotation keys outside a categorical frame
  key's categories; no sidus code outside the loader reads transcript columns other
  than coordinates, `feature_name`, and `cell_id`.

### Sources

pyarrow 25

- Reading and writing single files, `read_dictionary` ("Reading types as
  DictionaryArray"), row groups, metadata and statistics inspection:
  https://arrow.apache.org/docs/25.0/python/parquet.html (the unversioned
  `/docs/python/parquet.html` URL returned 404 when fetched)

pandas 3

- Working with text data, the default `str` dtype:
  https://pandas.pydata.org/docs/user_guide/text.html

dask (installed, `.venv/lib/python3.12/site-packages/dask/dataframe/`)

- `dask_expr/_collection.py:5140-5440` (`read_parquet` signature, docs, filesystem
  branches), `dask_expr/io/parquet.py:1344-1356` (blocksize default selection),
  `io/parquet/arrow.py:1000-1057` (`infer`/`adaptive`), `io/parquet/utils.py:108-109,
  754-762` (`default_blocksize`, `_infer_split_row_groups`)
- Public docs: https://docs.dask.org/en/stable/generated/dask.dataframe.read_parquet.html

spatialdata 0.8.0 (installed, `.venv/lib/python3.12/site-packages/spatialdata/`)

- `models/models.py:58-78` (`_parse_transformations`), `:667-945` (`PointsModel`),
  `models/_accessor.py` (attrs accessor and wrapped methods),
  `transformations/operations.py:21-69` (`set_transformation`)

spatialdata-io 0.7.1

- `readers/xenium.py:639-673` (`_get_points`, the upstream route)

sidus (this repository, at the time of the research)

- `src/sidus/io/loaders/xenium.py:336-372`, `src/sidus/tools/_query/backends/_spatial_frame.py`,
  `src/sidus/tools/handlers/_handler.py:359-360`, `src/sidus/testing/_factories.py:429-436`

10x Genomics (not fetched, HTTP 429)

- https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/outputs/xoa-output-transcripts
- https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs
