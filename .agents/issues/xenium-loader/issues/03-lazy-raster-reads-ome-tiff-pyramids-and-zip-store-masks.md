# Lazy raster reads: OME-TIFF pyramids and zip-store masks

Type: research
Status: resolved
Blocked by: None

## Question

What is the cheapest correct way to turn the bundle's rasters into spatialdata
multiscale elements without recomputing pyramids the files already hold?

Two rasters, two questions, answered against primary sources (tifffile, zarr 3, dask,
spatialdata and multiscale-spatial-image source and docs) with probes on the tiny
bundle under `fixture-backed-probe-runs`:

- **Morphology focus.** The OME-TIFF already stores five pyramid levels; upstream reads
  level 0 through `dask_image.imread` and rebuilds four levels with `scale_factors`.
  Can each stored level be opened lazily (tifffile `aszarr` into zarr 3 and dask) and
  assembled into the `DataTree` the `Image2DModel` expects, with the scale transforms
  spatialdata derives for a multiscale? Cover the 2.0.0+ layout where four channel
  files form one multi-file OME series (tifffile logs a multi-file-pyramid message
  upstream filters), the single-file v3 layout in hand, and the v4 `chNNNN_<name>`
  naming. Note chunking, the open-file handles a lazy graph keeps, and whether sidus's
  existing `read_multiscale_image` or `_read_as_spatialdata_image` already covers any
  of it.
- **Label masks.** `masks/0` and `masks/1` are zarr v2 arrays inside `cells.zarr.zip`,
  chunked 441 × 724. How should they be opened under zarr 3 (`ZipStore` lifetime,
  thread safety, rechunking to 4096), what pyramid method does spatialdata use for
  labels and is it lazy, and what does writing the result to a zarr store then reading
  it back cost versus holding the lazy graph?

Report graph size and wall time on the tiny bundle for each route, and what each route
implies for a full-slide bundle (tens of thousands of pixels per side, four channels,
16-bit). The answer feeds ticket 08.

## Answer

Resolved 2026-11-04 by a research agent. Caveats: the 4-file v3 and v4 layouts were
synthesised from the real file (zlib, assumed OME-XML shape), so their timings are
lower bounds; doc links were not fetched, every claim rests on installed source with
line numbers and on probes; full-slide figures are reasoning from chunk counts at an
illustrative 40,000 × 60,000 px, 4 channels, uint16.

- **Stored pyramid levels can be read lazily.** tifffile `aszarr(multiscales=True)`
  → `zarr.open_group` → `da.from_zarr` per level → a hand-built `DataTree` passes
  `Image2DModel.validate` and `SpatialData.write` on all three layouts with no warning
  or log line. `Image2DModel.parse` cannot accept a prebuilt pyramid.
  `_set_transformations` derives the same shape-ratio scales upstream does.
- **Cost, single file (upstream A0 vs stored levels A1).** Build 0.12 s vs 0.012 s;
  418 vs 73 tasks; lowest-level compute 0.105 to 0.134 s vs 0.011 s. A0's `imread` is
  one whole-page task. Four-file layouts: 1,672 vs 141 tasks, 0.379 s vs 0.003 s, and
  A0 raises a `UserWarning` per read task ("reading array from closed file") on the
  synthetic layouts, an error under strict warnings. Full slide: A1 about 12.6k tasks
  and 0.2 s for the lowest level; A0 decodes 4.8 GB per channel in one task and any
  coarse read decodes all of level 0 (about 39 s single-thread).
- **Pixel values.** Level 0 is bit-identical between routes; levels 1 to 4 have the
  same shapes but different values (max uint16 difference about 5.5 to 6.6k); no 2×2
  reducer tried reproduces the vendor levels.
- **Multi-file series.** Installed tifffile 2026.8.16 reads 4-file pyramids natively
  as one CYX series by `UUID FileName`; channel names come from `series.coords["C"]`
  or the OME XML. Upstream's "cannot read multi-file pyramids" log filter matches
  nothing in it.
- **Handles and lifetime (A1).** One open handle per file once computed; compute
  after `TiffFile.close()` raises `AssertionError`; an unclosed store gives
  `ResourceWarning` at GC; `ZarrTiffStore` cannot be pickled; threaded compute matches
  synchronous. With `da.from_zarr` over a `ZarrTiffStore`, a `SpatialData` that has a
  path breaks `repr`, `is_self_contained()`, and `write(overwrite=True)` with
  `AttributeError: 'ZarrTiffStore' has no attribute 'root'`; building with
  `da.from_array(zarr_array, chunks=zarr_array.chunks)` avoids it but then the backing
  file goes undetected.
- **Existing sidus code does not cover A1.** `read_multiscale_image` and
  `_add_image_scale` expect an OME-Zarr path with `omero` attrs and use `pow(2,
  level)` scales; `read_image` rejects `.ome.tif`; `_read_as_spatialdata_image` fails
  on any prebuilt `DataTree` under the installed xarray; the NDPI reader uses the same
  `aszarr` pattern without `close()`.
- **Labels.** Open with `ZipStore(path, read_only=True)` plus `zarr.open`; a path
  string fails. `ZipStore` pickles by path, reads under an `RLock`, reopens after
  `close()`, drops its handle at GC without warning. A 4096 rechunk is unaligned to
  the native 441 × 724 chunks (1.12× decode on the tiny bundle, about 1.3× interior at
  full scale); `(3969, 4344)` is aligned. spatialdata's label pyramid is lazy
  (ome-zarr-py `resize`, order 0, float64 per block, chained level to level); level 1
  equals `level0[1::2, 1::2]`; small labels vanish at coarse levels (24 → 21 values at
  level 4). Lazy graph vs written-then-read-back: 44 vs 11 tasks, lowest level 0.095 s
  vs 0.005 s; writing costs 0.21 s per mask, `read_zarr` 0.032 s; a written store with
  labels prints `no parent found for <Label ...>` to stderr under default logging.
  Full slide: 7,553 native chunks, lazy lowest level about 15 s, writing the pyramid
  about 25 s per mask.

### Sources

Installed source read (under `.venv/lib/python3.12/site-packages/`)

- tifffile `zarr.py` (`ZarrTiffStore`, lines 516-720), `tifffile.py` (changelog 205-222,
  `FileCache` 13500-13526, OME series reader 18860-19230, `xml2dict`, `tiffcomment`
  27102-27150), dist-info METADATA for the `zarr` extra.
- zarr `storage/_zip.py` (`ZipStore`, lines 75-360).
- dask `array.from_zarr` and `from_array` behaviour probed; dask-image
  `imread/__init__.py`; pims `tiff_stack.py:129-132`.
- spatialdata `models/models.py` (`RasterSchema.parse` 88-275, `validate` 277-355,
  `_check_chunk_size_not_too_large` 357-410), `models/pyramids_utils.py` (54-118),
  `transformations/_utils.py` (85-152, 208-228), `_io/_utils.py` (255-350),
  `_core/spatialdata.py` (1038-1085, 2085-2112), `config.py:24`.
- ome-zarr `dask_utils.py` (42-78).
- spatialdata-io `readers/xenium.py` (136, 734-855, 627-636), `readers/_utils/_utils.py`
  (69-83), `_constants/_constants.py` (129-140).
- sidus: `src/sidus/io/_utils.py` (154-232), `src/sidus/io/loaders/_utils.py`,
  `src/sidus/io/loaders/_images.py` (100-204, 258-327, 655-770), `pyproject.toml`
  (33-34, 96-100).

Documentation (primary references; the claims rest on the installed source and the
probes, and these pages were not re-fetched)

- zarr 3 storage (`ZipStore`): https://zarr.readthedocs.io/en/stable/api/zarr/storage/index.html
- zarr 3 user guide, storage: https://zarr.readthedocs.io/en/stable/user-guide/storage.html
- dask `from_zarr`: https://docs.dask.org/en/stable/generated/dask.array.from_zarr.html
- dask `from_array`: https://docs.dask.org/en/stable/generated/dask.array.from_array.html
- tifffile (`aszarr`, OME series, changelog): https://github.com/cgohlke/tifffile
- OME-TIFF (multi-file `UUID`/`FileName` in `TiffData`): https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html
- NGFF 0.5 (multiscales): https://ngff.openmicroscopy.org/0.5/
- spatialdata raster models: https://spatialdata.scverse.org/en/stable/api/models.html
