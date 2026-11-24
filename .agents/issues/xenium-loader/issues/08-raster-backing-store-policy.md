# Raster backing store policy

Type: grilling
Status: resolved
Blocked by: 03, 06

## Question

Does the loader persist a derived zarr for images and labels, and if so where, with
what contents, and for how long?

Today `create_image_backing=True` writes `spatial_data.zarr` into the raw `spatial_rna`
directory on first load, re-reads from it, and on later loads adds any element not yet
on disk. The notebook presents this as the reason a first load is slow and later ones
fast. It writes into vendor output, duplicates data the OME-TIFF may already hold as a
pyramid, and couples the loader to a write path. Ticket 03 says what reading the stored
pyramids directly costs. Decide:

- Whether a backing store exists at all once stored pyramids are read lazily; if the
  label pyramid still needs computing, whether that alone justifies it.
- Its location: inside the bundle, beside it, under a caller-given path, or a
  project-level directory from `samples.csv`.
- Its contents and invalidation: images and labels only; what happens when the bundle
  or the loader version changes; whether a stale store is detected or trusted.
- The public surface: a bool, a path, or nothing (the caller writes the `SpatialData`
  themselves when they want persistence).
- Whether this earns an ADR (hard to reverse once users have stores on disk).

The recommendation in play is no implicit write: images read their stored pyramids
lazily, labels build their pyramid lazily, and persistence is the caller's
`sdata.write`; if ticket 03 shows the lazy label pyramid is too slow to plot from, a
caller-given backing path for labels only.

## Answer

Resolved 2026-11-09 with Ben, two grilling rounds after one probe; Ben redirected
the opening recommendation (no store) on performance grounds, and the probe bore
him out.

- **The raster store exists and is on by default.** The focus image is a
  JPEG2000-compressed OME-TIFF; decoding a 1024 × 1024 tile costs 4.5 ms against
  1.2 ms for a zarr chunk, so every later full-resolution read is 2× to 11× slower
  from the TIFF. The store is a caller-controlled performance choice, not a
  workaround for spatialdata-io's reader, which still decodes level 0 in one task
  and recomputes the pyramid (the one-time slow first load the notebook describes).
- **Public surface.** One kwarg, `raster_store`, bool or path, replacing
  `create_image_backing` outright with no deprecation shim. `True` resolves to
  `spatial_data.zarr` inside the XOA output (today's name and place); a path
  redirects the store, for read-only sources or a shared location. Resolved by the
  paths class with the other bool-or-path flags. Project-level placement stays in
  the project-loading fog.
- **Contents.** Every raster element the caller turned on: the focus image and
  either label image (aligned images join once their contract clears). The image is
  built from the five stored OME-TIFF levels through tifffile's zarr view and a
  hand-built multiscale, which the research measured as a significant speed-up
  (no single-task level-0 decode, no pyramid compute, about ten times fewer tasks)
  in about fifteen lines with no warning; the store therefore carries the vendor's
  coarse-level values, not a recomputed pyramid. Labels go through
  `Labels2DModel.parse` as today; the ome-zarr Scaler deprecation it emits is
  covered by the filter already in `pyproject.toml`. Ben's criterion, recorded as a
  standing preference: hand-build what spatialdata's parse would do only for a
  significant speed-up, a trivially short routine, or an existing sidus method.
- **Read-back and staleness.** The loader writes what is missing, trusts what is
  present by element label, and returns only the elements this call asked for, so
  a store holding labels from an earlier load does not return them when labels are
  off, and a store that an old loader wrote under old element labels is simply
  extended with the new ones. A change to how sidus builds a raster is a release
  note telling users to delete the store, not a runtime check; the caller owns the
  store and sidus never evicts it.
- **The unstored image.** With `raster_store=False`, or during the first write, the
  lazy graph over the OME-TIFF closes its tifffile handle when the element is
  collected (no `ResourceWarning`, no compute against a closed file) and pickles by
  path, reopening on unpickle, so `deepcopy` and a distributed scheduler work. If
  pickling by path costs more than a small wrapper, that is the signal to return to
  this ticket.
- **Warnings posture, amended.** Ticket 06's "silence by construction, not by
  filter" binds emitters with no filter in place. The Scaler line already has one,
  which stands. The ome-zarr `no parent found for <Label ...>` line on read-back is a
  logger message, not a Python warning: it never reaches the sidus logger, and it is
  left in place and noted for the Downstream readiness ticket.
- **No ADR.** Vocabulary: *raster store* fixed in `CONTEXT.md` under *Loading*;
  "backing" and "cache" avoided.

## Comments

**2026-11-08, probe (Fable).** On the tiny Ileum output the focus image is a
JPEG2000-compressed OME-TIFF with 1024 × 1024 tiles and five stored levels. Warm,
per tile: JPEG2000 decode 4.5 ms, zarr chunk read 1.2 ms. Threaded full-level reads
are 2.3× slower from the TIFF at level 0 and 6× to 11× slower at levels 1 to 4; a
written zarr read back is the fast path at every level. Writing the store from the
stored levels costs one decode pass and no pyramid compute (374 ms here) and keeps
the vendor's level values; upstream's route recomputes the pyramid and writes
different coarse values. Upstream here is spatialdata-io 0.7.1's `xenium()`, which
still decodes level 0 in one task and rebuilds the pyramid; spatialdata has not
changed. Probe inputs: uint16, 3522 × 5789, dask synchronous and threaded.

**2026-11-08, round 1 settled (Ben).**

- The store stays as an explicit option, on by default: a caller-controlled
  performance choice justified by JPEG2000 decode, not a workaround for upstream's
  reader. The flag is `raster_store`, bool or path, replacing `create_image_backing`
  outright with no deprecation shim.
- Contents: every raster element the caller turned on (focus image and either
  label). The image is built from the five stored OME-TIFF levels (a significant
  speed-up, about fifteen lines, no warning); labels go through
  `Labels2DModel.parse` as today, and the ome-zarr Scaler deprecation is covered by
  the filter already in `pyproject.toml`. This amends ticket 06's "silence by
  construction" note: it binds emitters with no filter in place, and the Scaler line
  is not one of them.
- Location: inside the XOA output by default; a path redirects it (read-only
  sources). Project-level placement stays in the project-loading fog.
- Read-back returns only the elements this call asked for; staleness is trusted by
  element presence, as today; a change to how sidus builds a raster is a release
  note telling users to delete the store, not a runtime check.
- The ome-zarr `no parent found for <Label ...>` logger line on read-back is left in
  place and noted for the Downstream readiness ticket.
- Vocabulary: *raster store* fixed in `CONTEXT.md`; its lifetime is the caller's
  (sidus never evicts it), so "cache" stays avoided.

**2026-11-09, round 2 settled (Ben).** The store keeps today's `spatial_data.zarr`
name. With `raster_store=False`, or during the first write, the lazy image graph
over the OME-TIFF closes its tifffile handle when the element is collected and
pickles by path (reopen on unpickle). No ADR.

**2026-11-11, amended by [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md).**
Aligned images join the store's contents, as this answer anticipated, read from
their stored levels like the focus image. Read-back still trusts presence for
pixels. For an aligned image the transforms are built from the files on every load,
and the store's copy is rewritten when it differs, so a redone alignment is never
ignored. The focus image and label images map by identity into `sampleid_<id>`,
not `global`.

**2026-11-11, amended by [Downstream readiness of loaded elements](14-downstream-readiness-of-loaded-elements.md).**
Two changes and one confirmation. The ome-zarr `no parent found for <Label ...>`
line is no longer left in place: the loader quiets the `ome_zarr.reader` logger for
the duration of its read-back. The hand-built focus image carries what
`Image2DModel.parse` would give it (levels named `scale0` onward from fine to
coarse, a variable named `image` on each, `y` and `x` coordinate arrays), which the
image handler reads and this answer did not state. The unstored image's handle and
pickling behaviour stand as written; no sidus path copies or pickles an element, so
the property keeps no test of its own.
