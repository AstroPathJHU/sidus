# Element set, defaults, and sidus labels

Type: grilling
Status: resolved
Blocked by: 01, 02

## Question

Which elements does `load_xenium` offer, which load by default, and what is each one
called inside the `SpatialData`?

Today the loader exposes cell and nucleus boundaries, cell and nucleus labels,
transcripts, the cells table, morphology focus, and aligned images, with only the
images on by default; the notebook turns everything else on by hand. Upstream turns
everything on and also offers cells-as-circles. Decide:

- The element list, including whether cells-as-circles and `morphology.ome.tif` (the
  z-stack) are offered.
- The defaults: images only, as now; everything, as upstream; or a documented
  analysis-ready set (table, cell boundaries, focus image).
- The label each element takes after `sidus_element_label`: today `cells_boundaries`,
  `nucleus_boundaries`, `cells_labels`, `nucleus_labels`, `transcripts`,
  `morphology_focus`; upstream says `cell_boundaries` and `cell_labels`. AstroPath uses
  `cells_boundaries`; consistency within sidus or with upstream.
- Whether an element flag is a bool only (file at the fixed bundle path) or may also be
  a path, as the boundaries flags are today, and what one refusal covers a missing
  file.
- The warnings posture: which upstream log lines or warnings the loader must silence
  by construction (not by a blanket filter) to meet the no-output requirement.

The recommendation in play is to keep the sidus plural labels, default to the
analysis-ready set, keep bool-or-path flags for file-backed elements, drop
cells-as-circles and the z-stack, and let the version refusal from ticket 01 be the
only error the loader raises before reading.

## Answer

Resolved 2026-11-08 with Ben, two grilling rounds; every recommendation accepted.

- **Elements offered.** `morphology_focus` (image), `cells_labels` and
  `nucleus_labels` (the two masks in `cells.zarr.zip`), `cells_boundaries` and
  `nucleus_boundaries` (parquet polygons), `transcripts` (points), the cells table,
  and an `aligned_images` flag whose discovery and naming contract remains fog.
  Not offered: cells-as-circles (a derived view of the table's centroid and
  `cell_area` columns, with no circles convention elsewhere in sidus) and the
  `morphology.ome.tif` z-stack (never read upstream, the bulk of an XOA output on
  disk, no 3D raster consumer in sidus).
- **Defaults: the analysis-ready set.** Cells table, `cells_boundaries`, and
  `morphology_focus` load when nothing is passed; `nucleus_boundaries`, both labels,
  `transcripts`, and `aligned_images` are off. Labels cost a pyramid most analyses
  never touch (ticket 03), transcripts are the 100M-row element, and the table needs
  a region element on by default, so `cells_boundaries` is ticket 07's default
  annotation target.
- **Element labels.** Sidus plurals shared across modalities from `SIDUSCONST`:
  `cells_boundaries` (existing), `cells_labels`, `nucleus_boundaries`,
  `nucleus_labels`, `transcripts`. The focus image is `image` (`SIDUSCONST.IMAGES`),
  which the default element lookup resolves by suffix without an element id and
  which Visium and AstroPath already emit; `morphology_focus` survives only as the
  kwarg. Aligned images, once decided, follow AstroPath's `image_<kind>` pattern.
  `XeniumCONST` keeps only file names and drops `NUCLEUS_LABELS_SPEC`, which names a
  file that does not exist.
- **Sample prefix.** Every element is `sampleid_<id>_<label>` (`sample_label=True`),
  the form AGENTS.md names and AstroPath emits. The table is `sampleid_<id>_rna`,
  matching the elements and AstroPath's `sampleid_<id>_mIF`; the route is a
  `sample_label` keyword on `rename_table_with_sampleid` defaulting to the current
  unprefixed behaviour, so Visium is untouched. The Visium loader's `<id>_<label>` and
  `<id>_rna` forms are drift, out of scope for this map.
- **Flags.** Bool-or-path for the single-file elements (`cells_boundaries`,
  `nucleus_boundaries`, `transcripts`); bool only for elements backed by a fixed set
  of files (`cells_labels` and `nucleus_labels` share `cells.zarr.zip`; the table
  reads the h5, `cells.parquet`, and the zarr; `morphology_focus` is a directory of
  one to four OME-TIFFs; `aligned_images`). Every `True` flag resolves through
  `SampleSpatialPaths._validate_element_args`, so one `FileNotFoundError` from the
  paths class at construction is the single refusal for a missing file. Only ticket
  01's version gate fires earlier; no other error is raised before reading.
- **Warnings posture.** The loader emits through `sidus_warning` only, and the one
  expected warning is ticket 01's above-ceiling notice. Any third-party warning or log
  line on a well-formed output is a defect fixed at its seam, never a loader-side
  filter, and the pyproject filter list does not grow for this effort. Tests assert
  with `caplog` that the sidus logger stays empty on a normal load. Known emitters
  ticket 08 must design around: the ome-zarr Scaler deprecation (fires whenever a
  pyramid is computed through spatialdata's parse), `no parent found for <Label ...>`
  on stderr when a written store with labels is read back, the tifffile log filter
  upstream installs and never removes on error, and `ResourceWarning` from an
  unclosed tifffile zarr store at GC. Upstream's `label_id` warning and sidus's own
  1.3.0-to-2.0.0 warning die with the version floor.
- **Noted for the Downstream readiness fog.** With both labels on, the default
  `labels` suffix matches `cells_labels` and `nucleus_labels` alike, so an
  element-id-free labels request is ambiguous.

## Comments

**2026-11-08, round 1 settled (Ben agreed to every recommendation).**

- Elements offered: `morphology_focus`, `cells_labels`, `nucleus_labels`,
  `cells_boundaries`, `nucleus_boundaries`, `transcripts`, the cells table, and an
  `aligned_images` flag whose discovery and naming contract stays in the fog.
  Cells-as-circles dropped (a derived view of the table's centroid and `cell_area`).
  The `morphology.ome.tif` z-stack dropped (never read upstream, bulk of the output
  on disk, no 3D raster consumer in sidus).
- Defaults: analysis-ready set. Cells table, `cells_boundaries`, `morphology_focus`
  on; `nucleus_boundaries`, both labels, `transcripts`, `aligned_images` off. The
  default annotation target for ticket 07 is therefore `cells_boundaries`.
- Label vocabulary: sidus plurals (`cells_boundaries`, `cells_labels`,
  `nucleus_boundaries`, `nucleus_labels`, `transcripts`), shared across modalities
  from `SIDUSCONST`; `XeniumCONST` keeps only file names and drops
  `NUCLEUS_LABELS_SPEC`, which names a file that does not exist.
- Sample prefix: `sampleid_<id>_<label>` (`sample_label=True`), matching AstroPath and
  AGENTS.md. The Visium loader's `<id>_<label>` form is drift and out of scope.
- Flags: bool-or-path for the single-file elements (`cells_boundaries`,
  `nucleus_boundaries`, `transcripts`); bool only for `cells_labels`,
  `nucleus_labels`, `cells_table`, `morphology_focus`, `aligned_images`. Every `True`
  flag resolves through `SampleSpatialPaths._validate_element_args`, so one
  `FileNotFoundError` from the paths class at construction is the single refusal for
  a missing file; only ticket 01's version gate fires earlier.
- Warnings posture: the loader emits through `sidus_warning` only, and the one
  expected warning is ticket 01's above-ceiling notice. Any third-party warning or log
  line on a well-formed output is a defect fixed at its seam, never a loader-side
  filter; the pyproject filter list does not grow for this effort. Tests assert the
  sidus logger stays empty on a normal load. Ticket 08 inherits the label-store
  stderr line (`no parent found for <Label ...>`), the tifffile handle lifetime, and
  the Scaler deprecation as constraints.

**2026-11-08, round 2 settled (Ben agreed to both recommendations).**

- Image element label: `image` (`SIDUSCONST.IMAGES`), so the default element lookup
  (suffix `image`) finds the focus image without an element id and the three loaders
  share one image vocabulary. `morphology_focus` survives only as the kwarg. Aligned
  images, when their contract clears, follow AstroPath's `image_<kind>` pattern.
- Table name: `sampleid_<id>_rna`, matching the element prefix and AstroPath's
  `sampleid_<id>_mIF`. Route: a `sample_label` keyword on
  `rename_table_with_sampleid` defaulting to today's unprefixed behaviour, so Visium
  is untouched.
- Noted for the Downstream readiness fog, not decided here: with both labels on, the
  default `labels` suffix matches `cells_labels` and `nucleus_labels` alike.

**2026-11-09, amended by [Raster backing store policy](08-raster-backing-store-policy.md).**
The "silence by construction, not by filter" posture binds emitters with no filter
in place. The ome-zarr Scaler deprecation is already filtered in `pyproject.toml`,
and labels keep going through `Labels2DModel.parse`, so that filter stands as the one
accepted exception. The `no parent found for <Label ...>` line is an ome-zarr logger
message, not a warning, and is left for the Downstream readiness ticket.

**2026-11-10, amended by [Paths class and public kwargs contract](11-paths-class-and-public-kwargs-contract.md).**
`cells_table` is bool or path, not bool only, and resolves three attributes
(`cells_table`, `cells_summary`, `cells_segmentation`), any subset of which builds
the table; the single `FileNotFoundError` at construction now covers an explicit path
that does not exist and a search that finds none of the three, while a
default-searched companion that is absent is `None`. `XeniumCONST` keeps the XOA keys
read inside its files as well as the file names.

**2026-11-11, amended by [Test seams and fixtures](13-test-seams-and-fixtures.md).**
The line "tests assert with `caplog` that the sidus logger stays empty on a normal
load" is withdrawn. Warnings are already errors in the suite and that filter is the
proof of silence; the only logger assertion is the above-ceiling notice. The posture
itself stands: a third-party warning or log line on a well-formed output is fixed at
its seam, never filtered.

**2026-11-11, amended by [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md).**
`aligned_images` is no longer bool only: it is bool or a directory path, with
`aligned_images_kwargs_io` pinning an image and its alignment file per kind. The
`image_<kind>` label stands; a search recognises `he`, `if`, and `ihc`. Every
xenium element maps to the sample's coordinate system `sampleid_<id>`, as
AstroPath's do, and none to `global`.

**2026-11-11, amended by [Downstream readiness of loaded elements](14-downstream-readiness-of-loaded-elements.md).**
The warnings posture gains one loader-side exception. ome-zarr's `no parent found
for <Label ...>` line is a logger record that `spatialdata.read_zarr` produces on
any store holding a label image, so it has no seam in sidus to be fixed at; the
loader quiets the `ome_zarr.reader` logger for the duration of its raster-store
read-back. The two-label-images ambiguity noted above is settled on the
labels-rendering map: both label images resolve and each draws.
