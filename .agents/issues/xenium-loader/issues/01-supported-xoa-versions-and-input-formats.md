# Supported XOA versions and input formats

Type: grilling
Status: resolved
Blocked by: None

## Question

Which Xenium Onboard Analysis (XOA) output versions and bundle shapes does
`load_xenium` promise to read, and what does it do with the rest?

The format changed three times in ways the reader must branch on: before 1.3.0 the
cell ids are plain integers; 1.3.x carries `seg_mask_value`; 2.0.0 and later carry
`polygon_sets` and a `label_id` column in the boundary parquets, split the focus image
into a per-channel directory, and drop `morphology_mip`; 4.0.0 renames the focus files
and can add protein features with a fixed-point scaling factor. spatialdata-io supports
all of them, at the cost of four code paths and a csv-only fallback. The bundle in hand
and every current 10x instrument write 2.0.0 or later. Decide:

- The floor: 2.0.0 (polygon_sets), 3.0.0 (the bundle's version), or everything upstream
  reads.
- What happens below the floor: a `SidusValueError` naming the version and the floor,
  or a fall-through to `spatialdata_io.xenium` as-is.
- Whether `gex_only` is exposed and its default, given protein-bearing v4 bundles.
- Whether csv-only bundles (no parquet, no `cells.zarr.zip`) and the `morphology_mip`
  image are read at all.
- Whether this also re-confirms the destination as charted: the loader itself lands
  through build tickets, with the derived test dataset the only artifact this map
  produces directly.

The recommendation in play is a floor of 2.0.0 enforced by one refusal at the version
parse, `gex_only` exposed and defaulting to `True` as upstream does, csv-only bundles
and `morphology_mip` refused, so that every later ticket reasons about one on-disk
layout.

## Comments

### 2026-11-05 grilling round 1, settled points

- Destination stays as charted: decisions only, plus the derived test-data task.
- Floor is XOA 2.0.0. Clarified by Ben: no on-disk data is saved or stored as part of
  this effort; loader tests follow the Visium and AstroPath pattern and build their
  sample trees on the fly in temporary directories (round 2 reconciles this with
  tickets 10, 12, 13 and the Destination).
- Version string precedence follows upstream: xeniumranger rerun entry, then
  `analysis_sw_version`. A missing or unparsable version is an error with a message
  that says so plainly, not a silent assumption.
- Below the floor: one `SidusValueError` refusal naming the version and the floor,
  raised before any element is read. No fall-through to upstream.
- Above the tested range: a clear ceiling, with a sidus warning above it; prefer
  adding fixtures and tests when test data for a newer version is available (value
  and semantics settled in round 2).
- csv-only outputs are not read; a missing required file surfaces through the
  existing missing-file errors (round 2 clarifies what "csv-only" means here).
- Vocabulary fixed in `CONTEXT.md`: *XOA output* (dataset acceptable), *XOA version*.
  "Bundle" is avoided from here on.
- Still open after round 1: `gex_only` (not answered), the ceiling's value, whether
  invalid and unsupported versions are one error class or two, and whether the
  no-on-disk preference also binds the raster backing store (ticket 08).

### 2026-11-05 grilling round 2, settled points

- Test-data form: a writer in `sidus.testing.test_io` that emits a valid XOA output into
  a temporary directory; no committed real tree. Ticket 12 is ruled out of scope and
  the Destination is reworded.
- The no-on-disk preference binds tests and this map only; the loader's raster backing
  store stays with ticket 08.
- Ceiling at XOA major 4, compared by major; above it a sidus warning, the load
  continues as the newest known layout.
- `gex_only` exposed, default `True`.
- Ben overrode the two-class recommendation: one exception class with two message
  constants, as the AstroPath image errors do.
- csv-only outputs: parquet is the supported tabular form; the `.csv.gz` copies are
  never read; a missing parquet or zarr file fails through the existing missing-file
  errors with no csv-specific detection.

**2026-11-08, amended by [Cells table contract](07-cells-table-contract.md).** The
one `SidusValueError` subclass decided here covers the whole XOA output domain, not
only its version: it holds the two version messages above plus a third for a cell
identity mismatch between the h5, `cells.parquet`, and the zarr. The answer below
stands as written.

## Answer

Resolved 2026-11-05 with Ben, two grilling rounds.

- **Scope re-confirmed.** The destination stands as charted: this map produces
  decisions, and the loader lands through `to-spec` and `to-tickets`. One correction:
  no test data is committed or stored on disk by this effort. Loader tests build an
  XOA output on the fly in a temporary directory through a writer in
  `sidus.testing.test_io`, as the Visium and AstroPath tests do. Ticket 12 is therefore
  out of scope, and ticket 10 decides what the writer emits rather than whether a
  tree is committed.
- **Supported range.** Floor XOA 2.0.0, ceiling XOA major 4, compared by major
  version. The version is read once from `experiment.xenium`, a xeniumranger rerun's
  version taking precedence over `analysis_sw_version` as upstream does, before any
  element is touched.
- **Below the floor, and no version.** One `SidusValueError` subclass for XOA version
  failures, with two message constants in the AstroPath image-error style: one for a
  version that is missing or does not parse ("XOA version not found or not
  parsable ..."), one for a version below the floor naming the version and the floor.
  No fall-through to `spatialdata_io.xenium`.
- **Above the ceiling.** A sidus warning through the `sidus_warning` context manager,
  text in the `WARN` dataclass, once per load; the load continues treating the output
  as the newest known layout. When an output of a newer version becomes available,
  the preferred response is to extend the writer and tests and raise the ceiling, not
  to leave the warning in place.
- **`gex_only`.** Exposed as a public kwarg, default `True`, so protein features in a
  v4 output are excluded from `var` unless asked for.
- **Input formats.** Parquet, `cells.zarr.zip`, the 10x h5, and the OME-TIFF focus
  files are the supported inputs. The `.csv.gz` copies are never read and csv-only
  outputs are not detected; a missing required file fails through the existing
  missing-required-file errors. `morphology_mip` does not exist at or above 2.0.0 and
  is not an element.
- **Vocabulary.** *XOA output* and *XOA version* are now in `CONTEXT.md`; "bundle" is
  avoided from here on.
