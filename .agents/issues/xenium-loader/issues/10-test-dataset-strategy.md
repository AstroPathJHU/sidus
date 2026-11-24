# Test dataset strategy

Type: grilling
Status: resolved
Blocked by: 05, 06, 07

## Question

What dataset do the loader tests run on, and where does it live?

The brief asks for a dataset derived from a publicly available bundle and modelled on
the one spatialdata-io tests against. sidus already keeps two real Visium sample trees
under `tests/data` (85 MB, bytes preserved by `.gitattributes`), while its newer
pattern builds synthetic sample trees from `sidus.testing.test_io` factories and the
disk loaders in `tests/_helpers_tests.py` are marked deprecated. Ticket 05 gives the
license, manifest, and gaps. Decide:

- **Form.** A trimmed real bundle checked into `tests/data/<sampleid>/spatial_rna`; a
  synthetic writer in `sidus.testing.test_io` that emits the same formats
  (`cells.zarr.zip`, parquet, 10x h5, OME-TIFF) from small arrays; or both, with the
  real bundle for integration and the writer for seams.
- **Trimming.** Which files from the manifest are kept, whether the focus image is
  downsampled or cropped to shrink it, and whether the transcripts are subset.
- **Gaps.** How multinucleate cells, nucleus-free cells, and protein features are
  covered: a second derived bundle, an edited copy of this one, or the synthetic writer.
- **Naming and attribution.** The sampleid the tree takes (the Visium trees are
  `pt15`, `pt19`), and where the CC BY attribution and source URL are recorded.
- **Dependent packages.** Whether the dataset or writer ships in `sidus.testing` so
  circuss and the others can build xenium tests from it.

The recommendation in play is both: the trimmed real bundle in `tests/data` with an
attribution file beside it, and a writer in `sidus.testing.test_io` that produces the
same layout for the cases the bundle lacks.

## Answer

Resolved 2026-11-09 with Ben, one grilling round; every recommendation accepted. The
form (a synthetic writer, nothing committed) and the file list were settled upstream
by tickets 01, 07, 08, and 09; this ticket decides the writer's shape, scale, gap
cases, version stamping, and focus layouts.

- **Shape.** `XeniumConfig`, a dataclass following `AstroPathConfig`, plus
  `create_xenium_sample(tmp_path, sampleid, config=None) -> Path`, which writes
  `<tmp_path>/<sampleid>/spatial_rna/` holding the XOA output and is exported from
  `sidus.testing.test_io` so dependent packages build xenium tests from it. Static
  defaults (feature names, cell layout) live in a `XeniumData` namespace in
  `sidus.testing._data` beside `VisiumData`. The touch-only `create_xenium_tree` stub
  stays for the paths tests, as the Visium and AstroPath tree stubs do, with its file
  list corrected once ticket 11 fixes what the paths class validates (the
  nonexistent `nucleus.zarr.zip` goes; `experiment.xenium`, the h5, `cells.parquet`,
  `cells.zarr.zip`, and a `morphology_focus` directory come in). No attribution file:
  nothing is derived from the 10x output; the module docstring names the XOA version
  whose layout the writer mirrors.
- **Default scale, coherent by construction.** Deterministic (seeded). Cells are
  rectangles on a grid in pixel space, each with a smaller nucleus rectangle inside.
  Both masks are painted from those rectangles with value row + 1; both boundary
  parquets, the `polygon_sets` vertices, and the `cells.parquet` centroids and areas
  derive from the same rectangles converted to microns by the stamped `pixel_size`;
  transcripts assigned to a cell lie inside its rectangle and `UNASSIGNED` rows lie
  outside every cell. The focus image derives from the masks (background low,
  cytoplasm mid, nucleus bright) so a crop assertion has an independently derivable
  expected value. Defaults: 8 cells; a 512 × 768 px image with 256 × 256 tiles and
  three stored levels; mask chunks of 200 × 300 so they do not divide the shape
  evenly (the chunk-alignment case ticket 03 found); 6 genes plus a few non-gene
  features across the real `feature_type` values (`Negative Control Codeword`,
  `Negative Control Probe`, `Unassigned Codeword`) so `gex_only` has something to
  drop; about four transcripts per cell plus a handful unassigned. `cells.parquet`
  carries the fourteen XOA 3.0.0 columns (ticket 07's note said thirteen; the real
  file has fourteen, corrected there by comment). Never written: `morphology.ome.tif`,
  the Explorer `.zarr.zip` files, the `.csv.gz` copies, `gene_panel.json`.
- **Gap cases.** Three independent booleans on the config, all off by default so the
  default output mirrors the real 1:1 nucleus bijection. `multinucleate` gives cell
  index 1 two nuclei: a repeated row in `polygon_sets/0/cell_index`, two `label_id`
  values for one `cell_id` in `nucleus_boundaries.parquet`, two regions in the nucleus
  mask, `nucleus_count` 2. `nucleus_free` gives cell index 2 no nucleus: the missing
  row, no mask region, `nucleus_count` 0. `protein` adds two `Protein Expression`
  features to the h5, stores their counts multiplied by a `protein_scaling_factor`
  written on the h5 root attrs (the name upstream reads), and tags them in
  `feature_type`.
- **Version stamping.** `analysis_sw_version: str | None` defaulting to a 3.0.0 string
  in 10x's form (`xenium-3.0.0.15`) and `xenium_ranger_version: str | None = None`,
  both written raw into `experiment.xenium` (`None` omits the key), so tests stamp a
  below-floor, above-ceiling, unparsable, or missing version, or a rerun entry that
  must take precedence. The focus-directory layout follows the stamped major: 4 and
  above writes the 4.0 names (`ch0000_dapi.ome.tif`, channel names in the OME XML);
  2 and 3 write `morphology_focus_NNNN.ome.tif`; a below-floor stamp writes the 2/3
  layout since the loader refuses before reading. No independent layout switch.
- **Focus channels.** `focus_channels` is 1 (default) or 4. The four-file case writes
  four single-channel, tiled, multi-level OME-TIFFs linked through the OME XML
  (`TiffData` with `UUID FileName`), which tifffile reads as one CYX series, with
  channel names from upstream's fixed 2/3 names or the OME XML under 4.0. Included
  now because the segmentation-kit output is the common production case and the
  layout on which upstream's per-task warning fires.
- **Cell ids.** The writer generates `(prefix, suffix)` uint32 pairs for the zarr
  `cell_id` array and derives the string ids through spatialdata-io's public encoder,
  so the h5 barcodes, `cells.parquet`, and the zarr agree by construction; an
  identity-mismatch test breaks agreement by editing one file after writing.
- **Aligned images.** The writer gains an aligned-image option only once ticket 15
  decides discovery and naming; nothing is emitted for it until then.
- **Toolchain check.** A probe on tifffile 2026.8.16 and zarr 3.3.0 wrote a tiled
  SubIFD pyramid OME-TIFF that reads back as stored levels through the zarr view
  ticket 03 relies on, and a zarr v2 `ZipStore` that reopens read-only, both under
  `warnings.simplefilter("error")`.
- **Vocabulary.** *Sample tree* fixed in `CONTEXT.md` under *Loading*.

## Comments

**2026-11-09, round 1 settled (Ben agreed to every recommendation).**

- Shape: `XeniumConfig` dataclass plus `create_xenium_sample`, exported from
  `sidus.testing.test_io`; `XeniumData` defaults in `sidus.testing._data`; the
  `create_xenium_tree` stub stays for paths tests with a corrected file list; no
  attribution file.
- Scale: coherent-by-construction rectangles; 8 cells, 512 × 768 px image, 256 px
  tiles, three stored levels, 200 × 300 mask chunks, 6 genes plus non-gene feature
  types, about four transcripts per cell plus unassigned rows; only the files a
  2.0.0+ reader touches.
- Gap cases: `multinucleate`, `nucleus_free`, `protein` booleans, each altering one
  known cell, all off by default.
- Version: raw `analysis_sw_version` and `xenium_ranger_version` strings, `None`
  omits the key; focus layout follows the stamped major.
- Focus channels: 1 or 4, the 4-file OME-XML-linked layout included now.
- Cell ids derived through the public upstream encoder.
- Vocabulary: *sample tree* fixed.

**2026-11-10, amended by [Paths class and public kwargs contract](11-paths-class-and-public-kwargs-contract.md).**
The table loads from any subset of the h5, `cells.parquet`, and `cells.zarr.zip`, so
`XeniumConfig` needs a way to omit each of the three (ticket 13 names the fields),
keeping the rule that a test case is a config value and never a hand-edited tree.
The `create_xenium_tree` stub's file list is now fixed: `experiment.xenium`,
`cell_feature_matrix.h5`, `cells.parquet`, `cells.zarr.zip`, a `morphology_focus/`
directory holding one file, `cell_boundaries.parquet`, `nucleus_boundaries.parquet`,
`transcripts.parquet`.

**2026-11-11, amended by [Test seams and fixtures](13-test-seams-and-fixtures.md).**
`XeniumConfig` gains three booleans, default `True`, that omit each cells table
file: `cells_table` (the h5), `cells_summary` (`cells.parquet`), `cells_segmentation`
(`cells.zarr.zip`, both masks with it). The writer stamps each stored focus level
`k` with a value offset no downsample of level 0 produces, so a loader that
recomputes the pyramid is detectable by value. `create_xenium_tree` gains
`omit: Collection[str] = ()`. The writer and the stub get no tests of their own;
the loader and paths tests are their only pin.

**2026-11-11, amended by [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md).**
`XeniumConfig` gains `aligned_images` (a tuple of kinds, empty by default),
`alignment_files` (bool, `True`), and `aligned_levels` (int, 3). The writer puts
`<name>_<kind>_image.ome.tif` and `<name>_<kind>_imagealignment.csv` at the root of
the XOA output, the image drawn from the grid rectangles under one exact matrix that
swaps the axes, scales by 2, and translates by whole pixels, with each stored level
stamped as the focus image's are. The hand-edit exception widens from the
identity-mismatch case to two more: a test overwrites the alignment file with a
malformed matrix, or adds one image with unsupported axes.
