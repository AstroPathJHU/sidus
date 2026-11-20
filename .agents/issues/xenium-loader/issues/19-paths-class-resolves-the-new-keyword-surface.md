# 19: The paths class resolves the new keyword surface

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Paths class and
public keywords" holds the decisions this ticket implements, with the element table under
"Elements, defaults, and element labels" and the stub under "Test builders". Ticket numbers
below 18 that the spec cites are the map's decision tickets, which carry the reasoning.

## What to build

Constructing `XeniumSpatialPaths` on a sample tree resolves every keyword to a path or
`None`, raises one `FileNotFoundError` for anything the caller asked for that is not there,
and exposes nothing else. The loader can then test presence uniformly and never re-derive a
file name.

- **Defaults.** The cells table, the cell boundaries, the focus image, and the raster store
  are on; everything else is off.
- **Manifest.** Its path is resolved and required whatever the flags, so a directory that is
  not an XOA output fails at construction.
- **Single-file elements.** `cells_boundaries`, `nucleus_boundaries`, and `transcripts` take
  a bool or a path.
- **Label images.** Each label flag resolves to the cell segmentation zarr under
  `spatial_rna`.
- **Focus image.** `morphology_focus` resolves to the focus directory, which must exist. Its
  per-version file layout is the loader's to read.
- **Cells table files.** Three attributes named by role: `cells_table` (the feature matrix),
  `cells_summary`, and `cells_segmentation`. `True` searches `spatial_rna` for the three
  default names. A directory path searches that directory only. A file path is the feature
  matrix, and the other two are searched in its directory, then in `spatial_rna`. `False`
  sets all three to `None`. `cells_table_kwargs_io`, keyed by the three attribute names, pins
  a file and replaces the search for that key while the flag is on. A file absent by default
  search is `None`; an explicit path that does not exist, and a search that finds none of
  the three, each raise.
- **Raster store.** `True` is the store's name inside `spatial_rna`; a relative path resolves
  against `spatial_rna`; an absolute path stands; `False` is `None`. No existence check. The
  attribute replaces the old store-path property.
- **Relative paths.** A path flag, and a relative path inside `cells_table_kwargs_io`,
  resolve against the sample path. Only the raster store resolves against `spatial_rna`.
- **Aligned images.** `aligned_images` stays a plain bool, off by default. Ticket 29 gives it
  discovery.
- **Removed, with no shim.** `create_image_backing`, `imread_kwargs`, `image_models_kwargs`,
  `labels_models_kwargs` (it returns as a sample class keyword in ticket 24), the
  `spatial_io_kwargs` attribute, and the store-path property.

The xenium constants gain the file names this class resolves and lose the one naming a
nucleus zarr file that no XOA output contains. The touch-only `create_xenium_tree` stub
touches the manifest, the feature matrix, the cell summary, the cell segmentation zarr, a
focus directory holding one file, and the three parquets, and gains an `omit` collection so
a missing file is a parametrized value. The xenium paths test module is rewritten, since
every test in it pins removed surface.

The sample class's old element-loading body is the only reader of the attributes this ticket
removes. It fails on every element today, has no tests, and is replaced whole by ticket 20.
Leave it alone here.

## Blocked by

None (can start immediately).

## Prior art

`AstroPathSpatialPaths`, whose bool-or-path flags resolve through the base class's
element-argument validation and whose cells table accepts a directory. `VisiumSpatialPaths`
for the `spatial_rna` default and override.

## Acceptance criteria

- [ ] With no keywords, the table, cell boundaries, focus image, and raster store resolve and
      every other element attribute is `None`; every resolved attribute is a path or `None`
- [ ] A sample tree without the manifest raises `FileNotFoundError` at construction
- [ ] Each parquet flag accepts a bool or a path, and `True` with the file absent raises
      `FileNotFoundError`
- [ ] Each label flag resolves to the cell segmentation zarr, and `morphology_focus` to the
      focus directory
- [ ] The four `cells_table` forms resolve the three attributes as described, and
      `cells_table_kwargs_io` pins a file only while the flag is on
- [ ] A cells table file absent by default search is `None`; an explicit missing path and a
      search that finds none of the three each raise `FileNotFoundError`
- [ ] A relative path inside `cells_table_kwargs_io` resolves against the sample path
- [ ] `raster_store` resolves in its three forms with no existence check
- [ ] The removed keywords and attributes no longer exist, with no deprecation shim
- [ ] `create_xenium_tree` touches the eight entries and honours `omit`
- [ ] The paths test module covers the spec's paths seam list, less the aligned-image cases
- [ ] The class docstring states how each default path is derived, which arguments override
      it, and whether each input is a file, a directory, or a relative name

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, codebase-design
