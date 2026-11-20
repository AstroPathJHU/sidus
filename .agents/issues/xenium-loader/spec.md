# Xenium loader: working, tested, efficient

Status: ready-for-agent

Synthesized 2026-11-19 by `to-spec` from the resolved wayfinder map [map.md](map.md) and its
seventeen tickets under [issues/](issues/). Every decision below was made on the map with
Ben; the ticket named beside each group carries the reasoning. Where a later ticket amended
an earlier one, this spec states the amended form only. Test seams confirmed with Ben
2026-11-19; two points no ticket had settled were decided at that step and are marked
"decided at `to-spec`".

## Problem Statement

As a spatial-omics analyst with Xenium data I cannot load it with sidus. `load_xenium` fails
on the first element it touches, whichever element that is:

- The label images are opened through a zip path that zarr 3 no longer accepts, and the
  nucleus mask is looked up in a file no XOA output contains.
- The cells table calls a private upstream helper whose signature changed in spatialdata-io
  0.7, and would then write a list-valued obs column that no handler or zarr writer can
  consume.
- A misspelled flag raises `KeyError` whenever the focus image is turned off.
- The transcripts lose their spatialdata attrs, so the points element carries a transform
  but no feature or instance key, and the feature names are decoded row by row and read
  twice.
- Nucleus boundaries are indexed by cell, so the nuclei of a multinucleate cell share one
  index value.

Around those failures, the loader is hard to use and impossible to trust:

- The defaults load images only. I turn on the table and the cell boundaries by hand every
  time, and nothing tells me which element the table describes.
- Nothing states which XOA versions are supported. An older output fails wherever its layout
  happens to differ.
- The first load writes a zarr into the vendor's output under a flag whose name does not say
  what it holds, and I cannot redirect it for a read-only source.
- The table's three source files are all-or-nothing, so an output shipped without its masks
  or its matrix gives me no table at all.
- In a project `samples.csv` a column cannot mix a path with `True` or `False`, an empty
  cell is an error, and a mapping keyword cannot be written at all.
- There are no loader tests, the paths tests pin the broken surface, and the example
  notebook loads private data nobody else can run.

Where upstream's reader does work, it does not scale: it makes a full pass over the feature
names, each boundary file, `cells.parquet`, and the matrix, and it rebuilds both raster
pyramids from level 0 although the OME-TIFF already stores one. On a full slide any coarse
read then decodes all of level 0.

## Solution

`io.load_xenium(sampleid, sample_path)` returns a `SpatialData` holding the analysis-ready
set: the cells table, the cell boundaries, and the focus image. The table annotates the
boundaries, so cells colour by a gene or an obs column with no further wiring. Flags turn on
nucleus boundaries, both label images, transcripts, and aligned H&E, IF, or IHC images.
Every element is named `sampleid_<id>_<label>` with the labels sidus shares across
modalities, the table is `sampleid_<id>_rna` carrying the sidus attrs, and everything lives
in the sample's own coordinate system `sampleid_<id>`, as an AstroPath sample does.

The load is lazy and quiet. Rasters are read from the pyramid levels the files already
store, transcripts are never computed, and a well-formed XOA output produces no warning and
no log line. A raster store, on by default and written inside the XOA output, makes later
full-resolution reads fast; `raster_store=False` loads a read-only output with nothing
written, and a path puts the store elsewhere.

The loader states what it supports and refuses the rest early. XOA 2.0.0 through major 4
load; an older or unreadable version, a missing file the caller asked for, and a directory
that is not an XOA output each fail when the sample is constructed, before any data is read.
Where an element is built from several files, the loader loads what is there: any subset of
the cells table files builds a table.

A project of xenium samples loads through `load_project`, with every loader keyword a
`samples.csv` column: a column may mix paths, bools, and empty cells, and mapping keywords
are JSON cells. The loader is pinned by tests that write a small, coherent XOA output into a
temporary directory through a builder dependent packages can reuse, and an example notebook
shows the load and the plots on a public 10x dataset.

## User Stories

Loading a sample

1. As a spatial-omics analyst, I want to load an XOA output with a sample id and a sample
   path alone, so that I can start analysis without learning the loader's flags.
2. As a spatial-omics analyst, I want the default load to hold the cells table, the cell
   boundaries, and the focus image, so that I can colour cells by a table column straight
   away.
3. As a spatial-omics analyst, I want every element named `sampleid_<id>_<label>` with
   labels shared across modalities, so that the selectors I use on AstroPath data work on
   Xenium data.
4. As a spatial-omics analyst, I want the table named `sampleid_<id>_rna` and carrying the
   sidus attrs, so that the handlers and the project merge recognise it.
5. As a spatial-omics analyst, I want a load of a well-formed XOA output to emit no warning
   and no log line, so that real problems are not buried in noise.
6. As a spatial-omics analyst, I want the load to stay lazy and to read only what I asked
   for, so that a full slide opens in seconds.
7. As a spatial-omics analyst, I want to pass `spatial_rna` for an XOA output kept outside
   the sample tree, so that I do not have to move vendor data.

Versions and refusals

8. As a spatial-omics analyst, I want a clear error naming my XOA version and the supported
   floor when my output is older than 2.0.0, so that I know why it will not load.
9. As a spatial-omics analyst, I want a clear error when the XOA version is missing or
   cannot be parsed, so that the loader never guesses a layout.
10. As a spatial-omics analyst, I want an output newer than the tested range to load with
    one notice, so that a new instrument release does not block my work.
11. As a spatial-omics analyst with a xeniumranger rerun, I want the rerun's version to
    decide, so that a resegmented output is read by the layout it actually has.
12. As a spatial-omics analyst, I want a directory with no manifest to fail before anything
    is opened, so that a wrong path is obvious.
13. As a spatial-omics analyst, I want a missing file for a flag I turned on to raise one
    `FileNotFoundError` when the sample is constructed, so that I learn of it before a long
    read starts.

Elements and flags

14. As a spatial-omics analyst, I want one flag per element, so that I load nucleus
    boundaries, label images, or transcripts only when I need them.
15. As a spatial-omics analyst, I want the three parquet flags to take a path as well as a
    bool, so that a boundary or transcripts file kept elsewhere still loads.
16. As a spatial-omics analyst, I want the focus image under the default label `image`, so
    that an image request with no element named finds it.

Cells table

17. As a spatial-omics analyst, I want the table to annotate the cell boundaries by default,
    so that shapes colour by a table column with no extra argument.
18. As a spatial-omics analyst, I want the table to annotate the cells label image when the
    boundaries are off and that label image is on, so that a raster-only load still has an
    annotated table.
19. As a spatial-omics analyst, I want an unannotated table when neither cell element is
    loaded, so that a table-only load works and warns of nothing.
20. As a spatial-omics analyst, I want the `cells_labels` column present whatever the
    annotation target, so that I can retarget the table later with spatialdata's own setter.
21. As a spatial-omics analyst, I want obs to keep every `cells.parquet` column, with the
    centroids in `obsm["spatial"]` and `z_level` beside them, so that I can filter on the
    vendor's QC values.
22. As a spatial-omics analyst, I want `var` to keep the feature type of each feature, so
    that I can split protein from gene features later.
23. As a spatial-omics analyst, I want gene-expression features only by default and
    `gex_only=False` to keep the rest, so that controls and protein features are opt-in.
24. As a spatial-omics analyst with a protein panel, I want protein counts in real units, so
    that I do not have to undo a fixed-point scaling myself.
25. As a spatial-omics analyst, I want a table from whichever of the cells table files are
    present, so that an output shipped without its masks or its matrix still gives me the
    rest.
26. As a spatial-omics analyst, I want an obs-only table when the feature matrix is absent,
    so that I can still work with the cell summary.
27. As a spatial-omics analyst, I want to point `cells_table` at a directory or at a matrix
    file, and to pin each file with `cells_table_kwargs_io`, so that files kept apart still
    build one table.
28. As a spatial-omics analyst, I want a path I named that does not exist, and a search that
    finds nothing, to be errors while a file absent by default search is not, so that the
    loader is strict about what I said and lenient about what I did not.
29. As a spatial-omics analyst, I want an error when the cell ids disagree across the cells
    table files, so that a mismatched output never yields a silently misaligned table.

Shapes

30. As a spatial-omics analyst, I want the cell boundaries indexed by the string `cell_id`,
    so that they align with the table and the transcripts without a cast.
31. As a spatial-omics analyst, I want one row per nucleus with its `cell_id` beside it, so
    that a multinucleate cell keeps every nucleus and a nucleus-free cell has none.

Rasters and the raster store

32. As a spatial-omics analyst, I want the focus image built from the pyramid levels the
    file stores, so that an overview read does not decode the full-resolution level.
33. As a spatial-omics analyst, I want a multi-channel focus image and the XOA 4 file naming
    read with their channel names, so that segmentation-kit outputs load like DAPI-only
    ones.
34. As a spatial-omics analyst, I want the cells and nucleus label images as multiscale
    elements in their native chunking, so that segmentations are available at every zoom.
35. As a spatial-omics analyst, I want `labels_models_kwargs` to override the label images'
    chunks and scale factors, so that I control the store I own.
36. As a spatial-omics analyst, I want a raster store written by default, so that every
    later full-resolution read is fast.
37. As a spatial-omics analyst with a read-only source, I want `raster_store=False`, so that
    nothing is written.
38. As a spatial-omics analyst, I want `raster_store` to take a path, so that the store can
    sit on fast or shared storage.
39. As a spatial-omics analyst, I want a second load to return only the elements I asked for
    that time, so that a store holding more does not change what I get.
40. As a spatial-omics analyst, I want the store extended with rasters it lacks and never
    evicted, so that it is mine to keep or delete.
41. As a spatial-omics analyst, I want the read-back to be silent, so that the ome-zarr
    label line does not appear on every load.
42. As a spatial-omics analyst using a distributed scheduler, I want the unstored focus
    image to pickle and copy, so that `raster_store=False` does not limit how I compute.

Transcripts

43. As a spatial-omics analyst, I want every column of the transcripts file with its file
    dtype and no rows filtered, so that quality filtering is a query I write.
44. As a spatial-omics analyst, I want `feature_name` categorical with known, sorted
    categories, so that codes are deterministic and no extra pass runs later.
45. As a spatial-omics analyst, I want `cell_id` as a string with unassigned transcripts
    kept under their `UNASSIGNED` marker, so that the column matches the table and nothing
    is dropped.
46. As a spatial-omics analyst, I want `z` kept as a coordinate axis, so that the element
    matches what spatialdata models for points.
47. As a spatial-omics analyst, I want the transcripts loaded without a compute, so that a
    file of hundreds of millions of rows costs nothing until I read it.

Coordinate systems and aligned images

48. As a spatial-omics analyst, I want every element of a sample in `sampleid_<id>`, so that
    Xenium and AstroPath samples follow one convention and nothing sits in `global`.
49. As a spatial-omics analyst, I want `aligned_images=True` to find the H&E, IF, and IHC
    OME-TIFFs in the XOA output, so that I do not name each file.
50. As a spatial-omics analyst, I want to give a directory, or to pin an image and its
    alignment file per kind, so that images kept elsewhere or named differently still load.
51. As a spatial-omics analyst, I want each aligned image as `sampleid_<id>_image_<kind>`
    with a coordinate system of its own, so that it can be viewed alone.
52. As a spatial-omics analyst, I want the alignment file's affine to place the image in the
    sample's coordinate system, so that it overlays the cells.
53. As a spatial-omics analyst, I want an image with no alignment file to load unregistered
    and without a message, so that a missing registration does not hide the image.
54. As a spatial-omics analyst, I want a redone alignment picked up on the next load even
    with a raster store, so that a stale transform is never used.
55. As a spatial-omics analyst, I want clear errors for a malformed alignment matrix, an
    image with unsupported axes, and two images of one kind, so that I know what to fix or
    pin.
56. As a spatial-omics analyst, I want the aligned image read from its stored levels with
    its own axes and channel names, so that a gigabyte H&E opens lazily.

Projects

57. As an analyst with a project of Xenium samples, I want `load_project` with
    `modality="xenium"`, so that all samples load into one `SpatialData`.
58. As an analyst with a project, I want every loader keyword available as a `samples.csv`
    column, so that per-sample differences live in the sample's row.
59. As an analyst with a project, I want a column to mix paths, `true`/`false`, and empty
    cells, so that one sample can differ without rewriting the column.
60. As an analyst with a project, I want an empty cell to mean the loader's default, so that
    I fill in only what differs.
61. As an analyst with a project, I want mapping keywords written as JSON cells, so that
    pinned files and label kwargs are expressible in the csv.
62. As an analyst with a project, I want a relative path inside a mapping resolved against
    the sample path, so that it behaves like every other relative path.
63. As an analyst with a project, I want a JSON cell that does not parse to raise an error
    naming the sample and the column, so that I can find the cell.
64. As an analyst with a read-only project, I want `raster_store=False` project-wide or a
    column of store paths, so that the project loads without writing into it.
65. As an analyst with a project, I want `merge_tables=True` to merge the tables of samples
    that share their flags, so that I analyse the cohort as one table.
66. As a Visium or AstroPath user, I want the same csv cell rules, so that `samples.csv`
    behaves one way for every modality.

Maintaining and extending

67. As a package maintainer, I want the loader to call only upstream's public surface, so
    that an upstream refactor cannot break it again.
68. As a package maintainer, I want the paths class to resolve only what lives on disk, with
    every resolved attribute a path or `None`, so that the loader tests presence uniformly.
69. As a package maintainer, I want one exception class per failure domain, so that the
    exception surface stays small and callers catch by domain.
70. As a package maintainer, I want the loader tests to write their XOA output into a
    temporary directory, so that no test data is committed.
71. As a package maintainer, I want a recomputed pyramid to show by value in a test, so that
    the stored-level route cannot regress unseen.
72. As a package maintainer, I want the laziness claims pinned under a scheduler that
    refuses to compute, so that a full pass cannot creep back in.
73. As a package maintainer, I want the removed keywords named in a release note, so that
    users of the old surface know what changed.
74. As a downstream developer, I want `XeniumConfig` and `create_xenium_sample` exported
    with the other on-disk builders, so that dependent packages build Xenium tests from the
    same factory.
75. As a downstream developer, I want multinucleate, nucleus-free, protein, multi-channel,
    aligned-image, and version cases as config fields, so that I never hand-edit a written
    tree.

Documentation

76. As a documentation reader, I want a Xenium notebook that runs on a public dataset, so
    that I can reproduce every cell.
77. As a documentation reader, I want the notebook to show the default load, a fuller load,
    the raster store, and plots of each element, so that I see what each element is.
78. As a documentation reader, I want the `load_xenium` docstring to state the cells table
    file rules, the annotation target order, the mapping keywords, and `gex_only`, so that
    the reference answers what the notebook leaves out.
79. As a documentation reader, I want the `samples.csv` page to state the cell rules with a
    JSON example row, so that I can write a project file correctly.
80. As a documentation reader, I want the `spatial_rna` glossary entry to name the XOA
    output, so that the link from the Xenium paths docs lands on a true definition.
81. As a documentation reader, I want the loading tutorial to point to the Xenium notebook,
    so that I can find it from the general entry point.

## Implementation Decisions

Decisions are grouped by the layer they land in. Each group names the ticket that settled
it; the ticket carries the reasoning.

### Fixed by standing preference

- Readers are efficient and silent: no warning or stray log line on a well-formed XOA
  output, and no full pass over data the call did not ask for. Upstream is reused where its
  method is public, current, and scales; sidus owns the method where upstream is private,
  outdated, makes a full pass it need not, or a cheaper route exists.
- spatialdata's model parse is reused. Hand-building what a parse would produce is justified
  only by a significant measured speed-up, a trivially short routine, or an existing sidus
  method. The focus image and aligned images qualify (stored levels); label images do not.
- Load what is there. In Ben's words: "An element built from several files reads what it can
  from a directory, a missing explicit path is an error and finding nothing is an error."
- One exception class per failure domain with one message constant per condition.
- No test data is committed or stored by this effort.
- A sample holds its own data. Anything that differs by sample is a value in that sample's
  `samples.csv` row; there is no project-wide data mapping, no `<sampleid>` substitution
  inside a mapping, and no project-level store.
- The loader is the scope. A loaded element is ready when it is present with the expected
  datatype and shape. The project loader's reading of `samples.csv` cells is in reach;
  everything downstream of the loader is not.
- Docstring wording is build work under the `sidus-documentation` skill and the notebook
  under `create-example-notebook`. This spec records the facts public docs must state, not
  the sentences.

### Reuse boundary ([ticket 02](issues/02-upstream-reader-inventory-and-reuse-boundary.md), [ticket 11](issues/11-paths-class-and-public-kwargs-contract.md), [ticket 15](issues/15-aligned-images-discovery-and-transform-contract.md))

- `spatialdata_io.xenium` and `xenium_aligned_image` are never called. Every private
  upstream import goes: the table helper, the cell-id column decoder, the raster kwargs
  initializer, and the version parser, along with spatialdata's private transformation
  helper.
- The one upstream call is the cell-id encoder that turns the zarr's `(prefix, suffix)`
  `uint32` pairs into string cell ids. It is public-named though outside upstream's
  `__all__`.
- Elements are produced by the spatialdata table, shapes, points, and labels model parses.
  Images are hand-built multiscales that satisfy the image model.

### Supported versions and the version gate ([ticket 01](issues/01-supported-xoa-versions-and-input-formats.md), [ticket 11](issues/11-paths-class-and-public-kwargs-contract.md))

- The supported range is XOA 2.0.0 through major 4, the ceiling compared by major version.
- The XOA version is read once from the manifest, a xeniumranger rerun's entry taking
  precedence over the original run's analysis software version. Sidus parses 10x's
  `xenium-<version>` form and the rerun entry itself.
- The paths class resolves the manifest path and checks that it exists, unconditionally, so
  a directory that is not an XOA output fails first. The sample class parses the manifest
  and runs the gate in its constructor. Constructing the sample is therefore where every
  path and version refusal happens, and the load method only reads. Refusals about file
  content (a cell identity mismatch, a malformed alignment matrix, unsupported image axes)
  are raised when the file is read.
- One XOA output error class, a `SidusValueError`, holds three message constants: a version
  that is missing or does not parse; a version below the floor, naming the version and the
  floor; a cell identity mismatch across the cells table files. There is no fall-through to
  upstream.
- Above the ceiling the loader emits one sidus warning per load, its text in the `WARN`
  constants, through the `sidus_warning` context manager, and continues as the newest known
  layout. When an output of a newer major becomes available, the response is to extend the
  test builder and the tests and raise the ceiling, not to leave the warning in place.
- Inputs are parquet, `cells.zarr.zip`, the 10x feature matrix h5, and the OME-TIFF images.
  The `.csv.gz` copies are never read and csv-only outputs are not detected; a missing
  parquet or zarr fails through the missing-file refusal. `morphology_mip` is never an
  element. The loader's old 1.3.0-to-2.0.0 branch and its version-comparison helper go.

### Elements, defaults, and element labels ([ticket 06](issues/06-element-set-defaults-and-sidus-labels.md))

| Keyword | Element label | Kind | Default | Accepts |
|---|---|---|---|---|
| `cells_table` | `sampleid_<id>_rna` | table | on | bool, or a path to the matrix file or a directory |
| `cells_boundaries` | `sampleid_<id>_cells_boundaries` | shapes | on | bool or path |
| `morphology_focus` | `sampleid_<id>_image` | image | on | bool |
| `nucleus_boundaries` | `sampleid_<id>_nucleus_boundaries` | shapes | off | bool or path |
| `cells_labels` | `sampleid_<id>_cells_labels` | label image | off | bool |
| `nucleus_labels` | `sampleid_<id>_nucleus_labels` | label image | off | bool |
| `transcripts` | `sampleid_<id>_transcripts` | points | off | bool or path |
| `aligned_images` | `sampleid_<id>_image_<kind>` | image | off | bool or a directory path |
| `raster_store` | (not an element) | | on | bool or path |

- Not offered: cells-as-circles (a derived view of the table's centroids and areas) and the
  `morphology.ome.tif` z-stack.
- The focus image takes the shared `image` label, so the default label finds it;
  `morphology_focus` survives only as the keyword. Aligned images follow AstroPath's
  `image_<kind>` pattern.
- The table name is reached through a `sample_label` keyword on the shared table-rename
  utility. Its default keeps today's unprefixed name, so the Visium loader is untouched.
- Warnings posture: the loader emits through `sidus_warning` only, and its one expected
  warning is the above-ceiling notice. A third-party warning or log line on a well-formed
  output is a defect fixed at its seam, never filtered in the loader, and the pytest warning
  filter list does not grow. Two accepted exceptions: the ome-zarr Scaler deprecation that
  the labels parse emits is covered by the filter already in the project configuration, and
  the loader quiets the ome-zarr reader's logger around its raster-store read-back (below).

### Coordinate systems ([ticket 15](issues/15-aligned-images-discovery-and-transform-contract.md))

- The sample's coordinate system is `sampleid_<id>`, the focus image's pixel space, as
  AstroPath names its own. No xenium element maps to `global`.
- The focus image and both label images map there by identity. Boundaries and transcripts
  map there by `Scale(1/pixel_size)` on x and y, the pixel size read from the manifest.
- An aligned image always carries the identity into `sampleid_<id>_<kind>`. With an
  alignment file it also carries the affine into `sampleid_<id>`, listed first.
- Consequence, known and not judged on the map: two xenium samples in one `SpatialData`
  share no coordinate system, and an unregistered aligned image shares none with its
  sample's cells.

### Paths class and public keywords ([ticket 11](issues/11-paths-class-and-public-kwargs-contract.md), amended by tickets [15](issues/15-aligned-images-discovery-and-transform-contract.md) and [16](issues/16-project-level-loading-of-xenium-samples.md))

- Ownership split. The paths class resolves only what lives on disk: `spatial_rna`, the
  element flags, the cells table files, the aligned images, the raster store, and the
  manifest. Behavioural options are keywords of the sample class and `load_xenium` beside
  `datatype` and `merged_key`: `gex_only` (default `True`) and `labels_models_kwargs`.
- Every resolved attribute is a path or `None`, so the loader tests presence uniformly and
  never re-derives a file name. Each flag that is on resolves through the base paths class's
  existing element-argument validation, so a missing file is one `FileNotFoundError` at
  construction.
- `spatial_rna` defaults to the `spatial_rna` folder of the sample tree and holds the XOA
  output.
- The three parquet flags resolve to their file. Both label flags resolve to
  `cells.zarr.zip` under `spatial_rna`. `morphology_focus` resolves to the focus directory,
  checked to exist; reading its per-version layout is the loader's.
- Cells table files. Three attributes named by role: `cells_table` (the feature matrix),
  `cells_summary` (`cells.parquet`), `cells_segmentation` (`cells.zarr.zip`).
  - `cells_table=True` searches `spatial_rna` for the three default names.
  - A directory path searches that directory only, never falling back to `spatial_rna`.
  - A file path is the feature matrix; the other two are searched in that file's directory,
    then in `spatial_rna`.
  - `False` sets all three to `None`.
  - `cells_table_kwargs_io`, a mapping keyed by the three attribute names, pins any file to
    an explicit path and replaces the search for that key. It applies only while the flag is
    on.
  - Two refusals, both the existing `FileNotFoundError`: an explicit path that does not
    exist, and a search that finds none of the three. A file absent by default search is
    `None`, never an error.
- `raster_store`: `True` is `spatial_data.zarr` inside `spatial_rna`; a relative path
  resolves against `spatial_rna`; an absolute path stands; `False` is `None`. No existence
  or parent-directory check is made: the store's writer creates it and reports a bad path.
  The resolved attribute replaces the old `xenium_sdata` property.
- `aligned_images` resolves as the aligned images group below states.
- Relative paths: a path flag resolves against the sample path, as today, and so does a
  relative path inside `cells_table_kwargs_io` or `aligned_images_kwargs_io`. The raster
  store is the one flag resolved against `spatial_rna`.
- Removed with no deprecation shim and no explicit rejection: `create_image_backing`,
  `imread_kwargs`, `image_models_kwargs`, the `spatial_io_kwargs` attribute, and the
  `xenium_sdata` property. The base paths class swallows unknown keywords silently; that is
  base behaviour and stays. A release note names the removed keywords.
- `labels_models_kwargs` stays, moves to the sample class, and applies to both label images.
- The `h5ad_file` keyword is still resolved by the base paths class; the xenium loader does
  not read it.
- `samples.csv` allow-list for xenium: `spatial_rna`, `cells_boundaries`,
  `nucleus_boundaries`, `transcripts`, `cells_labels`, `nucleus_labels`, `cells_table`,
  `cells_table_kwargs_io`, `morphology_focus`, `aligned_images`,
  `aligned_images_kwargs_io`, `raster_store`, `labels_models_kwargs`, `gex_only`, and the
  common keywords (which already carry `datatype` and `merged_key`). `h5ad_file` stays off.

### Cells table ([ticket 07](issues/07-cells-table-contract.md), amended by tickets [10](issues/10-test-dataset-strategy.md) and [11](issues/11-paths-class-and-public-kwargs-contract.md))

- The build is sidus-owned: scanpy's 10x h5 reader for the feature matrix, one pyarrow read
  of `cells.parquet`, and one zarr read of the cell ids, `cell_summary`, and the cells
  polygon set's `cell_index` from `cells.zarr.zip`.
- Each column has one source file, so the files present predict the table:

  | File | Contributes |
  |---|---|
  | Feature matrix | `X`, `var` (`gene_ids`, `feature_types`, `genome`), `cell_id` |
  | `cells.parquet` | the seven count columns, `segmentation_method`, `cell_area`, `nucleus_area`, `nucleus_count`, and the centroids into `obsm["spatial"]` |
  | `cells.zarr.zip` | `z_level`, the `cells_labels` column; and the areas, `nucleus_count`, and centroids when `cells.parquet` is absent |

- obs: every `cells.parquet` column except the two centroids; `z_level`; `cells_labels` as
  int64 (the cells label image's value for that row); `segmentation_method` categorical;
  `cell_id` as a string column and also the `obs_names`; `region`, categorical, only when
  the table is annotated; `sampleid` as the sidus attrs utility writes it. No nucleus
  column.
- Without the feature matrix the table is obs-only: `X` is `None`, `var` is empty, and
  `obs_names` come from `cells.parquet`'s `cell_id`, else the zarr's. `gex_only` and the
  protein correction do not apply.
- `gex_only=True` keeps gene-expression features only. Under `gex_only=False` the
  fixed-point protein scaling factor stored on the h5 is undone on the protein features'
  counts inside the table build.
- Identity check: the cell ids of the files present are compared pairwise and in full, by
  vectorised comparison. A mismatch raises the XOA output error.
- Annotation target: a fixed fall-through among the loaded elements, `cells_boundaries`,
  then `cells_labels`, else the table is unannotated. `cells_labels` is a target only when
  the table carries the `cells_labels` column, which needs `cells.zarr.zip`. The instance
  key follows the target: `cell_id` (string) for the boundaries, `cells_labels` (int64) for
  the label image. An unannotated table has no `region` column and no spatialdata region or
  instance-key attrs. Nucleus elements are never a target. No keyword selects the target;
  the order is documented on `cells_table`.
- `uns` carries the sidus attrs and the spatialdata attrs only, nothing from the manifest.
  The sidus attrs are datatype `rna`, the xenium modality, the merged key, and the sample
  id, written by the shared sidus attrs utility as the other loaders do.

### Shapes ([ticket 07](issues/07-cells-table-contract.md))

- Each boundary file is read once with pyarrow and its polygons assembled from the ragged
  vertex arrays, the existing sidus method, kept.
- `cells_boundaries`: one polygon per `cell_id`, indexed by the string `cell_id`, the index
  named `cell_id`.
- `nucleus_boundaries`: one polygon per `label_id`, indexed by that integer, the index named
  `label_index` and equal to the nucleus label image's value, with `cell_id` as a column. A
  multinucleate cell has one row per nucleus and a nucleus-free cell has none.
- Both boundary files are assumed to carry `label_id` and a string `cell_id` (checked on the
  XOA 3.0.0 Ileum output); there is no fallback for an output without them.
- No second table for nuclei: the one fact it would hold is the `cell_id` column.

### Focus image ([ticket 03](issues/03-lazy-raster-reads-ome-tiff-pyramids-and-zip-store-masks.md), [ticket 08](issues/08-raster-backing-store-policy.md), [ticket 14](issues/14-downstream-readiness-of-loaded-elements.md))

- The image is built from the pyramid levels the OME-TIFF stores, each opened lazily through
  tifffile's zarr view, and assembled into a hand-built multiscale. Nothing decodes level 0
  to make a coarser level and no pyramid is computed, so the coarse levels hold the vendor's
  values.
- Layouts: XOA 2 and 3 write `morphology_focus_NNNN.ome.tif`, one file or four files linked
  through their OME XML that tifffile reads as one channel-first series; XOA 4 writes
  `chNNNN_<name>.ome.tif`. Channel names are read from the file: its series coordinates or
  its OME XML.
- The multiscale carries what the image model's parse would give it: levels named `scale0`
  onward from fine to coarse, a variable named `image` on each level, `y` and `x` coordinate
  arrays, and the channel names in `c`. These count as the image's shape.
- The unstored image (`raster_store=False`, or during the first write) closes its tifffile
  handle when the element is collected, never computes against a closed file, raises no
  `ResourceWarning`, and pickles by path, reopening on unpickle, so `deepcopy` and a
  distributed scheduler work. If this costs more than a small wrapper, return to ticket 08.
- A constraint the build must design around, found by ticket 03: a dask array built directly
  over tifffile's zarr store cannot be pickled and breaks spatialdata's path introspection
  (its repr, its self-containment check, and an overwriting write) once the `SpatialData`
  has a path.

### Label images ([ticket 03](issues/03-lazy-raster-reads-ome-tiff-pyramids-and-zip-store-masks.md), [ticket 08](issues/08-raster-backing-store-policy.md), [ticket 11](issues/11-paths-class-and-public-kwargs-contract.md))

- Both masks live in `cells.zarr.zip`, a zarr v2 store: `masks/0` is the nuclei and
  `masks/1` the cells. The store is opened read-only through an explicit zip store; a path
  string does not work under zarr 3.
- Each label image goes through the labels model parse with two sidus defaults: `chunks`
  taken from the zarr array's native chunking, and `scale_factors` of `[2, 2, 2, 2]` to
  match the focus image's five levels. The caller's `labels_models_kwargs` is laid over
  those defaults key by key.
- The pyramid is spatialdata's and is lazy; the Scaler deprecation it emits is covered by
  the existing filter.

### Raster store ([ticket 08](issues/08-raster-backing-store-policy.md), amended by tickets [14](issues/14-downstream-readiness-of-loaded-elements.md) and [15](issues/15-aligned-images-discovery-and-transform-contract.md))

- The raster store is on by default because the focus image is JPEG2000-compressed and a
  zarr chunk reads several times faster than a TIFF tile. It is a caller-controlled
  performance choice.
- It holds rasters only, and every raster the caller turned on: the focus image, either
  label image, and aligned images. Tables, shapes, and points are never written to it.
- With the store on, the loader writes the requested rasters the store lacks, trusts those
  present by element label, and returns the store's rasters for only the elements this call
  asked for. A store holding label images from an earlier load does not return them when the
  label flags are off, and a store an older loader wrote under old element labels is simply
  extended.
- There is no staleness check. A change to how sidus builds a raster is a release note
  telling users to delete the store. The caller owns the store and sidus never evicts it.
- For an aligned image the store supplies pixels only. Its transforms are built from the
  files on every load and the store's copy is rewritten when it differs, so an image whose
  alignment file has changed or gone is never left with the old affine.
- For the duration of its read-back the loader raises the level of the ome-zarr reader's
  logger and restores it after, as the Visium loader does for spatialdata's logger around
  its upstream read. spatialdata's reader logs `no parent found for <Label ...>` on any
  store holding a label image; the line has no seam in sidus to be fixed at.
- On a read-only tree a default load surfaces the store writer's own error. No fallback.

### Transcripts ([ticket 04](issues/04-transcripts-at-scale.md), [ticket 09](issues/09-transcripts-points-contract.md))

- The element is the whole `transcripts.parquet`: all thirteen columns with the file's
  dtypes, no row filtering and no filter keyword. Column order is the coordinates, then
  `feature_name`, then `cell_id`, then the rest in file order.
- `z` is a coordinate axis, so the element is 3D under the loader's 2D x/y transform.
- `feature_name` is categorical with the file's own category set, obtained by one pyarrow
  pass over that column read row group at a time through dictionary decoding, and sorted
  lexicographically. Not the table's `var` and not the gene panel. There is no bytes-decode
  fallback.
- `cell_id` is a pandas string column and keeps the literal `UNASSIGNED` marker.
- Partitioning is dask's default, with no keyword and no index change.
- The points model parse is the sole writer of attrs and transform. It is called once on the
  dask frame after the categorical is applied, with the coordinate rename done by the
  parse, the feature key `feature_name`, the instance key `cell_id`, `sort=True` so nothing
  is read or shuffled, and the scale into `sampleid_<id>`. Nothing edits the frame after the
  parse.
- `cell_id` is the only link to the table. The loader guarantees the column and its dtype,
  nothing about a join.

### Aligned images ([ticket 15](issues/15-aligned-images-discovery-and-transform-contract.md))

- Discovery. `True` searches the root of the XOA output, not its subdirectories; a directory
  path searches that directory instead. A search recognises three kinds by file name,
  `*_he_image`, `*_if_image`, and `*_ihc_image`, each ending `.ome.tif` or `.ome.tiff`.
- `aligned_images_kwargs_io` is a mapping from kind to an `image` path and an optional
  `alignment` path. It applies only while the flag is on and replaces the search for that
  kind. Its key may be any lowercase token.
- Alignment file. For a searched image, or a pinned image with no `alignment` entry, it is
  the file beside the image whose name is the image's with the `.ome.tif` or `.ome.tiff`
  ending replaced by `alignment.csv`. With none, the image loads unregistered and with no
  message.
- Refusals at construction, both the existing `FileNotFoundError`: a named path that does
  not exist, and a flag that is on with no image found or pinned.
- The kind names the element (`sampleid_<id>_image_<kind>`) and the image's own coordinate
  system (`sampleid_<id>_<kind>`).
- Transform. The affine is the file's 3 × 3 matrix as written, on x and y. It maps
  aligned-image pixels to focus-image pixels. No inversion, unit conversion, decomposition,
  half-pixel correction, or resampling is applied, and the matrix may carry a reflection.
- Read route. The focus image's: the levels stored in the file, with axes and channel names
  read from it. Interleaved RGB gives channels `r`, `g`, `b`; a channel-first image takes
  its OME channel names. A single-level file loads with its one level. Aligned images take
  no parse kwargs.
- One aligned-image error class with three message constants: an alignment file that is not
  a 3 × 3 numeric matrix ending `[0, 0, 1]` with an invertible linear part; an image whose
  axes are neither interleaved RGB nor channel-first; two images of one kind found by a
  search, whose message tells the caller to pin. The third is raised when the search runs,
  the first two when the files are read.

### Project loading and `samples.csv` ([ticket 16](issues/16-project-level-loading-of-xenium-samples.md))

- The csv cell rules land where the base project class reads `samples.csv`, for every column
  and every modality:
  1. An empty cell drops that key for that sample, so the loader default applies.
  2. A column whose name ends in `_kwargs` or `_kwargs_io` holds a JSON object, parsed into
     a mapping.
  3. In any other column, a text cell equal to `true` or `false`, ignoring case and
     surrounding spaces, becomes a bool.
  4. Everything else passes as pandas read it. `0` and `1` stay integers, since the slide
     and batch id columns are integers and content cannot tell a flag from an id.
- A bool-or-path column may therefore mix paths, bools, and empty cells. Rule 2 gives
  Visium's mapping keyword the same JSON encoding.
- `SamplesCsvError`, a `SidusValueError` beside the other path exceptions, has one message
  naming the sample id and the column. It is raised when a rule-2 cell does not parse as a
  JSON object.
- A mapping passed as a `load_project` keyword still reaches every sample through the
  existing mechanism. It is not refused, documented, or tested.
- The raster store across a project is a csv column (one value per sample) or a
  `load_project` keyword (`False` for a read-only project). Nothing else is added.
- `merge_tables` follows what is there. The supported case is a project whose samples share
  their flags: the per-sample tables merge into the merged table beside themselves, its
  region listing each sample's annotation target. Without `merge_tables`, any mix of tables
  passes through under its own name.
- Before the cell rules land, check whether circuss or zenix subclass the base project class
  and would see rule 1. Neither repository was on the machine when this was decided or when
  this spec was written.

### Constants, exceptions, warnings, exports

- The xenium constants keep the XOA file names (the manifest, the three parquets,
  `cells.zarr.zip` under a neutral name since it backs the table too, `cells.parquet`, the
  feature matrix, the focus directory, the raster store's name) and the XOA keys read inside
  those files (the two mask keys, the polygon sets, the `cell_summary` column names, the
  pixel size, the `UNASSIGNED` marker). They drop the constant naming a nucleus zarr file
  that does not exist and the five element labels.
- The element labels move to the shared sidus constants beside the existing cells
  boundaries label: `cells_labels`, `nucleus_boundaries`, `nucleus_labels`, `transcripts`.
- Three new exception classes, each re-exported from the public exceptions package: the XOA
  output error (three messages), the aligned-image error (three messages), and
  `SamplesCsvError` (one message). Prior art: the OME-Zarr read error, one class holding a
  message constant per condition.
- One new warning text in the `WARN` constants: the above-ceiling notice.
- `XeniumConfig` and `create_xenium_sample` are exported from the on-disk test builders
  package beside the AstroPath and Visium builders; the static defaults sit in a
  `XeniumData` namespace beside `VisiumData`.

### Test builders ([ticket 10](issues/10-test-dataset-strategy.md), amended by tickets [11](issues/11-paths-class-and-public-kwargs-contract.md), [13](issues/13-test-seams-and-fixtures.md), and [15](issues/15-aligned-images-discovery-and-transform-contract.md))

- Shape. `XeniumConfig`, a dataclass after `AstroPathConfig`, and
  `create_xenium_sample(tmp_path, sampleid, config=None)`, which writes a sample tree
  holding the XOA output and returns the sample path. The module docstring names the XOA
  version whose layout the writer mirrors. No attribution file: nothing is derived from 10x
  data.
- Coherent by construction and deterministic. Cells are rectangles on a grid in pixel space,
  each with a smaller nucleus rectangle inside. Both masks are painted from those rectangles
  with value row + 1. Both boundary parquets, the polygon-set vertices, and the
  `cells.parquet` centroids and areas derive from the same rectangles, converted to microns
  by the stamped pixel size. Transcripts assigned to a cell lie inside its rectangle and
  unassigned transcripts lie outside every cell. The focus image derives from the masks
  (background low, cytoplasm mid, nucleus bright), so a crop has an independently derivable
  expected value.
- Default scale: 8 cells; a 512 × 768 px focus image with 256-px tiles and three stored
  levels; mask chunks of 200 × 300, which do not divide the shape evenly; 6 genes plus
  non-gene features across the real feature types (negative control codeword, negative
  control probe, unassigned codeword); about four transcripts per cell plus a handful
  unassigned.
- Files written, and only these: the manifest; the feature matrix with a feature type per
  feature; `cells.parquet` with the fourteen XOA 3.0.0 columns; `cells.zarr.zip` as a zarr
  v2 zip store with the cell-id pairs, the eight-column `cell_summary`, both polygon sets'
  `cell_index`, and both masks; both boundary parquets with `label_id`; `transcripts.parquet`
  with the thirteen columns in file dtypes, unassigned rows, control-codeword features,
  `feature_name` written out of sorted order, and one row group; the focus image as tiled,
  multi-level OME-TIFF.
- Cell ids are generated as `uint32` pairs and their strings derived through upstream's
  public encoder, so the three cells table files agree by construction.
- Each stored focus level is stamped with a value offset that no downsample of level 0
  produces, so a loader that recomputes the pyramid is detectable by value. Aligned images
  are stamped the same way.
- `XeniumConfig` fields:

  | Field | Default | Effect |
  |---|---|---|
  | `multinucleate` | off | One known cell gets two nuclei: a repeated `cell_index` row, two `label_id` values for one `cell_id`, two mask regions, `nucleus_count` 2 |
  | `nucleus_free` | off | One known cell gets no nucleus: the missing row, no mask region, `nucleus_count` 0 |
  | `protein` | off | Two protein features whose stored counts are multiplied by a scaling factor written on the h5 |
  | `analysis_sw_version` | a 3.0.0 string in 10x's form | Written raw into the manifest; `None` omits the key |
  | `xenium_ranger_version` | `None` | Written raw as the rerun entry; `None` omits it |
  | `focus_channels` | 1 | 1 or 4; four writes four single-channel files linked through the OME XML |
  | `cells_table`, `cells_summary`, `cells_segmentation` | on | Each off omits that cells table file; omitting the segmentation drops both masks |
  | `aligned_images` | empty | A tuple of kinds; `he` and `ihc` are interleaved RGB `uint8`, `if` is two-channel, channel-first `uint16` with channel names in its OME metadata |
  | `alignment_files` | on | Off writes no alignment file |
  | `aligned_levels` | 3 | 1 writes a single-level image |

- The focus file layout follows the stamped major: 4 and above writes the XOA 4 names; 2 and
  3, and any below-floor stamp, write the XOA 2 and 3 names. There is no separate layout
  switch.
- Aligned files go at the root of the XOA output under 10x's image and alignment names. The
  image is drawn from the grid rectangles on a grid of its own, related to the focus image
  by one fixed matrix that swaps the axes, scales by 2, and translates by whole pixels:
  off-diagonal terms, a negative determinant, and every expected coordinate an integer.
- The touch-only `create_xenium_tree` stub stays for the paths tests. It touches the
  manifest, the feature matrix, `cells.parquet`, `cells.zarr.zip`, a focus directory holding
  one file, and the three parquets, and gains an `omit` collection so a missing file is a
  parametrized value. It gains nothing for aligned images (decided at `to-spec`).

### Public documentation facts ([ticket 17](issues/17-example-notebook-content.md), [ticket 16](issues/16-project-level-loading-of-xenium-samples.md))

- `load_xenium` and the paths class document: the element table above; the cells table file
  rules and what each file contributes; the annotation-target order on `cells_table`;
  `gex_only`; `labels_models_kwargs` and its two defaults; `raster_store` in its three
  forms, that the store is trusted as found and deleted by hand when stale; the aligned
  image discovery, kinds, and unregistered case; the supported XOA range; that an alignment
  matrix is stored as written, with the possible pixel-origin error noted.
- The `samples.csv` page states the four cell rules with one example row showing a quoted
  JSON cell. The `load_project` docstring gains one sentence on them. The premise that every
  sample holds its own data goes in the description of the samples csv path argument, which
  `load_project` interpolates.
- The notebook. The xenium technology-focus notebook is rewritten as a loading notebook
  titled "Loading and Plotting Xenium Data", keeping its label, landing card, and toctree
  entry. The Sphinx build does not execute notebooks, so it is run once and committed with
  its outputs.
  - It loads the public 10x tiny Ileum output (XOA 3.0.0), unpacked by the reader into
    `~/data.dir/ileum/spatial_rna/` and loaded with the sample id `ileum` and the sample
    path `~/data.dir/ileum`. A markdown cell gives the download URL, names the dataset,
    credits 10x Genomics, links the dataset page, and states the licence. No cell downloads.
  - Sections, in order: title and intro with the tip list the loading tutorial uses; getting
    the data; the default load, printed, with prose on the three default elements, the
    element names, and `spatial_rna` for an output kept elsewhere; a second load turning on
    nucleus boundaries, transcripts, and both label images, printed; the raster store (what
    the first load wrote and where, the read-back, a `raster_store=False` cell, the path
    form in prose, a stale store deleted by hand, no timings); plots on the second load's
    object; aligned images in one prose paragraph; one closing sentence on `load_project`.
  - Plots use sidus static plotting only: the focus image; cell boundaries coloured by a
    gene and by an obs column; nucleus boundaries coloured by the same table column;
    transcripts plain and by `feature_name`; one bbox crop with a sentence that a bbox is in
    the sample's pixel units. Label images are loaded and printed, not drawn.
  - Stays out: circles, the z-stack, Explorer imports, `h5ad_file`, `merge_tables`, any plot
    on a non-default table form, autoreload magics, private paths or gene names, the old
    backing-store wording, and any mention of or comparison with upstream's reader.
  - The committed outputs carry no warning or stderr text. A cell that warns is changed, not
    filtered: the bbox avoids the focus image's all-zero corner.
  - Prose says "Xenium Onboard Analysis (XOA) output" once and "XOA output" after, and
    "raster store" for the zarr. Keywords appear in single backticks linking `load_xenium`.
- Three edits outside the notebook, and no others: one markdown sentence in the core loading
  tutorial pointing to the xenium notebook; the public `spatial_rna` glossary entry widened
  to name the XOA output beside Space Ranger; the new URLs in the external references
  definitions.
- Release notes: the removed keywords, and that a store written by an earlier sidus is
  deleted by hand when sidus changes how it builds a raster.

### Vocabulary

Fixed in the glossary under *Loading* and used throughout: *XOA output*, *XOA version*,
*element label*, *default label*, *annotation target* and *unannotated*, *raster store*,
*unassigned transcript*, *sample tree*, *cells table files*; under *Rasters*, *label image*.
Avoided: bundle, cache, backing, companion, sidecar, sample folder, orphan transcript. No
term and no ADR is added by this spec.

## Testing Decisions

A good test here asserts what a caller can observe at the seam that owns it: which elements
a load returns, their names, datatypes, shapes, attrs, coordinate systems, and values, and
the errors raised. Never a private method, an internal call sequence, or a third-party
logger. Exhaustive matrices sit at the owning seam and every higher entry point pins only
its delta. A test case is a `XeniumConfig` value passed through the fixture, never a written
tree edited by hand, with three exceptions made by the test after the writer runs: one file
edited for the identity mismatch, an alignment file overwritten with a malformed matrix, and
one image added with unsupported axes. Expected values are literals at the assertion.
Warnings are errors.

Seams, confirmed with Ben 2026-11-19:

1. **Paths class**, the existing xenium paths test module, rewritten because every test in
   it pins removed surface. Through the paths class on the touch-only stub:
   - the defaults, every resolved attribute a path or `None`;
   - the bool and path forms of the three parquet flags;
   - the four `cells_table` forms and `cells_table_kwargs_io`, an absent cells table file
     resolving to `None`, and a relative path inside a mapping resolving against the sample
     path;
   - `raster_store` in its three forms;
   - an explicit missing path, an empty search, and a missing manifest each raising
     `FileNotFoundError`;
   - aligned images: `True` at the root, a directory, a pin under other names, a named
     missing path, an empty search, and two images of one kind raising the aligned-image
     error. Each test touches the image and alignment files it needs inline, as the module
     already does for explicit parquet paths (decided at `to-spec`).
2. **Loader**, a new loader test module beside the Visium and AstroPath ones. Every test
   goes through the public `io.load_xenium`, refusals included, since it constructs the
   sample. Classes split by element:
   - *Table.* The default load's name, sidus attrs, spatialdata attrs, and shape; the table
     built from each of the seven subsets of the cells table files; the annotation-target
     fall-through (boundaries, label image, unannotated) by attrs and instance-key dtype;
     `gex_only` both ways; the protein scaling undone; the identity-mismatch refusal.
   - *Shapes.* Each boundary flag on and off; the index name and dtype of each; the
     multinucleate and nucleus-free cells.
   - *Rasters and raster store.* The focus image on one and four channels and on the XOA 2/3
     and XOA 4 layouts, with its structure (level names, the `image` variable, the `y` and
     `x` coordinates, channel names); a crop of `scale1` equal to the writer's stamped
     value, unstored and after the store round trip; both label images, their `scale0`
     chunks equal to the writer's native chunks; `labels_models_kwargs` overriding chunks
     and scale factors on the written store; the store's three behaviours (the first load
     writes the requested rasters, the second reads them back and returns only what that
     call asked for, `raster_store=False` writes nothing). Aligned images: a registered
     image (label, both coordinate systems in order, the affine equal to the config's
     matrix, channel names, stored levels by value); the unregistered image with its own
     coordinate system only; the single-level file; the store round trip, and a changed
     alignment file rewriting the store's transform; the two refusals raised at read.
   - *Transcripts.* The spatialdata attrs and the scale into `sampleid_<id>`; `feature_name`
     categorical with known, sorted categories equal to the file's set; `cell_id` a string
     column still holding `UNASSIGNED`; axes x, y, z; the thirteen columns in the decided
     order; one partition.
   - *Version gate and refusals.* The two version errors; the above-ceiling notice by
     `caplog` on the sidus logger, on a load that still succeeds; a rerun version taking
     precedence.

   Two laziness claims sit in those classes, not in one of their own: a load with the focus
   image, both label images, and transcripts on and the raster store off runs under a
   scheduler that refuses to compute, with the table and boundaries off so the pin does not
   dictate how small arrays are read; and a second load from an existing store runs under
   the same scheduler.
3. **Project**, a new xenium class in the existing project loading test module, through
   `io.load_project` reading a `samples.csv`. A class fixture builds two samples from
   `create_xenium_sample` and each test writes its csv inline; there is no project builder.
   Three tests: a csv row becomes loader keywords (a column mixing a path and `False`, an
   empty cell, and a JSON `labels_models_kwargs` cell, asserted by which elements each
   sample holds and by the label image's level count); a JSON cell that does not parse
   raises `SamplesCsvError`; `merge_tables=True` on two default samples gives a merged table
   whose region lists both samples' cell boundaries. The cell rules are tested once, through
   xenium rows.
4. **Table rename utility**, the existing tests of the shared table-rename utility: one
   added case for the `sample_label` keyword. The loader's table test then asserts only the
   resulting name (decided at `to-spec`).

Fixture. One per-test `xenium_sample` fixture on `tmp_path`, in a new conftest for the io
tests, with optional indirection: its parameter is a mapping of `XeniumConfig` overrides,
empty by default. It returns the sample path and the test calls `io.load_xenium` itself.
There is no session-scoped tree, because the default raster store writes into the XOA output
and a shared tree would carry one test's store into the next. The fixture moves to the root
conftest when a second subpackage needs it.

Silence. No test asserts an empty log. Warnings are already errors in the suite and that
filter is the proof, so each test that reads a lazy element computes a small read from it (a
coarse image crop, a label crop, the transcripts values) and a warning raised at compute is
seen. The one logger assertion is the above-ceiling notice. Errors are asserted with
`pytest.raises(<Error>, match=<fragment>)`, the fragment being the few words that
distinguish the message.

Not tested: the writer and the stub, which the loader and paths tests pin and nothing else
does ("Tests and test data do not need to be tested"); anything downstream of the loader
(the resolver, the handlers, the query engines, the plotters); any third-party logger,
including the loader's quieting of the ome-zarr line; the unstored image's handle and
pickling behaviour; the order in which elements are inserted; docstring wording; the
notebook, which is run by hand. Documented only, never asserted: task counts, wall-clock
ratios, dask's row-group threshold, and the single pyarrow pass over `feature_name`, whose
pin would name a pyarrow call.

Prior art: the Visium and AstroPath loader tests, which build a sample tree on `tmp_path`
and load it through the public `io` function; their paths tests on touch-only tree stubs;
the Visium project loading class with its inline csv; the existing table-rename tests; the
compute-refusing scheduler and the computed-values helper already exported from the testing
package.

## Out of Scope

- Rendering label images or transcripts in the static or interactive plots. The
  labels-rendering spec owns label images; points plotting is its own effort.
- Xenium Explorer selection import, and xeniumranger resegmentation outputs beyond the
  version they record in the manifest.
- Changes to the Visium or AstroPath loaders, except the shared table-rename utility. The
  Visium loader's unprefixed element and table names are drift from the convention and are
  left in place.
- A project-wide cache of loaded `SpatialData` objects, a project-level raster store, and a
  `<sampleid>` placeholder for the store.
- Committed or stored test data, a derived tree under the test data directory, and an
  attribution file.
- XOA outputs below 2.0.0 and csv-only outputs: the first is refused by version, the second
  fails on its missing files.
- Cells-as-circles and the z-stack.
- The `h5ad_file` route for a re-saved AnnData on a xenium sample, ruled out for now.
- Dependency floors for the packages the loader imports directly, and the lowest-direct CI
  pass.
- The base paths class swallowing unknown keywords.
- Downstream behaviour on a loaded xenium object. Found by probe and left unfixed: the
  resolver raises spatialdata's `ValueError` when an unannotated table is asked for a
  column, even through an explicit binding; a table read with no column raises `TypeError`
  on an obs-only table, and the interactive scatter plot raises `IndexError` on one; a z
  range in a bbox is ignored under a scale transform; the image colour transform warns on an
  all-zero crop. Not probed: the first-listed coordinate-system fallback for a lone aligned
  image, an unregistered image requested with the cells, rendering under a mirroring affine,
  and two samples sharing no coordinate system.
- The table concatenation behind `merge_tables=True`. Found by probe and left unfixed: mixed
  annotation targets raise `KeyError: 'instance_key'`; unannotated tables raise `KeyError:
  'spatialdata_attrs'`; two merged-key values raise `KeyError: 'merged_key'` for every
  modality; an obs-only table merged with a full one takes zeros for its counts, which
  cannot be told from zero counts.
- A `0` or `1` cell in a flag column of `samples.csv`, which keeps raising the invalid input
  path error.
- A docs build, and any CI step that executes the notebook.

## Further Notes

- Provenance: the wayfinder map [map.md](map.md), charted 2026-11-04 from Ben's brief and a
  probe of the loader against the 10x tiny Ileum output, resolved 2026-11-19. Four research
  tickets (02 to 05) and twelve grilling tickets (01, 06 to 11, 13 to 17) carry the
  evidence; ticket 12 was closed as out of scope.
- Order of work: `to-tickets` is next. The notebook is one build ticket, last in line and
  blocked by every loader ticket.
- Two manual steps for Ben on the notebook ticket: placing a copy of the Ileum output at
  `~/data.dir/ileum/spatial_rna/` beforehand, and checking the attribution wording against
  10x's page and the plots before it closes. Done means the notebook runs top to bottom from
  a fresh kernel on a copy with no raster store yet, its outputs carry no warning or stderr
  text, and it passes the `create-example-notebook` checklist.
- Left to the build: the gene, the obs column, and the bbox the notebook plots, picked from
  what shows well on 23 cells; the names of the XOA output and aligned-image exception
  classes, under the `<Domain><Condition>Error` rule; the shape of the paths attribute that
  holds the resolved aligned images per kind.
- Deliberate asymmetries, not to be tidied: a relative `raster_store` resolves against
  `spatial_rna` while every other relative path resolves against the sample path; the
  Visium names stay unprefixed; removed keywords are swallowed, not rejected.
- Measured figures, for documentation and never for assertion (probed on spatialdata-io
  0.7.1, spatialdata 0.8.0, zarr 3.3.0, tifffile 2026.8.16, pyarrow 25, pandas 3): the
  stored-level focus image builds in 73 tasks against upstream's 418 and reads its coarsest
  level about ten times faster; a full slide's coarse read is about 0.2 s against about
  39 s; a zarr chunk reads in 1.2 ms against 4.5 ms for a JPEG2000 tile, 2× to 11× per
  level; an aligned image's coarsest level reads through 3 tasks against 79.
- Unverified, carried forward:
  - 10x's own attribution wording. Its pages returned HTTP 429 to every agent, so CC BY 4.0
    stands on secondary evidence; Ben reads the page once on the notebook ticket.
  - Xenium Explorer's pixel-origin convention. Storing the matrix as written may be off by
    at most 1.35 focus-image pixels on 10x's public breast cancer H&E; documented, not
    corrected.
  - The row-group layout of a full-run `transcripts.parquet`, so no per-row-group
    partitioning rule is made.
  - Whether an early 2.0.0 build lacks `label_id` in its boundary files. The loader assumes
    the column.
  - Whether circuss or zenix subclass the base project class (see the project group).
- Glossary gap for `domain-modeling`, not changed here: the *raster store* entry names the
  focus image and label images, and aligned images now join them.
- Known naming drift, Ben's to fix: the agent docs and the testing package docstring still
  give the on-disk builders' old import name.
- No ADR touches the loading area, and none of the thirteen on file is contradicted.

## Comments

- 2026-11-19: synthesized by `to-spec` from the resolved map. Seams confirmed with Ben. Two
  decisions made at this step, neither settled by a ticket: the `sample_label` keyword is
  pinned by one case at the table-rename utility's existing tests, and the aligned-image
  paths tests touch their files inline, so the touch-only stub gains nothing for them
  (ticket 15 had left the second to the spec). Status `ready-for-agent`; `to-tickets` is
  next.
