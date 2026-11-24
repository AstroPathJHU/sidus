# 27: The cells table from its three files

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Cells table" holds
the decisions this ticket implements, with the table name under "Elements, defaults, and
element labels", the writer's part under "Test builders", and the tests under "Testing
Decisions" (the *Table* class). Ticket numbers below 18 that the spec cites are the map's
decision tickets.

## What to build

A default `io.load_xenium` returns the cells table as `sampleid_<id>_rna`, annotating the
cell boundaries, so cells colour by a gene or an obs column with no further wiring. This
ticket covers the table built from all three cells table files; ticket 28 makes any subset
of them enough.

- **Build.** Sidus-owned: scanpy's 10x h5 reader for the feature matrix, one pyarrow read of
  the cell summary, and one zarr read of the cell ids, the cell summary array, and the cells
  polygon set's index from the cell segmentation zarr. Build the table as per-file
  contributions, each column from one file, so ticket 28 can drop any of them.
- **obs.** Every cell summary column except the two centroids; `z_level`; `cells_labels` as
  int64, the cells label image's value for that row; `segmentation_method` categorical;
  `cell_id` as a string column and also the `obs_names`; `region`, categorical, only when
  the table is annotated. No nucleus column.
- **Elsewhere.** The centroids sit in `obsm["spatial"]`. `var` keeps scanpy's feature
  columns. `uns` carries the sidus attrs and the spatialdata attrs only.
- **`gex_only`.** A keyword of the sample class and `load_xenium`, `True` by default, which
  keeps gene-expression features only. Ticket 28 pins both settings.
- **Annotation target.** A fixed fall-through among the loaded elements: the cell
  boundaries, then the cells label image, else the table is unannotated. The instance key
  follows the target: `cell_id` (string) for the boundaries, `cells_labels` (int64) for the
  label image. An unannotated table has no `region` column and no spatialdata region or
  instance-key attrs. Nucleus elements are never a target and no keyword selects one.
- **Name and attrs.** The table is renamed through the table-rename utility's
  `sample_label` keyword and carries datatype `rna`, the xenium modality, the merged key,
  and the sample id.
- **Identity check.** The cell ids of the three files are compared pairwise and in full by
  vectorised comparison. A mismatch raises the XOA output error, which gains its third
  message here.

The writer gains the feature matrix (the cell-id strings as barcodes, six genes plus
non-gene features across the real feature types, a feature type per feature), the cell
summary with its fourteen XOA 3.0.0 columns, and the table's arrays in the cell segmentation
zarr: the cell-id pairs, the eight-column cell summary array, and both polygon sets'
indices. Under `multinucleate` the nucleus polygon set repeats the known cell's row and its
`nucleus_count` is 2; under `nucleus_free` the row is missing and the count is 0. The three
files agree by construction. Column names and dtypes follow the XOA 3.0.0 Ileum output kept
locally as the probes' reference; read its schema and commit nothing from it.

## Blocked by

- 18: Shared element labels and the sample-prefixed table name. The table's name comes from
  the `sample_label` keyword.
- 21: Cell and nucleus boundaries. The default annotation target is the cell boundaries
  element.
- 22: The focus image from its stored pyramid levels. A true default load needs the writer
  to produce the default-on focus image.
- 24: Cells and nucleus label images. The second annotation target is the cells label image,
  and the writer adds the table's arrays to the zarr that ticket creates.

## Prior art

The AstroPath loader's table build, its sidus attrs, and its `sampleid_<id>_mIF` name. The
Visium loader's call to the table-rename utility after it parses its table.

## Acceptance criteria

- [ ] A default load holds `sampleid_<id>_rna` with the sidus attrs, a region naming the cell
      boundaries element, the instance key `cell_id`, and the shape the writer's defaults
      give under `gex_only=True`
- [ ] obs holds the columns listed above with the stated dtypes, the centroids are in
      `obsm["spatial"]` and not in obs, and `uns` holds nothing from the manifest
- [ ] With the cell boundaries off and the cells label image on, the table annotates the
      label image and its instance key is the int64 `cells_labels`
- [ ] With both cell elements off the table is unannotated: no `region` column and no
      spatialdata region or instance-key attrs, with `cell_id` and `cells_labels` still
      present as columns
- [ ] After a test edits one file so the cell ids disagree, the load raises the XOA output
      error, matched on a short message fragment
- [ ] With `cells_table` off the table is absent
- [ ] The tests sit in a table class of the loader test module and go through
      `io.load_xenium` on the `xenium_sample` fixture
- [ ] The `load_xenium` docstring states `cells_table` with the annotation-target order, and
      `gex_only`

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-exceptions
