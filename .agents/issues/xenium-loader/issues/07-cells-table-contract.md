# Cells table contract

Type: grilling
Status: resolved
Blocked by: 06

## Question

What does the `<sampleid>_rna` table carry, which element does it annotate, and how
are nuclei related to cells?

Upstream builds obs from `cells.parquet` plus `z_level` and `nucleus_count` from the
zarr `cell_summary`, adds an integer `cell_labels` column, keeps `cell_id` as the
instance key when the region is `cell_circles` and switches to `cell_labels` otherwise.
The old sidus loader picked the region by which elements were requested (boundaries
first, then labels) and wrote a list-valued `nucleus_labels` column that no sidus
handler or zarr writer can consume. Decide:

- **Annotation target.** One fixed region (cell boundaries, so `ShowShapes` colours by
  a table column with no further wiring), or the first requested element in a stated
  order, or several tables; and what the table annotates when no spatial element is
  requested.
- **Instance key.** `cell_id` string throughout (matching the boundaries index and the
  transcripts `cell_id`), or `cell_labels` int when the target is a raster; and how
  `TablesHandler` and the query engines read either.
- **obs columns.** Which of the fifteen upstream columns stay, the `region` value,
  and the sidus attrs (`datatype`, `modality`, `merged_key`, `sampleid_key`) exactly as
  `rename_table_with_sampleid` writes them.
- **Nuclei.** Nucleus boundaries and labels indexed by `label_index` with `cell_id` as
  a column, as upstream does for multinucleate cells, or by `cell_id`; and whether a
  nucleus element can be an annotation target at all.
- **Protein features.** If ticket 01 keeps `gex_only=False` reachable, where the
  scaling-factor correction lives and whether feature types are kept in `var`.

The recommendation in play is cell boundaries as the one target, `cell_id` as the
instance key everywhere, `cell_labels` kept as an obs column for the raster, nuclei
indexed by `label_index` with `cell_id` beside them, and all upstream obs columns
retained.

## Answer

Resolved 2026-11-08 with Ben, two grilling rounds; every recommendation accepted.

- **Annotation target.** A fixed fall-through order among the loaded elements:
  `cells_boundaries`, then `cells_labels`, else the table is *unannotated* (no `region`
  column, no spatialdata region or instance-key attrs; parsed by the table model
  alone, with `cell_id` and `cells_labels` present as plain columns). No refusal and no
  hidden element: spatialdata warns when a table names an element the `SpatialData`
  lacks, so the target is always one the caller asked for. Nucleus elements are never
  a target of the rna table; their grain is one nucleus, not one cell. The order is
  documented on the `cells_table` kwarg; no kwarg selects the target.
- **Instance key follows the target.** `cell_id` (string) when the target is
  `cells_boundaries`, `cells_labels` (int64, the raster value, row + 1 under the cells
  bijection) when it is the raster. Sidus matches table rows to element instances by
  value, so the key's dtype must equal the target's identity dtype. The `cells_labels`
  column is present whatever the target, so a user can retarget later with
  spatialdata's own setter.
- **obs and var.** Every `cells.parquet` column except the two centroids, which live in
  `obsm["spatial"]` only; `z_level` from the zarr `cell_summary`; `cells_labels` int64;
  `region` (when annotated) and `segmentation_method` categorical; `cell_id` string and
  also the `obs_names`; `sampleid` written by `update_sidus_attrs`; no nucleus column.
  `var` keeps scanpy's `gene_ids`, `feature_types`, and `genome`, so protein and gene
  features can be split later. The table carries no payload from `experiment.xenium`
  in `uns` beyond the sidus and spatialdata attrs.
- **Nuclei.** `nucleus_boundaries` is indexed by integer `label_index` (the
  `nucleus_labels` raster value) with `cell_id` as a column, so each nucleus of a
  multinucleate cell has its own row and a nucleus-free cell has none; the index is
  named `label_index`, and the `cells_boundaries` index is named `cell_id`.
  `nucleus_labels` carries no mapping of its own. No second table: the one fact it
  would hold already lives on `nucleus_boundaries`.
- **Protein.** Under `gex_only=False` the fixed-point `protein_scaling_factor` from the
  h5 attrs is undone on the protein rows of `X` inside sidus's own table build.
- **Build route: sidus-owned.** scanpy `read_10x_h5`, one pyarrow read of
  `cells.parquet`, one zarr read of `cell_summary` and `polygon_sets/1/cell_index`.
  Upstream's table helper is private and needs its private context; the public
  `xenium()` route rewrites the region to `cell_labels` or `cell_circles` and runs
  sampled identity checks that surface as `UserWarning`. Sidus checks the h5 barcodes
  against `cells.parquet` and the zarr cell ids in full (one vectorised comparison),
  and a mismatch raises the XOA output error: ticket 01's version class widened to the
  whole output domain, with a third message constant (amendment recorded on ticket
  01), since no caller catches a broken output differently from an unreadable version.
- **Vocabulary.** *Annotation target* and *unannotated table* fixed in `CONTEXT.md`
  under *Loading*.

## Comments

**2026-11-08, round 1 settled (Ben agreed to every recommendation).**

- Annotation target: a fixed fall-through order, `cells_boundaries`, then
  `cells_labels`, else an unannotated table (no region, no instance key). Nucleus
  elements are never in the order; their grain is one nucleus, not one cell. No
  refusal and no hidden element: spatialdata warns when a table names an element the
  `SpatialData` lacks, so the target is always a loaded element.
- Instance key follows the target: `cell_id` (string) for `cells_boundaries`,
  `cells_labels` (int64) for the raster. The `cells_labels` column is present whatever
  the target, so a user can retarget later.
- obs: every `cells.parquet` column except the two centroids, which live in
  `obsm["spatial"]` only; `z_level` from the zarr `cell_summary`; `cells_labels`
  int64; `region` and `segmentation_method` categorical; `cell_id` string, also the
  `obs_names`; `sampleid` written by `update_sidus_attrs`. No nucleus column.
- Nuclei: `nucleus_boundaries` indexed by integer `label_index` with `cell_id` as a
  column; `nucleus_labels` carries no mapping; the rna table has no nucleus column;
  a nucleus element is never an annotation target of the rna table; no second table.
- Protein: the `protein_scaling_factor` correction lives in sidus's table build;
  `var` keeps scanpy's `gene_ids`, `feature_types`, `genome`.
- Build route: sidus-owned (scanpy `read_10x_h5`, pyarrow `cells.parquet`, one zarr
  read of `cell_summary` and `polygon_sets/1/cell_index`), because the upstream helper
  is private, the public route rewrites the region, and its sampled identity checks
  surface as `UserWarning`. The identity check is full, not sampled, and an
  inconsistency raises one `SidusValueError`.

**2026-11-08, round 2 settled (Ben agreed to every recommendation).**

- Unannotated table: no `region` column and no spatialdata region or instance-key
  attrs; `cell_id` and `cells_labels` stay as plain columns.
- Index names: `cell_id` on `cells_boundaries`, `label_index` on `nucleus_boundaries`.
- Exception: one class for the XOA output domain, holding ticket 01's two version
  messages and the identity-mismatch message; ticket 01 amended by comment.
- Vocabulary: *annotation target* and *unannotated table* fixed in `CONTEXT.md`.
- `uns`: nothing from `experiment.xenium`; sidus and spatialdata attrs only.

**2026-11-09, amended by [Test dataset strategy](10-test-dataset-strategy.md).** The
real `cells.parquet` carries fourteen columns, not thirteen: `cell_id`, the two
centroids, seven count columns (`transcript_counts`, `control_probe_counts`,
`genomic_control_counts`, `control_codeword_counts`, `unassigned_codeword_counts`,
`deprecated_codeword_counts`, `total_counts`), `cell_area`, `nucleus_area`,
`nucleus_count`, `segmentation_method`. The obs contract above is unchanged (every
column but the centroids); only the count was off.

**2026-11-10, amended by [Paths class and public kwargs contract](11-paths-class-and-public-kwargs-contract.md).**
Ben was not aware the table's information was split across three files when this
contract was fixed, and chose "load what is there": any subset of the h5,
`cells.parquet`, and `cells.zarr.zip` builds the table, and each column keeps one
source. The h5 gives `X`, `var`, `cell_id`; the parquet gives the seven QC counts,
`segmentation_method`, the areas, `nucleus_count`, and the centroids into
`obsm["spatial"]`; the zarr gives `z_level` and the `cells_labels` column, and
supplies areas, `nucleus_count`, and centroids when the parquet is absent. Without
the h5 the table is obs-only (`X` `None`, empty `var`, `obs_names` from the parquet's
`cell_id`, else the zarr's), and `gex_only` and the protein-scaling correction do not
apply. The identity check runs pairwise across the files present. `cells_labels` is
an annotation target only when the table carries the `cells_labels` column. The
build route, nucleus contract, and `uns` rule above are unchanged.
