# 28: The cells table from any subset of its files, and non-gene features

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Cells table" holds
the decisions this ticket implements (the per-file table, the obs-only table, `gex_only`,
and the protein correction), with the writer's part under "Test builders" and the tests
under "Testing Decisions" (the *Table* class). Ticket numbers below 18 that the spec cites
are the map's decision tickets.

## What to build

`io.load_xenium` loads what is there: any subset of the cells table files builds a table, so
an XOA output shipped without its masks, its matrix, or its cell summary still gives the
rest. Separately, the features a table keeps follow `gex_only`, and protein counts come back
in real units.

**Any subset.** Each column has one source file, so the files present predict the table:

- The feature matrix gives `X`, `var`, and `cell_id`.
- The cell summary gives the seven count columns, `segmentation_method`, the two areas,
  `nucleus_count`, and the centroids.
- The cell segmentation zarr gives `z_level` and the `cells_labels` column, and supplies the
  areas, `nucleus_count`, and the centroids when the cell summary is absent.
- Without the feature matrix the table is obs-only: `X` is `None`, `var` is empty, and
  `obs_names` come from the cell summary's `cell_id`, else the zarr's. `gex_only` and the
  protein correction do not apply.
- The identity check runs pairwise across the files present.
- The cells label image is an annotation target only when the table carries the
  `cells_labels` column, which needs the zarr.

**Non-gene features.** `gex_only=False` keeps every feature. Under it, the fixed-point
protein scaling factor stored on the feature matrix is undone on the protein features'
counts inside the table build.

The writer gains three `XeniumConfig` booleans, on by default, named after the paths class
attributes: `cells_table`, `cells_summary`, and `cells_segmentation`. Each one off omits
that file, and omitting the segmentation drops both masks with it. It also gains `protein`,
off by default, which adds two protein features whose stored counts are multiplied by a
scaling factor written on the feature matrix.

## Blocked by

- 27: The cells table from its three files. This ticket relaxes its build and extends its
  writer output.

## Prior art

Ticket 27's per-file build. The paths class already resolves a cells table file absent by
default search to `None` and refuses a search that finds none of the three (ticket 19).

## Acceptance criteria

- [ ] Each of the seven non-empty subsets of the cells table files builds a table, with the
      columns its files contribute and no others
- [ ] Without the feature matrix the table is obs-only, with `obs_names` from the cell
      summary, else from the zarr
- [ ] Without the cell summary, the areas, `nucleus_count`, and the centroids come from the
      zarr
- [ ] Without the zarr the table has no `z_level` and no `cells_labels` column, and the
      cells label image is not an annotation target
- [ ] `gex_only=True` keeps the gene-expression features only and `gex_only=False` keeps
      every feature
- [ ] Under `protein` with `gex_only=False`, the protein features' counts equal the unscaled
      values the writer started from
- [ ] The subsets are `XeniumConfig` values passed through the `xenium_sample` fixture,
      parametrized, never a written tree edited by hand
- [ ] The `load_xenium` docstring states what each cells table file contributes, the
      obs-only table, and that protein counts are unscaled

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd
