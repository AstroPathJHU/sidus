# Downstream readiness of loaded elements

Type: grilling
Status: resolved
Blocked by: 08, 09

## Question

Which sidus contracts beyond the SpatialData models does each loaded xenium element
satisfy at load time, so the handlers, the query engines, and the plotters work on a
fresh `load_xenium` result with no further wiring?

Ticket 07 fixed the table joins: `cells_boundaries` by its `cell_id` index when it is
the annotation target, `cells_labels` by its integer raster value otherwise, and
`nucleus_boundaries` reachable from a cell only through its `cell_id` column. Tickets
08 and 09 fix the raster backing and the transcripts columns. Decide:

- **Shapes.** Whether `ShowShapes` / `SpatialPlot` colour `cells_boundaries` by a table
  column with no extra arguments, and what a nucleus element needs to be coloured by a
  cell-level column: a join through its `cell_id` column in the shapes handler, or no
  support at load time.
- **Labels.** What the labels-rendering spec expects of `cells_labels` and
  `nucleus_labels` beyond `Labels2DModel` (dtype, pyramid, transform), and how the
  default `labels` suffix is resolved when both load and an element-id-free request
  matches both (ticket 06): an element id is required, `cells_labels` wins, or the
  labels-rendering spec owns the rule.
- **Points.** What the points handler expects of `transcripts` for the `cell_id` join to
  the table, given ticket 09's columns, and whether the loader guarantees it.
- **Boundary.** Which of these the loader guarantees and tests, versus which belong to
  the handlers and the labels-rendering spec.

The recommendation in play is that the loader guarantees the models plus the joins
decided in tickets 07 and 09, and the two-labels ambiguity is resolved by requiring an
element id, documented on the loader, not by a loader-side rename.

## Comments

**2026-11-11, round 1 asked (Fable), nothing settled yet.** Facts gathered for the
round, so a resumed session need not re-read them. Sources: two code readings and a
probe that reshaped upstream's `spatialdata_io.xenium` read of the local Ileum output
into the contract of tickets 06, 07, and 09 (sample `ileum`, 23 cells, 1985
transcripts) and ran it through the real resolver, coordinator, and plotters on
spatialdata 0.8.0 and ome-zarr 0.18.0. The loader's own builds (table, points,
hand-built image) were not exercised, since the loader does not run.

- **Decided elsewhere, not re-asked.** The two-label-images rule belongs to the
  labels-rendering map:
  [Resolver default for Xenium labels](../../labels-rendering/issues/07-resolver-default-for-xenium-labels.md)
  resolved 2026-11-09 that the default label is a suffix, a sample-only selection
  yields every label image, and each draws in resolution order (insertion order in
  memory, alphabetical after a zarr round trip). The "require an element id"
  recommendation above predates it. The probe confirms both label images resolve from
  an id-free request. Label images drawing through the image layer and
  `SpatialPlot(elements_to_plot="labels")` raising "No 'images' found" are that map's
  known defects.
- **The default contract works.** With the table annotating `cells_boundaries` on a
  string `cell_id`: `cells_boundaries` colours by an obs column or a gene with no
  extra argument (match class `REGION`, binding `cell_id` to `cell_id`);
  `nucleus_boundaries` colours by a cells-table column through its `cell_id` column
  (`INSTANCE_DATA_INDEX`, many nuclei to one cell, index stays `label_index`);
  `transcripts` reach a table column the same way; the image, both label images, and
  transcripts (plain and by `feature_name`) draw; a bbox crops transcripts. The
  resolver reads the table's instance key; nothing in sidus reads the points
  element's own `feature_key` or `instance_key`.
- **Join key dtype.** The frame merge needs both keys of one kind (string with
  string, integer with integer) and raises `MergeKeyTypeError` otherwise.
- **Join policy.** The default is inner. Of 1985 transcripts 1181 are unassigned, so
  a table-column request returns 804 rows; `how="left"` returns 1985 with 804
  labelled. Nothing special-cases `UNASSIGNED`.
- **Raster-targeted table** (instance key `cells_labels`). `cells_boundaries` still
  joins through the shared `cell_id` name. `nucleus_boundaries` and `transcripts` find
  no match: alone, the request raises the standard unresolved-queries
  `SidusValueError`; with an explicit binding
  (`join(left_on="cell_id", right_on="cell_id")`) both join.
- **Unannotated table.** Any shapes or points request for a column the table holds
  raises spatialdata's own `ValueError` ("No spatialdata_attrs key found in
  table.uns ... Please parse the table") from `_check_region_table_keys`
  (`tools/elements/_request_parsers.py:355`). That line calls the raising
  `get_table_keys` before any match class, the explicit one included, and for every
  candidate table, so an explicit binding raises too and a second, annotated table in
  the sample cannot win. A non-raising `_get_table_keys` already exists in
  `utils/_tables.py`. Table-only queries, `TablesHandler`, and every plot that asks
  for no table column work.
- **Obs-only table.** obs-column reads and shapes colouring by an obs column work; a
  gene request is refused with the standard `SidusValueError`. A table read with no
  column raises `TypeError: 'NoneType' object is not subscriptable`
  (`tools/_query/backends/_anndata_store.py:431`) whenever a filter applies, and the
  automatic sample filter always does, so `query(sdata, id, tables="rna")` fails; the
  unfiltered read returns `None`. `hv_plot.scatter_plot` raises `IndexError`
  (`plotting/_hvplots/hv_base.py:231`) on an empty `var`.
- **Missing obs columns.** A request for a column the table lacks is refused with the
  standard `SidusValueError`; nothing assumes `z_level`, `cells_labels`, or the QC
  columns exist.
- **Third axis.** Nothing raises on x, y, z. Bounds, the transform, the crop, and the
  datashader canvas name x and y; z rides along untransformed (microns beside pixel
  x and y in `global`). A z range in a bbox is silently ignored under the `Scale`,
  because `transform_bbox` returns a y/x box: 1985 rows came back with and without a
  z range that should keep 1081. Filtering on z as a column works.
- **Points cost at plot time.** No dependence on the index, divisions, or partition
  count. Three full passes precede a draw: a `len` per points element, a min/max for
  the extent, and a min/max plus count at render.
- **Image requirements beyond the model.** The image handler and layer need levels
  named `scale0` onward in fine-to-coarse order, a variable named `image` on each
  level, `y` and `x` coordinate arrays (extent, crop, and spacing read them), and
  channel names in `c`; a channel whose name contains `AF` is hidden by default. No
  sidus path deep-copies or pickles an element, and `load_project` concatenates
  rasters by reference.
- **All-zero image crop.** The image colour transform emits `RuntimeWarning: invalid
  value encountered in divide` when a crop holds only zeros, which pytest turns into
  a failure. The Ileum focus image has an all-zero corner, and
  `SpatialPlot(points=...)` draws the image underneath, so a transcripts plot cropped
  there warns too. A bbox is in `global` pixel units, not the boundaries' microns.
- **ome-zarr line.** `ome_zarr.reader` logs `no parent found for <Label ...>` at
  WARNING when a label group names no source image (`reader.py:225`). Sidus
  configures only the `sidus` logger, so the line reaches stderr through Python's
  last-resort handler. The Visium loader already raises spatialdata's logger level
  around its upstream read (`io/loaders/visium.py:230-242`).
- **Feature type.** A frame carrying a `cell_id` column is styled as cells, so
  `nucleus_boundaries` and `transcripts` take the cell style keys.
- **Seen in passing.** `rename_table_with_sampleid` has no `sample_label` keyword yet
  (ticket 06's route, build work). The Scaler deprecation fires at `import sidus`
  under `-W error`; the pytest filter covers it and Python hides it at runtime.

**2026-11-11, round 1 answered (Ben), redirecting most recommendations; round 2
asked.** Round 1 proposed five loader guarantees, a join test class through
`sidus.tools.query`, and in-effort fixes at the resolver and the AnnData store. Ben's
ruling:

- **Scope.** This effort fixes the xenium loader; anything outside the loader is out
  of scope. That rules out the resolver change for an unannotated table, the AnnData
  store change for an obs-only table, the bbox z range, and any test that runs a
  loaded object through the handlers, the query engines, or the plotters.
- **Transforms.** Transforms and coordinate systems belong to the coordinate-system
  question, which
  [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md)
  is working in another session. Nothing on this ticket states which coordinate
  system an element maps to. The `global` wording in the facts above describes the
  probe's object, which follows upstream's convention; it is not a decision.
- **Checks.** The loader tests check that each requested element is present with the
  expected datatype and shape, and nothing else.
- **Read from the ruling, to be confirmed in round 2:** the two-label-images
  recommendation is withdrawn in favour of the labels-rendering decision; element
  order is not a guarantee and is not tested; the pickling property of the unstored
  image keeps no test of its own; no glossary change.
- **Still open, asked in round 2:** whether the hand-built focus image's level names,
  `image` variable, and `y`/`x` coordinates count as its expected shape (neither
  raster ticket states them, and the image handler reads all three); and whether the
  ome-zarr line on the loader's own read-back is left or silenced for that call.

**2026-11-11, round 2 answered in part (Ben).**

- The hand-built focus image's structure counts as its expected shape: level names,
  the `image` variable, and the `y`/`x` coordinates are checked with the image.
- The four readings above are confirmed: the two-label-images recommendation is
  withdrawn, element order is neither guaranteed nor tested, the pickling property
  keeps no test of its own, and the glossary is unchanged. The out-of-scope line on
  the map and the one-line correction on
  [Transcripts points contract](09-transcripts-points-contract.md) are approved; the
  correction is made.
- The ome-zarr line is not yet answered. Ben asked whether it comes from sidus or a
  dependency. Reproduced with no sidus import (spatialdata 0.8.0): writing a
  `SpatialData` holding one image and one label image and reading it back with
  `spatialdata.read_zarr` logs one record, logger `ome_zarr.reader`, level WARNING,
  `ome_zarr/reader.py:225`, message `no parent found for <ome_zarr.reader.Label
  object at 0x...>: None`. It is a log record, not a Python warning, so the suite's
  warnings-as-errors filter never sees it, and it appears on every spatialdata read
  of a store with a label image, whoever wrote the store. The recommendation changed
  from silencing it in the loader to leaving it: a loader-side mute would guard
  against an upstream behaviour in one of the places it shows.

**2026-11-11, note from [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md), resolved while this ticket is in progress.**
Facts this ticket is working from changed. The xenium sample's coordinate system is
`sampleid_<id>`, as AstroPath's is, and no xenium element maps to `global`, so
bboxes and transforms read in `sampleid_<id>`. An aligned image
(`sampleid_<id>_image_<kind>`) is RGB or multi-channel, always carries the identity
into `sampleid_<id>_<kind>`, and with an alignment file also carries an affine into
`sampleid_<id>`, listed first; that affine may mirror and swap axes. The map's
standing decision for this ticket lists what to check.

**2026-11-11, round 2 settled (Ben).** The ome-zarr line is quieted where it occurs.
Ben's words were "I want it to be quiet in place", read as silencing the line at the
loader's read-back call and not as leaving it, against the recommendation to leave
it. The checks ticket 15 handed over while this ticket was open (a lone aligned
image's first-listed coordinate system, an unregistered image requested with the
cells, rendering under a mirroring affine, two samples sharing no coordinate system)
all sit downstream of the loader, so round 1's scope ruling covers them; none was
probed or judged.

## Answer

Resolved 2026-11-11 with Ben over two grilling rounds, after two code readings and a
probe of an object shaped to the contract of tickets 06, 07, and 09. Ben redirected
the ticket: round 1 recommended five loader guarantees, a join test class, and fixes
at the resolver and the AnnData store, and he ruled out everything outside the
loader.

- **Boundary.** The loader guarantees, and its tests check, that each requested
  element is present with the expected datatype and shape. That is the whole of
  "ready". The datatypes and shapes are the ones the contract tickets fix (06, 07,
  08, 09, 11, 15) and ticket 13 lists as assertions; this ticket adds one, below.
  Nothing downstream of the loader (the element resolver, the handlers, the query
  engines, the plotters) is changed, pinned, or tested on this map, and no loader
  test runs a loaded object through them.
- **Transforms.** Which coordinate system an element maps to, and by what transform,
  is ticket 15's decision (`sampleid_<id>`, never `global`). This ticket states
  nothing about transforms.
- **Focus image structure.** The one addition. The hand-built focus image carries
  what `Image2DModel.parse` would give it: levels named `scale0` onward from fine to
  coarse, a variable named `image` on each level, and `y` and `x` coordinate arrays,
  beside the channel names in `c` that ticket 03 reads from the file. These count as
  the image's expected shape and are checked with it wherever the loader returns the
  hand-built image. Neither raster ticket stated them, and the image handler reads
  all three. Amends tickets 08 and 13.
- **The ome-zarr line.** The loader quiets it in place: for the duration of its own
  raster-store read-back it raises the level of the `ome_zarr.reader` logger and
  restores it after, as the Visium loader does for spatialdata's logger around its
  upstream read. The line is ome-zarr's, not sidus's: `spatialdata.read_zarr` on any
  store holding a label image logs `no parent found for <Label ...>` at WARNING,
  because spatialdata's writer names no source image on a label group. It is the one
  loader-side exception to ticket 06's "never a loader-side filter", and no test
  asserts it (ticket 13: nothing asserts on a third-party logger). Amends tickets 06
  and 08, which left the line in place.
- **Shapes.** Nothing beyond tickets 07 and 11. On the default contract
  `cells_boundaries` and `nucleus_boundaries` both colour by a table column with no
  extra argument today, the nuclei through their `cell_id` column; that is a fact
  about the resolver, not a loader guarantee.
- **Label images.** The two-label-images rule is the labels-rendering map's:
  [Resolver default for Xenium labels](../../labels-rendering/issues/07-resolver-default-for-xenium-labels.md)
  resolves both and draws each. The recommendation in this ticket's question
  (require an element id) is withdrawn. The order in which the loader inserts
  elements is not a guarantee and is not tested.
- **Points.** Nothing beyond ticket 09. The `cell_id` column and its string dtype are
  the loader's part; ticket 09's "a join is always possible" is corrected by comment
  there.
- **Unstored image.** No sidus path copies or pickles an element. Ticket 08's
  property (the handle closes with the element, the element pickles by path) stays a
  build property with no test of its own.
- **Checks handed here by earlier tickets.** Tickets 08, 09, and 11 asked for checks
  on a fresh load. The loader does not run, so they were made once, by probe, on the
  contract-shaped object, and the comments above hold the results. Ticket 15's were
  not made, and whether the first-listed fallback for a lone aligned image is a
  contract is not judged here: the fallback is the resolver's. None becomes a test.
- **Left unfixed, out of scope.** Recorded on the map, with the detail in the
  comments above: the resolver raises spatialdata's `ValueError` when an unannotated
  table is asked for a column; a table read with no column raises `TypeError` on an
  obs-only table; a z range in a bbox is ignored under a scale transform; the image
  colour transform warns on an all-zero crop.
- **Vocabulary.** No glossary term and no ADR.
