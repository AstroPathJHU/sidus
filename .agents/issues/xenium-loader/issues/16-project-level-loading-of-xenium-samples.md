# Project-level loading of xenium samples

Type: grilling
Status: resolved
Blocked by: 11

## Question

What do `load_project` and `samples.csv` need for a xenium modality now that ticket 11
has fixed the per-sample surface?

Ticket 11 fixed the `samples.csv` allow-list and left three things to this ticket.
Decide:

- **The raster store across a project.** Whether each sample's `raster_store` is a
  csv column of paths, a project-level store directory holding one store per
  sample, or always the default inside each XOA output; and what a read-only project
  tree (the common shared-storage case) needs.
- **Mapping kwargs in a csv.** `labels_models_kwargs` and `cells_table_kwargs_io` are
  mappings; whether the csv expresses them (a JSON cell, a per-key column) or they
  are programmatic-only and dropped from the allow-list.
- **The re-saved AnnData route.** Whether the xenium loader honours the base paths
  class's `h5ad_file` kwarg for a processed AnnData, and what it replaces when it does
  (the cells table files, or the whole load).
- **Concatenation.** How several xenium samples merge into one `SpatialData`: element
  labels are already prefixed, so what `merge_tables` and `merged_key` do to the
  per-sample `sampleid_<id>_rna` tables, and whether obs-only tables (ticket 11)
  concatenate with full ones.

The recommendation in play is: `raster_store` is a csv column defaulting to `True`;
mapping kwargs are programmatic-only; `h5ad_file` is honoured as a replacement for
the cells table files alone; concatenation follows what the Visium and AstroPath
loaders already do, and ticket 14 owns whether obs-only tables survive it.

## Comments

**2026-11-11, round 1 asked (Fable), nothing settled yet.** Facts gathered for the
round, so a resumed session need not re-read them. Sources: a reading of
`io/sidus_io.py`, `io/paths/{sample,project,xenium}.py`, `io/loaders/visium.py`, and
`utils/_tables.py`, and one probe (pandas 3.0.5, anndata 0.13.2, spatialdata 0.8.0)
that ran csv text through `read_csv(...).to_dict(orient="records")` as
`_process_samples_from_file` does, the resulting cells through
`SampleSpatialPaths._validate_element_args`, and hand-built tables of ticket 07's and
ticket 11's shapes through `sd.concatenate` and the real `concat_tables`. The loader
itself was not exercised, since it does not run.

- **Two routes into a sample's kwargs.** A csv column, and a keyword on
  `load_project` itself (`ProjectSpatialPaths.project_kwargs`), which applies to
  every sample and overrides the csv row. `LOADERS_ALLOWED_KWARGS` filters both, so
  a kwarg dropped from the list is unreachable project-wide as well as from a csv.
  `datatype` and `merged_key` are already on the xenium list through
  `COMMON_ALLOWED_KWARGS`; ticket 11's note that they are missing is off.
- **A third route.** `load_project(samples=[...])` takes ready-built `SpatialData`
  objects and only concatenates (and merges tables), so anything a csv cannot say is
  reachable through per-sample `load_xenium` calls.
- **csv cell types.** A column of only `True`/`False` (any case) arrives as Python
  bools. A column of only paths arrives as strings. A column mixing the two arrives
  as strings throughout, and `"True"` is taken as a relative path
  (`FileNotFoundError: Could not find path '<sample>/True'`). An empty cell is a
  float `nan` and raises `InvalidInputPathError`; `0`/`1` are ints and raise the
  same. A JSON cell is a plain string. All of this is `BaseProject` behaviour shared
  with Visium and AstroPath; xenium has six bool-or-path flags to meet it with.
- **Path resolution.** A relative path flag resolves against the sample path with
  `<sampleid>` substituted (`_append_sample_path`); an absolute path stands with no
  substitution. Ticket 11 resolves a relative `raster_store` against `spatial_rna`.
  Neither ticket 11 nor 15 says how a relative path inside a `_kwargs_io` mapping
  resolves. AstroPath's `merge_config` is the one config-like kwarg in a csv today,
  and it is a path to a file.
- **`h5ad_file` today.** The base paths class resolves it for every modality
  (`False` by default, `True` searches `<sample>/adata.h5ad`, a path is validated at
  construction). Visium swaps upstream's table for `read_h5ad(file)` and re-stamps
  the name and sidus attrs; its spatial elements still load from the raw files. The
  xenium paths class resolves the attribute, the xenium loader never reads it, and
  the xenium allow-list omits it.
- **Concatenation without `merge_tables`.** Any mix of tables rides through
  `sd.concatenate` under its own `sampleid_<id>_rna` name, obs-only beside full
  included.
- **`merge_tables=True`.** `load_project` merges by datatype and never reads the
  merged-key groups. Two default tables merge into `merged` beside the per-sample
  tables: region lists each sample's `cells_boundaries`, instance key `cell_id`,
  sidus attrs intact. Two obs-only tables merge to n × 0 with `X` `None`. Obs-only
  with full merges with the obs-only sample's counts as zeros (`fill_value=0`), as
  differing panels zero-fill a gene a sample lacks. Mixed annotation targets raise
  `KeyError: 'instance_key'`, unannotated tables `KeyError: 'spatialdata_attrs'`
  (`concat_tables` reads the region key unguarded), and two `merged_key` values
  `KeyError: 'merged_key'`, the last for every modality. `obs_names` repeat across
  samples in the merged table, as Visium barcodes do; the anndata warning is
  suppressed inside `_merge_with_var`.
- **Corrected while probing.** anndata 0.13.2 concatenates an `X`-less table with a
  full one; it does not refuse.

Round 1 asks: the raster store across a project, mixed and empty csv cells, the
three mapping kwargs, the `h5ad_file` route, and what `merge_tables` promises.
Project-level tests and the `samples.csv` docs wait on those answers.

**2026-11-11, round 1 answered (Ben), redirecting two recommendations.**

- **Raster store: nothing new.** `raster_store` is a csv column or `False`
  project-wide. No `<sampleid>` placeholder (the round's recommendation) and no
  project-level store keyword. Ben: "Someone who saves a project level store like
  that should load the rasters on their own."
- **csv cells: fixed at the seam.** An empty cell drops the key so the loader
  default applies, and `true`/`false` strings become bools. Ben: "the project level
  load is in reach within reason and this is within reason." This reverses the
  round's recommendation to leave it, and sets the scope rule for this ticket: the
  project loader is in reach within reason.
- **Mapping kwargs: JSON cells.** Ben: "there is no project wide mapping. the entire
  premise of the project and sample is that every sample contains all the data for
  itself. Project level files can be stored for configuration across samples." The
  project-wide mapping with `<sampleid>` substitution the round offered "does not
  exist". A relative path inside a mapping lands at `project/<sampleid>/<file>`.
- **`h5ad_file`: out of scope for now.** The xenium loader does not read it.
- **`merge_tables`: follows what is there.** The supported case is a project whose
  samples share their flags; the `concat_tables` failures and the zero-fill are
  recorded, not fixed.

**2026-11-11, round 2 asked (Fable).** Facts gathered for it:

- `LoadProject` is the only `BaseProject` subclass in sidus. The other family
  packages are not on this machine, so whether circuss or zenix subclass it is
  unverified.
- Every allow-listed kwarg whose name ends in `_kwargs` or `_kwargs_io` is a mapping:
  the three xenium ones and Visium's `spatial_io_kwargs`, which has no csv encoding
  today (`dict("<str>")` raises in the Visium paths class).
- `slideid` and `batchid` are integer csv columns, so a `0`/`1` cell cannot be told
  from an id by content.
- `sidus.testing.test_io` has `make_visium_project` (samples plus a `sampleid`-only
  csv); `TestLoadVisiumProject` in `tests/io/test_sidus_io.py` builds its project in
  a class-level autouse fixture and writes any other csv inline.
- `load_project`'s own refusals are bare `ValueError`s; the path refusals live in
  `logging/exceptions/_paths.py`.

Round 2 asks: the exact cell rules, which cells are read as JSON, what a cell that
does not parse raises, whether a mapping keyword on `load_project` is left alone,
the project-level tests and their seam, where the cell rules are documented, and a
glossary entry for *project*.

**2026-11-11, round 2 answered (Ben agreed to six recommendations and redirected the
seventh).** The cell rules, the name rule for JSON cells, the `SamplesCsvError`
refusal, leaving a mapping keyword alone, the three project tests, and the docs
placement stand as recommended. The proposed *project* glossary entry is declined.
Ben: "This should be documented in the samples argument description. It is how the
argument and the paths function I think."

## Answer

Resolved 2026-11-11 with Ben, two grilling rounds after one probe. Ben redirected
three recommendations: the csv cells are fixed rather than left (round 1), mapping
kwargs are JSON cells rather than programmatic-only (round 1), and the project
premise goes in an argument description rather than the glossary (round 2). He ruled
the `h5ad_file` route out for now and declined a `<sampleid>` placeholder for the
raster store.

- **Scope.** Ben: "the project level load is in reach within reason and this is
  within reason", said of the csv cell rules. This qualifies the loader-only
  preference from
  [Downstream readiness of loaded elements](14-downstream-readiness-of-loaded-elements.md):
  the cell rules and what they need (the JSON parse, one exception class, their
  docs) are in; `concat_tables`, a project-level store, and the `h5ad_file` route
  are not.
- **The premise.** Ben: "there is no project wide mapping. the entire premise of the
  project and sample is that every sample contains all the data for itself. Project
  level files can be stored for configuration across samples." Anything that differs
  by sample is a value in that sample's `samples.csv` row. No project-wide data
  mapping and no `<sampleid>` substitution is offered or documented.
- **The raster store across a project.** Nothing new. `raster_store` is a csv column
  (one value per sample) or a `load_project` keyword (`False` for a read-only
  project). No placeholder, no project-level store keyword, no fallback: a default
  load on a read-only tree surfaces the writer's own error. Ben: "Someone who saves
  a project level store like that should load the rasters on their own."
- **csv cell rules.** Applied in `BaseProject._process_samples_from_file` to every
  column, for every modality:
  1. An empty cell drops that key for that sample, so the loader default applies.
  2. A column whose name ends in `_kwargs` or `_kwargs_io` holds a JSON object,
     parsed into a mapping.
  3. In any other column, a text cell equal to `true` or `false`, ignoring case and
     surrounding spaces, becomes a bool.
  4. Everything else passes as pandas read it. `0` and `1` stay integers, since
     `slideid` and `batchid` are integer columns and content cannot tell a flag from
     an id; a `0`/`1` flag keeps raising `InvalidInputPathError`.

  A bool-or-path column may therefore mix paths, bools, and empty cells.
- **Mapping kwargs.** `labels_models_kwargs`, `cells_table_kwargs_io`, and
  `aligned_images_kwargs_io` are JSON cells in a csv; rule 2 gives Visium's
  `spatial_io_kwargs` the same encoding. A relative path inside a mapping resolves
  against the sample path, landing at `project/<sampleid>/<file>` as every relative
  path flag does, which tickets 11 and 15 had left unstated (both amended by
  comment). A mapping passed as a `load_project` keyword still reaches every sample
  through the existing mechanism; it is not refused, not documented, and not tested.
- **Refusal.** One new class for the `samples.csv` domain, `SamplesCsvError` (a
  `SidusValueError`), in `logging/exceptions/_paths.py` and re-exported from
  `sidus.logging.exceptions`, with one message naming the sample id and the column.
  It is raised when a rule-2 cell does not parse as a JSON object.
- **Allow-list.** Ticket 11's xenium list plus `aligned_images_kwargs_io` from
  ticket 15. `datatype` and `merged_key` are already on it through
  `COMMON_ALLOWED_KWARGS`. `h5ad_file` stays off.
- **`h5ad_file`.** Out of scope for now (Ben). The base paths class still resolves
  the kwarg; the xenium loader does not read it.
- **Concatenation.** `merge_tables` follows what is there. The supported case is a
  project whose samples share their flags: the per-sample tables merge into `merged`
  beside themselves, its region listing each sample's annotation target. Without
  `merge_tables` any mix of tables passes through under its own name, obs-only
  beside full included, which answers the question this ticket had left to ticket
  14. Found by probe and left unfixed in `concat_tables`: mixed annotation targets
  raise `KeyError: 'instance_key'`; unannotated tables raise `KeyError:
  'spatialdata_attrs'`; two `merged_key` values raise `KeyError: 'merged_key'` for
  every modality; an obs-only table merged with a full one takes zeros for its
  counts, which cannot be told apart from zero counts.
- **Tests.** The seam is `io.load_project` reading a `samples.csv`. A new
  `TestLoadXeniumProject` class in `tests/io/test_sidus_io.py` builds two samples
  from `create_xenium_sample` in a class fixture, and each test writes its csv
  inline; no project builder in `sidus.testing`. Three tests: a csv row becomes
  loader kwargs (ticket 13's test, its csv widened to carry a column mixing a path
  and `False`, an empty cell, and a JSON `labels_models_kwargs` cell, asserted by
  which elements each sample holds and by the label image's level count); a rule-2
  cell that does not parse raises `SamplesCsvError`, by `pytest.raises(...,
  match=<fragment>)`; `merge_tables=True` on two default samples gives a `merged`
  table whose region lists both samples' `cells_boundaries`. The cell rules are
  tested once, through xenium rows. The relative path inside a mapping is a paths
  class case and joins `tests/io/paths/test_xenium.py` (ticket 13 amended by
  comment).
- **Docs.** The cell rules go on the `samples.csv` page with one example row showing
  a quoted JSON cell, and in one sentence of the `load_project` docstring; the
  xenium columns stay documented by `load_xenium`. The premise goes in the
  description of the samples argument (Ben). Fable's reading of "the samples
  argument", which Ben did not spell out: `samples_csv_path` on
  `ProjectSpatialPaths`, whose description `load_project` interpolates. No docs
  build.
- **Unverified.** Whether circuss or zenix subclass `BaseProject` and would see rule
  1; neither repository is on the machine this was resolved on. Check before the
  cell rules land.
- **Vocabulary and ADR.** No glossary term: Ben declined a *project* entry in favour
  of the argument description. No ADR.
