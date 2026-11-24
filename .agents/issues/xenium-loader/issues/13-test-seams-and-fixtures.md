# Test seams and fixtures

Type: grilling
Status: resolved
Blocked by: 10, 11

## Question

Which test modules pin the loader, through which seams, and on which fixtures?

With the dataset in place and the public surface fixed, decide, under
`sidus-pytest-conventions`:

- The modules: `tests/io/paths/test_xenium.py` exists and tests the paths class
  against an empty-file tree; a `tests/io/loaders/test_xenium.py` does not exist.
  Whether path resolution stays on the touched-file builder or moves to the real tree.
- The seams: `io.load_xenium` end to end per element flag, `load_project` with a
  xenium row in `samples.csv`, and the sidus attrs on the table; which assertions use
  `sidus.testing` helpers.
- The no-output requirement: how a test proves no warning and no log line escaped
  (pytest's `filterwarnings = error` already turns warnings into failures; what covers
  `logging.info` from upstream).
- The scale claims: which efficiency properties from tickets 03, 04, 08, and 09 are
  testable on the tiny tree (graph laziness, single read of a column, no pyramid
  recompute) and how, versus which are documented only.
- Fixtures: session-scoped loads of the real tree versus per-test, and what the
  synthetic writer (if ticket 10 chose one) must expose for the gap cases.

## Comments

**2026-11-11, round 1 asked (Fable), nothing settled yet.** Facts gathered for the
round, so a resumed session need not re-read them:

- Already settled upstream and not re-asked: paths tests stay on the touch-only
  `create_xenium_tree` stub with ticket 11's eight-file list; the paths-class and
  loader seams tickets 07, 08, 09, and 11 handed here (map, standing decisions for
  ticket 13); a test case is a `XeniumConfig` value, the identity-mismatch case the
  one hand edit.
- Every test in `tests/io/paths/test_xenium.py` pins surface ticket 11 removed
  (`create_image_backing`, `xenium_sdata`, `spatial_io_kwargs`, bool-valued label
  and table attributes), so the module is rewritten, not extended.
- The Visium and AstroPath loader tests call their builder inline or from a class
  autouse `_setup` on `tmp_path`; there is no `tests/io/conftest.py`, and no
  loader test uses a session-scoped tree.
- `raster_store=True` is the default and writes `spatial_data.zarr` inside the XOA
  output, so a default load changes the sample tree it reads.
- `filterwarnings = error` covers Python's warning stream only. `caplog` hooks the
  root logger, the sidus logger propagates to it, and existing tests assert with
  `caplog.at_level("WARNING", logger="sidus")`. The one third-party emitter known to
  be a logger record, not a warning, is ome-zarr's `no parent found for <Label ...>`
  on reading back a store with labels (left in place by ticket 08 for ticket 14).
  Round 1 also named tifffile's multi-file-pyramid message; that was wrong: ticket
  03 found tifffile 2026.8.16 reads the four-file layout natively and logs nothing.
  The per-task `reading array from closed file` `UserWarning` fires at compute, not
  at load. `sidus_warning` runs under `catch_warnings` with `simplefilter("always")`
  and sends the warning to the sidus logger, so a sidus warning is logged, never
  raised, even under the error filter.
- `sidus.testing` already exports `refuse_compute` (a scheduler that fails the test
  on any dask execution) and `computed_values`.
- Dependency floors today: `spatialdata >= 0.8.0`, `spatialdata_io >= 0.7.0`,
  `pyarrow >= 18.0.0`; `zarr`, `tifffile`, and `h5py` are not direct dependencies.
  CI runs a second pass under `uv lock --resolution lowest-direct`. The map's probes
  ran on spatialdata-io 0.7.1, zarr 3.3.0, tifffile 2026.8.16.
- Naming drift seen, not acted on: the on-disk builders import as
  `sidus.testing.test_io` (renamed in d40ecdd6), while `AGENTS.md` and the
  `sidus.testing` module docstring still say `sidus.testing.io`.

**2026-11-11, round 1 answered (Ben); awaiting confirmation of the summary.**

- Accepted as recommended: one seam, `io.load_xenium`, in a new
  `tests/io/loaders/test_xenium.py` with classes split by element; the
  `load_project` delta alone (one dispatch-and-allow-list test in
  `tests/io/test_sidus_io.py`); `XeniumConfig` booleans `cells_table`,
  `cells_summary`, `cells_segmentation` and an `omit` parameter on
  `create_xenium_tree`; a per-test `xenium_sample` fixture in a new
  `tests/io/conftest.py` taking `XeniumConfig` overrides by indirection; the scale
  claims list (lazy load and lazy read-back under `refuse_compute`, stored levels
  stamped by the writer, native label chunks, one transcripts partition; task
  counts, timings, the row-group threshold, and the single pyarrow pass documented
  only); one writer fidelity test against upstream's public `xenium()` plus a
  build-time schema probe against the real Ileum output.
- No-output proof, Ben overriding the recommendation: no dedicated test and no
  empty-sidus-log assertion, because warnings are already errors in the suite. Ben
  wrote "Q6"; read as Q5 (the no-output proof) from its content, to be confirmed.
- Dependency floors: out of scope for this effort (Ben); no standing note.
- The `sidus.testing.io` naming drift in `AGENTS.md`: Ben updates it himself.

**2026-11-11, round 2 settled (Ben).**

- "Q6" in round 1 was the no-output proof; the scale-claims list stands.
- The earlier "empty sidus log" lines go: ticket 06's posture line and the item in
  ticket 09's transcripts assertions, both amended by comment. The above-ceiling
  `caplog` assertion stays; nothing else asserts on a logger.
- The value assertions compute a small read from each lazy element (a coarse image
  crop on the one-channel and four-channel layouts, a label crop, the transcripts
  values), so the error filter sees a warning raised at compute. No new test.
- No tests for the writer, reversing round 1's fidelity test. Ben: "Tests and test
  data do not need to be tested."

**2026-11-11, amended by [Aligned images discovery and transform contract](15-aligned-images-discovery-and-transform-contract.md).**
The aligned-image cases this ticket placed in the rasters class are named in that
ticket's answer, beside the paths cases on the touch-only stub. The hand-edit
exception widens from the identity-mismatch case to a malformed alignment file and
an image with unsupported axes. Any assertion that names a transform's coordinate
system names `sampleid_<id>`, not `global`.

**2026-11-11, amended by [Downstream readiness of loaded elements](14-downstream-readiness-of-loaded-elements.md).**
The rasters class also asserts the hand-built focus image's structure as part of its
shape: level names from `scale0`, the `image` variable on each level, and the `y`
and `x` coordinate arrays, matching what `Image2DModel.parse` builds. This map adds
no test that runs a loaded object through the handlers, the query engines, or the
plotters. The loader's quieting of the ome-zarr label line has no assertion, as this
ticket's rule on third-party loggers already has it.

**2026-11-11, amended by [Project-level loading of xenium samples](16-project-level-loading-of-xenium-samples.md).**
The project seam grows from one test to three, in a `TestLoadXeniumProject` class in
`tests/io/test_sidus_io.py` whose class fixture builds the two samples: this
ticket's dispatch test with its csv widened to carry the csv cell rules (a column
mixing a path and `False`, an empty cell, a JSON `labels_models_kwargs` cell); a
JSON cell that does not parse raising `SamplesCsvError`; and `merge_tables=True` on
two default samples. Still no project builder. The paths tests gain one case: a
relative path inside a `_kwargs_io` mapping resolves against the sample path.

## Answer

Resolved 2026-11-11 with Ben, two grilling rounds. Ben dropped the no-output test
(round 1) and the writer fidelity test (round 2) and ruled dependency floors out of
scope; every other recommendation accepted. The seam lists tickets 01, 07, 08, 09,
10, and 11 handed here stand except where this answer amends them.

- **Modules.** `tests/io/paths/test_xenium.py` is rewritten, since each of its four
  tests pins surface ticket 11 removed. `tests/io/loaders/test_xenium.py` is new.
  `tests/io/test_sidus_io.py` gains one test. `tests/io/conftest.py` is new.
- **Owning seam.** Every loader test goes through the public `io.load_xenium`,
  refusals included, since it constructs the sample. Test classes split by element:
  table, shapes, rasters and raster store, transcripts, version gate and refusals.
  No test reaches a `XeniumSample` private method, and no element builder gets an
  internal seam.
- **Paths seams**, on the touch-only stub: the defaults, with every flag's attribute
  `Path | None`; the bool-or-path forms of the three parquet flags; the four
  `cells_table` forms plus `cells_table_kwargs_io`; an absent cells table file
  resolving to `None`; an explicit missing path and an empty search each raising
  `FileNotFoundError`; `raster_store` in its three forms; a missing manifest raising.
- **Loader seams**, each a `XeniumConfig` value loaded through `io.load_xenium`:
  - Table: the default load with its sidus attrs and spatialdata attrs; the table
    built from each of the seven subsets of the cells table files; the annotation
    target fall-through (boundaries, labels, unannotated) by attrs and instance-key
    dtype; `gex_only` both ways; the protein scaling undone; the identity-mismatch
    refusal after a one-file edit.
  - Shapes: each boundary flag on and off; the `multinucleate` and `nucleus_free`
    cells.
  - Rasters: the focus image on one and four channels and on the 2/3 and 4.0
    layouts; both labels; `labels_models_kwargs` overriding `chunks` and
    `scale_factors` on the written store; the raster store's three behaviours from
    ticket 08.
  - Transcripts: ticket 09's list, less the empty sidus log.
  - Version gate: the two version errors by `pytest.raises(..., match=<fragment>)`,
    the above-ceiling notice by `caplog` on a load that still succeeds, and a rerun
    version taking precedence.
- **Project seam.** One test: a xenium row in `samples.csv` dispatches to the loader
  and a csv column reaches it, asserted by element names, on two samples from
  `create_xenium_sample` with the csv written inline. No project builder. Every
  other project-level test is ticket 16's to name.
- **Fixtures.** One per-test `xenium_sample` fixture on `tmp_path` in
  `tests/io/conftest.py`, with optional indirection: `request.param` is a dict of
  `XeniumConfig` overrides, empty by default. It returns the sample path and the
  test calls `io.load_xenium` itself. No session-scoped tree: the default raster
  store writes into the XOA output, so a shared tree would carry one test's store
  into the next. The fixture moves to the root conftest when a second subpackage
  needs it; session scope is revisited only if the writer measures slow.
- **What the builders expose.** `XeniumConfig` gains three booleans, default `True`,
  named after the paths-class attributes and the `cells_table_kwargs_io` keys:
  `cells_table`, `cells_summary`, `cells_segmentation`. Omitting
  `cells_segmentation` drops both masks, which live in that file. The writer stamps
  each stored focus level `k` with a value offset no downsample of level 0
  produces. `create_xenium_tree` gains `omit: Collection[str] = ()`, so a missing
  file is a parametrized value.
- **Silence (amends tickets 06 and 09).** No test asserts an empty log. Warnings
  are already errors in the suite, and that filter is the proof; the value
  assertions therefore compute a small read from each lazy element, so a warning
  raised at compute is seen. The one logger assertion is the above-ceiling notice.
  Third-party logger records are unasserted; the one known is ome-zarr's label line,
  already ticket 14's.
- **Scale claims.** Tested: a load with the focus image, both labels, and
  transcripts on and `raster_store=False` runs under `refuse_compute` (table and
  boundaries off, so the pin does not dictate how small arrays are read); a second
  load from an existing store runs under `refuse_compute`; a crop of `scale1`
  equals the writer's stamped value, unstored and after the store round trip; label
  `scale0` chunks equal the writer's native 200 × 300; `npartitions == 1`.
  Documented only: task counts, wall-clock ratios, the 512 MiB row-group threshold,
  and the single pyarrow pass over `feature_name`, whose pin would name a pyarrow
  call.
- **Helpers.** `refuse_compute` and `computed_values` from `sidus.testing`; no new
  assertion helper, and expected values are literals at the assertion (by
  `sidus-pytest-conventions`, not put to Ben as a question).
- **No tests for the writer.** Ben: "Tests and test data do not need to be tested."
  The writer and the stub are pinned only through the loader and paths tests, as the
  Visium and AstroPath builders are. Fable's reading of that principle, which Ben
  did not state: the build-time schema probe against the real Ileum output offered
  in round 1 is dropped as an acceptance step too.
- **Out of scope.** Dependency floors for the packages the loader imports directly,
  and the lowest-direct CI pass (Ben).
- **Vocabulary.** No change to `CONTEXT.md`.
