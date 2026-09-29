# Probe current annotation behavior

Type: task
Status: resolved

## Question

Pin the actual current behavior of `AnnotatedHandler.get_table_annotation`
(`src/sidus/tools/handlers/_annotated.py`) as the compatibility baseline, via
fixture-backed probes (see the `fixture-backed-probe-runs` skill):

- Does the dask points path really run `.loc`-label assignment against a dask frame
  (supported? eager compute? error?), or does an earlier step materialize to pandas?
- Confirm the effective join semantics of assign-then-`dropna(subset=labels)`
  (inner-on-annotation), including duplicate-instance-key behavior (raise? silent
  duplication?).
- Record row-order and index expectations downstream plotting relies on.

The answer is a factual baseline; the handler conversion contract ticket depends on it.

## Answer

Probed 2026-08-25 at commit 83e2889 (pandas 3.0.5, dask 2026.7.1, geopandas 1.1.4,
spatialdata 0.8.0) via scratch pytest probes against `mock_sdata` /
`mock_sdata_points_table`, mirroring `get_table_annotation` line by line for the dask
path and driving `ShapesHandler`/`PointsHandler.from_inputs` end-to-end for the rest.
Line numbers refer to `src/sidus/tools/handlers/_annotated.py` at this commit.

### 1. Dask points path: dead on arrival, before the join

Nothing upstream materializes to pandas — bbox filtering and frame-column `where`
filtering both stay lazy, and the frame reaching `get_table_annotation` is still a
dask DataFrame. But whenever a table actually resolves (a `column`, or a `where`
bound to a table column), the method raises **before any join logic**:

- Line 89 `anno.loc[anno.index.notna()]` → `AttributeError: 'Index' object has no
  attribute 'notna'` (dask-expr Index has no `notna`). This kills **both** the
  column branch and the no-column mask branch; confirmed end-to-end for
  `column="total_counts"` and `where={"total_counts": 10}` on `test_points`.
- Behind that, each branch has its own further blocker: line 96
  `anno.index.isin(...)` fails dask-expr metadata generation (`RuntimeError:
  Failed to generate metadata for Isin(...)`), and line 112's `.loc` label
  assignment raises `TypeError: 'LocIndexer' object does not support item
  assignment` (surfaced through spatialdata's accessor patch,
  `spatialdata/models/_accessor.py`). Line 103 (pandas `obs[key].isin(dask
  index)`) does work, via an implicit eager compute of the dask index.
- The re-key step (lines 85–87 `reset_index` + `set_index(instance_key)`) is lazy
  but **globally sorts** the frame by instance key (shuffle,
  `known_divisions=False`), so original point order would not survive even if the
  later steps worked.

So the only functioning dask path today is `table_name is None` (early return at
line 74): bbox + frame-column `where` only, frame returned lazy and in original row
order. Table-annotated points are currently impossible, which means the frame-engine
conversion has **no dask compatibility baseline to preserve** — it only has to keep
the table-less early-return path lazy.

### 2. Effective join semantics (pandas/GeoDataFrame path)

Assign-then-`dropna(subset=labels)` behaves as **inner join on the annotation frame,
plus drop-null-labels**:

- Annotation rows with no matching table row are dropped (8-row shapes frame with a
  4-row table → 4 rows out). Table rows with no matching annotation row are ignored.
- A matched row whose table value is null is **also dropped** — `dropna` cannot
  distinguish "no match" from "matched, value is NaN". A true inner join would keep
  that row; an engine replacement must decide whether to preserve this quirk.
- Duplicate instance key in the **annotation frame** → raises `ValueError: Must
  have equal len keys and value when setting with an iterable` (pandas broadcast
  shape mismatch in the `.loc` setitem). No silent duplication.
- Duplicate instance key in the **table obs** → no error, silent
  **last-write-wins** (obs rows `[cell_1→5, cell_1→10]` leave `cell_1 = 10`).
- Alignment is by key, independent of table row order (reversing `obs` changes
  nothing).
- Requested label columns come out **float64 even for integer table columns** (the
  column is staged as all-NaN then partially assigned); int→float coercion is part
  of the current observable contract.

### 3. Row order and index expectations downstream

- Pandas path output: annotation-frame row order is preserved end-to-end; the index
  is a fresh unnamed `RangeIndex` (the pre-join index survives as a column, e.g.
  `cell_id`, via the line 86 `reset_index` and the final `_reset_index`); requested
  label columns are appended last. The no-column mask path is identical minus the
  new column.
- Plotting consumes these frames **by column name only**
  (`ganno[style.resolved_column]`, feature-key columns in `_get_shape_key`); the
  index is never used semantically (only `len(ganno.index)` and
  `panno.head(1).empty`), and row order affects paint order only. Points renderers
  do require the returned frame to still be dask (datashader computes lazily).
  A future engine join therefore must preserve columns and the former-index column,
  but not index identity; row order is a soft (visual) expectation, not a
  correctness contract.

Repro: scratch module run per `fixture-backed-probe-runs`
(`uv run python -m pytest -p tests.conftest -p no:cacheprovider -c pyproject.toml
--rootdir . -s -q -W default <scratch.py>`); probes covered column end-to-end,
line-by-line dask steps, table-`where`, duplicate keys both sides, NaN label
values, reversed obs order, and minimal pandas `.loc`-setitem repros.
