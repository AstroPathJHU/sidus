# The table form narrows from the compiled projections and applies masks in their read shape

Type: build
Status: ready-for-agent
Blocked by: 01, 02
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions, sidus-documentation, sidus-uv-commands

## What to build

An analyst asking for `as_table=True` gets a copy shaped by the mask the filter produced.
A flat mask subsets the rows on the query axis, as today, and the copy drops unused
categories as anndata does. A filter spanning both axes keeps every row and the copy's
primary matrix and every layer carry the mask as shape-preserving masked arrays, applied
after the copy is made, so the table form agrees with the masked matrix the data form
returns. A ragged filter keeps every row and the ragged store it reads keeps only the
elements it keeps, a missing element treated as not kept. The copy is narrowed from the
compiled projections themselves rather than by re-walking and recompiling columns: a
projection that pins a position on `var` keeps that variable, one that reads an `obs`
column keeps that column, and one that reads an axis index by name, a logical
combination, or a whole matrix narrows nothing, so `select(column=agg("var2", "mean"))`
narrows the variables to `var2` and an alias narrows by the field it reads. The region,
instance, and sampleid key columns and `uns` are always kept. The table form no longer
raises the mask-shape error for spanning or ragged masks.

## Acceptance criteria

- [ ] `select_table` reads narrowing off the compiled projections returned by the
      clause-compiling operation; no column is compiled a second time.
- [ ] Narrowing through an aggregation and through an alias keeps the field read; an
      index-named read narrows nothing; the existing rows, var and obs narrowing, whole
      copy, and key-and-`uns` retention pins pass; pinned on the engine.
- [ ] A spanning filter in the table form keeps every row and masks the copy's matrix and
      every layer; the mask survives `.copy()`; pinned on the engine.
- [ ] A ragged filter in the table form keeps every row and keeps only the kept elements of
      the ragged store, dropping missing ones; other stores are unchanged; pinned on the
      engine.
- [ ] The engine's former mask-shape pins for spanning and ragged masks in the table form
      are replaced by the two behaviors above; the mask-shape error class and message stay
      for ticket 04.
- [ ] The `select_table` docstring describes the narrowing rule and the three mask shapes.
- [ ] Targeted pytest on the engine and tables handler tests passes; ruff check and format
      pass on every touched file.
