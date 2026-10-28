# Query missing values and mask contracts: ragged selection, membership, wide reductions, masked reads

Status: ready-for-agent

Runs after `query-reductions-and-ragged-fixes`. Five of its behaviours are decided and
buildable now. Four more wait on the grilling tickets in this directory; each gated item
names its ticket, and the build decomposition for a gated item follows that ticket's
answer.

## Problem Statement

A correctness review of the AnnData query engine on 2026-10-24 found paths that return a
plausible result that is wrong, beside the paths the previous spec already covers.

- Selecting a ragged field by a ragged predicate keeps the elements whose predicate is
  missing. `select(col("airr:umi"), where=where("airr:umi", 5))` returns a row
  `[5, None]` where the subset-table form of the same plan returns `[5]`. The two entry
  points disagree, and the data form hands the analyst a missing element they filtered
  for a value.
- Membership over a ragged field whose rows all have the same length takes a numpy
  shortcut that drops missingness. On a two-element-per-row field with one missing entry,
  `in` reads the missing entry `False` and `not_in` reads it `True`, so `all` over
  `not_in` passes a row whose only unmatched element is missing. The irregular layout
  keeps the entry missing, so the same query answers differently depending on whether
  the rows happen to be equal in length. An empty membership list raises an
  `IndexError` on a ragged field and yields all-`False` on a flat one.
- A reduction over a dense multi-column `obsm` or `varm` store collapses the whole store
  to one scalar. `agg("X_pca", "mean")` is the grand mean, not one mean per cell, and
  `agg(where("X_pca", 2, ">"), "any")` is one boolean, which the engine then refuses as a
  filter. The errors for an unreduced wide filter tell the analyst to reduce the mask
  onto the query axis with `any` or `all`; that remedy does not exist.
- A predicate over a matrix or layer that an earlier subset masked compares the hidden
  values. The mask form returns a masked boolean array, and a caller who converts it to
  numpy sees hidden entries as matches.
- A predicate on an axis index addressed by name yields a pandas series, and combining
  it with a ragged predicate raises a pandas `TypeError`; combined with a flat one it
  works.
- Negative predicates disagree about missing values on flat columns. On a nullable
  integer or string column, `ne` drops a missing row while `not_in` and `not(eq)` keep
  it; on a categorical or float column `ne` keeps it. Three spellings of "not equal"
  give three answers, and the answer depends on the column's dtype.
- Restricting a plan to a sample or region the table does not carry drops the
  restriction and returns every row.
- A flat filter on the var axis leaves an obs-aligned ragged or wide projection
  untouched. On a var-axis plan, `select(col("airr:locus"), where=where("gene_id", ...))`
  returns the whole ragged store, while the same plan over the matrix cuts it.
- Handing a bare predicate to an engine's selection entry points raises a pydantic
  validation error, though the engine's own wrapper promises to read it as a plan.

## Solution

Missingness has one rule at each boundary where a ragged mask is consumed: a reduction
and a selection both skip a missing element, so the data form of a ragged selection
drops what the subset-table form drops. Membership never leaves awkward for a ragged
field, whatever the row lengths, so a missing element stays missing under `in` and
`not_in`; an empty membership list matches nothing on every layout. A reduction over a
wide store reduces along the store's columns onto the store's axis, so a wide predicate
reduced with `any` or `all` is the flat mask the error messages promise. A comparison
over a masked read never matches a hidden entry. Every flat predicate yields a numpy
mask, the axis index included.

Four behaviours are decided by grilling before they are built: what a missing value does
under a negative predicate on a flat column, what an unknown sample or region
restriction does, whether a filter on one axis may sit beside a projection bound to the
other, and what a bare node means at an engine entry point.

## User Stories

1. As an analyst, I want `select(col("airr:umi"), where=where("airr:umi", 5))` to return
   only the elements equal to `5`, so that a missing element never appears in a selection
   I filtered by value.
2. As an analyst, I want the data form and the subset-table form of a ragged selection to
   keep the same elements, so that switching forms does not change my result.
3. As an analyst, I want `where("airr:umi", [1, 9], "in")` to read a missing element as
   missing whether or not every cell carries the same number of records, so that the
   answer depends on my data and not on its layout.
4. As an analyst, I want `all` over `not_in` to be `False` on a row whose only element is
   missing, so that a cell with no present value never passes a universal test.
5. As an analyst, I want `where("airr:locus", [], "in")` to match nothing and the
   `not_in` form to match every present element, on ragged and flat fields alike, so that
   an empty list is a query result and not a traceback.
6. As an analyst, I want `agg("X_pca", "mean")` to give one mean per cell, so that a
   reduction over an embedding reads like a reduction over a ragged field.
7. As an analyst, I want `agg(where("X_pca", 2, ">"), "any")` to be a flat mask I can
   filter with, so that the remedy the wide-filter error names actually works.
8. As an analyst, I want a reduction over a `varm` store to align to the var axis, so
   that it combines with var predicates and is refused beside obs ones.
9. As an analyst, I want a comparison over a matrix that an earlier subset masked to
   leave hidden entries unmatched, so that the mask I read back never selects data the
   subset hid.
10. As an analyst, I want a predicate on the obs or var index by name to combine with a
    ragged predicate, so that naming a cell and a record field in one filter works.
11. As an analyst, I want one rule for a missing value under `ne`, `not_in`, and `not`,
    the same on every column dtype, so that three spellings of "not equal" agree.
12. As an analyst, I want a restriction to a sample or region the table does not carry
    to tell me so or select nothing, never to return every row, so that a typo in a
    sample id cannot hand me the whole table.
13. As an analyst, I want a filter on one axis beside a projection bound to the other
    axis to be refused or to apply, never to pass the projection through unchanged, so
    that an unfiltered store is never mistaken for a filtered one.
14. As a developer, I want a bare predicate or column at an engine entry point to be
    read as a plan or refused with the engine's own message, so that the wrapper does
    what its contract says.
15. As a developer, I want the ragged-selection rule recorded beside the reduction rule
    in ADR 0004, so that both boundaries where missing becomes a decision are in one
    place.

## Implementation Decisions

### Decided: ragged selection skips missing elements

- The data form of a ragged selection fills a missing mask entry to `False` at the point
  the mask selects elements, as the subset-table form already does. The direct mask the
  mask form returns still carries missing entries; only its consumption as a selection
  fills. ADR 0004 gains a dated paragraph naming the selection as the second boundary,
  beside the reduction, where a missing element is skipped. This amendment follows the
  Kleene amendment the previous spec makes.

### Decided: membership stays in awkward on a ragged field

- Membership over a ragged field is evaluated in awkward for every layout. The shortcut
  that detects equal row lengths and goes through numpy is removed; a regular layout
  keeps its option type and its missing elements the way an irregular one does.
- An empty membership list evaluates to `False` for every present element under `in` and
  `True` under `not_in`, on ragged and flat fields; a missing ragged element stays
  missing. The node keeps accepting the empty list.

### Decided: a wide reduction reduces onto the store's axis

- A reduction over a wide `obsm` or `varm` read reduces along the store's columns and
  yields one value per row of the store, aligned to the store's axis: `obs` for an
  `obsm` store, `var` for a `varm` store. `any` and `all` yield a mask with the values
  return type; the numeric reductions yield the computed return type, with the identities
  the previous spec declares for flat reads. The result's shape is flat and its axis is
  the store's axis, so the existing axis check refuses it beside a predicate on the other
  axis.
- The scalar return type is kept for a flat operand only. The wide-filter error and the
  subset-table shape error keep their remedy text, which this decision makes true.

### Decided: a comparison over a masked read never matches a hidden entry

- When a read is a masked array, a comparison fills its result to `False` where the read
  is masked and returns a plain boolean array. The no-op mask is unchanged. The data form
  of a spanning selection keeps composing the read's own mask with the filter's, so its
  result does not change; the mask form stops exposing hidden data.

### Decided: every flat predicate is a numpy mask

- A comparison over an axis index addressed by name yields a numpy boolean array like
  every other flat comparison. The series form of the index read stays for projections,
  where its positions index the frame.

### Gated: missing values under negative predicates (grilling ticket 01)

- The rule for a missing flat value under `ne`, `not_in`, and `not` is decided once for
  both engines by ticket 01. Candidates are three-valued logic, where a missing value
  satisfies no comparison and `not` of missing is missing, so every spelling excludes
  the row; pandas semantics as they stand, made uniform across dtypes; or the present
  per-dtype behaviour declared and documented. Until the ticket resolves, no build ticket
  is cut for this item.

### Gated: an unknown sample or region (grilling ticket 02)

- Ticket 02 decides whether a restriction to a sample or region the table does not
  carry raises, selects nothing, or stands down with a warning. The public path resolves
  the table by sample before restricting, and the coordinator restricts per table, so
  the ticket also decides which caller the behaviour serves.

### Gated: a filter on one axis beside a projection bound to the other (grilling ticket 03)

- Ticket 03 decides whether a flat filter whose axis differs from a ragged or wide
  projection's axis is refused at compile, in the style of the existing axis error, or
  passes the projection through as an unfiltered read. The matrix case, which cuts the
  matrix along the filter's axis, is not in question.

### Gated: a bare node at an engine entry point (grilling ticket 04)

- Ticket 04 decides whether a bare predicate handed to the selection entry points is
  read as the plan's filter, a bare column as its projection, or either refused with an
  engine message. Reductions are both predicates and values, so the ticket also settles
  which side a bare reduction takes.

### Noted, not built

- After an opposite-axis restriction, a spanning or `varm`-wide mask from the mask form
  has the restricted relation's shape rather than the engine table's. Grilling ticket 05
  asks whether the mask form should return the full shape with the restricted entries
  `False`; no build item exists until it answers.
- An aliased whole layer, a multi-column projection that includes a ragged field, and a
  comparison or reduction over a whole awkward store addressed without a field all raise
  library errors rather than return wrong data. They are recorded here as known errors
  and are out of scope.

## Testing Decisions

Behaviour is tested at the AnnData engine seam, which owns every item; higher entry
points are not pinned, since they add no delta. Inputs come from the ragged table fixture
whose rows are `[1, 2, 3, 0]` elements long, the flat table fixture, and the dense-store
fixture built on the ragged table. The regular layout with a missing entry is built in
the test from values declared in the test, since no fixture carries one. Expected values
are derived from the declared values and written before the tests run.

- **Ragged selection** (prior art: the ragged-semantics and select-evaluation test
  classes): the data form over a ragged field with a missing element where the predicate
  is missing, pinned to drop that element; the subset-table form pinned to the same
  elements; the direct mask pinned to still carry the missing entry.
- **Membership** (prior art: the ragged-semantics membership case): `in` and `not_in`
  over a regular layout with a missing entry, pinned to keep it missing, and `all` over
  the `not_in` pinned `False` on the row whose only element is missing; the empty list
  under `in` and `not_in` on a ragged field and a flat column.
- **Wide reduction** (prior art: the reduction and wide-filter test classes): `any` and
  `mean` over a wide `obsm` read pinned per row with the values and computed return
  types and the `obs` axis; `any` over a wide predicate used as the filter of a flat
  projection, pinned to keep the rows it should; a `varm` reduction pinned to the `var`
  axis and refused beside an obs predicate.
- **Masked reads** (prior art: the where-evaluation and select-evaluation classes): a
  comparison on a table whose layer an earlier subset masked, pinned as a plain boolean
  array `False` at every hidden entry; the data form pinned unchanged.
- **Index predicates** (prior art: the where-evaluation class): a comparison on a named
  obs index pinned as a numpy array, and its conjunction with a ragged predicate pinned
  to the broadcast the flat-into-ragged case already pins.
- **ADR 0004** carries the selection paragraph; no test.
- Gated items are tested per the build tickets cut after their grilling ticket resolves,
  at the same seam.

## Out of Scope

- Missing-value semantics on the spatial frame engine, beyond the rule ticket 01
  decides binding both engines.
- Grouped reductions, labeling the engine output, and the selecting-data tutorial.
- The three library errors listed under "Noted, not built".
- The behaviours the previous spec owns: numeric reductions and identities, the explicit
  `obsm` key, typed comparisons, and Kleene connectives.

## Further Notes

- The regular-layout membership defect is the one place a ragged path converts to numpy
  before comparing; awkward's conversion of an option type gives a masked array, and the
  membership test reads the fill data. Keeping the comparison in awkward removes the
  conversion rather than guarding it.
- The wide-reduction decision changes the result of `agg` over a dense store from a
  scalar to a per-row vector. No test pins the scalar today, and the two error messages
  that mention the wide remedy already describe the per-row behaviour.
- Filling a masked comparison to `False` follows the same rule as filling a missing
  ragged element at a reduction: an entry the engine cannot see never matches. ADR 0002
  chose the masked array so hidden entries stay distinguishable from stored zeros; the
  predicate rule preserves that, since the read itself is untouched.
- The three grilling tickets about semantics (01, 02, 03) can be answered independently;
  ticket 04 is independent too. Ticket 05 is a shape question with no data-correctness
  consequence found, so it is last.
