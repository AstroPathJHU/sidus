# Query missing values and mask contracts: ragged selection, membership, wide reductions, masked reads

Status: done

Runs after `query-reductions-and-ragged-fixes`. Every behaviour is decided and buildable
now; the items decided by grilling name their ticket. The wayfinder map for those items
is `map.md`.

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
- A numeric reduction over a matrix or layer that an earlier subset masked returns a
  masked array, and a row hidden throughout carries the array's fill value, `0` or the
  dtype extreme, under its mask. The pairwise comparison path converts the result with
  `np.asarray`, which drops the mask, so a fully hidden row compares as a measurement.
  `mean` had this before the previous spec added `sum`, `min`, and `max`.

## Solution

Missingness has one rule at each boundary where a ragged mask is consumed: a reduction
and a selection both skip a missing element, so the data form of a ragged selection
drops what the subset-table form drops. Membership never leaves awkward for a ragged
field, whatever the row lengths, so a missing element stays missing under `in` and
`not_in`; an empty membership list matches nothing on every layout. A reduction over a
wide store reduces along the store's columns onto the store's axis, so a wide predicate
reduced with `any` or `all` is the flat mask the error messages promise. A comparison
over a masked read never matches a hidden entry. Every flat predicate yields one mask
kind, the axis index included. A missing flat value satisfies no comparison, positive or
negative, and `not` of missing is missing, so the three spellings of "not equal" agree on
every dtype and in both engines. A restriction to a sample or region the table does not
carry stands down and the plan runs over the whole table, with a warning for the sample,
since the resolver owns which table a query addresses and the engine never refuses what
it chose. An engine's selection entry points take a plan only: a bare predicate or
column is refused with the engine's own message naming the plan factory, never wrapped,
since loose grammar becomes a plan at the public query surface and nowhere below it. A
numeric reduction over a read an earlier subset masked skips the hidden entries and gives
a row hidden throughout the operator's identity, as a ragged row gets, so the result is a
plain array and a hidden row never reads as a measurement.

A filter on the query axis cuts the output, so a projection it cannot reach, a ragged
field, a wide store, or a reduction over either bound to the other axis, is refused in
the data form; a filter on the other axis cuts the relation, whatever it reads, and
every form, the mask form included, describes that cut relation.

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
    to stand down and run the plan over the whole table, with a warning for the sample,
    so that a sample id I attach as a label still queries the table and a typo is
    visible in the log.
13. As an analyst, I want a filter on the query axis beside a projection it cannot reach
    to be refused with a remedy naming the store's axis, and a filter on the other axis
    to restrict the relation whatever it reads, so that an unfiltered store is never
    mistaken for a filtered one and no conjunct is silently inert.
14. As a developer, I want a bare predicate or column at an engine's selection entry
    point refused with the engine's own message naming `select()`, so that the seam's
    contract is one rule, a plan only, in its signature and at runtime.
15. As a developer, I want the ragged-selection rule recorded beside the reduction rule
    in ADR 0004, so that both boundaries where missing becomes a decision are in one
    place.
16. As an analyst, I want `agg("X", "mean")` over a matrix an earlier subset masked to
    never report a fill value for a row the subset hid, so that a comparison against the
    reduction cannot match a measurement that was never taken.
17. As an analyst, I want a spanning or wide mask I read back beside a sample or var
    restriction to have the shape of the matrix the same plan returns, and the mask
    function's documentation to say so, so that the mask fits the data I selected and a
    mismatch against the whole table is a shape error, never a silent misread.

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

- When a read is a masked array, a comparison yields a mask that is missing at every
  hidden entry, and the boundary that consumes it fills missing to `False` (the
  three-valued rule below), so the mask form returns a boolean array `False` at every
  hidden entry and `not` over the comparison cannot resurrect one. The no-op mask is
  unchanged. The data form of a spanning selection keeps composing the read's own mask
  with the filter's, so its result does not change; the mask form stops exposing hidden
  data.

### Decided: every flat predicate is one mask kind

- A comparison over an axis index addressed by name yields the same mask kind as every
  other flat comparison, the nullable boolean mask the three-valued rule below names,
  so it combines with a ragged predicate the way any flat predicate does. The series
  form of the index read stays for projections, where its positions index the frame.

### Decided: predicates are three-valued over missing values (grilling ticket 01, ADR 0011)

- A missing flat value satisfies no comparison, positive or negative, and `not` of
  missing is missing: `ne`, `not_in`, and `not(eq)` all drop the row, on every dtype,
  in both engines. The `>`-family, `between`, and `in` already drop a missing value and
  are pinned, not changed; the bitwise operators are covered by the statement.
- A flat comparison yields a nullable boolean mask, missing where its value is missing
  or where the read was masked. Connectives combine it under Kleene logic, as ADR 0004's
  amendment does for ragged masks, and `not` keeps missing missing. Every boundary that
  consumes a mask fills missing to `False`: the filter, and the mask form's public
  output, which stays a plain boolean array.
- Unchanged: the no-op predicate is an all-`True` mask that filters nothing, and a
  reduction over a ragged mask fills missing to `False` at the reduction, so `not` over
  a reduction inverts a known boolean.
- The frame engine changes in the same build as the AnnData engine. Today it drops under
  `not(eq)` on nullable dtypes where the AnnData engine keeps, and matches it on every
  other cell of the per-dtype table.

### Decided: an unknown sample or region stands down (grilling ticket 02)

- A restriction to a sample the table does not carry stands down, as today, and warns
  through the package warning context with the message
  `Sample %r is not among the values of the sample column`; a restriction to a region
  the table does not declare stands down silently. The resolver owns which table serves
  an element and which table a public query addresses, and the engine never refuses
  what it chose: an uncarried sample id may be a typo or a label the analyst attached to
  the query. No analyst types a region; the coordinator passes the element's id, and
  the resolver's annotation match already decided that the table annotates the element,
  including by instance key alone.
- One rule at the engine seam serves the public query path and the coordinator alike;
  the spatial frame engine's restrictions stay no-ops. The other stand-downs are kept
  and pinned on purpose: no value requested, no sample column or region key on the
  table, and a plan that already filters the column, so the analyst's own filter wins.
  No new exception class.

### Decided: a query-axis filter must reach every projection (grilling ticket 03)

- In the data form, a filter on the query axis must reach every projection. A
  projection is reached when it is aligned to the query axis (a metadata column, a
  pinned feature read) or spans both axes (the matrix, a layer, and a `varm` store or a
  reduction over the matrix on a var plan, which the kept positions cut). A ragged
  field, a wide store, or a reduction over either, bound to the other axis, is not
  reached, and the plan is refused at compile with a new `CompileError` message naming
  the projection, its axis, and the query axis, with the remedy "query along the %r
  axis, or project a read the filter reaches". Every projection, not at least one: the
  data form builds several projections into a frame of one-dimensional columns keyed by
  the kept positions, so an unreached column there is a length error or a silent
  misalignment, never a ride-along. AnnData engine only.
- Exempt: a plan with no filter; a plan whose filter is consumed entirely as a
  restriction, which cuts the other axis's rows and the stores bound to it; and the
  no-op predicate, which filters nothing. A var plan carrying an obs restriction and a
  var filter and projecting an `obsm` store is refused, since the restriction is
  consumed first and the remaining var filter reaches nothing.
- The subset-table form keeps AnnData subsetting, documented: it cuts the relation
  along the query axis and other-axis stores ride along whole, as the handler docstring
  already promises; a ragged or wide projection narrows nothing. The mask form is
  untouched.
- A restriction is any conjunct whose compiled mask aligns to the other axis, not only
  an other-axis metadata column: a `varm`-reduced mask cuts var on an obs plan and a
  ragged-reduced mask cuts obs on a var plan, where today both are unchecked and, once
  the wide-reduction item is built, would misindex every read.

### Decided: a bare node at an engine entry point is refused (grilling ticket 04)

- The five selection entry points of each engine, `select_masks`, `select_data`,
  `select_table`, `on_sampleid`, and `on_region`, take a plan only. A bare node, any
  expression that is not a `Select`, raises `QueryPlanTypeError`, a new
  `SidusTypeError` subclass re-exported from the exceptions package, with the message
  `The engine's selection entry points take a plan; got a %r. Build one with select().`
  where `%r` is the node's kind. Nothing wraps a bare node: the front end already reads
  a bare `Where` through the column split as a projection plus a filter, so a
  role-based wrap would give the same node a second meaning, and a grammar-based wrap
  would open a second entry for loose grammar below the layer that owns it.
- The entry points narrow their annotation from `Expr` to `Select` in both engines and
  the `QueryEngine` protocol, and their docstrings stop promising to read any
  expression as a plan; the runtime refusal stays for untyped callers. The undocumented
  path that read a raw mapping into a plan is dropped. `compile` and `execute` keep
  accepting any expression, since the coordinator compiles a bare column to check it
  exists. Both engines follow the rule. The glossary gains **Plan**.

### Decided: the mask form keeps the restricted relation's shape (grilling ticket 05)

- A restriction cuts the relation the plan runs on and vanishes from the plan, so every
  form describes the cut relation. In the mask form, any dimension of a mask that lies
  on the axis opposite the plan's follows the restricted relation: a spanning mask on an
  obs plan loses the var columns a var restriction cut, a spanning mask on a var plan
  loses the obs rows an obs restriction cut, and a `varm`-wide mask on an obs plan is
  the store's shape over the restricted var axis. The flat query-axis mask is untouched.
  A plan whose filter is consumed whole as a restriction returns `None`, since no filter
  remains along the query axis; the no-op predicate stays an all-`True` mask. No
  behaviour changes; the engine protocol's module docstring, the AnnData engine's
  mask-form docstring, the tables handler's mask method, and the public mask function
  state the rule, and the handler stops saying `None` means neither a filter nor the
  sample restricts the rows. Rejected: the engine table's shape with `False` where the
  restriction cut, which would make the mask form the one form describing a relation
  the plan did not run on. The glossary gains **Restriction**. No ADR.

### Decided: a numeric reduction over a masked read takes the identity (grilling ticket 06, ADR 0004)

- `sum`, `mean`, `min`, and `max` over a matrix, layer, or wide store read that an
  earlier subset masked skip every hidden entry, and a row hidden throughout yields the
  operator's identity from the per-operator table the previous spec declares: `0` for
  `sum`, `NaN` for `mean`, `min`, and `max`, promoting an integer result to float. The
  dense reducer fills the identity and returns a plain numpy array, never a masked one,
  so the previous spec's statement for ragged reductions now holds for every numeric
  reduction. One rule at the reducer for every operand shape: per-row identities for a
  spanning read reduced onto the query axis and a wide store reduced onto its axis; the
  identity scalar for a flat operand, such as a pinned feature column, hidden throughout,
  which today reduces to numpy's `masked` constant.
- `count` counts no hidden entry, which the engine already does; it is pinned beside the
  four changed operators, not changed. `any` and `all` are settled by ticket 01.
- Consequences: the data form of a reduction is the same plain array whether or not the
  column is aliased, where today pandas filled `NaN` for an aliased or multi-column
  projection and a bare column returned the masked array; the pairwise comparison sees
  `NaN` for a hidden row, which the three-valued rule reads as missing. The read itself
  stays a masked array under ADR 0002; only its reduction fills. ADR 0004 carries a dated
  paragraph; no glossary term.

### Noted, not built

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
  obs index pinned as the flat mask kind, and its conjunction with a ragged predicate
  pinned to the broadcast the flat-into-ragged case already pins.
- **Three-valued predicates** (prior art: the where-evaluation class on each engine): a
  per-dtype case over nullable integer, string, categorical, and float columns with one
  missing row, pinned to drop that row under `eq`, `ne`, `not_in`, `not(eq)`, and `>`;
  `not` over a conjunction with one missing operand pinned to the Kleene result; `not`
  over a masked-read comparison pinned `False` at every hidden entry; `not` over a
  reduction pinned to invert the reduction's known boolean. Pinned at the AnnData engine
  seam and at the spatial frame engine seam, on pandas and dask frames.
- **Bare node** (prior art: the join-guard cases of the compiler tests): one test per
  engine seam parametrized over the five selection entry points with a bare `Where`,
  asserting `QueryPlanTypeError` with a distinctive part of its message, and the raw
  mapping pinned refused in the same test; `compile` over a bare column pinned to
  still succeed.
- **Unknown sample or region** (prior art: the sample- and region-restriction test
  classes): the uncarried sample pinned to leave the plan unchanged and to log the
  warning, asserted with `caplog` on the package logger against a distinctive part of
  the message; the undeclared region pinned to leave the plan unchanged with nothing
  logged; the remaining stand-downs pinned as they are today.
- **Cross-axis projection** (prior art: the select-evaluation and relation-restriction
  test classes): on a var-axis plan with a var filter, an `obsm` ragged field, an `obsm`
  wide store, and `mean` over the wide store each pinned refused with a distinctive part
  of the new message; the same projections pinned to return the whole store with no
  filter and the restricted store under a sample restriction; the matrix and a `varm`
  store pinned cut along var beside the same filter; the no-op predicate pinned exempt;
  the subset-table form pinned to cut the matrix along var and keep the `obsm` store
  whole. A `varm`-reduced mask on an obs plan pinned to cut the matrix columns as a
  restriction, in the relation-restriction class. The obs-plan mirror with a `varm`
  store pinned refused once.
- **Mask shape after a restriction** (prior art: the relation-restriction test class):
  the spanning mask on a var plan under a sample restriction pinned to the kept rows by
  every var; the `varm`-wide mask on an obs plan under a var restriction pinned to the
  kept var rows by the store's width; a restriction-only plan pinned `None` on both
  axes.
- **Masked reduction** (prior art: the reduction and select-evaluation test classes): on
  a table whose layer an earlier subset masked with one row hidden throughout, `mean`,
  `min`, and `max` over the layer pinned as a plain float array with `NaN` at that row
  and `sum` with `0`; `count` pinned `0` there; a comparison against the reduction pinned
  to leave that row unmatched; a pinned feature column hidden throughout reduced with
  `mean` pinned to the `NaN` scalar; the bare and aliased single-column data forms pinned
  to the same plain array.
- **ADR 0004** carries the selection paragraph and the masked-reduction paragraph; no
  test.

## Out of Scope

- Missing-value semantics on the spatial frame engine, beyond the three-valued rule
  that binds both engines.
- An explicit spelling that selects missing rows (`is_missing`). Under the three-valued
  rule no comparison keeps a missing row; the previous behaviour offered no deliberate
  spelling either, only the categorical `ne` accident. A separate effort owns the
  operator, including its ragged semantics.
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
- The two halves of the axis contract are deliberately asymmetric. A filter on the axis
  opposite the query axis is a restriction: it cuts the relation and vanishes from the
  plan, so a query-axis projection shows no trace of it, which is the existing,
  documented behaviour a sample restriction on a var plan relies on. A filter on the
  query axis is the plan's filter and promises to cut the output, so a projection with
  no dimension on that axis cannot honour it and is refused. Pass-through was rejected
  for the second half because every path it would keep returns what the same plan
  returns without its filter; no ADR, since the trade-off is that thin (ticket 03).
- Ticket 05 was a shape question with no data-correctness consequence; it resolved on
  2026-10-28 with no behaviour change, only documentation and pins, and its rule speaks
  of the relation rather than of which conjunct cut it, so it covers the restrictions
  ticket 03 broadened.
  Tickets 01 to 04 and 06 resolved on 2026-10-28. Ticket 06 was cut on 2026-10-28 from
  a finding the integration review of the previous spec deferred here; it extends ticket
  01's masked-read decision from comparisons to reductions. Its probe found that the
  subset-table form masks a wide store under a wide filter, so the wide reduction meets
  masked reads too and the decision covers it. numpy keeps the mask through a
  reduction with `0` or the dtype's fill sentinel under it, which is the value
  `np.asarray` surfaced.
