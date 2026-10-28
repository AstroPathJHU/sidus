# May a flat filter on one axis sit beside a ragged or wide projection bound to the other?

Type: grilling
Status: resolved
Blocked by: None

## Question

On a var-axis plan, a flat filter on a var metadata column cuts the matrix along var.
The same filter beside an obs-aligned projection, a ragged field or a dense `obsm`
store, leaves the projection untouched and returns the whole store, since a var mask has
nothing to cut along obs. A flat obs metadata projection on a var-axis plan is already
refused as a cross-axis column, so only the ragged and wide stores pass through.

Should the engine refuse the combination at compile, in the style of the existing
mixed-axis error, or let the projection through as a read the filter does not reach?

- Refuse: a plan whose filter cannot reach its projection is a mistake, and an
  unfiltered store returned from a filtered plan reads as a filtered one.
- Pass through, documented: the filter applies to the axis it names, and a projection on
  the other axis is by definition unaffected, as the subset-table form already behaves
  when it keeps the whole `obsm` store after cutting var.

The answer should also say whether the subset-table form, which today keeps the store
and cuts the matrix, follows the same rule as the data form.

## Comments

### Grilling round 1 (2026-10-28)

Settled:

- **Data form refuses at compile.** A filter on the query axis must reach every
  projection. A projection is reached when it is aligned to the query axis (a metadata
  column, a pinned feature read) or spans both axes (the matrix, a layer). A ragged
  field, a wide store, or a reduction over either, all bound to the other axis, is not
  reached, and the plan is refused. Rejected: pass through documented, which hands back an
  unfiltered store from a filtered plan with no trace of the filter in the output, against
  the handler's promise that projected values are aligned to the axis and restricted by
  the filter. AnnData engine only; the spatial frame engine has one axis.
- **Subset-table form keeps AnnData subsetting, documented.** The table form cuts the
  relation along the query axis and other-axis stores ride along whole; a ragged or wide
  projection narrows nothing. The refusal is a data-form check, where the existing
  filter-versus-projection checks live, and the cut is visible in the table's shape.
- **Restriction generalised.** A conjunct whose compiled mask aligns to the other axis
  restricts the relation, whatever it reads, not only an other-axis metadata column: a
  `varm`-reduced mask cuts var on an obs plan, a ragged-reduced mask cuts obs on a var
  plan. One contract: a filter on the query axis cuts the output, a filter on the other
  axis cuts the relation. Rejected: refusing non-metadata other-axis masks; deferring.
- **Error posture.** A new `CompileError` message naming the projection, its axis, and the
  query axis, with the remedy "query along the %r axis, or project a read the filter
  reaches". The build ticket loads `sidus-exceptions` and names the constant.

### Grilling rounds 2 and 3 (2026-10-28)

Settled:

- **No glossary term.** The ticket and spec carry the rule.
- **Every projection must be reached**, not at least one. The enumeration for a
  var-axis plan with a var filter in the data form: a var metadata column, a pinned obs
  row read, the matrix or a layer, a `varm` store, and a reduction over the matrix or a
  `varm` store are reached and unchanged; an `obsm` ragged field, an `obsm` wide store,
  and a reduction over either are inert today and refused, losing nothing since the
  same plan without the filter returns the same store. A two-dimensional or ragged read
  beside another projection already raises a library error and is untouched. A
  one-dimensional obs-bound reduction beside a var-aligned column in one frame, which
  today raises a pandas length error or silently misaligns when the lengths match, is
  refused with the cross-axis message; that is the one case the wording decides.
  Rejected: at least one projection reached, which leaves the misaligned frame to
  pandas.
- **Exempt from the check**: a plan with no filter; a plan whose filter is consumed
  entirely as a restriction, since the restriction cuts the other axis's rows and the
  stores bound to it; and the no-op predicate, which filters nothing and so has nothing
  to reach, as ADR 0011 treats it.
- **Consequence stated**: a var plan carrying both an obs restriction and a var filter,
  projecting an `obsm` store, is refused; the restriction is consumed first and the
  remaining var filter reaches nothing. The analyst drops the var conjunct.
- **Corrected during grilling**: the "ride-along" path (matrix cut, embedding whole) was
  offered as a path refusal would lose; it does not exist in the data form, where several
  projections build a frame of one-dimensional columns, and it lives in the table form,
  which the round-1 decision keeps.

## Answer

A filter on the query axis cuts the output, so in the data form it must reach every
projection; a filter on the other axis cuts the relation, whatever it reads. The
AnnData engine only, since the spatial frame engine has one axis.

- **Data form refuses at compile.** A projection is reached when it is aligned to the
  query axis (a metadata column, a pinned feature read) or spans both axes (the matrix,
  a layer, and a `varm` store or a reduction over the matrix on a var plan, which the
  kept positions cut). A ragged field, a wide store, or a reduction over either, bound
  to the other axis, is not reached, and a plan whose query-axis filter leaves any
  projection unreached is refused with a new `CompileError` message naming the
  projection, its axis, and the query axis, with the remedy "query along the %r axis,
  or project a read the filter reaches". Every projection, not at least one: the data
  form assembles several projections into a frame of one-dimensional columns keyed by
  the kept positions, so an unreached column there is a pandas length error or a silent
  misalignment, never a ride-along. Rejected: pass through documented, which hands back
  an unfiltered store from a filtered plan with no trace of the filter in the output,
  against the handler's promise that projected values are aligned to the axis and
  restricted by the filter.
- **Exempt.** A plan with no filter; a plan whose filter is consumed entirely as a
  restriction, since the restriction cuts the other axis's rows and the stores bound to
  it; and the no-op predicate, which filters nothing and has nothing to reach, as ADR
  0011 treats it. A var plan carrying both an obs restriction and a var filter and
  projecting an `obsm` store is refused: the restriction is consumed first and the
  remaining var filter reaches nothing.
- **Subset-table form keeps AnnData subsetting, documented.** The table form cuts the
  relation along the query axis and other-axis stores ride along whole, as the handler
  docstring already promises; a ragged or wide projection narrows nothing. The reach
  check is a data-form check, where the existing filter-versus-projection checks live.
  The mask form is untouched, since it has no projection.
- **Restriction generalised.** A conjunct whose compiled mask aligns to the other axis
  restricts the relation, not only an other-axis metadata column: a `varm`-reduced mask
  cuts var on an obs plan, a ragged-reduced mask cuts obs on a var plan. Both are
  unchecked today and would misindex every read once the wide-reduction item is built.
  Rejected: refusing non-metadata other-axis masks; deferring to a later ticket.
- **Nothing lost.** Every refused path returns today exactly what the same plan returns
  without its filter; a two-dimensional or ragged read beside another projection already
  raises a library error and is untouched.
- **No glossary term, no ADR.** The ticket and spec carry the rule; the spec's Further
  Notes state the asymmetry between the two halves and why. The build ticket loads
  `sidus-exceptions` and names the error constant.
