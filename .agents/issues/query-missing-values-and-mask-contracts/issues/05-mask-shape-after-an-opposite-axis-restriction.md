# Should the mask form return the engine table's shape after an opposite-axis restriction?

Type: grilling
Status: resolved
Blocked by: None

## Question

When a plan's filter carries a conjunct on the opposite axis, the engine restricts the
relation along that axis first and runs the rest of the plan on the restricted relation.
A flat mask along the query axis keeps its length, so the base contract, positional
along the join axis, holds. A spanning mask or a `varm`-wide mask comes back in the
restricted relation's shape: three variables become one, and a caller applying the mask
to the engine's own matrix gets a shape error rather than a wrong answer.

Should the mask form return a mask in the engine table's shape, `False` in the entries
the restriction removed, or is the restricted shape the contract, documented on the mask
form? The data form already returns the restricted matrix, which is the documented
behaviour for a var conjunct on an obs plan.

## Answer

The restricted relation's shape is the contract, documented; no behaviour changes.
Resolved 2026-10-28 in one grilling round, every recommendation accepted.

- **Restricted shape, documented.** A restriction cuts the relation the plan runs on and
  vanishes from the plan, so every form reads the cut relation: the data form's matrix,
  the subset-table form's table, and the mask form's mask agree about which relation
  they describe. A caller applying the mask to the engine's own matrix gets a shape
  error, never a wrong answer. Rejected: the engine table's shape with `False` where the
  restriction cut, which would make the mask form the one form describing a relation the
  plan did not run on, and would need the kept positions handed back to scatter the
  mask; refusing a spanning or wide mask beside a restriction, which loses a valid
  combination for no correctness gain.
- **One rule for every other-axis dimension.** Any dimension of a mask that lies on the
  axis opposite the plan's follows the restricted relation: the spanning mask's other
  dimension and a wide `varm` store's row dimension on an obs plan alike. A spanning mask
  keeps the matrix's orientation on both plan axes, so on an obs plan a var restriction
  cuts its columns and on a var plan an obs restriction cuts its rows. A `varm`-wide mask
  on an obs plan is the store's shape over the var axis, restricted or not; it was never
  positional along obs. The flat query-axis mask is untouched, since its axis is never
  the restricted one. The rule speaks of the relation, not of which conjunct cut it, so
  it covers the restrictions ticket 03 generalised.
- **A filter consumed whole as a restriction returns `None`.** No filter remains along
  the query axis, and `None` already means that at the engine and in the public mask
  path. Rejected: an all-`True` query-axis mask, which would claim a filter ran where
  none did. The no-op predicate stays an all-`True` mask, as ADR 0011 has it; the two
  are different plans.
- **Documentation seams.** The engine protocol's module docstring, which says a mask is
  positional along the engine's join axis, says instead that it is positional along the
  join axis of the relation the plan runs on, which a restriction has already cut. The
  AnnData engine's mask-form docstring, the tables handler's mask method, and the public
  mask function state the restricted shape and the `None` case. The handler's wording
  that `None` comes back when neither a filter nor the sample restricts the rows is
  wrong for a sample restriction on a var plan, which restricts obs rows and still
  returns `None`; it says `None` when nothing filters along the requested axis.
- **Pins**, in the relation-restriction class at the AnnData engine seam: the spanning
  mask on a var plan under a sample restriction pinned to the kept rows by every var; the
  `varm`-wide mask on an obs plan under a var restriction pinned to the kept var rows by
  the store's width; a restriction-only plan pinned `None` on both axes.
- **Glossary term `Restriction`** added to CONTEXT.md, since tickets 02, 03, and this one,
  the engine code, and a test class all use the word with one meaning that was nowhere
  written down. No ADR: the decision changes no behaviour and reversing it costs a
  docstring and a scatter, so two of the three ADR tests fail, the call ticket 03 made.
