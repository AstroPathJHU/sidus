# What happens when a plan is restricted to a sample or region the table does not carry?

Type: grilling
Status: resolved
Blocked by: None

## Question

The engine's sample and region restrictions stand down when the requested value is not
among the table's values, and the plan runs unrestricted: asking for sample `"nope"` on a
one-sample table returns every row. The same stand-down happens when the plan already
filters on the sample column, which is deliberate, since the analyst's own filter wins.

Which behaviour should an unknown value have?

- Raise, naming the table, the key column, and the values it carries, so a typo fails
  before any data is read.
- Select nothing, treating the restriction as a filter that matches no row, so a
  multi-table caller can concatenate results without checking each table first.
- Stand down with a warning, keeping today's result but making it visible.

Context for the answer: the public query path resolves the table by sample before it
restricts, so there the restriction is usually redundant; the coordinator restricts per
table and expects the annotation relation for one sample. The answer should say which
caller the behaviour serves, and whether sample and region follow the same rule.

## Comments

### Grilling round 1 (2026-10-28)

Settled:

- **Principle**: the resolver owns which table serves an element and which table a
  public query addresses; the engine never refuses what the resolver chose. A sample id
  the table does not carry may be a typo, or a label the analyst attached to the query,
  and the engine cannot tell which. Rejected: raise (turns a resolver policy into an
  engine error, and breaks the resolver's instance-key match to a table that declares
  other regions); select nothing (hides the same cases behind an empty result).
- **Sample**: the restriction stands down, as today. Whether it also warns is a round-2
  question; the user leans toward leaving the behaviour exactly as it stands.
- **Region**: stands down on every sub-case, with and without a declared region key, and
  is documented as deliberate: no analyst types a region, the coordinator passes the
  element's id, and the resolver's annotation match decides whether a table that
  declares other regions still annotates the element.
- **Callers**: one rule at the engine seam serves the public path and the coordinator
  alike; the spatial frame engine's restrictions stay no-ops.
- **Other stand-downs kept and pinned on purpose**: no value requested, no sample column
  or region key on the table, and a plan that already filters the column (the analyst's
  own filter wins).
- **Not an error**: no new exception class; if anything is emitted it is a warning.

### Grilling round 2 (2026-10-28)

Settled:

- **Warning**: the sample restriction stands down and warns through the package warning
  context, so the line lands in the sidus logger. Region stands down silently. Message
  text fixed by the user: `Sample %r is not among the values of the sample column`.
- **Spec**: user story 12 is reworded to the stand-down contract; the gated item becomes
  decided.
- **Glossary**: no new term; the ticket and spec carry the decision.

## Answer

A restriction to a sample or region the table does not carry stands down, and the plan
runs over the whole table. The resolver owns which table serves an element and which
table a public query addresses; the engine never refuses what the resolver chose, since
an uncarried sample id may be a typo or a label the analyst attached to the query, and
the engine cannot tell which.

- **Sample**: when the table has a sample column, the plan does not filter it, and the
  requested sample is not among the column's values, the restriction stands down and
  warns through the package warning context with the message
  `Sample %r is not among the values of the sample column`. Rejected: raise, which turns
  a resolver policy into an engine error; select nothing, which hides the same cases
  behind an empty result.
- **Region**: stands down silently on every sub-case, whether the table declares no
  region key or declares regions that omit the element. No analyst types a region; the
  coordinator passes the element's id, and the resolver's annotation match already
  decided that the table annotates the element, including by instance key alone.
- **Callers**: one rule at the engine seam serves the public query path and the
  coordinator alike. The spatial frame engine's restrictions stay no-ops.
- **Kept and pinned on purpose**: the other stand-downs, when no value is requested, when
  the table has no sample column or region key, and when the plan already filters the
  column, so the analyst's own filter wins.
- **Not an error**: no new exception class and no glossary term; user story 12 of the
  spec is reworded to this contract.
