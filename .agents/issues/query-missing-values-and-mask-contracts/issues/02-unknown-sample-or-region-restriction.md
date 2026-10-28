# What happens when a plan is restricted to a sample or region the table does not carry?

Type: grilling
Status: open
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
