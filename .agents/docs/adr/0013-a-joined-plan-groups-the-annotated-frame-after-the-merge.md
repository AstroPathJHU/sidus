# A joined plan groups the annotated frame after the merge

A `groupby` on a joined plan forms its groups on the annotated frame, after the
coordinator has restricted and filtered the annotation relation, checked the grain rule,
and had the frame engine merge it. Table-side keys and reduced fields cross the join as
bare labels, so at the group step every key is a plain column of one relation and the
engines still see join-free sub-plans. The output is a grouped relation, never an
annotated frame, and the grain rule is unchanged: a table with several rows per binding
is a violation grouped or not. Only flat columns take part across the join; a spanning
read, a wide store, or a ragged field on the table side is refused before any read, with
the table-only grouped plan as the remedy. The filter stays split by side, so a scalar
reduction inside it ranges over its own conjunct's restricted relation, and `how` reaches
the grouped result only through the missing labels a `left` join leaves.

Chosen because it gives the clause one meaning on every plan ("group shapes by
phenotype" is a group over the annotated instances), because the grain check keeps its
one place before the merge (ADR 0010), and because every table-side participant is one
column broadcast per partition, which is the only shape the frame side can take at scale
(ADR 0008). Rejected: refusing grouping in every joined plan, which sends the most
expected grouped query to a hand-written two-step; grouping the annotation side by the
binding to annotate from a finer-grain table, which makes the clause mean "reduce then
annotate" on one plan shape and moves the grain check into the group step, and which no
grammar spells (out of scope, not refused); and the reverse broadcast of a frame key into
the annotation relation to allow spanning and ragged reads across the join, which is the
frame computation ADR 0008 rejected (Ben, 2026-11-05).

Amendment (2026-11-10): the table side of a joined grouped plan is read as an ordinary
ungrouped projection, the binding beside each key and reduced field under its label. The
non-flat refusal holds, before any read, and is now the AnnData projection rule that a
projection of several columns holds flat reads and scalars only, covering table-side keys
and operands alike. The remedy its message names is the general one: project the read
alone, or reduce it to one value per row first.
