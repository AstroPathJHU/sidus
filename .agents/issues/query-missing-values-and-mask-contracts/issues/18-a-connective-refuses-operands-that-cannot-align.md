# A connective refuses operands that cannot align

Type: build
Status: done
Blocked by: None
Skills: sidus-exceptions, sidus-pytest-conventions, sidus-uv-commands

## What to build

An analyst combines two predicates with `and` or `or` on the AnnData engine, and the
operands do not align: a flat mask whose length is not the ragged operand's row count,
or two dense masks whose shapes cannot broadcast. Today a comparison between two such
reads is refused at compile with the incompatible-comparison error, naming each side's
shape, but the same pair under a connective is checked only when both sides are ragged
(the mixed-source error); any other misaligned pair reaches awkward or numpy and raises
a raw `ValueError` with no sidus message. Reproduced on 2026-10-28 while consolidating
the backend's missing-value handling.

One alignment check serves both the comparison and the connective, so the two paths
refuse the same pairs. Decided 2026-10-28 (see Answer): the connective raises the
mixed-source error it already raises for a ragged pair, since its message ("their
layouts are incompatible; reduce one with an any/all aggregation first") names the
remedy for every misaligned pair; the comparison path keeps its own error, whose message
speaks of comparing. The message names each operand by its column key, or by its
evaluated shape in the comparison error's spelling when the read has no key, and under
three or more operands it names the broadest operand and the first operand that cannot
align with it.

## Acceptance criteria

- [x] A connective over a flat mask whose length is not the ragged operand's row count
      is refused at evaluation with the decided sidus error, never a raw `ValueError`.
- [x] A connective over two dense masks whose shapes cannot broadcast is refused the
      same way.
- [x] The ragged-pair refusal keeps its current error and message; its existing pin
      passes unchanged.
- [x] The comparison path's refusals are unchanged; their existing pins pass.
- [x] The alignment rule is declared once and both paths read it; a connective checks
      every operand against the broadest one, as the broadcast already aligns to it.
- [x] The message names an operand with no column key by its evaluated shape, never
      `None`; the mixed-source format constant is unchanged.
- [x] `uv run ruff check` and `uv run ruff format --check` pass on the changed files, and
      the AnnData backend test module passes.

## Comments

### Facts gathered before the decision round (2026-10-28)

- Both refusals happen at evaluation, not compile: the comparison's pair check runs
  inside the compiled callable once both sides are read, because a ragged layout is only
  known from data. The connective's ragged-pair check runs at the same point. "At
  compile" in the description above is inaccurate; the acceptance criteria are right.
- The comparison error formats each side as `ragged[n]` or `shape (...)`; the
  mixed-source error formats the two operands' column keys. A predicate over a whole
  layer (`col()` with no field) compiles with no column key, so a key-formatted message
  for such an operand would print `None`.
- The comparison path has three pins (dense pair, two ragged layouts, ragged against a
  two-dimensional read) matching "incompatible outputs"; the connective has one pin,
  the ragged pair, matching "different sources". Both match on a message fragment only.
- The frame engine combines pandas masks on one index, so no misaligned pair exists
  there; the rule is AnnData-engine only, and the map's both-engines preference is met
  vacuously.

## Landed (2026-10-28)

`_operands_align` in the AnnData backend is the one rule; the comparison path and
`_LogicalEvaluator.check_alignment` both read it. The connective checks every operand
against the broadest, names the broadest and the first that cannot align, and falls
back to `CompileError.layout_of` for a keyless operand. Pinned through the engine: a
ragged field against a whole-layer mask (two and three operands) and a wide store
against a whole-layer mask. Two facts corrected while building: every compiled read
carries a key today (a whole-layer read's is `A.X`), so the keyless fallback is
type-permitted but not reachable from a plan and has no pin; and a one-dimensional mask
of the wrong length cannot reach a ragged connective, since the mixed-axis check refuses
the only reads of another length, so the reachable "flat" case is the two-dimensional
layer mask.

## Answer

Resolved 2026-10-28 with the user, one round, every recommendation accepted.

1. **Error class.** The connective raises `CompileError` with the existing mixed-source
   message for every misaligned pair: a flat mask whose length is not the ragged
   operand's row count, two dense masks that cannot broadcast, and the ragged pair it
   already refuses. The failure intent is one, two reads whose layouts cannot combine
   under a connective, and the remedy clause is right for all of them. No new exception;
   the comparison path keeps `CompileIncompatibleComparisonError`, whose intent and
   remedy differ. Reusing the comparison error, or adding a shared operands error both
   paths raise, were rejected: the first has the wrong verb and no remedy, the second
   breaks or contorts the comparison pins.
2. **Operand naming.** The message names each operand by its column key; an operand
   with no key (a whole-layer read) is named by its evaluated shape in the comparison
   error's spelling (`shape (4, 3)` or `ragged[4]`). The format constant is unchanged,
   so the ragged pin matches as before; only keyless operands render differently.
3. **N-ary connectives.** Every operand is checked against the broadest operand, which
   is what the broadcast already aligns to, and the message names the broadest operand
   and the first that cannot align with it, so it always names reads the analyst wrote.

Facts the build relies on: both refusals happen at evaluation and stay there, since a
ragged layout is only known from data; the frame engine combines masks on one index and
cannot produce a misaligned pair, so the rule is AnnData-engine only. No glossary term
and no ADR: the choice is reversible and unsurprising once the two messages are read.
