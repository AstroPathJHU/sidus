# 17: Resolver synthesizes the binding

**What to build:** Resolving a shapes or points element with table-side columns yields
a plan whose Join is complete: every annotation match class proposes a binding, the
shared-key case included, and an explicit join converges on the same resolved shape
with the user's keys kept. A table with no region or instance relationship qualifies
through an explicit join. Ambiguous or missing keys and a contradicted grain assertion
raise at resolution with the fields available and the join-grammar remedy. The handler
still ignores the Join until ticket 18, so today's behavior holds end to end. Spec:
Implementation Decisions → Resolver join synthesis; Testing Decisions seam 5; ADR 0007.

**Blocked by:** 12 (five-field `Join` node).

**Skills:** sidus-dataflow-management, sidus-exceptions, sidus-pytest-conventions

**Status:** ready-for-agent

- [ ] The per-table match helper returns an `AnnotationMatch` (precedence class plus the
      key pair it found); ranking consumes the class with today's six-class precedence
      unchanged; synthesis consumes the winner's pair; a synthesis failure on the winning
      table raises and never falls through to the next-ranked table.
- [ ] Every class proposes a binding: instance-key classes bind `instance_key` to itself;
      table-keys classes bind one shared name, or the compound tuple when the shared names
      equal the frame's two MultiIndex levels, and raise `AMBIGUOUS_KEYS` otherwise.
- [ ] Synthesis runs in the query-binding step right after the table is chosen and stamps
      `table_name` only; the bound plan carries a Join with all four slots plus `how`, a
      missing `left` filled as a Column on the frame key and a missing `right` as a
      table-pinned Column on the annotation key; a user-supplied `right` gets
      `table_name` pinned.
- [ ] Explicit convergence: fill, never override; a user `left_on` must name a field or
      index level of the frame (`LEFT_KEY_MISSING`) and a user `right_on` an obs column or
      obs index level of the winning table (`RIGHT_KEY_MISSING`); the join's right Column
      participates in table-name consistency; join Columns stay out of the projection
      split; an explicit Join whose `right_on` exists on a table's obs qualifies it at a
      new lowest-precedence `EXPLICIT` class with the column-holding check and the
      existing ambiguity error still applied; table targeting receives the join.
- [ ] A user `Column.instance_key` is verified against the table's declared one while the
      table is open and raises `INSTANCE_KEY_MISMATCH` on disagreement; it is never written.
- [ ] No table-side columns resolve to `join=None` even with a `how`; table-side columns
      always yield a Join, default `inner`.
- [ ] `JoinResolutionError`, a `SidusValueError` in the element-lookup exception module and
      exported, with the four cases above; every message names the element, the table,
      the frame's index and column names, the table's `instance_key`, and the remedy as
      join grammar.
- [ ] Tests through element resolution on the annotated-parser test classes, including
      the misaligned fixture: each match class's binding, the compound carve-out, the
      `EXPLICIT` class, fill-never-override, `how` without a table resolving to
      `join=None`, and each error by message; the index-key-only scenario now asserts a
      completed Join bound on the shared key.
- [ ] Docstrings for the match artifact and the parser's binding step; ruff check and
      format pass; targeted pytest nodes pass with warnings as errors.
