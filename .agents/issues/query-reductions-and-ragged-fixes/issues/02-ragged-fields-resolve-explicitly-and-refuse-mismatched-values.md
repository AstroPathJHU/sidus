# Ragged fields resolve with an explicit store key and refuse mismatched values at compile time

Type: build
Status: ready-for-agent
Blocked by: None
Skills: sidus-dataflow-management, sidus-exceptions, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands

## What to build

An analyst names a ragged field with its store, `col("airr:locus", table_key="obsm")`, and
it resolves to the same field as `col("airr:locus")`: an explicit table key tests the
column key against that store as a whole and then, when it carries a colon, by its
prefix, the order the bare route already uses, and a key that resolves by neither raises
the existing resolution error. The same analyst writes `where("airr:clone_id", "0")`
against an integer field, or `where("airr:clone_id", ["0", "1"], "in")`, or
`where("airr:locus", [0], "in")` against a string field, or `where("score", "x", "ne")`
against a flat integer column, and the plan is refused when it compiles with a new compile error case naming the field, the field's kind, and the
offending value's kind, in the style of the existing compile error cases. The field's
kind comes from the resolved data's type, a ragged field from its awkward primitive, a
flat column from its numpy or pandas dtype, a categorical from its categories; the
value's kind is string or numeric, a boolean counting as numeric; a membership list is
checked value by value. The rule covers ragged and flat fields and every comparison and
membership operator, for literal values only; a value that is itself an expression keeps
going through the pairwise path. A matching kind compiles and evaluates as today, so
string membership on a string ragged field and numeric membership on a numeric one are
unchanged.

## Acceptance criteria

- [ ] `_verify_table_key` resolves a colon path with an explicit `obsm` key to `obsm`,
      pinned at the table-key resolution seam beside the bare-path case, which keeps
      resolving.
- [ ] A new compile error case exists in the query exceptions, with a message naming the
      field, the field's kind, and the value's kind.
- [ ] On the AnnData engine the mismatch raises that compile error at compile time,
      parametrized over a string against a ragged integer field, a number against a
      ragged string field, a string against a flat integer column, and a number against
      a flat string column, for an equality operator and a membership operator; a
      matching kind still compiles and evaluates with the same values as before.
- [ ] No bare `AssertionError` or numpy `TypeError` escapes for these inputs, string
      membership against a numeric field no longer returns the field as its mask, and a
      flat mismatch no longer yields the quiet all-`False` (`eq`, `in`) or all-`True`
      (`ne`, `not_in`) mask it yields today.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on the changed files, and
      the AnnData backend and utils table test modules pass.
