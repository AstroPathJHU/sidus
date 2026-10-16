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

**Status:** done

- [x] The per-table match helper returns an `AnnotationMatch` (precedence class plus the
      key pair it found); ranking consumes the class with today's six-class precedence
      unchanged; synthesis consumes the winner's pair; a synthesis failure on the winning
      table raises and never falls through to the next-ranked table.
- [x] Every class proposes a binding: instance-key classes bind `instance_key` to itself;
      table-keys classes bind one shared name, or the compound tuple when the shared names
      equal the frame's two MultiIndex levels, and raise `AMBIGUOUS_KEYS` otherwise.
- [x] Synthesis runs in the query-binding step right after the table is chosen and stamps
      `table_name` only; the bound plan carries a Join with all four slots plus `how`, a
      missing `left` filled as a Column on the frame key and a missing `right` as a
      table-pinned Column on the annotation key; a user-supplied `right` gets
      `table_name` pinned.
- [x] Explicit convergence: fill, never override; a user `left_on` must name a field or
      index level of the frame (`LEFT_KEY_MISSING`) and a user `right_on` an obs column or
      obs index level of the winning table (`RIGHT_KEY_MISSING`); the join's right Column
      participates in table-name consistency; join Columns stay out of the projection
      split; an explicit Join whose `right_on` exists on a table's obs qualifies it at a
      new lowest-precedence `EXPLICIT` class with the column-holding check and the
      existing ambiguity error still applied; table targeting receives the join.
- [x] A user `Column.instance_key` is verified against the table's declared one while the
      table is open and raises `INSTANCE_KEY_MISMATCH` on disagreement; it is never written.
- [x] No table-side columns resolve to `join=None` even with a `how`; table-side columns
      always yield a Join, default `inner`.
- [x] `JoinResolutionError`, a `SidusValueError` in the element-lookup exception module and
      exported, with the four cases above; every message names the element, the table,
      the frame's index and column names, the table's `instance_key`, and the remedy as
      join grammar.
- [x] Tests through element resolution on the annotated-parser test classes, including
      the misaligned fixture: each match class's binding, the compound carve-out, the
      `EXPLICIT` class, fill-never-override, `how` without a table resolving to
      `join=None`, and each error by message; the index-key-only scenario now asserts a
      completed Join bound on the shared key.
- [x] Docstrings for the match artifact and the parser's binding step; ruff check and
      format pass; targeted pytest nodes pass with warnings as errors.

## Comments

### Landing note (ticket 17)

Implemented in `src/sidus/tools/elements/_request_parsers.py` (`AnnotationMatch`,
`_check_region_table_keys`, `_get_annotation_target_from_tables`, `_synthesize_join`
(with `_check_grain_assertions`, `_derive_join_keys`, `_check_key_names`, `_join_error`),
`_shared_binding`, the binding branch of `_parse_queries`) and
`JoinResolutionError` in `src/sidus/logging/exceptions/_element_lookup.py` (exported).
Tests in `tests/tools/elements/test__request_parsers.py`. Behaviours and owning nodes:

- Each match class proposes its binding: `TestAnnotatedParserJoin::test_join_is_bound_on_the_found_key_when_the_table_matches`
  (six cases, one per inferred class).
- Compound carve-out: `TestAnnotatedParserJoin::test_join_is_compound_when_the_shared_names_are_the_two_index_levels`.
- `AMBIGUOUS_KEYS`, with the full context message: `TestAnnotatedParserJoin::test_error_names_element_table_frame_and_remedy_when_shared_keys_are_ambiguous`.
- `LEFT_KEY_MISSING`, `RIGHT_KEY_MISSING`, `INSTANCE_KEY_MISMATCH`: `TestAnnotatedParserJoin::test_join_raises_when_a_key_or_grain_assertion_contradicts_the_data`;
  a matching assertion is kept and never written: `test_instance_key_assertion_is_kept_when_it_is_the_declared_grain`.
- Fill, never override: `test_user_values_win_when_the_join_is_explicit`,
  `test_missing_side_is_filled_from_the_match_when_one_key_is_given`,
  `test_policy_only_join_is_completed_when_table_columns_are_requested`.
- Table-side columns <=> Join: `test_join_is_dropped_when_no_column_is_table_side`; join
  columns outside the projection split: `test_join_column_is_not_a_table_side_column_when_the_element_lacks_its_field`;
  table-name consistency walks the join: `test_table_name_is_inconsistent_when_the_join_pins_another_table`.
- Misaligned fixture (`TestAnnotatedParserMisaligned`): the index-key-only scenario now
  asserts the completed Join (`test_join_binds_on_the_shared_key_when_only_the_index_key_matches`);
  `EXPLICIT` qualification, non-qualification, mirroring, ambiguity across explicit tables,
  and no fall-through from a failing winner (`test_explicit_join_*`, `test_explicit_key_is_mirrored_*`,
  `test_several_explicit_tables_*`, `test_winning_table_failure_raises_*`).

Readings where the ticket and spec were silent:

- `AnnotationMatch(order, keys)`: `keys` is the shared names both sides use (the instance
  key for instance-key classes, the frame's index names the obs also holds for table-keys
  classes, empty for `EXPLICIT`). Whether several shared names are ambiguous is decided at
  synthesis, so a non-winning table never raises.
- A binding key given on one side only is filled on the other from the match (fill, never
  override); an `EXPLICIT` match has no keys, so its one given side is mirrored and verified
  against both relations, so a frame lacking the name raises `LEFT_KEY_MISSING` (kept as the
  decided behaviour, 2026-10-16). An arity
  mismatch between a user key and a derived one surfaces as the `Join` validator's error.
- A compound `_on` names its side's projection by its first component
  (`Column(field=left_on[0])`), since a `Column` names one column and the node validator
  accepts membership.
- The compound carve-out requires exactly two index levels; the spec's "two MultiIndex
  levels" is read literally, so a three-level frame sharing all three names is ambiguous.
- The explicit-class `right_on` check accepts a tuple when every component is an obs column
  or obs index level; `Column.instance_key` assertions are checked on the table-side
  columns and the join's right side, against the declared key or `(region_key, instance_key)`
  as the coordinator does.
- The join clause is walked in `_validate_table_name_consistency` for the whole join (left
  as well as right), so a table-pinned `left` also participates; the coordinator still
  refuses it as a side-contract violation.
- With no table-side columns an existing Join (policy-only or full) is dropped, so the plan
  is join-free; an element with no fields at all returns before reaching this step, as before.

Code review changes (2026-10-16): `_synthesize_join` is split into `_check_grain_assertions`,
`_derive_join_keys`, `_check_key_names` and a `_join_error` builder, with error precedence
unchanged (assertions, then derivation, then key existence); `AnnotationMatch` documents
`Attributes:`; the compound-key size is `QueryCONST.COMPOUND_KEY_SIZE`; the str-or-tuple
conversion is `_as_list`, the private `_as_names` is deleted. The one-sided explicit key is
recorded in the spec as kept. Test node renamed:
`TestAnnotatedParserMisaligned::test_explicit_join_qualifies_a_table_when_it_has_no_other_relationship`
(covered by the `test_explicit_join_*` entry above).
