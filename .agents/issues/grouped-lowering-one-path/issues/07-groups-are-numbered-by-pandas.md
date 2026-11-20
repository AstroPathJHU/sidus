# 07: The groups are numbered by pandas

**Status:** ready-for-agent

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its section "The
groups are numbered by pandas" holds the decisions this ticket implements.

## What to build

The AnnData group step numbers its groups with the pandas grouping the frame engine
already uses, so both engines share one meaning of a row whose key is missing, and the
group evaluator no longer owns the numbering. Every grouped relation is unchanged.

Today a hand-written function on the group evaluator numbers the groups from the key
reads and returns each row's group code with the key relation, and one test calls it
directly.

After the change the step numbers the groups with pandas' own group numbering over a
frame of the key reads: groups in first-seen order, only observed categories, and a row
with any key missing naming no group. The key relation is each group's first row in code
order, each key column keeping its source dtype and its categories.

The condition is that the three grouped test classes on the AnnData engine stay green
unchanged. The replacement was checked on pandas 3.0.5 for three key shapes only: a
composite of a categorical and an integer key with one missing component, a nullable
integer key, and a nullable string key. The codes, the order, the categories, and the
dtypes matched, with a missing key numbered `NaN` where the function gives `-1`.

If any grouped engine test would have to change, take the fallback instead: keep the
function unchanged, move it to the general utilities module with its direct test, and
record in a comment on this ticket which test would have changed and how.

Two details the replacement has to hold. A key read by the axis index's name arrives as a
series indexed by the kept positions, and it groups by its values. Under a ragged key
every key read arrives at record grain as a nullable array.

One behaviour the direct test holds has no engine test today: composite keys take
first-seen order when the plan asks for it. Add that engine case first, with its expected
rows worked from the fixture, and confirm it passes on the current code before changing
any source.

## Blocked by

- 02: The group step runs on the group evaluator. The numbering is replaced in the step
  that ticket moves there.

## Prior art

The frame engine's group step, which drops the rows whose key is missing and groups its
participants with pandas in first-seen order over observed categories.

## Acceptance criteria

- [ ] An engine case pins composite keys in first-seen order, with expected rows worked
      from the fixture, and passes on the current code before any source changes
- [ ] The group step numbers its groups with pandas' group numbering, and the key relation
      keeps each key's source dtype and categories; or the fallback is taken and a comment
      on this ticket records which test would have changed
- [ ] No grouped engine test is changed to make the replacement pass
- [ ] The group evaluator no longer holds the numbering function, under either outcome
- [ ] The function's direct test is deleted when pandas replaces it, or moves with the
      function to the general utilities' tests under the fallback
- [ ] The three grouped test classes on the AnnData engine stay green, unchanged apart
      from the added case, including the composite-key, missing-key, unseen-category, and
      ragged-key cases

## Skills

sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation
