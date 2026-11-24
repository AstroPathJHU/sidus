# 01: A wide grouped relation is assembled in one construction

**Status:** Done

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its section "The
grouped relation is assembled once" holds the decisions this ticket implements.

## What to build

A grouped plan whose block has more than 100 columns returns its grouped relation with no
pandas performance warning, and so does a plan with an explicit group sequence over that
many reduced columns, on either engine. Every grouped relation's rows, columns, order,
dtypes, and identities are unchanged.

Today the AnnData group step assigns the block's reduced columns to the key relation as a
two-dimensional array under a list of new column names, and the finishing step in the
shared group-step module writes each reduced column of a listed plan in a loop. In pandas
3.0.5 both insert one column per name, and pandas raises a performance warning once a
frame holds more than 100 blocks that are not extension arrays. The test suite turns
warnings into errors.

That behaviour was read from the pandas source and has not been run. Start with the two
failing tests below. If a test does not fail on the current code, the reading is wrong
for that site: leave that site's source unchanged and record what the test showed in a
comment on this ticket.

After the change the group step collects each operand's reduced columns under their names,
builds the reduced part of the relation once, and joins it to the key relation. The
finishing step builds a listed plan's reduced columns in one construction.

The tables for these tests need many features and few rows. The testing package's table
builder allocates dense pairwise arrays by default, the square of the row count and the
square of the feature count, so keep both small enough for that: a few rows and a few
hundred features.

## Blocked by

None (can start immediately)

## Prior art

The select evaluator's projection of several columns, which reads every column and builds
its frame in one construction.

## Acceptance criteria

- [x] A test at the AnnData engine's data form groups a block of more than 100 columns and
      fails on the current code with the pandas performance warning, before any source
      changes
- [x] A test of the finishing step finishes an explicit group sequence over a relation
      with more than 100 reduced columns, an absent listed group taking each column's
      identity, and fails the same way before any source changes
- [x] Both tests pass after the change, with no warning filter added anywhere
- [x] The expected values in both tests come from worked arithmetic over the fixture, not
      from running the code
- [x] The group step builds the reduced part of the grouped relation in one construction,
      and the finishing step builds a listed plan's reduced columns in one construction
- [x] The grouped test classes on both engines and the coordinator's joined grouped tests
      stay green unchanged
- [x] For a test that does not fail on the current code, that site's source is unchanged
      and a comment on this ticket records what the test showed

## Skills

tdd, sidus-pytest-conventions, sidus-dataflow-management, sidus-documentation

## Comments

- Both red checks confirmed the pandas reading: before the source change, the AnnData test
  raised `PerformanceWarning` in the group step's block assignment and the finishing-step
  test raised it in the per-column loop, both at the 101st column. Both sites changed.
- The AnnData red check first failed on an unrelated refusal: at b4fbde8b `_as_select`
  refused every grouped plan, the data form included. Ben fixed that in `_base.py` before
  the work resumed; it lands in the same commit.
- `TablesHandler` calls a missing `_table_query` (`handlers/_tables.py`), which fails three
  handler query tests independent of this ticket. Not fixed here.
