# The grouping clause lowers under its own compiler method

Type: build
Status: Done
Blocked by: 03
Skills: sidus-dataflow-management, sidus-pytest-conventions

## What to build

On both engines the grouping clause lowers under the compiler method named for its
node. The method compiles each key, raises the key refusals there, and returns an
artifact that reads the keys by key name over the data it is handed. On the AnnData
engine the refusals are the opposite-axis check by name before the key compiles, then
the block-key and key-dtype rules over the compiled read; on the spatial frame engine
they are the geometry-key and key-dtype rules. The select lowering calls the method
through the ordinary dispatch, so the compiler contract test's visitor descends into the
clause. The keys carry no alias, so the reads are named by field; the group step
relabels the key relation with the projection's labels, which only the plan knows.

The group codes and a ragged key's record counts stay in the group step and are not part
of the clause's artifact. They depend on the rows the filter keeps and, under a ragged
filter, on the records it cuts from each read after the read runs, and they are shared
with every operand. The step calls the clause's artifact over the kept rows, cuts the
reads, numbers the groups once, and hands the codes to each operand. An implementer who
finds the codes drifting into the clause's artifact should stop and re-read the spec's
further notes.

## Acceptance criteria

- [x] Both engines lower the clause under the compiler method named for its node, with
      every key refusal and message unchanged
- [x] The contract test's visitor gains a method for the clause that records the node
      and descends into its keys, and the depth-first expectation gains the clause and
      its key column after the projection
- [x] Both engines' structural pins, that every node kind has a matching method, hold
- [x] The three grouped test classes on the AnnData engine and the frame engine's grouped
      tests stay green unchanged
- [x] The group codes and record counts are computed in the group step, not in the
      clause's artifact
