# 31: A project of xenium samples from `samples.csv`

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Project loading
and `samples.csv`" holds the decisions this ticket implements, with the allow-list under
"Paths class and public keywords", the docs under "Public documentation facts", and the
tests under "Testing Decisions" (the project seam). Ticket numbers below 18 that the spec
cites are the map's decision tickets.

## What to build

`io.load_project` with `modality="xenium"` loads a project of xenium samples, and every
loader keyword can be a `samples.csv` column. A column may mix paths, bools, and empty
cells, and a mapping keyword is a JSON cell.

**Before starting, a check for Ben.** The cell rules land in the base project class and so
reach every modality and any subclass. Whether circuss or zenix subclass that class, and
would see rule 1, could not be checked: neither repository was on the machine. Ben confirms
this before the rules land.

**The csv cell rules,** applied where the base project class reads `samples.csv`, to every
column and every modality:

1. An empty cell drops that key for that sample, so the loader default applies.
2. A column whose name ends in `_kwargs` or `_kwargs_io` holds a JSON object, parsed into a
   mapping.
3. In any other column, a text cell equal to `true` or `false`, ignoring case and
   surrounding spaces, becomes a bool.
4. Everything else passes as pandas read it. `0` and `1` stay integers.

**The refusal.** `SamplesCsvError`, a `SidusValueError` beside the other path exceptions,
with one message naming the sample id and the column. It is raised when a rule-2 cell does
not parse as a JSON object.

**The allow-list** for xenium becomes the spec's list. `h5ad_file` stays off it.

**Left alone.** A mapping passed as a `load_project` keyword still reaches every sample
through the existing mechanism: not refused, documented, or tested. The table concatenation
behind `merge_tables` is not changed; the failures the spec lists under Out of Scope stay.

**Docs.** The `samples.csv` page states the four rules with one example row showing a quoted
JSON cell. The `load_project` docstring gains one sentence on them. The description of the
samples csv path argument states the premise that every sample holds its own data, so
anything that differs by sample is a value in that sample's row. No docs build.

## Blocked by

- 24: Cells and nucleus label images. The csv test reads a label image's level count from a
  JSON `labels_models_kwargs` cell.
- 27: The cells table from its three files. The merge test needs two default samples with
  their tables.

## Prior art

The Visium project loading tests: a class fixture builds the samples and a test writes its
csv inline. The path exceptions module for where `SamplesCsvError` sits and how it is
re-exported.

## Acceptance criteria

- [ ] Ben has confirmed whether circuss or zenix subclass the base project class, and the
      answer is recorded in this ticket's comments
- [ ] An empty cell leaves the loader's default in force for that sample
- [ ] A `_kwargs` or `_kwargs_io` cell holding a JSON object reaches the loader as a mapping
- [ ] A `true` or `false` text cell, in any case and with surrounding spaces, reaches the
      loader as a bool, so a column may mix paths and bools
- [ ] A rule-2 cell that does not parse as a JSON object raises `SamplesCsvError`, matched on
      a short message fragment
- [ ] `SamplesCsvError` is re-exported from the public exceptions package
- [ ] The xenium allow-list equals the spec's list
- [ ] Three tests in a new xenium class of the project loading test module, through
      `io.load_project`, on two samples a class fixture builds from `create_xenium_sample`,
      each test writing its csv inline: a csv row becomes loader keywords (a column mixing a
      path and `False`, an empty cell, a JSON `labels_models_kwargs` cell, asserted by which
      elements each sample holds and by the label image's level count); the unparsable JSON
      cell; `merge_tables=True` on two default samples giving a merged table whose region
      lists both samples' cell boundaries
- [ ] No project builder is added to the testing package
- [ ] The existing Visium and AstroPath project tests pass unchanged
- [ ] The three docs pieces state what is listed above

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-exceptions
