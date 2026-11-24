# 18: Shared element labels and the sample-prefixed table name

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Elements,
defaults, and element labels" and "Constants, exceptions, warnings, exports" hold the
decisions this ticket implements. Ticket numbers below 18 that the spec cites are the map's
decision tickets, which carry the reasoning.

## What to build

A prefactor. Two shared pieces every xenium element ticket relies on land first, so those
tickets only use them. No loader behaviour changes here.

The shared sidus constants gain the four element labels they lack, beside the existing cells
boundaries label: `cells_labels`, `nucleus_boundaries`, `nucleus_labels`, and `transcripts`.
The xenium constants keep their own copies for now; ticket 20 removes them together with the
old loader body that reads them.

The shared table-rename utility gains a `sample_label` keyword. Off, the default, it behaves
exactly as today and names a table `<id>_<datatype>`, so the Visium loader is untouched. On,
the table ends up named `sampleid_<id>_<datatype>` and carries the same sidus attrs the
utility writes today.

## Blocked by

None (can start immediately).

## Prior art

`sidus_element_label` with `sample_label=True`, which already builds the prefixed form the
utility needs. The AstroPath loader's `sampleid_<id>_mIF` table is the name shape to match.

## Acceptance criteria

- [ ] The shared sidus constants hold `cells_labels`, `nucleus_boundaries`, `nucleus_labels`,
      and `transcripts`, with the values the glossary's *element label* entry lists
- [ ] With `sample_label` on, the table-rename utility leaves the table under
      `sampleid_<id>_<datatype>` with the sidus attrs written as before
- [ ] With the keyword left at its default, every existing caller gets the result it gets
      today; the Visium loader tests and the existing table-rename tests pass unchanged
- [ ] One case added to the existing table-rename tests pins the keyword, and no other test
      is added
- [ ] The utility's docstring states the keyword and its default

## Skills

sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, tdd
