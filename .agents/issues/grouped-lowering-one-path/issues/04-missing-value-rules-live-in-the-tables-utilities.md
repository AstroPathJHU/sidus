# 04: The missing-value rules live in the tables utilities

**Status:** ready-for-agent

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its section "The
missing-value rules move to the tables utilities" holds the decisions this ticket
implements.

## What to build

The four missing-value rules are importable from the tables utilities, without the query
backend. They are the functions that find missing entries, fill them, make chosen entries
missing, and turn a mask into the plain selection it makes. Their names, signatures, and
behaviour do not change, and no query result changes.

Today the rules are defined in the AnnData store module, whose docstring says the
missing-value rule lives there. Only the store and the AnnData backend use them.

After the change the rules are defined in the tables utilities, beside the awkward helpers
the store already imports from there, and the store and the backend import them from
there. The store's module docstring no longer says the rule lives in the store, and the
tables utilities' docstring says it lives there. The rules' test class moves with them to
the tables utilities' tests, unchanged.

The math utilities do not import the rules, now or in the later tickets. ADR-0004 and
ADR-0011 are unchanged: they decide what the rule means, not which module holds it, and
the `is_missing` spelling ADR-0011 names is a query spelling, not this function.

## Blocked by

None (can start immediately)

## Prior art

The awkward helpers in the tables utilities that the store already imports, such as the
one that reads a ragged field and the one that compares two ragged fields' structures.

## Acceptance criteria

- [ ] The four rules are defined in the tables utilities with their names, signatures,
      docstrings, and behaviour unchanged
- [ ] The store and the AnnData backend import the rules from the tables utilities, and
      the store defines and re-exports none of them
- [ ] The store's module docstring no longer says the rule lives there, and the tables
      utilities' module docstring says it does
- [ ] The rules' test class sits in the tables utilities' tests, its cases unchanged
- [ ] The math utilities import none of the rules
- [ ] The query test package and the utilities tests stay green, with no other test
      changed

## Skills

sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation
