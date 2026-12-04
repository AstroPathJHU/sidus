# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`.agents/GLOSSARY.md`**, or
- **`.agents/GLOSSARY-MAP.md`** if it exists: it points at one `GLOSSARY.md` per context. Read each one relevant to the topic.
- **`.agents/docs/adr/`**: read ADRs that touch the area you're about to work in. In multi-context repos, also check `.agents/docs/<context>/adr/` for context-scoped decisions.

If any of these files don't exist, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

This is a single-context repo:

```
/
├── .agents/
│   ├── GLOSSARY.md
│   └── docs/adr/
│       ├── 0001-example-decision.md
│       └── 0002-another-decision.md
└── src/
```

## ADR naming and identity

ADR filenames carry an area prefix after the number: `NNNN-<area>-<slug>.md`
(e.g. `0001-query-sampleid-is-a-loose-label.md`). Use an existing module prefix
(`query`, `elements`, `plotting`, `io`, ...) when the decision is scoped to one
module, or a policy prefix (`testing`, `docs`) for cross-cutting decisions — do
not file a repo-wide policy under a module prefix. The number is the ADR's
identity: reference ADRs by number in prose (`ADR-0005`), never renumber, and
treat slug renames as free.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0007 (event-sourced orders), but worth reopening because…_
