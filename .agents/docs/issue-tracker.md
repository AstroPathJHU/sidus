# Issue tracker: Local Markdown

Issues and specs for this repo live as markdown files in `.agents/issues/`.

## Conventions

- **Create an issue**: One feature per directory: `.agents/issues/<feature-slug>/issues`. The spec is `.agents/issues/<feature-slug>/spec.md`. Implementation issues are one file per ticket at  `.agents/issues/<feature-slug>/issues/<NN>-<slug>.md`, numbered from `01`, never a single combined tickets file.
- **Comment on an issue**: Comments and conversation history append to the bottom of the file under a `## Comments` heading
- **Triage state**: is recorded as a `Status:` line near the top of each spec or ticket (see `triage-labels.md` for the role strings)
- **Close**: Closing a spec or ticket updates the triage state to `Done`.
- **Blocking**: a `Blocked by` section in the ticket. A ticket is unblocked when every file it lists is `Done`.

## When a skill says "publish to the issue tracker"

Create a new file under `.agents/issues/<feature-slug>/` (creating the directory if needed).

## When a skill says "fetch the relevant ticket"

Read the file at the referenced path. The user will normally pass the path or the issue number directly.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a file with one **child** file per ticket.

- **Map**: `.agents/issues/<effort>/map.md` (the Notes / Decisions-so-far / Fog body).
- **Child ticket**: `.agents/issues/<effort>/issues/NN-<slug>.md`, numbered from `01`, with the question in the body. A `wayfinder:` line records the ticket type (`research`/`prototype`/`grilling`/`task`); a `Status:` line records `claimed`/`resolved`.
- **Blocking**: a `**Blocked by:** NN, NN` line near the top. A ticket is unblocked when every file it lists is `resolved`.
- **Frontier**: scan `.agents/issues/<effort>/issues` for files that are open, unblocked, and unclaimed; first by number wins. A ticket does not have a `Status` line until it is claimed.
- **Claim**: set `Status: claimed` and save before any work.
- **Resolve**: append the answer under an ## Answer heading, set `Status: resolved`, then append a context pointer (gist + link) to the map's Decisions-so-far in map.md.