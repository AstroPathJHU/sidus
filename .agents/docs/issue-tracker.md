# Issue tracker: Local Markdown

Issues and specs for this repo live as markdown files in `.agents/issues/`.

## Conventions

- One feature per directory: `.agents/issues/<feature-slug>/`
- The spec is `.agents/issues/<feature-slug>/spec.md`
- Implementation issues are one file per ticket at `.agents/issues/<feature-slug>/issues/<NN>-<slug>.md`, numbered from `01`, never a single combined tickets file
- Triage state is recorded as a `Status:` line near the top of each issue file (see `triage-labels.md` for the role strings)
- Comments and conversation history append to the bottom of the file under a `## Comments` heading

## When a skill says "publish to the issue tracker"

Create a new file under `.agents/issues/<feature-slug>/` (creating the directory if needed).

## When a skill says "fetch the relevant ticket"

Read the file at the referenced path. The user will normally pass the path or the issue number directly.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a file with one **child** file per ticket.

- **Map**: `.agents/issues/<effort>/map.md` (the Notes / Decisions-so-far / Fog body).
- **Child ticket**: `.agents/issues/<effort>/issues/NN-<slug>.md`, numbered from `01`, with the question in the body. A `Type:` line records the ticket type (`research`/`prototype`/`grilling`/`task`); a `Status:` line records `claimed`/`resolved`.
- **Blocking**: a `Blocked by: NN, NN` line near the top. A ticket is unblocked when every file it lists is `resolved`.
- **Frontier**: scan `.agents/issues/<effort>/issues/` for files that are open, unblocked, and unclaimed; first by number wins.
- **Claim**: set `Status: claimed` and save before any work.
- **Resolve**: append the answer under an `## Answer` heading and set `Status: resolved`. Re-read `map.md` immediately before writing to it and insert at an anchor rather than overwriting from a copy loaded earlier; re-scan sibling `Status:` lines for concurrent claims and resolutions before writing cross-ticket notes. Then append a context pointer link to the map's Decisions-so-far. A constraint on another ticket goes in the map's Notes as a dated `Standing decision (ticket NN, date)` bullet naming the target, never into the target's file.
- **Amend**: when a resolution changes a resolved ticket's answer, append a dated comment under that ticket's `## Comments` linking the amending ticket; the original `## Answer` stays as written.

## Landing operations

Used by `/orchestrate-spec`. The integration branch lands entirely inside the local repository: nothing is pushed and no GitHub PR is opened.

- **Open**: nothing beyond the integration branch itself.
- **Land**: merge the integration branch into the landing branch as a single unit, set `Status: done` on the spec issue and every ticket, then delete the integration branch.
