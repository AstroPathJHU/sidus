# Issue tracker: Local Markdown

Issues and specs for this repo live as markdown files in `.agents/issues/`.

## Conventions

- One feature per directory: `.agents/issues/<feature-slug>/`
- The spec is `.agents/issues/<feature-slug>/spec.md`, in the spec format below
- Tickets are one file per ticket at `.agents/issues/<feature-slug>/issues/<NN>-<slug>.md`, numbered from `01`, never a single combined tickets file. Every ticket opens with the ticket header below; its `Type:` line tells a build ticket from a wayfinder decision ticket, so the two kinds can share one directory and one number sequence
- Triage state is recorded as the `Status:` line in each spec and ticket header (see `triage-labels.md` for the role strings)
- Comments and conversation history append to the bottom of the file under a `## Comments` heading
- Spec and ticket bodies record behaviour and decisions, not file paths or code snippets, which go stale fast. The exception is a snippet a prototype produced that encodes a decision more precisely than prose can (state machine, reducer, schema, type shape): inline it trimmed to the decision-rich parts and note that it came from a prototype
- A ticket's landing note names the behaviour landed and the owning test node; helper names are optional, since refactors rename them and a closure review verifies the contract

## When a skill says "publish to the issue tracker"

Create a new file under `.agents/issues/<feature-slug>/` (creating the directory if needed).

## When a skill says "fetch the relevant ticket"

Read the file at the referenced path. The user will normally pass the path or the issue number directly.

## Spec format

Written by `to-spec`. `spec.md` opens with a title and a `Status:` line, then these sections in order:

```markdown
# <Spec title>

Status: ready-for-agent

## Problem Statement

The problem the user is facing, from the user's perspective.

## Solution

The solution to the problem, from the user's perspective.

## User Stories

A long, numbered list covering every aspect of the feature, each written
"As an <actor>, I want <a feature>, so that <benefit>".

## Implementation Decisions

The decisions made: modules built or modified and their interfaces, architectural
decisions, schema changes, API contracts, specific interactions, and technical
clarifications from the developer.

## Testing Decisions

What makes a good test here (external behaviour through the seam that owns it, not
implementation details), which modules are tested, and prior art for the tests.

## Out of Scope

What this spec rules out.

## Further Notes

Anything else about the feature.
```

## Ticket header

Every ticket opens with its title, the name sessions refer to it by (the number lives in the filename), then a block of `Key: value` lines:

```markdown
# <Ticket title>

Type: <build | research | prototype | grilling | task>
Status: <a triage role; open, claimed, or resolved for a decision ticket>
Blocked by: <NN, NN, or None>
Skills: <repository skills the implementer loads; build tickets only>
```

`build` marks a tracer-bullet ticket from `to-tickets`; the other four are wayfinder decision-ticket types. A ticket is unblocked when every ticket it lists is `resolved` or `done`.

## Build ticket format

Written by `to-tickets`; `/implement` and `/orchestrate-spec` read it. After the header, with `Status: ready-for-agent` at publish and `done` when landed:

```markdown
## What to build

The end-to-end behaviour this ticket makes work, from the user's perspective, not a
layer-by-layer implementation list.

## Acceptance criteria

- [ ] Criterion 1
- [ ] Criterion 2
```

## Wayfinding operations

Used by `/wayfinder`. The **map** is a file with one **child** file per ticket.

- **Map**: `.agents/issues/<effort>/map.md` (the Notes / Decisions-so-far / Fog body).
- **Child ticket**: `.agents/issues/<effort>/issues/NN-<slug>.md`, numbered from `01`, with the ticket header (`Type:` one of `research`/`prototype`/`grilling`/`task`; `Status:` one of `open`/`claimed`/`resolved`) and the question under a `## Question` heading.
- **Blocking**: the header's `Blocked by:` line.
- **Frontier**: scan `.agents/issues/<effort>/issues/` for decision tickets (a wayfinder `Type:`) that are open, unblocked, and unclaimed; first by number wins.
- **Claim**: set `Status: claimed` and save before any work.
- **Resolve**: append the answer under an `## Answer` heading and set `Status: resolved`. Re-read every shared artifact the resolution edits (`map.md`, and the spec when the map's destination folds decisions into it) in the command that writes it, inserting at an anchor read then rather than from a copy loaded at session start; re-scan sibling `Status:` lines for concurrent claims and resolutions before writing cross-ticket notes. The resolve step writes several files in one batch (ticket, map, spec): each write names its target by absolute path, since a `cd` in one command moves the working directory for every later write in the batch. Then append a context pointer (gist + link) to the map's Decisions-so-far. A constraint on another ticket goes in the map's Notes as a dated `Standing decision (ticket NN, date)` bullet naming the target, never into the target's file.
- **Amend**: when a resolution changes a resolved ticket's answer, append a dated comment under that ticket's `## Comments` linking the amending ticket; the original `## Answer` stays as written.

## Landing operations

Used by `/orchestrate-spec`. The integration branch lands entirely inside the local repository: nothing is pushed and no GitHub PR is opened.

- **Open**: nothing beyond the integration branch itself.
- **Land**: set `Status: done` on the spec issue and every ticket and commit on the integration branch, then merge it into the landing branch as a single unit from the worktree: `git -C <primary-checkout> merge --no-ff <integration-branch>`. Git refuses when the primary checkout has staged changes or unstaged edits to a file the merge touches; on a refusal, stop with the integration branch intact and report it for the user to land. The integration branch is deleted at worktree cleanup.
