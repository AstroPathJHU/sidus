# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues in the **tracker repo**, `beng1290/sidus-tracker`. Every `gh issue` command names it with `-R beng1290/sidus-tracker`; `gh pr` commands act on the code repo this clone tracks. Inside a clone a `gh issue` command without `-R` writes to the code repo, where each new issue, comment, and close emails that repo's watchers.

## Conventions

- **Create an issue**: `gh issue create -R beng1290/sidus-tracker --title "..." --body "..."`. Use a heredoc for multi-line bodies.
- **Read an issue**: `gh issue view <number> -R beng1290/sidus-tracker --json number,title,body,labels,comments`.
- **List issues**: `gh issue list -R beng1290/sidus-tracker --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` with appropriate `--label` and `--state` filters.
- **Make an issue a sub-issue of a parent**: `gh issue create -R beng1290/sidus-tracker --parent <parent> ...`, or `gh issue edit <parent> -R beng1290/sidus-tracker --add-sub-issue <child>` afterwards (`gh` 2.94+). Older `gh`: `gh api --method POST repos/beng1290/sidus-tracker/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>` (database id, as in **Blocking** below). Without sub-issues, put `Part of #<parent>` at the top of the child body.
- **Blocking**: GitHub's **native issue dependencies**, the canonical, UI-visible representation. Add an edge with `gh issue create -R beng1290/sidus-tracker --blocked-by <n>,<n> ...` or `gh issue edit <child> -R beng1290/sidus-tracker --add-blocked-by <blocker>` (`gh` 2.94+). Older `gh`: `gh api --method POST repos/beng1290/sidus-tracker/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's numeric **database id** (`gh api repos/beng1290/sidus-tracker/issues/<n> --jq .id`, _not_ the `#number` or `node_id`). Where dependencies aren't available, fall back to a `Blocked by: #<n>, #<n>` line at the top of the child body. A ticket is unblocked when every blocker is closed.
- **Count open blockers**: `gh api repos/beng1290/sidus-tracker/issues/<n> --jq .issue_dependencies_summary.blocked_by` (open blockers only; 0 means startable). `gh issue view <n> -R beng1290/sidus-tracker --json blockedBy` also lists closed blockers, so filter it: `--jq '[.blockedBy.nodes[] | select(.state == "OPEN")] | length'`.
- **Comment on an issue**: `gh issue comment <number> -R beng1290/sidus-tracker --body "..."`
- **Apply / remove labels**: `gh issue edit <number> -R beng1290/sidus-tracker --add-label "..."` / `--remove-label "..."`
- **Close**: post the explanation with `gh issue comment <number> -R beng1290/sidus-tracker --body "..."`, then `gh issue close <number> -R beng1290/sidus-tracker`. On an already-closed issue, `gh issue close --comment` drops the comment and still exits 0.

When the tracker repo is separate, links run one way, from the tracker to the code repo: a tracker issue may name a code-repo commit (this clone's `owner/repo@<sha>`) or pull request URL, while commit messages and pull request text in the code repo name no tracker issue. The code repo may be public while the tracker stays private, so a link into the tracker dead-ends for its readers.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh pr` equivalents:

- **Read a PR**: `gh pr view <number>`, then `gh pr view <number> --comments` (off a TTY, `--comments` prints only the comments, not the body), and `gh pr diff <number>` for the diff.
- **List external PRs for triage**: `gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`.
- **Comment / label / close**: `gh pr comment`, `gh pr edit --add-label`/`--remove-label`, `gh pr close`.

A bare `#42` may be a pull request in the code repo or an issue in the tracker repo: resolve with `gh pr view 42` and fall back to `gh issue view 42 -R beng1290/sidus-tracker`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Read it as in **Read an issue** above.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the body `wayfinder` › The map body defines. `gh issue create -R beng1290/sidus-tracker --label wayfinder:map`.
- **Child ticket**: an issue linked to the map as a GitHub sub-issue (see **Make an issue a sub-issue of a parent**). Where sub-issues aren't enabled, add the child to a task list in the map body and put `Part of #<map>` at the top of the child body. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: see **Blocking** under Conventions.
- **Frontier query**: list the map's open children (`gh issue list -R beng1290/sidus-tracker --state open`, scoped to the map's sub-issues / task list), drop any with an open blocker (see **Count open blockers**, or an open issue in the `Blocked by` line) or an assignee; first in map order wins.
- **Claim**: `gh issue edit <n> -R beng1290/sidus-tracker --add-assignee @me`, the session's first write.
- **Resolve**: `gh issue comment <n> -R beng1290/sidus-tracker --body "<answer>"`, then `gh issue close <n> -R beng1290/sidus-tracker`, then append a context pointer (gist + link) to the map's Decisions-so-far.

## Landing operations

Used by `integration-branch`. Every run opens an integration branch.

- **Open** (an integration branch is created): record the route. It is pull request when the landing branch is the default branch, `gh repo view --json defaultBranchRef --jq .defaultBranchRef.name`, and merge otherwise. On the pull request route, push the integration branch: `git push -u origin <integration-branch>`.
- **Land** (the work in scope is finished), by the route Open recorded:
  - **Merge**: merge the work in as a single unit, `git -C <primary-checkout> merge --no-ff <integration-branch>`. Then `git -C <primary-checkout> push origin <landing-branch>`. Close the issues the work finishes as under **Close**.
  - **Pull request**: `git push origin <integration-branch>`, then `gh pr create --head <integration-branch> --base <landing-branch> --title "<title>" --body-file <file>`, where `<file>` is a scratch file you write. When the tracker repo is the code repo, the file carries one `Closes #<n>` line for each open issue the work finishes; with a separate tracker repo it describes the work alone, and each of those issues is closed as under **Close**, with the pull request's URL as the explanation. Land is complete with the pull request open and, on a separate tracker repo, those issues closed.

## Post-build pass

**Post-build pass: craft:cleanup.** _(Set to the skill `/orchestrate-spec` runs over the code its build changed, written as the skill catalog lists it.)_
