---
name: sidus-line-endings
description: sidus repo stores LF for all text files; `.gitattributes` enforces. use when normalization commit is needed.
---

_This skill is informational._

The sidus repo stores **LF** for every text file, enforced repo-side by `.gitattributes` —
`* text=auto`; `*.bat text eol=crlf`; `tests/data/** -text` to keep vendor fixture bytes
exact.

The branch history rebuild commit is: "normalize repository to LF line endings via .gitattributes" —
find it with `git log --grep="normalize repository"`.

No `.git-blame-ignore-revs` file.