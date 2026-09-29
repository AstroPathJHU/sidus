# Accept-side parameters hint `str`; produce-side keeps the enum

Ben-approved, 2026-08-20; codified in the `sidus-documentation` skill's
`type-hints.md` (that skill is the authority — this records the decision).
Parameters that accept enum-valued input hint `str` everywhere, in public APIs
and internal hand-offs alike, because the enums are `StrEnum`s and callers pass
plain strings; normalized state and produce-side positions (pydantic fields,
ClassVars, registry keys, `parse`/`resolution_key` returns) keep the enum type.
Do not "fix" accept-side hints back to the enum: the looser hint is the
deliberate seam. (`str | Self` in `tools/elements/_types.py` is the seam
itself and stays as written.)
