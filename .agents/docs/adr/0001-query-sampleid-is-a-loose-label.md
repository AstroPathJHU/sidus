# `sampleid` is a loose label, not a strict key

Decided by Ben, 2026-08-14. `on_sampleid` skips filtering when a table does not
carry the requested sampleid: the label aliases element selection rather than
naming tables, so an unmatched label means "no constraint", never "no rows".
Strict sample filtering is expressed as an explicit `where` clause instead.
Pinned by `test_ignores_an_unknown_sample` (`tests/tools/query`).
