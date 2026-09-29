# Resolver join synthesis seam

Type: grilling
Status: claimed
Blocked by: 01

## Question

Where and how does the resolver synthesize the implicit Join after table resolution?
The seed spec pins the pipeline (candidate ranking stays independent; inference
receives already-resolved information); this ticket places the seam in the code.

- The seam's location relative to `_AnnotationParser.parse_annotations`
  (`src/sidus/tools/elements/_request_parsers.py`) and the existing flexible
  key-matching behavior (locate it: `TablesHandler` / request parsers) that becomes
  the inference input.
- The seam's inputs and outputs, and how the synthesized Join binds
  (`Query.with_join`) onto element objects.
- Failure modes: ambiguous or unavailable key correspondence must require an explicit
  Join — which exception type and message, following the sidus log-then-raise pattern
  (`logging/exceptions/`).
- How an explicit user Join passes through validation at the same seam, so both paths
  converge on one resolved representation and downstream never branches.
