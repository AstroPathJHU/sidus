# What does a bare predicate or column mean at an engine's selection entry points?

Type: grilling
Status: resolved
Blocked by: None

## Question

The engine's selection entry points promise to read any expression as a plan, but a bare
predicate handed to them raises a pydantic validation error, since a predicate is not a
plan and nothing wraps it. Every caller in the package passes a plan, so the branch is
unexercised; the question is what its contract should be.

- Wrap: a bare predicate becomes the plan's filter and a bare column its projection.
  A reduction is both a predicate and a value, so the rule must pick a side for it, or
  pick by its reduction (`any` and `all` filter, the rest project).
- Refuse: the entry points take a plan only, and a bare node raises the engine's own
  message naming the plan factory to use.

The answer applies to both engines, since the spatial frame engine carries the same
wrapper.

## Comments

### Grilling round 1 (2026-10-28)

Settled:

- **Refuse.** The engine's selection entry points (`select_masks`, `select_data`,
  `select_table`, `on_sampleid`, `on_region`) take a plan only; a bare node raises an
  engine error naming the `select()` factory. Wrapping was rejected on two grounds: the
  front end already reads a bare node through the column split (a bare `Where` projects
  its column and filters), so a role-based wrap would give the same node a second
  meaning, and a grammar-based wrap would open a second entry for loose grammar below the
  layer that owns it. No caller passes a bare node today.
- **Scope.** `compile` and `execute` keep accepting any expression; the coordinator
  compiles a bare column to check it exists.
- **Raw mapping.** The wrapper's undocumented path that reads a mapping into a plan is
  dropped; the entry points take a built plan only.
- **Glossary.** Add **Plan** to CONTEXT.md: the relational root an engine's selection
  entry points accept; a bare node is any expression that is not one.
- Ticket 02's standing preference does not bind this: a bare node is a type contract at
  an internal seam, not a resolver choice.

### Grilling round 2 (2026-10-28)

Settled:

- A new `SidusTypeError` subclass, `QueryPlanTypeError`, re-exported from the
  exceptions package; not a `CompileError` constant, since a bare node can be lowered
  and the failure is a wrong node type at a seam.
- Message names the node kind and the remedy, not the entry point, which the traceback
  already names: `The engine's selection entry points take a plan; got a %r. Build one
  with select().`
- The five entry points narrow their annotation from `Expr` to `Select` in both engines
  and the `QueryEngine` protocol, with the runtime refusal kept for untyped callers.
- Tested at both engine seams, one test per engine parametrized over the five entry
  points with a bare `Where`, asserting the exception and a distinctive part of its
  message; the raw mapping pinned refused in the same test.

## Answer

An engine's selection entry points take a plan only. A bare node, any expression that
is not a `Select`, is refused with the engine's own message; nothing wraps it.

- **Refuse, not wrap.** `select_masks`, `select_data`, `select_table`, `on_sampleid`,
  and `on_region` raise `QueryPlanTypeError`, a `SidusTypeError`, with the message
  `The engine's selection entry points take a plan; got a %r. Build one with select().`
  The `%r` is the node's kind. Rejected: wrapping by role (a predicate as the filter, a
  value as the projection), because the front end already reads a bare `Where` through
  the column split as a projection plus a filter, and the same node would mean two
  things depending on the door it entered; wrapping by the front end's grammar, because
  it opens a second entry for loose grammar below the layer that owns it. No caller in
  the package passes a bare node.
- **Scope.** `compile` and `execute` keep accepting any expression; the coordinator
  compiles a bare column to check it exists, and a compiled bare predicate is a
  legitimate reusable artifact.
- **Raw mapping.** The wrapper's undocumented path that read a mapping into a plan is
  dropped. The entry points take a built plan only, in annotation (`Select`, in both
  engines and the protocol) and at runtime.
- **Both engines**, under the map's standing preference that a rule is decided once.
- **Glossary.** **Plan** is added to CONTEXT.md as the relational root an engine's
  selection entry points accept; a bare node is defined inside it. No ADR: the choice
  is easy to reverse and surprises no reader of the signature.
- **Not bound by ticket 02.** That preference covers what the resolver chose; a bare
  node is a type contract at an internal seam.
