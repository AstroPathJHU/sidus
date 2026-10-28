# What does a bare predicate or column mean at an engine's selection entry points?

Type: grilling
Status: open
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
