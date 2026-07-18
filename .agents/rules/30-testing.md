---
paths:
  - "tests/**"
  - "src/**/*.py"
  - "pyproject.toml"
---

# Testing Standards

Apply these rules when adding or changing tests, fixtures, or testable source
behavior specific to `sidus`.

## What to test for common circuss implementation patterns

For :class:`BBox` assertions in tests:

- When asserting :class:`BBox`-like values, prefer axis-specific checks (for
  example `bbox[0:4]` for xy extents) or named accessors instead of strict
  tuple-length equality when optional dimensions may be present.


For coordinate system updates, test:

- When coordinate-system setters or update paths affect cached spatial state
  (for example `bbox`/`bounds`), include at least one state-reset regression
  test that verifies stale cached values are cleared and can be recomputed.


For loaders, test:

- verify `sidus` attrs in `uns`, naming conventions, expected table
  keys, and path handling.


For deprecations, test:

- For deprecations implemented with decorators in
  `sidus.logging.warnings`, prefer log-capture assertions (for example,
  `caplog` on logger `sidus`) over `pytest.warns(...)`, because these
  decorators route warning messages through the package logger.
- Use `pytest.warns(...)` only when the code path emits warnings directly to
  Python's warnings capture stream in the current implementation.


For plotting, test:

- For plotting code, test object construction and non-interactive render paths
  without requiring a display.



