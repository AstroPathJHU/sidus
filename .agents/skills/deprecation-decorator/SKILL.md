---
name: deprecation-decorator
description: Use this skill when adding or updating deprecated behavior in the Python package. Specifically when deprecation decorators are needed. The decorators are located in `sidus/logging/warnings.py`
---

# Deprecation Decorators Skill

## Purpose

Use this skill when adding or updating deprecation decorators in the Python package. 

The package should use reusable decorators for:

- Deprecating functions or methods.
- Deprecating classes.
- Deprecating renamed keyword arguments.
- Preserving backwards compatibility during refactors.
- Emitting consistent deprecation warnings through the package logger.

## When to Use

Use these decorators when:

- A public function has been replaced by another function.
- A public class has been replaced by another class.
- A method or constructor argument has been renamed.
- An old API should continue to work temporarily while warning users.
- Refactoring public-facing APIs without immediately breaking downstream code.

Do not use these decorators for private helper functions unless they are known to be used externally.

## 1. Inspect existing deprecation patterns

Decorators are located in `sidus/logging/warnings.py`.

- Use `deprecated_function` for deprecating functions or methods
- Use `deprecated_arg_name` for deprecating arguments
- Use `deprecated_class` for deprecating classes

## 2. Implementation

When renaming an API:

1. Add the new function, class, method, or argument.
2. Keep the old API as a thin compatibility layer.
3. Add the appropriate deprecation decorator.
4. Update internal package usage to call the new API directly.
5. Add or update tests for both the old and new APIs.
6. Update documentation to prefer the new API.
7. Mention the deprecation in release notes or changelog.

## 3. Testing Requirements

Always add tests for deprecation behavior.

In Sidus, decorators in `sidus.logging.warnings` route warning messages through
the package logger (`sidus`) via a custom `warnings.showwarning` handler.
That means `pytest.warns(...)` may not capture these deprecations.

Use `caplog` for decorator-based deprecations unless the implementation under
test emits directly to Python's warnings stream.

Test deprecated argument alias

```python
def test_deprecated_arg_name_warns_and_maps_argument(caplog):
    with caplog.at_level("WARNING", logger="sidus"):
        obj = ImageHandler(image, bbox=bounds)

    assert obj.bounds is bounds
    assert "'bbox' is deprecated use 'bounds' instead." in caplog.text
```

Test new argument does not warn

```python
def test_new_arg_name_does_not_warn(caplog):
    with caplog.at_level("WARNING", logger="sidus"):
        obj = ImageHandler(image, bounds=bounds)

    assert obj.bounds is bounds
    assert "'bbox' is deprecated use 'bounds' instead." not in caplog.text
```

Test deprecated class

```python
def test_deprecated_class_warns_on_construction(caplog):
    with caplog.at_level("WARNING", logger="sidus"):
        obj = OldImageHandler(image)

    assert isinstance(obj, OldImageHandler)
    assert "'OldImageHandler' is deprecated use 'NewImageHandler' instead." in caplog.text
```

Test deprecated function

```python
def test_deprecated_function_warns_and_returns_value(caplog):
    with caplog.at_level("WARNING", logger="sidus"):
        result = old_function(value)

    assert result == expected
    assert "'old_function' is deprecated use 'new_function' instead." in caplog.text
```

## Deprecated function or method

Use `deprecated_function` when an old function or method has a direct replacement.

For functions:

```python
@deprecated_function(new_function)
def old_function(...):
    ...
```

For methods:

```python
class Example:
    @deprecated_function(new_method)
    def old_method(self, ...):
        ...
```

## Deprecated classes

```python
@deprecated_class(NewClass)
class OldClass:
    ...
```

The preferred implementation should wrap the class __init__ method rather than replacing the class object with a function wrapper.

This preserves:

- isinstance
- subclassing behavior
- introspection
- class identity
- type checker compatibility as much as possible

Avoid using a regular function deprecation decorator directly on a class unless the goal is only to warn during construction and class identity does not matter.

## Deprecated constructor argument

Use `deprecated_arg_name` on __init__ when a class constructor argument has been renamed.

```python
class ImageHandler:
    @deprecated_arg_name({"bbox": "bounds"})
    def __init__(self, image, bounds=None):
        self.image = image
        self.bounds = bounds
```

This allows:

```python
ImageHandler(image, bbox=my_bounds)
```

to behave like:

```python
ImageHandler(image, bounds=my_bounds)
```

while emitting a deprecation warning.

Note, the old argument does not need to be added to the `init`.

## Deprecated method/function argument

Use `deprecated_arg_name` on any function or method where keyword arguments have been renamed.

```python
@deprecated_arg_name({"old_name": "new_name"})
def process_image(image, new_name=None):
    ...
```

Note that the old argument need not be added to the function inputs.