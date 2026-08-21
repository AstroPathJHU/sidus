"""tests for the sidus.shared._docs._docstring module."""

import importlib
import inspect
import pkgutil
import re

import pytest

import sidus
from sidus.logging.exceptions import MalformedDocstringSubstitutionError
from sidus.shared._docs._docstring import MODULES_TO_SKIP, interpd
from sidus.shared._docs._substitutions import PARAM_SUBSTITUTIONS


def _documented(doc: str):
    """Return a fresh function carrying ``doc`` so interpd can rewrite it."""

    def func():
        return None

    func.__doc__ = doc
    return func


class TestInterpd:
    """Coverage for docstring substitution and placeholder validation."""

    def test_substitutes_known_placeholder(self):
        """A well-formed %{key}s placeholder is replaced by its substitution text."""
        func = interpd(_documented("Summary.\n\nArgs:\n    %{bbox}s\n"))

        assert PARAM_SUBSTITUTIONS["bbox"] in func.__doc__
        assert "%{" not in func.__doc__

    def test_returns_object_unchanged_when_docstring_is_empty(self):
        """Objects without a docstring are returned as-is."""
        func = _documented("")

        assert interpd(func) is func
        assert func.__doc__ == ""

    def test_raises_key_error_when_key_is_unknown(self):
        """Unknown substitution keys raise at decoration time."""
        with pytest.raises(KeyError, match="not_a_key"):
            interpd(_documented("Args:\n    %{not_a_key}s\n"))

    @pytest.mark.parametrize(
        ("placeholder", "fragment"),
        [
            pytest.param("%{bbox)s", "%{bbox)s", id="wrong-closing-bracket"),
            pytest.param("%{bbox}", "%{bbox}", id="missing-suffix"),
            pytest.param("%{bbox", "%{bbox", id="unclosed"),
            pytest.param("%{bbox} s", "%{bbox}", id="spaced-suffix"),
        ],
    )
    def test_raises_and_keeps_docstring_when_placeholder_is_malformed(
        self, placeholder, fragment, caplog
    ):
        """Malformed placeholders raise, log, and leave the docstring unmodified."""
        doc = f"Summary.\n\nArgs:\n    {placeholder}\n"
        func = _documented(doc)

        with (
            caplog.at_level("ERROR", logger="sidus"),
            pytest.raises(
                MalformedDocstringSubstitutionError,
                match=re.escape(f"_documented.<locals>.func: {fragment}"),
            ),
        ):
            interpd(func)

        assert func.__doc__ == doc
        assert fragment in caplog.text


class TestPackageDocstrings:
    """Package-wide guard that rendered docstrings carry no placeholders."""

    def _sidus_objects(self):
        """Yield (qualname, object) for module-level members and class attributes."""
        for info in pkgutil.walk_packages(sidus.__path__, "sidus."):
            if any(skip in info.name for skip in MODULES_TO_SKIP):
                continue
            module = importlib.import_module(info.name)
            for name, obj in inspect.getmembers(module):
                if getattr(obj, "__module__", None) != info.name:
                    continue
                yield f"{info.name}.{name}", obj
                if inspect.isclass(obj):
                    for attr, member in vars(obj).items():
                        yield f"{info.name}.{name}.{attr}", member

    def test_no_docstring_keeps_a_substitution_placeholder(self):
        """Every sidus docstring is fully substituted or never used a placeholder."""
        leftovers = {
            qualname: re.findall(r"%\{\S*", obj.__doc__)
            for qualname, obj in self._sidus_objects()
            if isinstance(getattr(obj, "__doc__", None), str) and "%{" in obj.__doc__
        }

        assert not leftovers
