"""tests for the sidus.shared._docs._docstring module."""

import pytest
from anndata import AnnData

import sidus
from sidus.logging.exceptions import MalformedDocstringSubstitutionError
from sidus.shared._docs._docstring import get_package_index, interpd
from sidus.shared._docs._substitutions import PARAM_SUBSTITUTIONS


class TestInterpd:
    """Coverage for docstring substitution and placeholder validation."""

    def test_returns_object_unchanged_when_undocumented(self):
        """An object with no docstring is returned as itself, its docstring left unset."""

        def func(): ...

        assert interpd(func) is func
        assert func.__doc__ is None

    def test_rewrites_wrapped_function_when_decorating_a_classmethod(self):
        """A classmethod comes back as itself, its function's placeholders substituted."""

        def func(): ...

        func.__doc__ = "Summary.\n\nArgs:\n    %{bbox}s\n"
        method = classmethod(func)

        assert interpd(method) is method
        assert PARAM_SUBSTITUTIONS["bbox"] in func.__doc__
        assert "%{" not in func.__doc__

    def test_raises_key_error_when_key_is_unknown(self):
        """Unknown substitution keys raise at decoration time."""

        def func(): ...

        func.__doc__ = "Args:\n    %{not_a_key}s\n"
        with pytest.raises(KeyError, match="not_a_key"):
            interpd(func)

    def test_raises_keeping_docstring_when_placeholder_malformed(self):
        """A placeholder left unsubstituted raises and leaves the docstring as written."""

        def func(): ...

        func.__doc__ = "Summary.\n\nArgs:\n    %{bbox\n"
        with pytest.raises(MalformedDocstringSubstitutionError, match=r"%\{bbox"):
            interpd(func)

        assert func.__doc__ == "Summary.\n\nArgs:\n    %{bbox\n"

    def test_wrapper_keeps_own_annotations_when_placeholder_is_class_form(self):
        """A wrapper keeps its own annotations and bare names take the placeholder's."""

        def func(sdata: AnnData, table_name) -> str:  # pylint: disable=unused-argument
            ...

        func.__doc__ = "Summary.\n\nArgs:\n    %{HVSDataPlotBase:args}s\n"
        interpd(func)

        assert func.__annotations__["return"] is str
        assert func.__annotations__["sdata"] is AnnData
        assert func.__annotations__["table_name"] == str | list[str] | None


class TestPackageDocstrings:
    """Package-wide guard over the population the documenter renders."""

    def test_no_placeholder_survives_when_a_module_is_added(self):
        """Every indexed sidus docstring is fully substituted or never used a placeholder."""
        leftovers = {
            qualname: interpd.MALFORMED_RE.findall(obj.__doc__)
            for objects in get_package_index(sidus).values()
            for qualname, obj in objects.items()
            if interpd.MALFORMED_RE.search(obj.__doc__)
        }

        assert not leftovers
