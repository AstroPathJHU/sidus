"""Create docstrings for inherited classes kwargs.

Substitution logic is from matplotlib\\:
https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_docstring.py
"""

import inspect
import re
from collections.abc import Generator
from importlib import import_module
from types import GetSetDescriptorType, MemberDescriptorType
from typing import ClassVar, MethodDescriptorType, MethodWrapperType

from sidus.logging.exceptions import MalformedDocstringSubstitutionError
from sidus.shared._docs._substitutions import SUBSTITUTION_REFS

MODULES_TO_SKIP = ["_docs", "_geoalchemy2_patch", "_spatialdata_patch"]
INHERITED_ELEMENTS_TO_SKIP = ["attribute", "method", "data", "property"]
NAMES_TO_SKIP = [("property", "param")]
INDENT = 4
NON_WRITABLE_TYPES = (
    GetSetDescriptorType,
    MemberDescriptorType,
    MethodDescriptorType,
    MethodWrapperType,
)
SIDUS_BASE_CLASSES = [
    "sidus.io._utils.PathUtils",
    "sidus.tools.apply_transforms.ApplyTransforms",
    "sidus.tools.handlers._tables.TablesAnalyzer",
    "sidus.plotting._hvplots.hv_base.HVSDataPlotBase",
]
TYPE_ALIASES = {
    "anndata._core.anndata.AnnData": "anndata.AnnData",
    "pandas.core.frame.DataFrame": "pandas.DataFrame",
    "pandas.core.series.Series": "pandas.Series",
    "awkward.highlevel.Array": "ak.Array",
}
RETURN_ANNOTATION = "return"


def recursive_subclasses(cls: type) -> Generator[type, None, None]:
    """Yield *cls* and direct and indirect subclasses of *cls*.

    Added directly to remove dep. on ``matplotlib``
    version with this function.
    # from matplotlib._api import recursive_subclasses
    """
    yield cls
    for subcls in cls.__subclasses__():
        yield from recursive_subclasses(subcls)


def get_type_annotations(obj: object) -> dict:
    """Gets the type annotations for an object."""
    annotations = {}
    if inspect.getattr_static(obj, "__init__", None) is not None:
        annotations = getattr(obj.__init__, "__annotations__", {}).copy()
    annotations.update(getattr(obj, "__annotations__", {}).copy())
    return annotations


class _KwdocLoader(dict):
    """Used to get the documentation for the keyword arguments.

    Will also remove the ``**kwargs`` argument.
    """

    _base_class_ids: ClassVar[list[str]] = []
    types: ClassVar[dict[str, type]] = {}

    def __missing__(self, key: str) -> str:
        #
        obj = self._get_key_target(key)
        self.types.setdefault(key, get_type_annotations(obj))
        return self.setdefault(key, self.extract_kwdoc_for_kwargs(obj))

    def _get_key_id(self, key: str) -> tuple[str, str | None]:
        if not key.endswith(":args"):
            raise KeyError(key)
        name = key[: -len(":args")]
        name = name.strip()

        if "." in name:
            return name.split(".")
        return name, None

    def _get_class_elements(self) -> Generator[type, None, None]:
        for class_id in self._base_class_ids:
            mod_name, class_name = class_id.rsplit(".", 1)
            class_ = getattr(import_module(mod_name), class_name)
            yield from recursive_subclasses(class_)

    def _get_key_target(self, key: str) -> object:
        """Basic parser to lookup the substitution.

        The lookup is for elements before ":args", by default
        this looks up class docstrings but can also be used to lookup
        method docstrings.

        The class with the source documentation should inherit from the
        parent defined in the `_Kwdocloaders` of the ``_docstring.interpd``
        decorateor applied. (Ex. `PathUtils` for the basic decorator,
        `VizBase` for the `interpd_viz`, etc.)
        """
        name, meth = self._get_key_id(key)
        class_elements = self._get_class_elements()
        #
        try:
            obj = next(obj for obj in class_elements if obj.__name__ == name)
        except StopIteration as e:
            raise KeyError(key) from e
        except ValueError as e:
            raise KeyError(key) from e
        if meth is not None:
            return getattr(obj, meth)
        return obj

    def extract_kwdoc_for_kwargs(self, obj: object) -> str:
        """Extract only the kwargs-related section from the docstring."""
        doc = obj.__doc__
        if doc is None:
            return ""
        # Clean and split the docstring into lines
        lines = inspect.cleandoc(doc).splitlines()
        # Find the "Args:" section and only keep the part related to kwargs
        is_args_section = False
        in_kwargs_section = False
        filtered_lines = []
        #
        for line in lines:
            #
            if "Args:" in line:
                is_args_section = True
                continue
            #
            if not is_args_section:
                continue
            #
            if not line.lstrip():  # empty line indicates end of args
                break
            #
            if line.strip().startswith("**kwargs:"):
                in_kwargs_section = True
                continue
            #
            if in_kwargs_section:
                indent = len(line) - len(line.lstrip())
                if indent == INDENT:  # indent INDENT indicates a new parameter
                    in_kwargs_section = False
                else:
                    continue
            #
            filtered_lines.append(line)

        return ("\n".join(filtered_lines)).lstrip()


class _PathsKwdocLoader(_KwdocLoader):
    _base_class_ids: ClassVar[list[str]] = SIDUS_BASE_CLASSES


class _KwdocSubstitution:
    """A `.Substitution` from ``matplotlib``, also includes type annotations.

    Was specifically designed for argument documentation, but additional
    subsitutions can be added by passing a named substitution to the
    ``params`` dictionary.

    The substitution is formatted as %{classname:args}s in the
    target docstring. The lookup is for elements before ":args",
    by default this looks up class docstrings but can also be used to lookup
    method docstrings.

    The class with the source documentation should inherit either
    ``SciBase`` or ``VizBase``. The target just needs the substitution
    reference and ``_docstring.interpd`` decorator. Any ``%{`` left after
    substitution is a malformed placeholder and raises
    :class:`~.MalformedDocstringSubstitutionError` at decoration time.
    """

    SUB_RE = re.compile(r"%\{(?P<key>[^}]+)\}s")
    _ARG_RE = re.compile(r"%\{(?P<key>[^}]+:args)\}s")
    MALFORMED_RE = re.compile(r"%\{\S*")

    def __init__(self, default_loader: type[_KwdocLoader] = _PathsKwdocLoader) -> None:
        self.params = default_loader()
        self.params.update(SUBSTITUTION_REFS)

    def __call__(self, obj: object) -> object:
        #
        if not obj.__doc__:
            return obj
        #
        _docs = inspect.cleandoc(obj.__doc__)
        arg_substitutions = re.findall(self._ARG_RE, _docs)
        _docs = self.SUB_RE.sub(lambda match: self.params[match.group("key")], _docs)
        malformed = self.MALFORMED_RE.findall(_docs)
        if malformed:
            raise MalformedDocstringSubstitutionError(obj, malformed)
        obj.__doc__ = _docs
        #
        if not arg_substitutions:
            return obj
        #
        annotations = get_type_annotations(obj)
        for key in arg_substitutions:
            annotations.update(self.params.types[key])
        #
        obj.__annotations__ = annotations
        #
        return obj

    def update(self, *args, **kwargs) -> None:
        """Update ``self.params`` (which must be a dict) with supplied args."""
        self.params.update(*args, **kwargs)


interpd = _KwdocSubstitution()
