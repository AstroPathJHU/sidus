"""Create docstrings for inherited classes kwargs.

Substitution logic is from matplotlib\\:
https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_docstring.py
"""

import inspect
import pkgutil
import re
from collections import OrderedDict
from collections.abc import Callable, Generator
from importlib import import_module
from types import GetSetDescriptorType, MemberDescriptorType, ModuleType
from typing import Any, ClassVar, MethodDescriptorType, MethodWrapperType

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
    "sidus.tools.spatial.RasterizeGeometries",
    "sidus.tools.spatial.VectorizeLabels",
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


def _qualified_name(
    obj: Any, name: str, pkg: ModuleType, cls: type | None = None
) -> str | None:
    """Return the index key for a documented package object, or ``None`` to skip it.

    Module-level objects must be defined inside ``pkg``; class members must be
    functions or methods so members inherited from third-party bases (for example
    ``param.Parameterized`` or exception bases) are not indexed. Non-writable
    descriptors, undocumented objects, docstring helpers, and dunder members are
    skipped as well.
    """
    if cls is None:
        mod = getattr(obj, "__module__", "")
        if not (mod == pkg.__name__ or mod.startswith(pkg.__name__ + ".")):
            return None
        key = f"{obj.__module__}.{obj.__qualname__}"
    else:
        if not (inspect.isfunction(obj) or inspect.ismethod(obj)):
            return None
        key = f"{cls.__module__}.{cls.__qualname__}.{obj.__name__}"
    if (
        isinstance(obj, NON_WRITABLE_TYPES)
        or obj.__doc__ is None
        or "doc" in getattr(obj, "__name__", "")
        or (name.startswith("__") and name.endswith("__"))
    ):
        return None
    return key


def get_package_index(pkg: ModuleType) -> dict[str, dict[str, Any]]:
    """Index the documented classes, functions, and methods of a package.

    Walks and imports every module of ``pkg`` except those in
    :data:`MODULES_TO_SKIP`, which the documenter never renders. The same index
    backs the Sphinx extension that restores substituted docstrings and the test
    sweep that guards against leftover placeholders, so both see one population.

    Args:
        pkg: The imported package to index.

    Returns:
        Mapping of ``"class"``, ``"function"``, and ``"method"`` to ordered
        mappings of fully qualified name to object.
    """
    pkg_index = {"class": OrderedDict(), "function": OrderedDict(), "method": OrderedDict()}
    #
    for module_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        if any(module in module_info.name for module in MODULES_TO_SKIP):
            continue
        mod = import_module(module_info.name)
        #
        for pkg_type, inspect_func in zip(
            ["class", "function"], [inspect.isclass, inspect.isfunction], strict=True
        ):
            for name, _obj in inspect.getmembers(mod, inspect_func):
                key = _qualified_name(_obj, name, pkg)
                if key is None:
                    continue
                pkg_index[pkg_type][key] = _obj
    #
    for cls in pkg_index["class"].values():
        for name, _obj in inspect.getmembers(cls):
            key = _qualified_name(_obj, name, pkg, cls)
            if key is None:
                continue
            pkg_index["method"][key] = _obj
    #
    return pkg_index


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


type DocstringTarget = Callable[..., object] | type | classmethod | staticmethod
"""An object whose docstring can be modified by a documentation decorator."""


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
    ``classmethod`` and ``staticmethod`` wrappers are unwrapped so the wrapped
    function is rewritten regardless of decorator order.
    """

    SUB_RE = re.compile(r"%\{(?P<key>[^}]+)\}s")
    _ARG_RE = re.compile(r"%\{(?P<key>[^}]+:args)\}s")
    MALFORMED_RE = re.compile(r"%\{\S*")

    def __init__(self, default_loader: type[_KwdocLoader] = _PathsKwdocLoader) -> None:
        self.params = default_loader()
        self.params.update(SUBSTITUTION_REFS)

    # pylint: disable=redefined-outer-name
    def __call__[DocstringTarget: Callable[..., object] | type | classmethod | staticmethod](
        self, obj: DocstringTarget
    ) -> DocstringTarget:
        # Method wrappers proxy ``__doc__`` reads to the wrapped function but keep
        # writes on the wrapper, so the function itself is the rewrite target.
        target = obj.__func__ if isinstance(obj, classmethod | staticmethod) else obj
        if not target.__doc__:
            return obj
        #
        _docs = inspect.cleandoc(target.__doc__)
        arg_substitutions = re.findall(self._ARG_RE, _docs)
        _docs = self.SUB_RE.sub(lambda match: self.params[match.group("key")], _docs)
        malformed = self.MALFORMED_RE.findall(_docs)
        if malformed:
            raise MalformedDocstringSubstitutionError(target, malformed)
        target.__doc__ = _docs
        #
        if not arg_substitutions:
            return obj
        #
        annotations = get_type_annotations(target)
        for key in arg_substitutions:
            annotations.update(self.params.types[key])
        #
        target.__annotations__ = annotations
        #
        return obj

    def update(self, *args, **kwargs) -> None:
        """Update ``self.params`` (which must be a dict) with supplied args."""
        self.params.update(*args, **kwargs)


interpd = _KwdocSubstitution()
