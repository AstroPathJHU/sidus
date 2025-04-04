"""
Create docstrings for inherited classes kwargs

Logic is from matplotlib\\:
https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_docstring.py
"""

# pylint: disable=import-outside-toplevel
# pylint: disable=super-init-not-called

from importlib import import_module
import inspect
import re


def recursive_subclasses(cls):
    """
    Yield *cls* and direct and indirect subclasses of *cls*.

    Added directly to remove dep. on ``matplotlib``
    version with this function.
    # from matplotlib._api import recursive_subclasses
    """
    yield cls
    for subcls in cls.__subclasses__():
        yield from recursive_subclasses(subcls)


def _get_type_annotations(obj):
    """
    Gets the type annotations for an object.

    """
    return getattr(obj, "__annotations__", {}) or getattr(
        obj.__init__, "__annotations__", {}
    )


class _KwdocLoader(dict):
    """
    Used to get the documentation for the keyword arguments.

    Will also remove the ``**kwargs`` argument.
    """

    _base_class_ids = []
    types = {}

    def __missing__(self, key):
        #
        obj = self._get_key_target(key)
        self.types.setdefault(key, _get_type_annotations(obj))
        return self.setdefault(key, self.extract_kwdoc_for_kwargs(obj))

    def _get_key_id(self, key):
        if not key.endswith(":args"):
            raise KeyError(key)
        name = key[: -len(":args")]
        name = name.strip()

        if "." in name:
            return name.split(".")
        return name, None

    def _get_class_elements(self):
        for class_id in self._base_class_ids:
            mod_name, class_name = class_id.rsplit(".", 1)
            class_ = getattr(import_module(mod_name), class_name)
            yield from recursive_subclasses(class_)

    def _get_key_target(self, key):
        """
        Basic parser to lookup the substitution.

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

    def extract_kwdoc_for_kwargs(self, obj):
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

        for line in lines:
            #
            if "Args:" in line:
                is_args_section = True
                continue
            #
            if not is_args_section:
                continue
            #
            if line == "":  # empty line indicates end of args
                break
            #
            if line.strip().startswith("**kwargs:"):
                in_kwargs_section = True
                continue
            #
            indent = len(line) - len(line.lstrip())
            #
            if in_kwargs_section:
                if indent == 4:  # indent 4 indicates a new parameter
                    in_kwargs_section = False
                else:
                    continue
            #
            filtered_lines.append(line)

        return ("\n".join(filtered_lines)).lstrip()


class _PathsKwdocLoader(_KwdocLoader):
    _base_class_ids = [
        "sidus.tools.sdata_utils.helpers.AttrsHandler",
        "sidus.tools.sdata_utils.accessors.TablesUtil",
        "sidus.io._ioutils.PathUtils",
        "sidus.plotting.vizbase.VizBase",
        "sidus.plotting.vizmetrics.MetricsPlotBase",
    ]


SUB_PATH_IO_NOTE = """
.. note::

    Always provide fully qualified paths when providing path arguments.
    Paths downstream of provided arguments will be referenced from the
    provided argument in the :ref:`data_structure_diagram_doc` but paths
    upstream will remain unchanged. The exception are *paths* that exist
    as properties but not arguments (most of the :spaceranger:`\\ ` files),
    only file names should be provided.

.. note::

    When *paths* are stored as variables we drop the *_path* part of the
    input argument variable for simplicity because the paths are typically
    stored in a ``paths`` attribute in classes that use them.

.. seealso::

    :ref:`data_structure_diagram_doc`:
        - Diagram of the directory structure with path delination and
          descriptions.

    :spaceranger:`\\ `:
        - Description of the :spaceranger:`\\ ` output.

    :ref:`examples`:
        - For examples on how to load the data with our default
          readers.
"""

ON_PROJECT = """on_project: Perform only on the :term:`merged_key` of the
:term:`datatype_key` group."""
ON_SAMPLES = """on_samples: Perform only on the separate sample tables defined
by having the same :term:`datatype_key`."""


class _KwdocSubstitution:
    """
    A `.Substitution` from ``matplotlib``, also includes type annotations.

    Was specifically designed for argument documentation, but additional
    subsitutions can be added by passing a named substitution to the
    ``params`` dictionary.

    The substitution is formatted as %(classname:args)s in the
    target docstring. The lookup is for elements before ":args",
    by default this looks up class docstrings but can also be used to lookup
    method docstrings.

    The class with the source documentation should inherit either
    ``SciBase`` or ``VizBase``. The target just needs the substitution
    reference and ``_docstring.interpd`` decorator.
    """

    def __init__(self, default_loader=_PathsKwdocLoader()):
        self.params = default_loader
        self.params["path_io_note"] = SUB_PATH_IO_NOTE
        self.params["on_project"] = ON_PROJECT
        self.params["on_samples"] = ON_SAMPLES

    def __call__(self, obj):
        #
        if not obj.__doc__:
            return obj
        #
        _docs = inspect.cleandoc(obj.__doc__)
        arg_substitutions = re.findall(r"%\(([^)]*?:args)\)s", _docs)
        obj.__doc__ = _docs % self.params
        #
        if not arg_substitutions:
            return obj
        #
        annotations = _get_type_annotations(obj)
        for key in arg_substitutions:
            annotations.update(self.params.types[key])
        obj.__annotations__ = annotations
        #
        return obj

    def update(self, *args, **kwargs):
        """
        Update ``self.params`` (which must be a dict) with the supplied args.
        """
        self.params.update(*args, **kwargs)


interpd = _KwdocSubstitution()
