"""Name cell phenotypes from a cells table and combine them into query predicates.

A base name is a lineage value of the lineage column, a marker decoded from the bits of the
marker column, or a true/false column of the table, checked in that order: a name found in
an earlier source is never read from a later one. Lineage values and markers are counted on
their own; a true/false column only once a phenotype uses it. Phenotypes combine base names
with ``&``, ``|``, ``~``, and parentheses, and are evaluated with
:func:`~sidus.tools.query_mask`.
"""

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
from anndata import AnnData

from sidus.logging.exceptions import CompartmentInputError
from sidus.shared._constants import CompartmentCONST
from sidus.tools._query._dsl import and_, not_, or_, where
from sidus.tools._query._expr import Predicate


@dataclass(frozen=True)
class BaseName:
    """One name a phenotype expression can use, and the predicate it stands for.

    Args:
        name: The name.
        predicate: The predicate keeping the cells the name stands for.
        description: How the name was read, such as ``exprphenotype & 256``.
        automatic: Whether the name is counted on its own without being used, as lineage
            values and markers are and true/false columns are not.
    """

    name: str
    predicate: Predicate
    description: str
    automatic: bool = True


def marker_bits(adata: AnnData, markers: Mapping[str, int] | None) -> dict[str, int]:
    """Return the marker bits: ``markers`` if given, else the table's AstroPath mapping.

    The mapping is read from ``uns["astropath_keys"]``: the first of ``expr_bitvalues`` and
    ``db_expr_cols`` that maps names to bits. Bits that are not positive are left out.
    """
    if markers is None:
        keys = adata.uns.get(CompartmentCONST.MARKER_UNS_KEY, {})
        markers = next(
            (
                keys[key]
                for key in CompartmentCONST.MARKER_MAPPINGS
                if isinstance(keys.get(key), Mapping) and keys[key]
            ),
            {},
        )
    return {str(name): int(bit) for name, bit in markers.items() if int(bit) > 0}


def base_names(
    adata: AnnData,
    *,
    lineage_column: str,
    marker_column: str,
    markers: Mapping[str, int] | None = None,
) -> dict[str, BaseName]:
    """Return the base names of a table, lineage values, then markers, then true/false columns.

    Args:
        adata: The cells table.
        lineage_column: The column of lineage values, such as ``phenotype``.
        marker_column: The integer column whose bits hold the markers, such as
            ``exprphenotype``.
        markers: Marker names to bits, overriding the table's AstroPath mapping.

    Returns:
        A mapping of each name to its :class:`BaseName`, in that order.
    """
    obs = adata.obs
    names: dict[str, BaseName] = {}
    if lineage_column in obs:
        column = obs[lineage_column]
        if isinstance(column.dtype, pd.CategoricalDtype):
            values = column.cat.remove_unused_categories().cat.categories
        else:
            values = pd.unique(column.dropna())
        for value in values:
            names[str(value)] = BaseName(
                str(value), where(lineage_column, value), f"{lineage_column} == {value!r}"
            )
    if marker_column in obs:
        for name, bit in marker_bits(adata, markers).items():
            names.setdefault(
                name,
                BaseName(
                    name,
                    where(marker_column, bit, "bitwise_and"),
                    f"{marker_column} & {bit}",
                ),
            )
    for name, dtype in obs.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            names.setdefault(
                str(name),
                BaseName(
                    str(name), where(name, value=True), f"{name} is true", automatic=False
                ),
            )
    return names


def parse_phenotype(
    label: str, expression: str, names: Mapping[str, BaseName]
) -> tuple[Predicate, list[str]]:
    """Return the predicate of a phenotype expression over base names, and the names used.

    Args:
        label: The phenotype's name, for error messages.
        expression: Base names combined with ``&``, ``|``, ``~``, and parentheses, such as
            ``CD8 & ~MANApos_global``.
        names: The base names the expression may use.

    Returns:
        The predicate, built with :func:`~.where`, :func:`~.and_`, :func:`~.or_`, and
        :func:`~.not_`, and the base names it uses, in the order they first appear.

    Raises:
        CompartmentInputError: If the expression cannot be read or names an unknown name.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as error:
        raise CompartmentInputError(
            CompartmentInputError.PHENOTYPE_SYNTAX, label, expression, error.msg
        ) from error
    nodes = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Name)),
        key=lambda node: node.col_offset,
    )
    used = list(dict.fromkeys(node.id for node in nodes))
    if unknown := sorted(set(used) - set(names)):
        raise CompartmentInputError(
            CompartmentInputError.UNKNOWN_PHENOTYPE_NAMES, label, unknown, list(names)
        )

    def _build(node: ast.AST) -> Any:
        match node:
            case ast.Name(id=name):
                return names[name].predicate
            case ast.UnaryOp(op=ast.Invert(), operand=operand):
                return not_(_build(operand))
            case ast.BinOp(left=left, op=ast.BitAnd(), right=right):
                return and_(_build(left), _build(right))
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                return or_(_build(left), _build(right))
        raise CompartmentInputError(
            CompartmentInputError.PHENOTYPE_SYNTAX,
            label,
            expression,
            f"'{ast.unparse(node)}' is not a name or a combination with '&', '|', or '~'",
        )

    return _build(tree.body), used
