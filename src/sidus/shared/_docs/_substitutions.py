"""Holds substitutions for docstrings."""

from dataclasses import dataclass
from typing import ClassVar

SUB_PATH_IO_NOTE = """
.. note::

    Always provide fully qualified paths when providing path arguments. Paths downstream
    of provided arguments will be referenced from the provided argument in the
    :ref:`data_structure_diagram_doc` but paths upstream will remain unchanged. The exception
    are *paths* that exist as properties but not arguments (most of the :spaceranger:`\\ `
    files), only file names should be provided.

.. seealso::

    :ref:`data_structure_diagram_doc`:
        - Diagram of the directory structure with path delination and descriptions.

    :spaceranger:`\\ `:
        - Description of the :spaceranger:`\\ ` output.

    :ref:`examples`:
        - For examples on how to load the data with our default readers.
"""

SAMPLE_ELEMENTS_SUPPORT = """
.. note::

    The ``sampleid`` and ``element`` arguments are used to perform a regex lookup
    during element selection. This has two use cases: 1) creates a sample cross-element
    context for downstream analysis, and 2) allows for shorthand input to these arguments
    vs having the full key for each element.

    Lookup precedence rules:

        - Explicit element key - the ``sampleid`` is only used to define cross-element context.
        - Elements that begin with the ``sampleid`` followed by an underscore and end with the
          ``element`` identifier (``sampleid`` prefixed by "sampleid\\_" are also included).
        - An element that ends with the ``element`` identifier and does not include the
          ``sampleid``.

    For example, ``sampleid="A"`` and ``images="images"`` would resolve to the following elements
    (in order of precedence):

        - ``sampleid_A_images``
        - ``A_images``
        - ``images``

    Thus, if we expand this to ``sampleid : ["A", "B", "C"]`` and ``images="images"`` we
    could resolve ``images`` elements for all three samples conveniently.

    Mappings can also be passed to the arguments. The keys of the mapping should specify
    either the ``sampleid`` or the ``element``, respectively. ``sampleid`` - ``element``
    specifics should be provided to an ``"elements"`` key under the ``sampleid``.

    For example, for ``sampleid``::

        sampleid = {
            "A": {"elements": {"images" : {"channels": ["DAPI", "PDL1"]}}}},
            "B": {"elements": {"images" : {"channels": "DAB"}}}},
        }

    For ``element``::

        element = {
            "cell_boundaries": {"column": "PD1"},
            "nuclei_boundaries": {"column": "phenotype"},
        }

    When mappings are resolved, precedence order (lowest to highest):

        1. Base context (applies to all samples/elements).
        2. Element-level context (applies to one element across all samples).
        3. Sample-level context (applies to all elements in one sample).
        4. Sample-Element-level context (applies to one element in one sample).

.. warning::

    If an ``element`` and ``sampleid`` are passed, and no elements match the ``sampleid``,
    all elements with the ``element`` label will be returned. This behavior is designed,
    but may be unexpected.
"""

SUB_ELEMENT_CONFIG_NOTE = """
.. note::

    The element configurations are interpreted from ``kwargs`` by downstream processing
    methods to determine how they should handle the element during processing events
    such as selection, data queries, filtering, plotting, and table annotation. For
    example, a ``bbox`` for an element would be interpreted to select data in the
    region, and a ``cmap`` would be applied to the element during plotting.
"""
SUB_QUERY_ELEMENT_KINDS = """
- Images: the raster with its channels, scale, bounding box, and coordinate system
  applied, see :meth:`~.ImageHandler.query`.
- Labels: the label image with its scale, bounding box, and coordinate system applied,
  sampled nearest neighbour, see :meth:`~.LabelsHandler.query`.
- Shapes: the frame annotated with the values projected from its table and filtered by
  ``where``, see :meth:`~.ShapesHandler.query`.
- Points: the lazy frame annotated the same way, see :meth:`~.PointsHandler.query`.
- Tables: the projected values aligned to ``axis``; with nothing projected, the table's
  ``X`` matrix restricted to the rows ``where`` keeps. See :meth:`~.TablesHandler.query`.
- Shapes, points, and tables whose query groups: the computed grouped relation, one row
  per group, see the Grouped plans section of :mod:`~.sidus.tools.query_api`.
"""
# continuation lines carry the four-space indent of a Returns section body
SUB_RASTER_RETURNS = """The transformed element for ``element_id``, or a dict of transformed
    elements keyed by element id when no element is named. A multiscale element with no
    scale given or set on the handler is returned as a :class:`~xarray.DataTree` with every
    scale transformed."""
# later entries carry the four-space indent of a Raises section body, their wraps eight
SUB_LABELS_KWARGS_RAISES = """\
:class:`~.SidusTypeError`: If the label image ``cmap`` is a DataFrame or another
        unsupported form, a ``cmap`` mapping key is not an integer id, or ``alpha`` is not
        a number.
    :class:`~.ColorMapError`: If the label image ``cmap`` is an unknown colormap name,
        holds no colors, holds a missing color (``None`` or NaN), or maps id ``0``.
    :class:`~.AlphaRangeError`: If ``alpha`` lies outside ``[0, 1]``.
    :class:`ValueError`: If the label image ``color`` or a color in its ``cmap`` is not a
        valid color. With ``color`` given, ``cmap`` is ignored and not validated."""
# fmt: off
PARAM_SUBSTITUTIONS = {
    "on_project": (
        "on_project: Perform only on the :term:`merged_key` of the :term:`datatype_key` "
        "group."
    ),
    "on_samples": (
        "on_samples: Perform only on the separate sample tables defined by having the same "
        ":term:`datatype_key`."
    ),
    "data": (
        "data: A :class:`~spatialdata.SpatialData`, ``SpatialElement``, "
        "or :class:`~anndata.AnnData` instance containing elements."
    ),
    "sampleid": (
        "sampleid: A sample identifier to use. Has two primary uses: 1) As an optional "
        "filter for element selection, and 2) To provide context for downsteam analysis "
        "across elements. If ``None``, no sampleid-based filtering is performed and no "
        "cross-element context is created. The optional ``sampleid`` matching is implicit "
        "during element lookup; the element name can include the sampleid but does not have "
        "to. Allowing the ``sampleid`` matching to be fuzzy enables cross-element context "
        "without having strict naming requirements for elements. See the note below for "
        "details on providing different input to these arguments."
    ),
    "element_type": (
        'element_type: One of "images", "labels", "shapes", "points", or "tables". When '
        "provided, restrict selection to that element type. If ``None``, all element types "
        "are resolved."
    ),
    "images": (
        "images: Image element to select in the SpatialData object. Allows "
        "an element name, an element suffix, sequence of names/suffixes, "
        "direct :class:`~xarray.DataArray`/:class:`~xarray.DataTree` objects, "
        "or a mapping of a name to specific element variables "
        '(e.g. ``{"images": {"channels": "channels"}}``). See the '
        "note below for details on providing different input to ``sampleid`` "
        "and ``element`` arguments."
    ),
    "labels": (
        "labels: Label image to select in the SpatialData object. Allows "
        "an element name, an element suffix, sequence of names/suffixes, "
        "direct :class:`~xarray.DataArray`/:class:`~xarray.DataTree` objects, "
        "or a mapping of a name to specific element variables "
        '(e.g. ``{"labels": {"scale": "scale0"}}``). '
        "A selection by ``sampleid`` alone selects every label image of the sample. See the "
        "note below for details on providing different input to ``sampleid`` "
        "and ``element`` arguments."
    ),
    "shapes": (
        "shapes: Shape element to select in the SpatialData object. Allows "
        "an element name, an element suffix, sequence of names/suffixes, "
        "direct :class:`~geopandas.GeoDataFrame` objects, "
        "or a mapping of a name to specific element variables "
        '(e.g. ``{"shapes": {"column": "layer_name"}}``). See the '
        "note below for details on providing different input to ``sampleid`` "
        "and ``element`` arguments."
    ),
    "points": (
        "points: Point element to select in the SpatialData object. Allows "
        "an element name, an element suffix, sequence of names/suffixes, "
        "direct :class:`~dask.dataframe.DataFrame` objects, "
        "or a mapping of a name to specific element variables "
        '(e.g. ``{"points": {"column": "phenotype"}}``). See the '
        "note below for details on providing different input to ``sampleid`` "
        "and ``element`` arguments."
    ),
    "tables": (
        "tables: Table element to select in the SpatialData object. Allows "
        "an element name, an element suffix, sequence of names/suffixes, "
        "direct :class:`~pandas.DataFrame` objects, "
        "or a mapping of a name to specific element variables "
        '(e.g. ``{"tables": {"column": "phenotype"}}``). See the '
        "note below for details on providing different input to ``sampleid`` "
        "and ``element`` arguments."
    ),

    "column": (
        "column: The values the query projects. Accepts a field name, a mapping that "
        "locates the field (for example by ``table_key`` or ``layer_name``), a list of "
        "those forms, or a built column expression such as :func:`~.col`, "
        ":func:`~.agg`, or :func:`~.alias`. Fields resolve against "
        "the element and the table annotating it."
    ),
    "var_column": (
        "var_column: Optional ``table.var`` column used to resolve values keyed by "
        "``column``. When provided in target specs, ``column`` values are interpreted "
        "against the specified ``var`` column."
    ),
    "where": (
        "where: The filter selecting the rows the query keeps. Accepts a field name, a "
        "mapping of fields to the values they must match, a mapping keyed by ``and``, "
        "``or``, or ``not`` that combines its contents, a list of those forms (a row is "
        "kept when any item matches), or a built predicate such as "
        ":func:`~.where` or :func:`~.and_`."
    ),
    "groupby": (
        "groupby: The keys that group the rows left after restriction and filter; every "
        "projection beside them is a key or a reduction. Accepts a key name, a mapping "
        "that locates the key, a list of those forms, or a built column expression. The "
        "result holds one row per observed group in ``sorted`` order, the key columns "
        "leading and each reduction after, named for its field; with nothing projected, "
        "the key columns alone. A row whose key is missing names no group, and a merged "
        "table pools its samples unless the sample column is keyed or restricted. Build "
        "the grouping with :func:`~.groupby` to list the groups returned or to "
        "order them ``first_seen``. See the Grouped plans section of "
        ":mod:`~.query_api`."
    ),
    "how": (
        "how: The join policy between a spatial element and its annotating table: "
        "``inner`` keeps only annotated rows and ``left`` keeps every row of the element. "
        "Exclusive with ``join``."
    ),
    "join": (
        "join: An explicit join between a spatial element and its annotating table, as a "
        "mapping of join fields or a built :func:`~.join`. Fields left unset are "
        "completed from the element's annotation. Exclusive with ``how``."
    ),
    "select": (
        "select: A built plan from :func:`~.select`. Given alone it is the "
        "whole query; given with ``column``, ``where``, ``groupby``, ``how``, or ``join`` "
        "its clauses come first and the keyword clauses merge after them."
    ),
    "coordinate_system": (
        "coordinate_system: Coordinate system selector or validator for resolved elements. "
        "If provided with a :class:`~spatialdata.SpatialData` input, elements are filtered "
        "to that coordinate system before selection. If ``None``, all coordinate systems "
        "are considered. If ``False``, coordinate-system consistency validation is skipped."
    ),
    "bbox": (
        "bbox: A bounding box to use as a spatial filter on selected elements."
    ),
    "raster_scale": "scale: The scale at which to retrieve a multiscale element.",
    "raster_coordinate_system": (
        "coordinate_system: The coordinate system to transform the element into. If "
        "``None``, the one set on the element or the handler."
    ),
    "raster_bbox": (
        "bbox: The bounding box of the output in the target coordinate system. If ``None``, "
        "the bounding box set on the element or the handler, else the bounds set on the "
        "handler or the element, which default to the element's extent."
    ),
    "raster_kwargs": (
        "**kwargs: Transform and tiling keywords, as accepted by "
        ":class:`~.ApplyTransformsToImages`, such as ``output_chunks``, ``overlap``, and "
        "``min_coverage``. An ``image_interp`` mapping of "
        ":func:`~scipy.ndimage.map_coordinates` keywords sets how the element is sampled "
        "when it is resampled under a transform."
    ),
    "allow_extras": (
        "allow_extras: Permit configuration keys outside the supported element "
        "properties and query keys. ``False`` raises for unknown keys, ``True`` skips "
        "the check entirely, and a collection of names allows those keys in addition "
        "to the supported set. Allowed extras are stored on the built requests and "
        "surface in the resolved element ``kwargs``."
    ),
    "allow_table_queries": (
        "allow_table_queries: Whether a table may be selected with a query. ``False`` "
        "raises for a table that a ``column``, ``where``, ``groupby``, or ``layer_name`` "
        "selection applies to, for a caller that reads every table whole."
    ),
    "set_table_annotation_target": (
        "set_table_annotation_target: If ``True``, update table annotation metadata using "
        ":meth:`~spatialdata.SpatialData.set_table_annotates_spatialelement` when a "
        "table-derived annotation target is resolved."
    ),
    "request_sampleid": (
        "sampleid: Sampleid for the request, used as an optional prefix for element "
        "lookup in the SpatialData instance. Requests without a sample ID apply to "
        "all samples."
    ),
    "request_name": (
        "name: Alias used for downstream processing and labeling. When requests are "
        "built from a mapping or sequence, the mapping key or sequence index is used "
        "as the ``name``."
    ),
    "request_coordinate_system": (
        "coordinate_system: Coordinate system for the request. For direct element "
        "objects it drives transform validation at registration: an element that does "
        "not carry the coordinate system gets an ``Identity`` transformation for it "
        '("global" when no coordinate system is set). For other requests it is stored '
        "as element-level spatial context that overrides the shared "
        ":class:`~.SpatialContext` value for this element downstream."
    ),
    "request_config_kwargs": (
        "**kwargs: Additional configuration for how the element should be handled "
        "during processing, restricted to the supported element properties (``bbox``, "
        "``scale``, ``channels``, etc.) and query keys (``column``, ``where``, etc.) "
        "an element uses for processing its specific data type."
    ),
    "strict": (
        "strict: If ``False``, return all elements of ``element_type`` when neither "
        "``sampleid`` nor an element identifier is provided."
    ),
    #
    "imshow_kwargs": (
        "imshow_kwargs: Keyword arguments for the image layer style; see "
        ":class:`~.ImageStyle`."
    ),
    "labels_kwargs": (
        "labels_kwargs: Keyword arguments for the label image style, which takes ``cmap``, "
        "``alpha``, ``color``, and any :meth:`~matplotlib.axes.Axes.imshow` keyword; see "
        ":class:`~.LabelsStyle`. The plot draws each label image as its own layer, in the "
        "order the label images are selected; a sample-only selection draws them in the "
        "order the SpatialData object holds them."
    ),
    "shapes_kwargs": (
        "shapes_kwargs: Keyword arguments for the shapes layer style; see "
        ":class:`~.ShapeStyle`."
    ),
    "points_kwargs": (
        "points_kwargs: Keyword arguments for the points layer style; see "
        ":class:`~.PointsStyle`."
    ),
}
# fmt: on


@dataclass
class PlotDocs:
    """plot docstrings."""

    BASIS = (
        "The basis for the plot, either 'obs', 'var', or 'var_columns'. Only one ``basis`` "
        "can be provided at a time."
    )
    COLORBY = "A column from ``obs`` to use to color the plot by. The default is ``None``."
    COLUMN = (
        "A column or list of column names to plot. If multiple columns are provided "
        "multiple plots will be rendered."
    )
    DIMENSIONS = (
        "A tuple or list of tuples to plot. If ``basis`` is 'var' the ``dimensions`` should "
        "indicate ``var_names`` or, if ``var_column`` is provided, correspond to categories "
        "in the ``var_column``. If ``basis`` is 'var_columns' the ``dimensions`` should "
        "indicate the columns from ``var`` to use. If the ``basis`` is a field from 'obsm', "
        "the ``dimensions`` should be integers corresponding to which ``dimensions`` to use. "
        "If a list of tuples is passed, multiple plots will be rendered."
    )
    DYNAMIC = (
        "Whether or not to return a DynamicMap with buttons for changing plotted elements or "
        "the plot element itself (only valid if a single plot is to be rendered)."
    )
    GROUPS = (
        "Groups from the ``colorby`` column to plot (only valid if the ``colorby`` column is "
        "categorical (defined as having ``dtypes``  of integer or string or having less than "
        "50 elements). ``groups`` will be cast to all plots."
    )
    GROUPBY = (
        "A column from ``obs`` to use to group the plot by. The default is ``None``. For "
        "histograms, each group is rendered in a separate plot. For other plots the groups "
        "are rendered in the same plot."
    )
    KDE = (
        "When plotting a histogram, whether or not to plot the density or frequency of "
        "observations."
    )
    KIND = (
        "The kind of plot to make, options are 'histogram', 'bar', and 'violin'. "
        "More may be added."
    )
    LAYER = (
        "A layer from the :attr:`~anndata.AnnData.layers` attribute of the ``table_name`` "
        "to plot. Defaults to use ``X``."
    )
    SDATA = "The ``SpatialData`` instance containing tables to plot."
    TABLE_NAME = (
        "The table or list of tables from the ``sdata`` to plot. If multiple table names "
        "are provided multiple plots will be rendered."
    )
    USELOG = (
        "Plot as log, allows natural log plus 1 and changing for log in dynamic mode. "
        "Options are ``False``, 'logx', 'logy', 'log', 'log1p', 'log1px', 'log1py'."
    )
    VAR_COLUMN = (
        "A column from the ``var`` table to use for the ``dimensions``, for example "
        "alternative 'gene names'. Similar to ``basis`` only one ``var_column`` can be "
        "provided at a time."
    )

    BASIC: ClassVar[dict[str, str]] = {
        "BASIS": BASIS,
        "COLORBY": COLORBY,
        "COLUMN": COLUMN,
        "DIMENSIONS": DIMENSIONS,
        "DYNAMIC": DYNAMIC,
        "GROUPS": GROUPS,
        "GROUPBY": GROUPBY,
        "KDE": KDE,
        "KIND": KIND,
        "LAYER": LAYER,
        "SDATA": SDATA,
        "TABLE_NAME": TABLE_NAME,
        "USELOG": USELOG,
        "VAR_COLUMN": VAR_COLUMN,
    }


SUBSTITUTION_REFS = {
    "path_io_note": SUB_PATH_IO_NOTE,
    "sample_elements_support": SAMPLE_ELEMENTS_SUPPORT,
    "element_config_note": SUB_ELEMENT_CONFIG_NOTE,
    "query_element_kinds": SUB_QUERY_ELEMENT_KINDS,
    "raster_returns": SUB_RASTER_RETURNS,
    "labels_kwargs_raises": SUB_LABELS_KWARGS_RAISES,
    **PARAM_SUBSTITUTIONS,
    **PlotDocs.BASIC,
}
