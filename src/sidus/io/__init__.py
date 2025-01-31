"""
Module for loading datasets from a :term:`sample` or :term:`project`.

The *sidus* :mod:`.io` module provides efficient readers for loading spatial
omics data for a :term:`sample` or multiple :term:`sample`\\s into a
:class:`~spatialdata.SpatialData` instance. Data can also be loaded by the
standard `spatialdata_io` package and made *sidus* compatible with
:func:`.update_sidus_attrs`. However, the *sidus* :mod:`.io`
differs from the standard `spatialdata_io` package in a few significant
ways, which are detailed below and highlighted in the :ref:`loading_data`
tutorial.

First, the *sidus* :mod:`.io` module names elements using a :term:`sample`
specific indentifier (i.e. the :term:`sampleid`). Second, the module uses
:func:`.update_sidus_attrs` to add :term:`sidus attributes`. Next, the
:mod:`.io` module is flexibly designed around a robust and scalable
:ref:`data organization structure<data_organization_doc>`. Finally, the
:mod:`.io` module uses these features to introduce seemless and convenient
:term:`project` level loaders for multiple :term:`sample`\\s into a single
:class:`~spatialdata.SpatialData` instance.

Importantly, standardizing the naming convention of elements and using the
:term:`sidus attributes` allows downstream plotting and analysis methods to
be conviently applied across multiple :term:`sample`\\s in a :term:`project`.
"""

from .loaders.astropath import load_astropath
from .loaders.astropath import add_astro_image
from .loaders.astropath import add_astro_shape
from .loaders.astropath import add_table_from_dataframe
from .loaders.visium import load_visium
from .sidus_io import load_project

__all__ = (
    "load_visium",
    "load_astropath",
    "add_astro_image",
    "add_astro_shape",
    "add_table_from_dataframe",
    "load_project",
)
