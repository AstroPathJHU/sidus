:html_theme.sidebar_secondary.remove:

.. include:: ./defs/external_refs.txt


.. _sidus_home_page:

.. image:: ./_figs/sidus_logo_wide.png
   :alt: sidus (Scalable Interface for Data and Universal Spatial-Omics)
   :class: dark-light
   :align: center

=========================================================

.. image:: https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=ffdd54
   :alt: Python 3.11

.. image:: https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=ffdd54
   :alt: Python 3.12

.. image:: https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=ffdd54
   :alt: Python 3.13

-------------------------------------------------------------------------------

*sidus* is a |python| package designed for convenient and scalable analysis of
multiomic spatial data across multiple samples and modalities. The name *sidus*,
meaning "a group of stars" or "constellation" in Latin, reflects the package's
inspiration from astronomy.

At it's core, *sidus* leverages the :class:`~spatialdata.SpatialData` format,
introducing modifications that enable a clean, streamlined analysis and plotting
API. These enhancements facilitate seamless integration with interactive
visualization tools, with most plotting functionalities built on the
|holoviews| backend for a rich, dynamic user experience.

Furthermore, *sidus* supports standardized analysis by unifying element naming
conventions and adding the :term:`sidus attributes` within the :attr:`~anndata.AnnData.uns`
in the :attr:`~spatialdata.SpatialData.tables` of a :class:`~spatialdata.SpatialData`
instance. Its robust and scalable data architecture, built around a flexible
:ref:`data_organization_doc`, ensures efficient handling and analysis of diverse
multiomic spatial datasets from multiple samples.

-------------------------------------------------------------------------------

.. grid:: 1 2 2 4
   :gutter: 3

   .. grid-item-card:: :material-outlined:`info;2em;sd-text-primary` Introduction
      :link: intro/introduction
      :link-type: doc

      Learn about the core functionality of
      *sidus*, how to :ref:`install the package<install_py_package>`,
      and ways to :ref:`contributing_doc` to its development.
   
   .. grid-item-card:: :material-outlined:`schema;2em;sd-text-primary` Library Design
      :link: design/library_design
      :link-type: doc
      
      Explore the package’s architecture,
      including data organization and
      primary data structures.

   .. grid-item-card:: :material-outlined:`data_exploration;2em;sd-text-primary` Tutorials
      :link: pkg_examples_tutorials/examples_and_tutorials
      :link-type: doc
      
      Follow step-by-step guides to apply
      *sidus* to real-world analysis tasks.

   .. grid-item-card:: :material-outlined:`api;2em;sd-text-primary` API
      :link: _generated/index
      :link-type: doc
      
      Access detailed API documentation
      to understand and use classes, methods,
      and functions within *sidus*.

-------------------------------------------------------------------------------

.. toctree::
   :hidden:
   :caption: Components

   intro/introduction
   design/library_design
   pkg_examples_tutorials/examples_and_tutorials

*sidus* API:
----------------------

.. autoapisummary::

   sidus.analysis
   sidus.externals
   sidus.io
   sidus.tools
   sidus.plotting
   sidus.preprocessing

.. toctree::
   :hidden:
   :caption: API

   API <_generated/index>
   
