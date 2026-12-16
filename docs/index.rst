:layout: landing
:content_max_width: 72rem

.. include:: ./defs/external_refs.txt


.. _sidus_home_page:

=====
sidus
=====

.. div:: sidus-hero

   .. div:: sidus-hero-body

      .. image:: ./_static/brand/sidus_wordmark_dark.svg
         :alt: sidus
         :class: sidus-hero-wordmark no-scaled-link dark-light
         :width: 250px

      .. rst-class:: sidus-hero-kicker

      Scalable Interface for Data and Universal Spatial-Omics

      .. rst-class:: sidus-hero-headline

      A unified framework for multimodal spatial omics analysis.

      .. rst-class:: sidus-hero-lede

      *sidus* is an open-source |python| framework that provides a unified
      interface for the integration, querying, analysis, and visualization of
      spatial omics data.

      .. div:: sidus-hero-actions

         .. button-ref:: getting_started/index
            :ref-type: doc
            :class: sidus-btn sidus-btn-primary

            Quick Start

         .. button-ref:: tutorials/index
            :ref-type: doc
            :class: sidus-btn sidus-btn-outline

            Explore Tutorials

         .. button-link:: https://github.com/AstroPathJHU/sidus
            :class: sidus-btn sidus-btn-ghost

            :octicon:`mark-github` GitHub

.. grid:: 1 1 2 2
   :gutter: 4
   :class-container: sidus-overview

   .. grid-item::

      Spatial omics technologies provide increasingly detailed measurements of
      biological systems, capturing molecular expression, tissue morphology,
      cellular identity, and spatial organization. Integrating these
      measurements across technologies, specimens, and spatial scales remains
      a computational challenge.

   .. grid-item::

      Built on :class:`~spatialdata.SpatialData`, *sidus* extends the spatial
      data ecosystem with standardized :ref:`data organization
      <data_organization_doc>`, spatially aware operations, and scalable
      computational workflows that support analysis across multiple samples
      and modalities.

.. figure:: ./_static/brand/showcase_placeholder.svg
   :alt: Placeholder for the sidus showcase figure
   :class: no-scaled-link dark-light
   :figclass: sidus-showcase
   :width: 100%

   Showcase figure in preparation: spatial imaging, cellular measurements,
   spatial querying, and downstream analysis across representative
   technologies.


Core capabilities
-----------------

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: sidus-capabilities

   .. grid-item-card:: :material-outlined:`hub;1.6em` Multimodal integration
      :link: user_guide/loading_data
      :link-type: doc

      Integrate molecular measurements, microscopy images, cellular
      annotations, and other spatial data within a common computational
      framework.

   .. grid-item-card:: :material-outlined:`filter_alt;1.6em` Spatial querying
      :link: user_guide/selecting_data
      :link-type: doc

      Select, filter, join, and aggregate heterogeneous spatial data through
      a unified, composable query interface.

   .. grid-item-card:: :material-outlined:`scatter_plot;1.6em` Spatial analysis
      :link: tutorials/spatial_clustering
      :link-type: doc

      Investigate cellular organization, molecular heterogeneity, spatial
      neighborhoods, and tissue architecture.

   .. grid-item-card:: :material-outlined:`transform;1.6em` Coordinate transformations
      :link: concepts/index
      :link-type: doc

      Query and analyze spatial elements across coordinate systems while
      accounting for their spatial transformations.

   .. grid-item-card:: :material-outlined:`insights;1.6em` Interactive visualization
      :link: user_guide/plotting_elements
      :link-type: doc

      Explore molecular expression, tissue morphology, and spatial
      relationships through integrated, interactive visualizations.

   .. grid-item-card:: :material-outlined:`dynamic_feed;1.6em` Scalable computation
      :link: concepts/data_model/index
      :link-type: doc

      Work with large images, extensive cellular datasets, and collections of
      specimens through scalable data representations and computational
      operations.


Tutorials
---------

.. grid:: 1 2 2 4
   :gutter: 3
   :class-container: sidus-workflows

   .. grid-item-card:: Imaging-based spatial transcriptomics
      :img-top: ./_static/brand/workflow_xenium.svg
      :class-img-top: dark-light
      :img-alt: Abstract point field illustration
      :link: tutorials/xenium
      :link-type: doc

      Explore cellular and molecular organization in Xenium datasets.

   .. grid-item-card:: Spatial transcriptomics
      :img-top: ./_static/brand/workflow_visium.svg
      :class-img-top: dark-light
      :img-alt: Abstract spot array illustration
      :link: tutorials/visium
      :link-type: doc

      Investigate spatial expression patterns in Visium datasets.

   .. grid-item-card:: Multiplex immunofluorescence
      :img-top: ./_static/brand/workflow_mif.svg
      :class-img-top: dark-light
      :img-alt: Abstract cell field illustration
      :link: tutorials/astropath
      :link-type: doc

      Analyze cellular phenotypes and tissue architecture in whole-slide
      specimens.

   .. grid-item-card:: Spatial domain identification
      :img-top: ./_static/brand/workflow_domains.svg
      :class-img-top: dark-light
      :img-alt: Abstract spatial domain illustration
      :link: tutorials/spatial_clustering
      :link-type: doc

      Characterize spatially organized cellular and molecular populations.


The sidus ecosystem
-------------------

*sidus* provides a general-purpose foundation for spatial omics analysis and
interoperability with specialized scientific software.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: sidus-ecosystem

   .. grid-item-card:: AstroPathDB
      :link: https://docs.astropath.org/

      Computational access to large-scale multiplex immunofluorescence
      datasets.


Citation and publications
-------------------------

If you use *sidus* in your research, please cite the software and relevant
methodological publications.

.. admonition:: In preparation
   :class: note

   Citation details, publications, and acknowledgments will be listed here.
   Until then, please reference the
   `sidus repository <https://github.com/AstroPathJHU/sidus>`_.


.. toctree::
   :hidden:

   getting_started/index
   user_guide/index
   concepts/index
   tutorials/index
   API Reference <_generated/index>
   development/index
