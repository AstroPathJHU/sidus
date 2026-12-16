.. include:: ./../defs/external_refs.txt

.. _concepts_doc:

===================
Concepts & Methods
===================

.. rst-class:: section-subtitle

The data model and the spatial methods behind *sidus*.

These pages explain how *sidus* organizes data and how its spatial methods work, for readers
who want to know what a result means before relying on it. The :doc:`data_model/index`
describes the data organization every loader expects.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: :material-outlined:`account_tree;2em;sd-text-primary` Data Model
      :link: data_model/index
      :link-type: doc

      Element names, table attributes, and the directory layout of a project.

   .. grid-item-card:: :material-outlined:`grid_4x4;2em;sd-text-primary` Coordinate Systems
      :link: coordinate_systems
      :link-type: doc

      How elements are placed in coordinate systems, and how queries and plots choose one.

      :bdg-secondary:`In preparation`

   .. grid-item-card:: :material-outlined:`layers;2em;sd-text-primary` Spatial Alignment
      :link: spatial_alignment
      :link-type: doc

      How elements from one or more modalities share a coordinate system.

      :bdg-secondary:`In preparation`

   .. grid-item-card:: :material-outlined:`tune;2em;sd-text-primary` Normalization
      :link: normalization
      :link-type: doc

      Normalization methods for expression and image measurements.

      :bdg-secondary:`In preparation`

   .. grid-item-card:: :material-outlined:`scatter_plot;2em;sd-text-primary` Spatial Algorithms
      :link: spatial_algorithms
      :link-type: doc

      Neighborhood analysis, spatial clustering, and the assumptions behind them.

      :bdg-secondary:`In preparation`

.. toctree::
   :hidden:

   data_model/index
   coordinate_systems
   spatial_alignment
   normalization
   spatial_algorithms
