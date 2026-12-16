.. include:: ./../defs/external_refs.txt

.. _user_guide_doc:

==========
User Guide
==========

.. rst-class:: section-subtitle

Load, select, query, and plot spatial data with *sidus*.

Each page covers one capability on small example datasets. Start with :doc:`loading_data`,
which builds the :class:`~spatialdata.SpatialData` objects the other pages work with.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Loading Data
      :img-top: imgs/loading.png
      :link: loading_data
      :link-type: doc

      Load a single sample or a project of samples with the :mod:`.io` module.

   .. grid-item-card:: Selecting and Querying Data
      :img-top: imgs/selecting.png
      :link: selecting_data
      :link-type: doc

      Select elements and query their data with the :func:`~.sidus.tools.query_api.query`
      function and the query factories.

   .. grid-item-card:: Plotting Elements
      :img-top: imgs/plotting.png
      :link: plotting_elements
      :link-type: doc

      Plot images, labels, shapes, and points with the :mod:`.plotting` module.

   .. grid-item-card:: :material-outlined:`image;2em;sd-text-primary` Accessing Images
      :link: images
      :link-type: doc

      A primer on image elements for those new to ``SpatialData``.

   .. grid-item-card:: :material-outlined:`transform;2em;sd-text-primary` Transformations
      :link: transformations
      :link-type: doc

      Read, set, and apply the transformations that place elements in a coordinate system.

      :bdg-secondary:`In preparation`

.. toctree::
   :hidden:

   loading_data
   selecting_data
   plotting_elements
   images
   transformations
