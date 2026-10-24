.. _examples:

=======================
Examples and Tutorials
=======================

Here we provided an introduction to some of the base functionality of ``sidus``. 
Full descriptions can be found in the :ref:`API<api>` section of the
documentation.

.. note::
   
   - '*': Beside the names indicates tutorials that have not been started
   - '+': Indicates tutorials that are in progress

Core Functionality of ``sidus``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. grid:: 1 2 3 3
   :gutter: 2


   .. grid-item-card:: 
      :img-top: core/imgs/loading.png
      :link: core/loading_data
      :link-type: doc
      :text-align: center

      Learn how to load datasets with ``sidus`` from
      a single sample or a project of samples with
      the :mod:`.io` module.
   
   .. grid-item-card:: 
      :img-top: core/imgs/plotting.png
      :link: core/plotting_elements
      :link-type: doc
      :text-align: center
      
      Learn how to plot different elements
      with ``sidus`` using the :mod:`.plotting`
      module.

   .. grid-item-card::
      :img-top: core/imgs/selecting.png
      :link: core/selecting_data
      :link-type: doc
      :text-align: center

      Learn how to select elements and query
      their data with the :func:`~sidus.tools.query`
      function and the query factories in
      :mod:`sidus.tools`.


.. toctree::
   :hidden:
   :caption: Core Functionality of sidus

   core/loading_data
   core/plotting_elements
   core/selecting_data


Spatial Data Primers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. grid:: 1 2 3 3
   :gutter: 2


   .. grid-item-card:: 
      :link: spatialdata_primers/images
      :link-type: doc
      :text-align: center

      A primer on accessing images for those new
      to working with ``SpatialData``.

.. toctree::
   :hidden:
   :caption: Spatial Data Primers

   spatialdata_primers/images


Technology Focus
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. grid:: 1 2 3 3
   :gutter: 2


   .. grid-item-card:: 
      :link: technology_focus/xenium
      :link-type: doc
      :text-align: center

      Loading and Plotting Xenium Data
   
   .. grid-item-card:: 
      :img-top: technology_focus/imgs/visium.png
      :link: technology_focus/visium
      :link-type: doc
      :text-align: center
      
      Analyze a 10x Visium slide with
      ``sidus`` using the :mod:`.tools` and
      :mod:`.analysis` modules
   
   .. grid-item-card:: 
      :link: technology_focus/astropath
      :link-type: doc
      :text-align: center

      Analyze AstroPath slides with
      ``sidus``
   

.. toctree::
   :hidden:
   :caption: Technology Focus

   technology_focus/xenium
   technology_focus/visium
   technology_focus/astropath


Spatial
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card::
      :link: spatial/spatial_clustering
      :link-type: doc
      :text-align: center

      Perform spatial clustering

.. toctree::
   :hidden:
   :caption: Spatial

   spatial/spatial_clustering


Help Building & Adding to Documentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. grid:: 1 2 3 3
   :gutter: 2


   .. grid-item-card::
      :img-top: documentation/imgs/example.png 
      :link: documentation/show_panels
      :link-type: doc
      :text-align: center

      Showing Plots from Panel in Documentation


.. toctree::
   :hidden:
   :caption: Help Building & Adding to Documentation

   documentation/show_panels