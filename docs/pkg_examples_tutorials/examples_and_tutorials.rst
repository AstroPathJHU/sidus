.. _examples:

=======================
Examples and Tutorials
=======================

Here we provided an introduction to some of the base functionality of *sidus*. 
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

      Learn how to load datasets with *sidus* from
      a single sample or a project of samples with
      the :mod:`.io` module.
   
   .. grid-item-card:: 
      :img-top: core/imgs/plotting.png
      :link: core/plotting_elements
      :link-type: doc
      :text-align: center
      
      Learn how to plot different elements
      with *sidus* using the :mod:`.plotting`
      module.
   
   .. grid-item-card:: 
      :img-top: core/imgs/visium_analysis.png
      :link: core/visium_analysis
      :link-type: doc
      :text-align: center
      
      Analyze a 10x Visium slide with
      *sidus* using the :mod:`.tools` and
      :mod:`.analysis` modules

.. toctree::
   :hidden:
   :caption: Core Functionality of *sidus*

   core/loading_data
   core/plotting_elements
   core/visium_analysis


Technology Focus
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. grid:: 1 2 3 3
   :gutter: 2


   .. grid-item-card:: 
      :link: technology_focus/xenium
      :link-type: doc
      :text-align: center

      Loading and Plotting Xenium Data
   

.. toctree::
   :hidden:
   :caption: Technology Focus

   technology_focus/xenium