.. include:: ./../defs/external_refs.txt

.. _getting_started_doc:

===============
Getting Started
===============

.. rst-class:: section-subtitle

Install *sidus* and run a first spatial analysis.

*sidus* is installed from a clone of its repository into a |uv| environment. Start with
:doc:`installation`; :doc:`setting_up_a_local_environment` adds an editor and |jupyter| for
working through the notebooks in the :ref:`user_guide_doc` and :ref:`tutorials_doc`.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: :material-outlined:`download;2em;sd-text-primary` Installation
      :link: installation
      :link-type: doc

      Clone the repository and install the locked dependencies.

   .. grid-item-card:: :octicon:`codespaces;2em;sd-text-primary` Local Environment
      :link: setting_up_a_local_environment
      :link-type: doc

      Set up |uv|, an editor, and |jupyter| for analysis or development.

   .. grid-item-card:: :material-outlined:`rocket_launch;2em;sd-text-primary` First Spatial Analysis
      :link: first_spatial_analysis
      :link-type: doc

      Load, select, query, and plot a public dataset from start to finish.

      :bdg-secondary:`In preparation`

.. toctree::
   :hidden:

   installation
   setting_up_a_local_environment
   first_spatial_analysis
