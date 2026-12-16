.. include:: ./../defs/external_refs.txt

.. _development_doc:

===========
Development
===========

.. rst-class:: section-subtitle

Contribute code and documentation to *sidus*.

These pages are for anyone changing *sidus*. Start with :doc:`contributing` for the branch,
review, and formatting rules, then :doc:`building_the_docs` before changing a docstring or
page. Report a problem or propose a change with an |sidus_issue|.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :material-outlined:`library_add;2em;sd-text-primary` Contributing
      :link: contributing
      :link-type: doc

      Branches, pull requests, and code formatting.

   .. grid-item-card:: :material-outlined:`account_tree;2em;sd-text-primary` Architecture
      :link: architecture
      :link-type: doc

      How data flows through the subpackages, and which one owns each step.

      :bdg-secondary:`In preparation`

   .. grid-item-card:: :material-outlined:`menu_book;2em;sd-text-primary` Building the Docs
      :link: building_the_docs
      :link-type: doc

      Document a new subpackage and build the documentation locally.

   .. grid-item-card:: Showing Plots from Panel
      :img-top: imgs/example.png
      :link: show_panels
      :link-type: doc

      Show a static image of an interactive plot in a notebook page.

.. toctree::
   :hidden:

   contributing
   architecture
   building_the_docs
   show_panels
