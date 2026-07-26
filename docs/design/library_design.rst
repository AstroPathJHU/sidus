.. include:: ./../defs/external_refs.txt

.. _library_design_doc:

==================================
Library Design
==================================

This section details information related to the library design.

The library was designed around :class:`~spatialdata.SpatialData` and extends
the provided :class:`~spatialdata.SpatialData` readers providing improved
scalability for analysis of multiple samples. *sidus* does this in a few ways, 
first by standardizing element names and adding some additional
attribute descriptions to the :term:`sidus_attributes` :attr:`~anndata.AnnData.uns`
field of the :attr:`~spatialdata.SpatialData.tables` elements. This allows us
to automate basic QC methods across a set of samples and align/merge data
across the samples. It also allows us to provide a clean interface for spatial
plots of the samples in the :mod:`.plotting` interface. 

Next, the library implements a standarized :ref:`data_organization_doc`
to further increase scalability that resembles how we set up data for our projects.
We use this data structure to set up appropriate links for different files when
building objects for analysis across samples. Importantly, the links created 
inside the |python| objects are fully modifable and the names of
most components of the directory tree can be added as input variables when
loading data. This means you can organize your data however you want and still
use our package. For more details, see the :ref:`data_organization_doc` section and for
examples of this in action see the tutorials on loading datasets in the
:ref:`examples` section. 

.. grid:: 1 2 3 3
   :gutter: 4

   .. grid-item-card:: :material-outlined:`info;2em;sd-text-primary` Data Structure Description
      :link: schema/data_organization_schema
      :link-type: doc

      A overview description of the
      data organization schema

   .. grid-item-card:: :material-outlined:`storage;2em;sd-text-primary` Data Structure Diagram
      :link: schema/data_structure_diagram
      :link-type: doc
      
      A data structure diagram
      with linked definitions for referencing


   .. grid-item-card:: :material-outlined:`article;2em;sd-text-primary` samples.csv
      :link: schema/samples_csv
      :link-type: doc
      
      A desciption of the samples.csv
      file for samples in a project
      with column definitions and
      an example

.. toctree::
   :caption: Data Organization Schema
   :hidden:

   schema/data_organization_schema
   schema/data_structure_diagram
   schema/samples_csv
