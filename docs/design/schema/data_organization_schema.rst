.. include:: ./../../defs/external_refs.txt

.. _data_organization_doc:

================
Data Structure
================

This section outlines the default data organization structure expected by the package,
with examples provided in :ref:`data_structure_diagram_doc`. The structure is largely
inspired by the formats used in the |sdss| and closely resembles the |bids| model.

While the code is designed to work with this format, most paths can be customized
when loading a sample into :class:`~spatialdata.SpatialData`. However, when attempting
to autoload and analyze multiple samples, adherence to this format becomes
more critical. Details on input variables for these objects are available in their
respective documentation and are also summarized in the following sections.
Throughout the documentation, references to input paths will often point back to
this section.

If your data is organized differently, it may be more straightforward to construct
separate :class:`~spatialdata.SpatialData` objects and then concatenate them.
For more information on loading the data, refer to the :ref:`sidus_examples` section.

This organizational schema serves as a reference for understanding the default
input/output structure. When specifying input paths, always use full paths 
(as emphasized throughout the package documentation). The code will treat
input paths as literals, overriding default references unless otherwise noted.

.. grid:: 1 2 2 2
   :gutter: 5

   .. grid-item-card:: :material-outlined:`storage;2em;sd-text-primary` Data Structure Diagram
      :link: data_structure_diagram
      :link-type: doc

      A data structure diagram
      with linked definitions for referencing

   .. grid-item-card:: :material-outlined:`article;2em;sd-text-primary` samples.csv
      :link: samples_csv
      :link-type: doc
      
      A desciption of the samples.csv
      file for samples in a project
      with column definitions and
      an example
