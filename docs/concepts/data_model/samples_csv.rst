.. _samples_csv:

==================================
samples.csv
==================================

When analyzing a set of samples, we can provide an input samples.csv file,
the default location for this file is shown above in :ref:`data_structure_diagram_doc`.
The code uses this file to build file names and make unique names for some
variables in the data models. An example schema of the file is shown below
followed by an example of a samples.csv file.

.. csv-table:: Samples CSV Schema
   :file: ./csv/samples_schema.csv
   :widths: 10, 10
   :header-rows: 1
   :class: longtable

.. csv-table:: Samples CSV Example
   :file: ./csv/samples.csv
   :widths: 5, 10, 10, 10
   :header-rows: 1
   :class: longtable

Loader keywords
---------------

A column named after a keyword of the modality's :term:`sample` loading function, such as
:func:`~.load_xenium`, sets that keyword for the :term:`sample` of each row. Each cell is
read by four rules:

1. An empty cell leaves the loader's default in place for that :term:`sample`.
2. A column whose name ends in ``_kwargs`` or ``_kwargs_io`` holds a JSON object, read as a
   mapping. Quote the cell and double each quote inside it.
3. In any other column, the text ``true`` or ``false``, in any case and with surrounding
   spaces, is a bool.
4. Every other cell is read as written. ``0`` and ``1`` are numbers, so write a flag as
   ``true`` or ``false``.

A column can therefore mix paths, bools, and empty cells. In this row of a Xenium project,
the :term:`sample` loads its cell boundaries from a named file, keeps the default for its
nucleus boundaries, and loads its cells label image with two levels:

.. code-block:: text

   sampleid,cells_boundaries,nucleus_boundaries,cells_labels,labels_models_kwargs
   sample_1,spatial_rna/cell_boundaries.parquet,,true,"{""scale_factors"": [2]}"
