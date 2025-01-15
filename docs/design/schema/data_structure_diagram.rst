.. include:: ./../../defs/external_refs.txt

.. _data_structure_diagram_doc:

==================================
Data Structure Diagram
==================================

This diagram illustrates the data organization structure. The format
used for references is: "`variable_name`: 'example'". Where applicable,
`variable_name` links to a glossary definition, and default values are
indicated by "\*".

The structure is based on the data organization used by |sdss| and
is similar to the |bids| model.”

--------------------------------------------------------------------------

|  :material-outlined:`folder_open;2em;sd-text-primary` :term:`project_path`: 'x:'
|    :material-outlined:`article;2em;sd-text-primary` :ref:`samples_csv`
|    :material-outlined:`folder;2em;sd-text-primary` :term:`sampleid`: 'sampleid_0'
|    :material-outlined:`folder;2em;sd-text-primary` :term:`sampleid`: 'sampleid_1'
|    :material-outlined:`folder_open;2em;sd-text-primary` :term:`sampleid`: 'sampleid_2'   
|      :material-outlined:`folder_open;2em;sd-text-primary` :term:`spatial_rna_path`: 'spatial_rna' *
|        :material-outlined:`article;2em;sd-text-primary` ``barcodes``: 'barcodes.tsv' *
|        :material-outlined:`article;2em;sd-text-primary` ``features``: 'features.tsv' *
|        :material-outlined:`perm_media;2em;sd-text-primary` ``filtered_features``: 'filtered_features_bc_matrix.h5' *
|        :material-outlined:`perm_media;2em;sd-text-primary` ``raw_features``: 'raw_features_bc_matrix.h5' *
|        :material-outlined:`grid_on;2em;sd-text-primary` ``matrix``: 'matrix.mtx' *
|        :material-outlined:`perm_media;2em;sd-text-primary` ``spaceranger_spatial``: 'spatial' *
|    :material-outlined:`folder;2em;sd-text-primary` :term:`sampleid`: 'sampleid_3'
|      :material-outlined:`folder_open;2em;sd-text-primary` :term:`image_path`: 'wsi*.zar' *
|      :material-outlined:`perm_media;2em;sd-text-primary` :term:`annotations_path`: 'im3/ScanN'
|      :material-outlined:`folder_open;2em;sd-text-primary` :term:`cell_geoms_path`: 'geom/inform' *
|        :material-outlined:`perm_media;2em;sd-text-primary` ``cell_geom_csvs``: ':term:`sampleid`\_[XXXXX,YYYYY]_cellGeomLoad.csv'
|      :material-outlined:`folder_open;2em;sd-text-primary` :term:`cell_expressions_path`: 'inform_data/Phenotyped/Results/Tables' *
|        :material-outlined:`article;2em;sd-text-primary` ``cell_expression_csvs``: ':term:`sampleid`\_[XXXXX,YYYYY]_cleaned_phenotype_table.csv'

.. _spatial_project_input_paths:

Project Level Input Paths
-----------------------------------------

.. glossary::

   project_path
      The :term:`project_path` can be passed as input when creating a
      project using a :ref:`samples_csv`. The path should be a
      directory that holds sample level data, separated into subfolders
      labeled by their :term:`sampleid`. The default reference location for
      a :ref:`samples_csv` file is also in this folder. See the
      :ref:`data_structure_diagram_doc` for more details on reference locations.
   
   samples_path
      This is the fully qualified path to the :ref:`samples_csv` that can
      be passed as input when creating a project. The default location
      is in the :term:`project_path` and named :ref:`samples.csv`. If a
      :term:`samples_path` is supplied without a :term:`project_path`, the
      :term:`samples_path` will be taken as the root when trying to load the
      samples.


.. _spatial_sample_input_paths:

Sample Level Input Paths
-------------------------------------

.. glossary::

    sampleid
        The :term:`sampleid` is a unique specifier for each of the samples that
        will be analyzed (ex: 'pt15'). By default this will be used to label
        the data when it is loaded into a sample. It is one of two
        required inputs when building a sample. For examples on how to
        input the :term:`sampleid` see the d:ref:`sidus_examples` section.
    
    sample_path
        The :term:`sample_path` is the full path to a sample's data
        (ex. 'x:/pt15'). If a sample is being built this path must be
        provided. If sample data is being autoloaded as a project
        using a :ref:`samples_csv`, for each row the :term:`sampleid` will be
        appended to the input :term:`project_path` to build the
        :term:`sample_path`.

    spatial_rna_path
        The :term:`spatial_rna_path` is the path for the :spaceranger:`\ `
        output of a sample. By default path is built by appending 'spatial_rna'
        to the :term:`sample_path`. To modify the default location, pass a
        fully qualified path to this argument when building a sample.
    
    image_path
        The full path to the sample whole slide image zarr directory for an
        |astropath| sample. By default the path is built by searching for
        ":attr:`~.SampleSpatialPaths.sample`/wsi/.*zarr". The
        folder should have a whole slide image zarr pyramid.

    annotations_path
        This is not yet in use.

    cell_geoms_path
        The full path to the sample cell geoms folder. By default the path is
        built as ":attr:`~.SampleSpatialPaths.sample`/geom". The folder should
        have cell polygons files for each hpf.

    cell_expressions_path
        The full path to the sample cell inform data output folder. By default
        the path is built as
        ":attr:`~.SampleSpatialPaths.sample`/inform_data/Phenotyped/Results/
        Tables". The folder should have cell expression data files for each
        hpf.
    

    

    