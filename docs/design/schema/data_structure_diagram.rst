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
|    :material-outlined:`article;2em;sd-text-primary` :term:`samples_csv_path`: 'samples.csv'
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
|      :material-outlined:`folder_open;2em;sd-text-primary` :term:`cells_boundaries_path`: 'geom/inform' *
|        :material-outlined:`perm_media;2em;sd-text-primary` ``cell_geom_csvs``: ':term:`sampleid`\_[XXXXX,YYYYY]_cellGeomLoad.csv'
|      :material-outlined:`folder_open;2em;sd-text-primary` :term:`cells_table_path`: 'inform_data/Phenotyped/Results/Tables' *
|        :material-outlined:`article;2em;sd-text-primary` ``cell_expression_csvs``: ':term:`sampleid`\_[XXXXX,YYYYY]_cleaned_phenotype_table.csv'

.. _spatial_project_input_paths:

General :term:`project` Level Terms
-----------------------------------------

.. glossary::

   project
      The :term:`project` is used throughout *sidus* to denote a set of
      :term:`sample`\s that will be analyzed together. The :term:`project` could
      contain data from a single data modality or from multiple modalities.

   project_path
      The :term:`project_path` can be passed as input when creating a
      :term:`project` using a :ref:`samples_csv`. The path should be a
      directory that holds :term:`sample` level data, separated into subfolders
      labeled by their :term:`sampleid`. The default reference location for
      a :ref:`samples_csv` file is also in this folder. See the
      :ref:`data_structure_diagram_doc` for more details on reference locations.
   
   samples_csv_path
      This is the fully qualified path to the :ref:`samples_csv` that can
      be passed as input when creating a :term:`project`. The default location
      is in the :term:`project_path` and named :ref:`samples_csv`. If a
      :term:`samples_csv_path` is supplied without a :term:`project_path`, the
      :term:`samples_csv_path` will be taken as the root when trying to load the
      :term:`sample`\s.


.. _spatial_sample_input_paths:

General :term:`sample` Level Terms
-------------------------------------

.. glossary::

    sample
        The :term:`sample` is used throughout *sidus* to denote the
        data from a single source, typically either a single patient
        or mouse.

    sampleid
        The :term:`sampleid` is a unique specifier for each of the :term:`sample`\s that
        will be analyzed (ex: 'pt15'). By default this will be used to label
        the data when it is loaded into a :term:`sample`. It is one of two
        required inputs when building a :term:`sample`\. For examples on how to
        input the :term:`sampleid` see the d:ref:`sidus_examples` section.
    
    sample_path
        The :term:`sample_path` is the full path to a :term:`sample`'s data
        (ex. 'x:/pt15'). If a :term:`sample` is being built this path must be
        provided. If :term:`sample` data is being autoloaded as a :term:`project`
        using a :ref:`samples_csv`, for each row the :term:`sampleid` will be
        appended to the input :term:`project_path` to build the
        :term:`sample_path`.

    sidus attributes
        The :term:`sidus attributes` refer to a set of keys which are added to
        the :attr:`~anndata.AnnData.uns` field within the
        :attr:`~spatialdata.SpatialData.tables` of a
        :class:`~spatialdata.SpatialData`. These attributes are added when loading
        data using the *sidus* :mod:`.io` module. They are then used throughout the
        code to specify whether or not a table or set of tables are from the same
        data modaility. The keys can also be added after loading a
        :class:`~spatialdata.SpatialData` instance using the function
        :func:`.update_sidus_attrs`. The keys are the :term:`datatype_key`,
        :term:`modality_key`, :term:`merged_key`, and :term:`sampleid_key`.
    
    datatype_key
        The :term:`datatype_key` is used in the :term:`sidus attributes` to
        to define what datatype is being analyzed (ex: 'rna' or 'ir') in the
        current :attr:`~spatialdata.SpatialData.tables` of a
        :class:`~spatialdata.SpatialData` instance
    
    modality_key
        The :term:`modality_key` is used in the :term:`sidus attributes` to
        to define what modality is being analyzed (ex: 'visium' or 'mIF') in
        the current :attr:`~spatialdata.SpatialData.tables` of a
        :class:`~spatialdata.SpatialData` instance

    merged_key
        The :term:`datatype_key` is used in the :term:`sidus attributes` to
        to define a group of :attr:`~spatialdata.SpatialData.tables` in a
        :class:`~spatialdata.SpatialData` instance that will be analyzed
        together. This key will be used for the table name if the data is
        concatenated by :func:`.concat_tables`. If the key is equal to the
        name of the table then we assume it is a merged table.

    sampleid_key
        The :term:`datatype_key` is used in the :term:`sidus attributes` to
        to define what samples are being analyzed in the current
        :attr:`~spatialdata.SpatialData.tables` of a
        :class:`~spatialdata.SpatialData` instance. Sometimes this will be
        used to name things, but will also be used to look for corresponding
        elements for the :term:`sample`\s in the
        :class:`~spatialdata.SpatialData` instance.

Visium specific :term:`sample` Level Terms
---------------------------------------------

.. glossary::

    spatial_rna_path
        The :term:`spatial_rna_path` is the path for the :spaceranger:`\ `
        output of a :term:`sample`. By default path is built by appending
        'spatial_rna' to the :term:`sample_path`. To modify the default location, pass a
        fully qualified path to this argument when building a :term:`sample`.

|astropath| specific :term:`sample` Level Terms
-------------------------------------------------

.. glossary::

    image_path
        The full path to the :term:`sample` whole slide image zarr directory for an
        |astropath| :term:`sample`. By default the path is built by searching for
        ":term:`sampleid`/wsi/.*zarr". The folder should have a whole slide image
        zarr pyramid.

    annotations_path
        This is not yet in use.

    cells_boundaries_path
        The full path to the :term:`sample` cell geoms folder. By default the path is
        built as ":attr:`~.SampleSpatialPaths.sample`/geom". The folder should
        have cell polygons files for each hpf.

    cells_table_path
        The full path to the :term:`sample` cell inform data output folder. By default
        the path is built as
        ":term:`sampleid`/inform_data/Phenotyped/Results/
        Tables". The folder should have cell expression data files for each
        hpf.
    

    

    