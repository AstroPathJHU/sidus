.. include:: ./../defs/external_refs.txt

.. _building_the_docs_doc:

=================
Building the Docs
=================

The documentation is built with |sphinx|. Its |autoapi| extension renders the
:ref:`API Reference <api>` from the Google-style
`docstrings <https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html>`_
in the code, so a documented function, class, or module needs no page of its own.

Documenting a new subpackage
============================

|autoapi| expects the code in |subpackage| folders one level below ``src/sidus``. To list a
new |subpackage| in the API Reference, add it to both the toctree and the ``autoapisummary``
of ``docs/_templates/index.rst``, under *Modules* for user-facing code or *Extended
Documentation* for supporting code.

Building locally
================

The default ``uv sync`` installs the documentation dependencies, and
``uv sync --no-default-groups --group docs`` installs only those. Build the HTML from the
repository root with the command the CI runs:

.. code-block:: text

   SPHINXOPTS="-W --keep-going" uv run make -C docs html

``-W`` turns every warning into an error, so a broken reference or a page outside every
toctree fails the build. Open ``docs/_build/html/index.html`` to view the result.
``uv run make -C docs clean`` removes an earlier build.

Every |PR| into |main| or ``dev`` builds the documentation, and every |push| to |main|
deploys it. To show an interactive plot in a notebook page, see :doc:`show_panels`.
