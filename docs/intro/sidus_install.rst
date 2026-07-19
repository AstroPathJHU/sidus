.. _install_py_package:

============================
Installing sidus
============================
To install the package, start by cloning the repository with:

.. code-block:: text

    git clone https://github.com/AstroPathJHU/sidus.git

Navigate to the repository in a command prompt and use the following to create
the project environment and install the locked dependencies:

.. code-block:: text

    uv sync --no-default-groups

For use in a Jupyter notebook, install the ``jupyter`` extra:

.. code-block:: text

    uv sync --no-default-groups --extra jupyter

For building docs only:

.. code-block:: text

    uv sync --no-default-groups --group docs

For testing only use:

.. code-block:: text

    uv sync --no-default-groups --group test

For development, ``uv sync`` installs the default ``dev`` dependency group,
which includes the testing, documentation, and Jupyter dependencies. Run tools
inside the project environment with ``uv run``:

.. code-block:: text

    uv run pytest tests




