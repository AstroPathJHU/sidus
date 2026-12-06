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

The default install takes the PyTorch build published on PyPI, which is the CUDA build on
Linux and the CPU-only build on Windows and macOS. To choose the build, add the ``cpu`` or
``gpu`` dependency group:

.. code-block:: text

    uv sync --no-default-groups --group cpu
    uv sync --no-default-groups --group gpu

``cpu`` installs the CPU-only build, a much smaller download on Linux. ``gpu`` installs the
CUDA 13.2 build on Linux and Windows. Use one group at a time. Installs with ``pip`` take the
PyPI build.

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




