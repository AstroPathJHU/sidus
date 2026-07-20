.. include:: ./../defs/external_refs.txt

.. _setting_up_a_local_environment_doc:

============================================
Setting up a local environment
============================================

This guide explains how to set up sidus locally for analysis or development.
If you encounter a problem that is not covered here, open an |sidus_issue|.

Setting up VS Code
============================================

Install an editor such as Visual Studio Code and add its Python, Jupyter, and
Ruff extensions. Open the cloned sidus repository as a workspace so VS Code can
discover the project environment in ``.venv``.

.. _uv_environment_help:

Setting up a |uv| environment
============================================

We use |uv| for Python installation, virtual environments, dependency
resolution, and running project commands. Follow the `uv installation
instructions <https://docs.astral.sh/uv/getting-started/installation/>`_, then
open a new terminal and verify the installation:

.. code-block:: text

   uv --version

Clone the repository, navigate to its root directory, and synchronize the
environment:

.. code-block:: text

   uv sync

This installs the Python version selected by ``.python-version`` when needed,
creates a local ``.venv``, and installs the versions recorded in ``uv.lock``.
There is no separate environment to activate when commands are run with uv:

.. code-block:: text

   uv run python
   uv run pytest tests

You may alternatively activate ``.venv`` with the usual virtual-environment
activation command or select its Python interpreter in |vscode|. Running tools
with ``uv run`` is recommended because it keeps the environment synchronized.

Opening a Jupyter notebook in VS Code
============================================

Install the Jupyter extra and launch VS Code from the repository:

.. code-block:: text

   uv sync --extra jupyter

When selecting a notebook kernel, choose the Python interpreter from the
repository's ``.venv`` directory.

Managing dependencies
============================================

Runtime dependencies belong in ``project.dependencies`` in ``pyproject.toml``.
Add one with:

.. code-block:: text

   uv add package-name

Add contributor-only tools to an appropriate dependency group:

.. code-block:: text

   uv add --group test package-name
   uv add --group docs package-name

After dependency metadata changes, uv updates ``uv.lock`` automatically. Commit
both ``pyproject.toml`` and ``uv.lock`` so every contributor and CI installation
uses the same resolved versions. Do not commit the local ``.venv`` directory.
