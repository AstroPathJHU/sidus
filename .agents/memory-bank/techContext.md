# Technical Context

## Language and Packaging

- Language: Python.
- Package layout: `src/` layout with package source under `src/sidus/`.
- Build backend: Hatchling via `hatchling.build`.
- Versioning: `hatch-vcs` with generated version file configured in
  `pyproject.toml`.
- Package metadata source: `pyproject.toml`.
- Python requirement in `pyproject.toml`: `>=3.12, <3.14`.

## Core Runtime Dependencies

Dependencies declared in `pyproject.toml` include:

- Spatial and single-cell data: `spatialdata`, `spatialdata_io`, `scanpy`,
  `shapely`, `anndata` via dependencies, and related scientific stack packages.
- Visualization and interactive plotting: `bokeh`, `geoviews`, `holoviews`,
  `matplotlib` via dependencies, `nbformat`, and Jupyter-related optional deps.
- Image and array processing: `opencv-python`, `nibabel`, `pyarrow`, `awkward`,
  `torch`, `scikit-misc`, `igraph`, and `imantics`.
- Documentation runtime dependency: `sphinx`.

## Optional Dependency Groups

`pyproject.toml` defines these optional extras:

- `docs`: documentation dependencies including `nbsphinx`, `pandoc`,
  `pydata-sphinx-theme`, `sphinx-autoapi`, `sphinx-autodoc-typehints`, and
  `sphinx-design`.
- `r`: `anndata2ri`.
- `test`: test and quality dependencies including `pytest`, `pytest-datafiles`,
  `pytest-mock`, `black`, `flake8`, `pylint`, `pylint-pytest`, `pre-commit`,
  `ruff`, and `sidus[r]`.
- `jupyter`: Jupyter-related dependencies.
- `dev`: `sidus[docs,test,jupyter]` plus `selenium`.

## Tooling and Style

- Black line length: 80.
- Ruff line length: 80, with lint selection set to `ALL` and several explicit
  ignores for annotation, docstring, pandas, try/exception-message, and other
  rules.
- Pylint max line length: 85 with adjusted complexity/design thresholds.
- Flake8 is configured in `.flake8` and run by pre-commit.
- Pre-commit hooks include Black, Flake8, Pylint for pre-push, Ruff check, and
  Ruff format.
- Ruff pydocstyle convention is Google.

## Test Configuration

- Pytest configuration is in `pyproject.toml`.
- `filterwarnings` starts with `error`, then lists specific ignored warnings for
  known third-party deprecations or compatibility warnings.
- Pytest logging is enabled with INFO-level CLI logs.
- Test source lives under `tests/` and mirrors package domains.

## Documentation Stack

- Documentation source lives under `docs/`.
- Sphinx configuration is in `docs/conf.py`.
- Sphinx extensions include:
  - `sphinx.ext.napoleon`
  - `nbsphinx`
  - `autoapi.extension`
  - `sphinx.ext.intersphinx`
  - `sphinx.ext.autodoc`
  - `sphinx_design`
  - `sphinx.ext.autosectionlabel`
  - `sphinx.ext.extlinks`
  - `_extens.force_interpd`
- HTML theme: `pydata_sphinx_theme`.
- AutoAPI reads from `../src/sidus` relative to `docs/conf.py`.
- Notebook examples are stored under `docs/pkg_examples_tutorials/`.

## Development Environment Rules

- Repository instructions require resolving a conda environment before running
  Python, pytest, pre-commit, git hooks, or project-dependent commands.
- Resolution order from `Agents.md`:
  1. `AGENT_CONDA_ENV` if set.
  2. `CONDA_DEFAULT_ENV` if set and not `base`.
  3. Repository default only if explicitly declared in active agent instructions.
  4. Ask the user if no environment can be resolved.
- Global rules additionally state to use the conda environment named `dev` for
  Python commands, but repository `Agents.md` says to resolve environment first;
  when in doubt, avoid Python commands until resolved or ask the user.

## Important File Paths

- Package entry point: `src/sidus/__init__.py`.
- Project loader: `src/sidus/io/sidus_io.py`.
- Modality loaders: `src/sidus/io/loaders/`.
- Path references: `src/sidus/io/paths/`.
- Element resolver: `src/sidus/tools/elements/_resolver.py`.
- Element model and request helpers: `src/sidus/tools/elements/`.
- Handlers: `src/sidus/tools/handlers/`.
- Shared Sidus attrs and table helpers: `src/sidus/shared/utils/_tables.py`.
- Element label and lookup helpers: `src/sidus/shared/utils/sdata_utils.py`.
- Plot entry points: `src/sidus/plotting/expose_plots.py`.
- Analysis metrics: `src/sidus/analysis/metrics.py`.
- Tests: `tests/`.
- Docs: `docs/`.

## Command Notes

- Prefer focused commands and tests over broad commands.
- Do not run Python/pytest/pre-commit without a resolved conda environment.
- For docs-only Memory Bank creation, running tests is not necessary because no
  package code changes are made; verification should focus on file creation and
  repository status.