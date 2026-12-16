<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/brand/sidus_lockup_display_dark.svg">
    <img src="./docs/_static/brand/sidus_lockup_display_light.svg" width="320" alt="sidus (Scalable Interface for Data and Universal Spatial-Omics)" />
  </picture>
</p>
<p align="center"><em>Scalable Interface for Data and Universal Spatial-Omics</em></p>

[![Format and Lint](https://github.com/AstroPathJHU/sidus/actions/workflows/format-and-lint.yml/badge.svg?branch=main&event=push)](https://github.com/AstroPathJHU/sidus/actions/workflows/format-and-lint.yml)
[![Tests](https://github.com/AstroPathJHU/sidus/actions/workflows/pytests.yml/badge.svg?branch=main&event=push)](https://github.com/AstroPathJHU/sidus/actions/workflows/pytests.yml)
[![Sphinx Deployment](https://github.com/AstroPathJHU/sidus/actions/workflows/sphinx-deployment.yml/badge.svg?branch=main&event=push)](https://github.com/AstroPathJHU/sidus/actions/workflows/sphinx-deployment.yml)


[![python](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat&logo=python&logoColor=ffdd54)](https://www.python.org)
[![python](https://img.shields.io/badge/Python-3.13-3776AB.svg?style=flat&logo=python&logoColor=ffdd54)](https://www.python.org)
[![python](https://img.shields.io/badge/Python-3.14-3776AB.svg?style=flat&logo=python&logoColor=ffdd54)](https://www.python.org)
#
*sidus* is a package for spatial data visualization and analysis. The full documentation for the package can be found
[here](https://astropathjhu.github.io/sidus/).

### Contributing
See the [Contributing Page](https://astropathjhu.github.io/sidus/development/contributing.html) for details on how to contribute.

# Installation and Getting Started
## Installation
clone the repository with: <br>
```
git clone https://github.com/AstroPathJHU/sidus.git
```
navigate to the repository in a command prompt and use uv to create the
project environment and install the locked dependencies:
```
uv sync --no-default-groups
```

Run commands in the project environment with `uv run`, for example
`uv run python` or `uv run pytest tests`.
