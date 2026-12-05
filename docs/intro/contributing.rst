.. include:: ./../defs/external_refs.txt

.. _contributing_doc:

=================
Contributing
=================

Welcome to the *sidus* contributing guide!
==============================================

This page is designed to help people interested in helping develop 
*sidus*. 

Making Changes
==============================================

Please to do not directly push to the |main| branch of the repository.
To make changes in the repo, please always create a new branch. We recommend 
creating an |GI| on the GitHub page and link that branch to the |GI|.
This gives us a great forum to talk about changes and keep track of
developments. 


When merging changes to the |main| branch, please open a |PR| and verify
that all checks are passing before merging/closing the request. 

Code formatting
==============================================
GitHub Actions check the code on every |PR| and |push|. |ruff| checks the formatting and lints
the code, and |pylint| runs further lint checks.

The repository sets its own line lengths. |ruff| formats code to 95 characters, and |pylint|
accepts lines up to 100. Please follow these settings when developing.

Documentation
==============================================
We have also set up extensive Sphinx documentation via |sphinx| |autoapi|
extensions. The |autoapi| setup expects all code to be written in files 
hosted in |subpackage| folders one level below the *src/sidus* folder. 
Spinx uses `docstrings <https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html>`_ 
in the code to build the documentation. If this format is adhered to a new
|subpackage| can be documented with the following steps:
- Adding the new |subpackage| folder name to the './sidus/docs/index.rst' under the *sidus API* section
- when the working branch is merged to the |main| branch, the documentation will be regenerated with the updated |subpackage|.

To view the documentation changes before uploading to GitHub, do the following:
- open a |cmd| and navigate to the './sidus/docs' folder (use ``cd`` in Windows) 
- run the command ``make.bat html``
- a new documentation will be created at './sidus/docs/_build/html/index.html'.
