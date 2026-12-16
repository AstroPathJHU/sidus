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
