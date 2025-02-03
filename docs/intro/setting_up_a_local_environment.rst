.. include:: ./../defs/external_refs.txt

.. _setting_up_a_local_environment_doc:

============================================
Setting up A Local Environment
============================================

The aim of this documentation is for someone without coding experience to get
started analyzing datasets. To that end this section details what you need to 
get started from scratch in the databases. 

We aren't able to envision all road blocks or issues so if something new comes
up or you think additional documentation would be helpful in a certain area,
head over to the github page and open an |sidus_issue|. Please keep
in mind that this is the method that our lab typically uses for setting things
up but is by no means the only way to set up a local environment and is not meant
to be a holistic |python| guide. 

.. warning::
   
   This guide was designed around setting things up on a Windows OS and somethings
   may be a bit different on a MAC or UNIX system.

.. note::
    
   We recommend using |conda| to create a virtual environment when working locally.
   The :ref:`conda_environment_help` section contains a brief introduction to virtual
   environments.


.. _setting_up_vs_code:

Setting up VSCode
======================================

To get started we recommend installing an IDE such as Visual Studio Code. 
An IDE is a software that helps programmers or data analysts write code 
efficiently. Here is a link to the install page for |vscode|.

Once |vscode| is downloaded and installed, head over to the |python| website and 
download and install that as well (`python install <https://www.|python|.org/downloads/>`_).

Next, open |vscode|. It will start by asking you to configure the user interface display,
the defaults are usually fine in most cases. Once set up, it is important to install
a few extensions. On the left hand panel select |extensions|.

.. |extensions| image::  ./../_figs/extension_marketplace_icon.png
               :alt: extensions

Search for and install the following extensions:

- |python|
- |jupyter|
- |black| Formatter
- |pylint|

If you want to further help to configure the formatting extensions head 
to the :ref:`contributing_doc` section, these settings are usually unecessary
unless you are writing a lot of code or want to edit the package. 

.. _jupyter_help:

Opening a |jupyter| Notebook in |vscode|
==========================================

Next, open a new file by using 'File > New File...' on the menu bar, a window 
should open in the center of |vscode| asking about the file type. Select 
'|jupyter| Notebook' to open a new |jupyter| notebook. You can then get started 
writing code!

There are a number of great tutorials on |jupyter| online, here is a
link to one on `dataquest <https://www.dataquest.io/blog/jupyter-notebook-tutorial/>`_.
Since we are in |vscode| and running |jupyter| locally, we can skip the sections labeled 
'Installation' and 'Running Jupyter'.

.. note::

   At some point along the way of testing out the |jupyter| notebook, |vscode| will pop up
   with a message to install ``.ipykernel``. Make sure to say *yes* to installing, this
   package is needed to run |jupyter| locally.

.. _conda_environment_help:

Setting up a |conda| environment
============================================

Next you'll want to configure a |conda| environment. We use |conda| for
development. |conda| can be installed from their website, here is a link
for `instructions <https://conda.io/projects/conda/en/latest/user-guide/install/index.html>`_.
The |conda| environment for development is stored at *./.conda/environment.yml*. Make sure to
edit the ``prefix`` field at the bottom as needed.

Additional |conda| help can be found on their
`website <https://conda.io/projects/conda/en/latest/index.html>`_.

.. note::
   
   When installing |conda| be sure to allow for it to be added to the PATH
   and install shortcuts. This will allow |vscode| to use |conda| and allow
   you to find the *Anaconda Prompt* (described below).
   
.. note:: 
   
   It may be helpful to restart |vscode| after installing |conda|.

.. _activating_a_conda_environment:

Activating an environment
============================================

To create and activate an environment, first open an "Anaconda Prompt".
Directions for opening a prompt can be found in the |conda|
`verify install instructions <https://docs.anaconda.com/anaconda/install/verify-install/>`_. 

Alternatively, on the top window of the |vscode| window, select
'Terminal > New Terminal' and a terminal will open at the bottom of the
|vscode| window. When hovering over the 'Terminal', on the right side of
the terminal there will be a a set of icons that look like: |terminal_icons|.
If the terminal prompt is not 'cmd' select the 'down arrow' icon next to the
'+' and select 'Command Prompt'. This should open a 'cmd'  prompt in the terminal,
as long as |conda| was added to the PATH the following commands should work in
that window. 

.. |terminal_icons| image::  ./../_figs/extension_marketplace_icon.png
               :alt: extensions

In the prompt use:

.. code-block:: text

   conda env create -f \*/environment.yml
   conda activate circuss

Once activated, you can install new packages.

If a different person has created the environment or you have added the environment
with the ``prefix`` option to specify a location for installing the
enviroment you will need to add the env path to your paths using:

.. code-block:: text

   conda config --add envs_dirs \*/path_up_to_but_not_including_environment

Though it's recommended that you do not share environments accross users as issues
with sharing |conda| enviroments are well documented.

When using remote |conda| enviroments or enviroments on a remote server and
|vscode| you will also need to add the server to *Allowed  UNCHosts*. This
option can be found under 
*File > Preferences > Settings > Security > Allowed UNCHosts*.
More documentation about UNC hosts can be found in the |vscode|
`Working with UNC Paths <https://code.visualstudio.com/docs/setup/windows#_working-with-unc-paths>`_
documentation.

Moreover, when using |vscode| and after installing the |conda| enviroment,
when editing |python| files directly make sure to select the environment in the
tab at the bottom of the |vscode| UI to tell |vscode| which version of |python|
to use when running the provided extensions noted above.

Exporting environment.yml file
============================================

To export a new environment use:

.. code-block:: text

   conda env export > */.conda/environment.yml

.. _pip_help:

What are packages and what is a ``pip install``?
============================================================================

Packages are code that other people have written to do stuff. 
Packages have been made in |python| to do just about anything you need, *circuss*
is an example of such a package. Part of programming is installing new packages, 
most publicly released packages have a been released onto |pypi|. |pypi| is a code 
repository that invokes standards on packages (like making sure no two packages
have the same name). 

As a user you can download and install packages from |pypi|
using ``pip install [packagename]`` in a terminal. To open a terminal go up to the 
menu bar and select 'Terminal > New Terminal'. A terminal will open on the bottom
of the screen, you should be able to install a package like 'numpy' using 
``pip install numpy``.

If this throws an error like ``pip not found`` or ``pip not recognized as an internal
or external command``, it likely means that ``pip`` is not
on the enviroment PATH. Typically, this is done when |python| is installed. To fix
this follow the directions in this link: |fix pip|.