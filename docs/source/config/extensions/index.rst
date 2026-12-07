.. _extensions_overview:

==================
IPython extensions
==================

A level above configuration are IPython extensions, Python modules which modify
the behaviour of the shell. They are referred to by an importable module name,
and can be placed anywhere you'd normally import from.

Getting extensions
==================

A few important extensions are :ref:`bundled with IPython <bundled_extensions>`.
Others can be found on the `extensions index
<https://github.com/ipython/ipython/wiki/Extensions-Index>`_ on the wiki, and
the `Framework :: IPython tag <https://pypi.python.org/pypi?:action=browse&c=586>`_
on PyPI.

Extensions on PyPI can be installed using ``pip``, like any other Python package.

Using extensions
================

To load an extension while IPython is running, use the ``%load_ext`` magic:

.. sourcecode:: ipython

    In [1]: %load_ext myextension

To load it each time IPython starts, list it in your configuration file::

    c.InteractiveShellApp.extensions = [
        'myextension'
    ]

Writing extensions
==================

An IPython extension is an importable Python module that has a couple of special
functions to load and unload it. Here is a template::

    # myextension.py

    def load_ipython_extension(ipython):
        # The `ipython` argument is the currently active `InteractiveShell`
        # instance, which can be used in any way. This allows you to register
        # new magics or aliases, for example.

    def unload_ipython_extension(ipython):
        # If you want your extension to be unloadable, put that logic here.

This :func:`load_ipython_extension` function is called after your extension is
imported, and the currently active :class:`~IPython.core.interactiveshell.InteractiveShell`
instance is passed as the only argument. You can do anything you want with
IPython at that point.

:func:`load_ipython_extension` will not be called again if the users use
`%load_extension`.  The user has to explicitly ask the extension to be
reloaded (with `%reload_extension`). In cases where the user asks the extension to
be reloaded, the extension will be unloaded (with
`unload_ipython_extension`), and loaded again.

Useful :class:`InteractiveShell` methods include :meth:`~IPython.core.interactiveshell.InteractiveShell.register_magic_function`,
:meth:`~IPython.core.interactiveshell.InteractiveShell.push` (to add variables to the user namespace) and
:meth:`~IPython.core.interactiveshell.InteractiveShell.drop_by_id` (to remove variables on unloading).

.. seealso::

   :ref:`defining_magics`

You can put your extension modules anywhere you want, as long as they can be
imported by Python's standard import mechanism.

When your extension is ready for general use, please add it to the `extensions
index <https://github.com/ipython/ipython/wiki/Extensions-Index>`_. We also
encourage you to upload it to PyPI and use the ``Framework :: IPython``
classifier, so that users can install it with standard packaging tools.

Managed loading and unloading
=============================

Normally, unloading an extension only calls its ``unload_ipython_extension``
function, and it is up to that function to undo whatever the extension set
up.  Loading an extension in *managed* mode makes IPython track the magics
and event callbacks the extension registers while loading, and withdraw them
automatically when the extension is unloaded::

    In [1]: em = get_ipython().extension_manager

    In [2]: em.load_extension("myextension", managed=True)

    In [3]: %myextension_magic  # magics registered by the extension work now

    In [4]: em.unload_extension("myextension")  # ...and are gone after this

While a managed extension's ``load_ipython_extension`` runs, registrations it
makes in the calling thread through
:meth:`~IPython.core.interactiveshell.InteractiveShell.register_magic_function`
and :meth:`~IPython.core.events.EventManager.register` are captured into a
batch instead of taking effect immediately:

* The whole batch takes effect atomically once the load hook returns
  successfully.  If the hook raises, nothing is applied and the extension is
  not marked as loaded.
* Unloading revokes the batch before ``unload_ipython_extension`` runs, and
  even when the extension defines no unload hook at all.  If the unload hook
  raises, the extension still counts as unloaded.  Revoking does not wait for
  magics or callbacks that are already running to finish.
* A magic of a revoked batch that was fetched earlier with
  ``find_line_magic``/``find_cell_magic`` raises ``RuntimeError`` when called.
* When several sources register the same magic name, the last effective and
  still valid registration wins, so unloading one extension restores the
  previous registration.  The same callback function registered from several
  sources is still called at most once per event dispatch, and revoking one
  source keeps the others.
* Reloading a managed extension with ``em.reload_extension`` keeps it
  managed: the old batch is revoked before the new load hook runs, and a
  failed reload leaves the extension unloaded.
* Calling ``load_extension``, ``unload_extension`` or ``reload_extension``
  for an extension while a managed load, unload or reload of that same
  extension is still in progress raises ``RuntimeError``.

``managed`` must be a boolean; anything else raises ``TypeError``.  Extensions
loaded without ``managed=True`` behave exactly as before.

.. _bundled_extensions:

Extensions bundled with IPython
===============================

.. toctree::
   :maxdepth: 1

   autoreload
   storemagic

* ``octavemagic`` used to be bundled, but is now part of `oct2py <https://blink1073.github.io/oct2py/>`_.
  Use ``%load_ext oct2py.ipython`` to load it.
* ``rmagic`` is now part of `rpy2 <https://rpy2.github.io/>`_. Use
  ``%load_ext rpy2.ipython`` to load it, and see :mod:`rpy2.ipython.rmagic` for
  details of how to use it.
* ``cythonmagic`` used to be bundled, but is now part of `cython <https://github.com/cython/cython/>`_
  Use ``%load_ext Cython`` to load it.
* ``sympyprinting`` used to be a bundled extension, but you should now use
  :func:`sympy.init_printing` instead.
