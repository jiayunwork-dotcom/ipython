Managed extension loading and unloading
=======================================

Extensions can now be loaded in *managed* mode by passing ``managed=True`` to
:meth:`IPython.core.extensions.ExtensionManager.load_extension`::

    em = get_ipython().extension_manager
    em.load_extension("myextension", managed=True)

While a managed extension's ``load_ipython_extension`` hook runs, the magics
and event callbacks it registers in the calling thread through
``shell.register_magic_function`` and ``shell.events.register`` are captured
into a batch instead of taking effect immediately.  The batch takes effect
atomically once the hook returns successfully -- if the hook raises, nothing
is applied and the extension is not marked as loaded.

Unloading the extension with ``em.unload_extension`` revokes the batch before
the extension's unload hook runs, and even when the extension defines no
unload hook at all, so the magics and event callbacks a managed extension
registered stop working when it is unloaded.  A magic of a revoked batch that
was fetched earlier with ``find_line_magic``/``find_cell_magic`` raises
``RuntimeError`` when called, and revoking does not wait for magics or
callbacks that are already running to finish.

Reloading a managed extension with ``em.reload_extension`` keeps it managed:
the old batch is revoked before the new load hook runs, and a failed reload
leaves the extension unloaded.  Calling ``load_extension``,
``unload_extension`` or ``reload_extension`` for an extension while a managed
operation on it is still in progress raises ``RuntimeError``.
