# encoding: utf-8
"""A class for managing IPython extensions."""

# Copyright (c) IPython Development Team.
# Distributed under the terms of the Modified BSD License.

import os
import os.path
import sys
import threading
from contextlib import contextmanager
from importlib import import_module, reload

from traitlets.config.configurable import Configurable
from IPython.core.registration import RegistrationBatch, capturing_registrations
from IPython.utils.path import ensure_dir_exists
from traitlets import Instance


#-----------------------------------------------------------------------------
# Main class
#-----------------------------------------------------------------------------

BUILTINS_EXTS = {"storemagic": False, "autoreload": False}


class ExtensionManager(Configurable):
    """A class to manage IPython extensions.

    An IPython extension is an importable Python module that has
    a function with the signature::

        def load_ipython_extension(ipython):
            # Do things with ipython

    This function is called after your extension is imported and the
    currently active :class:`InteractiveShell` instance is passed as
    the only argument.  You can do anything you want with IPython at
    that point, including defining new magic and aliases, adding new
    components, etc.

    You can also optionally define an :func:`unload_ipython_extension(ipython)`
    function, which will be called if the user unloads or reloads the extension.
    The extension manager will only call :func:`load_ipython_extension` again
    if the extension is reloaded.

    Extensions can additionally be loaded in *managed* mode (see
    :meth:`load_extension`).  A managed extension's magics and event
    callbacks, registered through ``shell.register_magic_function`` and
    ``shell.events.register`` while its load hook runs, are tracked as a
    batch: they take effect atomically once the hook returns successfully,
    and they are automatically revoked when the extension is unloaded, even
    if it does not define an unload hook.

    You can put your extension modules anywhere you want, as long as
    they can be imported by Python's standard import mechanism.
    """

    shell = Instance('IPython.core.interactiveshell.InteractiveShellABC', allow_none=True)

    def __init__(self, shell=None, **kwargs):
        super(ExtensionManager, self).__init__(shell=shell, **kwargs)
        self.loaded = set()
        # module name -> RegistrationBatch, for extensions loaded managed.
        self._managed_batches = {}
        # Names with a managed load/unload/reload currently in progress.
        self._managed_ops = set()
        self._managed_ops_lock = threading.Lock()

    def load_extension(self, module_str: str, *, managed: bool = False):
        """Load an IPython extension by its module name.

        Parameters
        ----------
        module_str : str
            The module name of the extension.
        managed : bool, optional
            Load the extension in managed mode.  The magics and event
            callbacks that ``load_ipython_extension`` registers in the
            calling thread, via ``shell.register_magic_function`` and
            ``shell.events.register``, are then tracked as a batch: they only
            take effect, atomically, once the hook returns successfully, and
            they are revoked when the extension is unloaded or reloaded.
            Defaults to False, in which case the extension is unmanaged and
            its registrations take effect immediately, as before.

        Returns the string "already loaded" if the extension is already loaded,
        "no load function" if the module doesn't have a load_ipython_extension
        function, or None if it succeeded.

        Raises
        ------
        TypeError
            If ``managed`` is not a bool.
        RuntimeError
            If a managed load, unload or reload of this extension is already
            in progress.
        """
        if not isinstance(managed, bool):
            raise TypeError("managed must be a bool, got %r" % (managed,))
        try:
            return self._load_extension(module_str, managed=managed)
        except ModuleNotFoundError:
            if module_str in BUILTINS_EXTS:
                BUILTINS_EXTS[module_str] = True
                return self._load_extension(
                    "IPython.extensions." + module_str, managed=managed
                )
            raise

    def _load_extension(self, module_str: str, *, managed: bool = False):
        self._check_managed_op_free(module_str)
        if module_str in self.loaded:
            return "already loaded"

        assert self.shell is not None

        if managed:
            with self._managed_operation(module_str):
                return self._load_managed_extension(module_str)

        with self.shell.builtin_trap, capturing_registrations(None):
            if module_str not in sys.modules:
                mod = import_module(module_str)
            mod = sys.modules[module_str]
            if self._call_load_ipython_extension(mod):
                self.loaded.add(module_str)
            else:
                return "no load function"

    def _load_managed_extension(self, module_str: str):
        """Load an extension in managed mode.

        The caller must hold the managed operation for ``module_str``.
        """
        with self.shell.builtin_trap:
            if module_str not in sys.modules:
                mod = import_module(module_str)
            mod = sys.modules[module_str]
            if not hasattr(mod, "load_ipython_extension"):
                return "no load function"
            batch = RegistrationBatch(self.shell, module_str)
            # Capture the hook's registrations; they take effect atomically
            # when the batch is committed after the hook returns.  If the
            # hook raises, the exception propagates, the batch is dropped
            # and the extension is not marked as loaded.
            with capturing_registrations(batch):
                mod.load_ipython_extension(self.shell)
            try:
                batch.commit()
            except Exception:
                batch.revoke()
                raise
            self.loaded.add(module_str)
            self._managed_batches[module_str] = batch

    def unload_extension(self, module_str: str):
        """Unload an IPython extension by its module name.

        For a managed extension, the batch of magics and event callbacks it
        registered while loading is revoked before its unload hook runs, and
        also when it defines no unload hook at all; the extension counts as
        unloaded even if its unload hook raises.  Revoking does not wait for
        magics or callbacks that are already running to finish.

        For an unmanaged extension, this function looks up the extension's
        name in ``sys.modules`` and simply calls
        ``mod.unload_ipython_extension(self)``.

        Returns the string "no unload function" if an unmanaged extension
        doesn't define a function to unload itself, "not loaded" if the
        extension isn't loaded, otherwise None.

        Raises
        ------
        RuntimeError
            If a managed load, unload or reload of this extension is already
            in progress.
        """
        if BUILTINS_EXTS.get(module_str, False) is True:
            module_str = "IPython.extensions." + module_str
        self._check_managed_op_free(module_str)
        if module_str not in self.loaded:
            return "not loaded"

        if module_str in self._managed_batches:
            with self._managed_operation(module_str):
                return self._unload_managed_extension(module_str)

        if module_str in sys.modules:
            mod = sys.modules[module_str]
            if self._call_unload_ipython_extension(mod):
                self.loaded.discard(module_str)
            else:
                return "no unload function"

    def _unload_managed_extension(self, module_str: str):
        """Unload a managed extension.

        The caller must hold the managed operation for ``module_str``.
        """
        batch = self._managed_batches.pop(module_str)
        # The extension counts as unloaded even if its unload hook raises.
        self.loaded.discard(module_str)
        # Revoke this batch's magics and event callbacks before the unload
        # hook runs.
        batch.revoke()
        if module_str in sys.modules:
            mod = sys.modules[module_str]
            if hasattr(mod, "unload_ipython_extension"):
                mod.unload_ipython_extension(self.shell)

    def reload_extension(self, module_str: str):
        """Reload an IPython extension by calling reload.

        If the module has not been loaded before,
        :meth:`InteractiveShell.load_extension` is called. Otherwise
        :func:`reload` is called and then the :func:`load_ipython_extension`
        function of the module, if it exists is called.

        A managed extension stays managed across a reload: its old batch of
        registrations is revoked before the new load hook runs, and the new
        hook's registrations are tracked as a new batch.  If the reload fails
        once it has started, the extension is left unloaded.

        Raises
        ------
        RuntimeError
            If a managed load, unload or reload of this extension is already
            in progress.
        """

        if BUILTINS_EXTS.get(module_str, False) is True:
            module_str = "IPython.extensions." + module_str
        self._check_managed_op_free(module_str)

        if module_str in self._managed_batches:
            # A managed extension stays managed across a reload.
            with self._managed_operation(module_str):
                if module_str in sys.modules:
                    self._reload_managed_extension(module_str)
                else:
                    # The module went away; drop the stale batch and load
                    # the extension afresh, still managed.
                    batch = self._managed_batches.pop(module_str)
                    self.loaded.discard(module_str)
                    batch.revoke()
                    self._load_managed_extension(module_str)
            return

        if (module_str in self.loaded) and (module_str in sys.modules):
            self.unload_extension(module_str)
            mod = sys.modules[module_str]
            reload(mod)
            if self._call_load_ipython_extension(mod):
                self.loaded.add(module_str)
        else:
            self.load_extension(module_str)

    def _reload_managed_extension(self, module_str: str):
        """Reload a managed extension, keeping the new load managed.

        The caller must hold the managed operation for ``module_str``.  Any
        failure once the reload has started leaves the extension unloaded.
        """
        # Revoke the old batch before the unload hook and the new load run.
        old_batch = self._managed_batches.pop(module_str)
        self.loaded.discard(module_str)
        old_batch.revoke()
        mod = sys.modules[module_str]
        if hasattr(mod, "unload_ipython_extension"):
            mod.unload_ipython_extension(self.shell)
        reload(mod)
        if hasattr(mod, "load_ipython_extension"):
            batch = RegistrationBatch(self.shell, module_str)
            with capturing_registrations(batch):
                mod.load_ipython_extension(self.shell)
            try:
                batch.commit()
            except Exception:
                batch.revoke()
                raise
            self.loaded.add(module_str)
            self._managed_batches[module_str] = batch

    def _check_managed_op_free(self, module_str: str):
        """Raise RuntimeError if a managed op on ``module_str`` is in progress."""
        with self._managed_ops_lock:
            if module_str in self._managed_ops:
                raise RuntimeError(
                    "Cannot load, unload or reload extension %r: a managed "
                    "load, unload or reload of this extension is already in "
                    "progress" % module_str
                )

    @contextmanager
    def _managed_operation(self, module_str: str):
        """Mark a managed load/unload/reload of ``module_str`` as in progress."""
        with self._managed_ops_lock:
            if module_str in self._managed_ops:
                raise RuntimeError(
                    "Cannot load, unload or reload extension %r: a managed "
                    "load, unload or reload of this extension is already in "
                    "progress" % module_str
                )
            self._managed_ops.add(module_str)
        try:
            yield
        finally:
            with self._managed_ops_lock:
                self._managed_ops.discard(module_str)

    def _call_load_ipython_extension(self, mod):
        if hasattr(mod, 'load_ipython_extension'):
            mod.load_ipython_extension(self.shell)
            return True

    def _call_unload_ipython_extension(self, mod):
        if hasattr(mod, 'unload_ipython_extension'):
            mod.unload_ipython_extension(self.shell)
            return True
