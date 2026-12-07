"""Infrastructure for tracking registrations made by managed extensions.

This module implements the bookkeeping behind the ``managed`` mode of
:meth:`IPython.core.extensions.ExtensionManager.load_extension`.

While a managed extension's ``load_ipython_extension`` hook runs, the magics
and event callbacks it registers through
:meth:`~IPython.core.interactiveshell.InteractiveShell.register_magic_function`
and :meth:`~IPython.core.events.EventManager.register` are captured into a
:class:`RegistrationBatch` instead of taking effect immediately.  The batch
only takes effect, atomically, once the hook returns successfully, and it is
revoked when the extension is unloaded, restoring any registrations the batch
shadowed.
"""

# Copyright (c) IPython Development Team.
# Distributed under the terms of the Modified BSD License.

import functools
import threading
from contextlib import contextmanager

# A single lock guards all registration bookkeeping (magic registration
# history, event callback records, and batch commit/revoke), so that a batch
# takes effect -- and is revoked -- atomically with respect to magic lookup
# and event dispatch.  It is never held while extension hooks or user
# callbacks run, so a blocked load hook does not prevent other threads from
# running magics or dispatching events, and unloading an extension does not
# wait for already running magics or callbacks to finish.
registration_lock = threading.RLock()

# Per-thread state holding the batch currently capturing registrations.  It
# is only set while a managed load hook runs in the thread.
_capture_state = threading.local()


def current_registration_capture():
    """Return the batch capturing registrations in this thread, if any.

    Returns ``None`` when the calling thread is not running a managed
    extension load hook, in which case registrations apply immediately.
    """
    return getattr(_capture_state, "batch", None)


@contextmanager
def capturing_registrations(batch):
    """Capture registrations made in this thread into ``batch``.

    While this context is active, registrations made through the tracked
    entry points in the current thread are recorded into ``batch`` instead of
    taking effect.  ``batch`` may be ``None`` to temporarily disable
    capturing, so that hooks run by unmanaged loads are not swallowed by an
    enclosing managed load.
    """
    previous = getattr(_capture_state, "batch", None)
    _capture_state.batch = batch
    try:
        yield batch
    finally:
        _capture_state.batch = previous


class RegistrationBatch:
    """The magics and event callbacks registered by one managed load.

    Instances are created by the
    :class:`~IPython.core.extensions.ExtensionManager` when an extension is
    loaded with ``managed=True``.  Registrations are captured while the load
    hook runs, applied atomically by :meth:`commit` once it returns
    successfully, and withdrawn by :meth:`revoke` when the extension is
    unloaded.
    """

    def __init__(self, shell, extension_name):
        self.shell = shell
        self.extension_name = extension_name
        # (MagicsManager, func, magic_kind, magic_name) tuples, in the order
        # the load hook registered them.
        self.magics = []
        # (EventManager, event, function) tuples, in registration order.
        self.events = []
        self.committed = False
        self.revoked = False

    # -- capture, called from the tracked registration entry points ---------

    def capture_magic(self, magics_manager, func, magic_kind, magic_name):
        self.magics.append((magics_manager, func, magic_kind, magic_name))

    def capture_event(self, event_manager, event, function):
        self.events.append((event_manager, event, function))

    # -- lifecycle ----------------------------------------------------------

    def commit(self):
        """Make all captured registrations take effect atomically."""
        with registration_lock:
            for magics_manager, func, magic_kind, magic_name in self.magics:
                magics_manager._apply_magic_registration(
                    func, magic_kind, magic_name, self
                )
            for event_manager, event, function in self.events:
                event_manager._apply_registration(event, function, self)
            self.committed = True

    def revoke(self):
        """Withdraw this batch's registrations.

        Registrations of the same magic name or callback from other sources
        (including unmanaged ones) are left in place and become effective
        again.  This does not wait for already running magics or callbacks to
        finish.
        """
        with registration_lock:
            if self.revoked:
                return
            # Flip the flag first so that magics obtained earlier start
            # raising RuntimeError right away.
            self.revoked = True
            managers = []
            seen = set()
            for registration in self.magics + self.events:
                manager = registration[0]
                if id(manager) not in seen:
                    seen.add(id(manager))
                    managers.append(manager)
            for manager in managers:
                manager._revoke_registrations(self)

    def magic_wrapper(self, func, magic_kind, magic_name):
        """Wrap a managed magic so calls after revocation raise RuntimeError."""

        @functools.wraps(func)
        def managed_magic(*args, **kwargs):
            if self.revoked:
                raise RuntimeError(
                    "The %s magic %r is no longer available: extension %r "
                    "has been unloaded." % (magic_kind, magic_name, self.extension_name)
                )
            return func(*args, **kwargs)

        return managed_magic
