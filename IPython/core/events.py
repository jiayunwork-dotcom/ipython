"""Infrastructure for registering and firing callbacks on application events.

Unlike :mod:`IPython.core.hooks`, which lets end users set single functions to
be called at specific times, or a collection of alternative methods to try,
callbacks are designed to be used by extension authors. A number of callbacks
can be registered for the same event without needing to be aware of one another.

The functions defined in this module are no-ops indicating the names of available
events and the arguments which will be passed to them.

.. note::

   This API is experimental in IPython 2.0, and may be revised in future versions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterable

from .registration import current_registration_capture, registration_lock

if TYPE_CHECKING:
    from IPython.core.interactiveshell import InteractiveShell


class _EventRegistration:
    """One recorded event callback registration.

    ``token`` is ``None`` for unmanaged registrations, otherwise the
    :class:`~IPython.core.registration.RegistrationBatch` that owns the
    registration.  ``active`` is flipped to ``False`` when the registration
    is withdrawn, so that an event dispatch already in progress skips it when
    it resumes.
    """

    __slots__ = ("func", "token", "active")

    def __init__(self, func: Callable[..., Any], token: Any) -> None:
        self.func = func
        self.token = token
        self.active = True


class EventManager:
    """Manage a collection of events and a sequence of callbacks for each.

    This is attached to :class:`~IPython.core.interactiveshell.InteractiveShell`
    instances as an ``events`` attribute.

    .. note::

       This API is experimental in IPython 2.0, and may be revised in future versions.
    """

    def __init__(
        self,
        shell: InteractiveShell,
        available_events: Iterable[str],
        print_on_error: bool = True,
    ) -> None:
        """Initialise the :class:`CallbackManager`.

        Parameters
        ----------
        shell
            The :class:`~IPython.core.interactiveshell.InteractiveShell` instance
        available_events
            An iterable of names for callback events.
        print_on_error:
            A boolean flag to set whether the EventManager will print a warning which a event errors.
        """
        self.shell = shell
        self.callbacks: dict[str, list[Callable[..., Any]]] = {
            n: [] for n in available_events
        }
        # Registration records behind ``callbacks``; each record tracks the
        # source (unmanaged or a managed extension batch) it belongs to, so
        # that revoking one source keeps registrations from other sources.
        self._registrations: dict[str, list[_EventRegistration]] = {
            n: [] for n in available_events
        }
        self.print_on_error = print_on_error

    def register(self, event: str, function: Callable[..., Any]) -> None:
        """Register a new event callback.

        When called from a managed extension's load hook (see
        :meth:`IPython.core.extensions.ExtensionManager.load_extension`), the
        registration is captured and only takes effect, atomically with the
        rest of the hook's registrations, once the hook returns successfully;
        it is withdrawn again when the extension is unloaded.

        Parameters
        ----------
        event : str
            The event for which to register this callback.
        function : callable
            A function to be called on the given event. It should take the same
            parameters as the appropriate callback prototype.

        Raises
        ------
        TypeError
            If ``function`` is not callable.
        KeyError
            If ``event`` is not one of the known events.
        """
        if not callable(function):
            raise TypeError('Need a callable, got %r' % function)
        capture = current_registration_capture()
        if capture is not None:
            # Validate the event name now, but hold the registration until
            # the managed load commits.
            if event not in self.callbacks:
                raise KeyError(event)
            capture.capture_event(self, event, function)
            return
        self._apply_registration(event, function, None)

    def _apply_registration(
        self, event: str, function: Callable[..., Any], token: Any
    ) -> None:
        """Append a registration record owned by ``token`` (None if unmanaged).

        Registering the same function again from the same source is a no-op.
        """
        with registration_lock:
            records = self._registrations[event]
            for record in records:
                if record.token is token and record.func == function:
                    return
            records.append(_EventRegistration(function, token))
            self._refresh_callbacks(event)

    def _refresh_callbacks(self, event: str) -> None:
        """Recompute the effective (deduplicated) callback list for ``event``."""
        callbacks: list[Callable[..., Any]] = []
        for record in self._registrations[event]:
            if record.func not in callbacks:
                callbacks.append(record.func)
        self.callbacks[event] = callbacks

    def _revoke_registrations(self, token: Any) -> None:
        """Withdraw all callback registrations owned by ``token``.

        Callbacks registered from other sources are kept, even when they are
        the same functions.
        """
        with registration_lock:
            for event, records in self._registrations.items():
                removed = [r for r in records if r.token is token]
                if not removed:
                    continue
                for record in removed:
                    record.active = False
                    records.remove(record)
                self._refresh_callbacks(event)

    def unregister(self, event: str, function: Callable[..., Any]) -> None:
        """Remove a callback from the given event."""
        with registration_lock:
            records = self._registrations[event]
            matched = [r for r in records if r.func == function]
            if not matched:
                raise ValueError(
                    "Function {!r} is not registered as a {} callback".format(
                        function, event
                    )
                )
            for record in matched:
                record.active = False
                records.remove(record)
            self._refresh_callbacks(event)

    def trigger(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Call callbacks for ``event``.

        Any additional arguments are passed to all callbacks registered for this
        event. Exceptions raised by callbacks are caught, and a message printed.

        Each callback is called at most once per trigger, even if it was
        registered from several sources.  Callbacks whose registration was
        withdrawn while an earlier callback was still running are skipped.
        """
        with registration_lock:
            records = list(self._registrations[event])
        seen = set()
        for record in records:
            if not record.active:
                continue
            func = record.func
            if id(func) in seen:
                continue
            seen.add(id(func))
            try:
                func(*args, **kwargs)
            except (Exception, KeyboardInterrupt):
                if self.print_on_error:
                    print(
                        "Error in callback {} (for {}), with arguments args {},kwargs {}:".format(
                            func, event, args, kwargs
                        )
                    )
                self.shell.showtraceback()

# event_name -> prototype mapping
available_events: dict[str, Callable[..., Any]] = {}

def _define_event(callback_function: Callable[..., Any]) -> Callable[..., Any]:
    available_events[callback_function.__name__] = callback_function
    return callback_function

# ------------------------------------------------------------------------------
# Callback prototypes
#
# No-op functions which describe the names of available events and the
# signatures of callbacks for those events.
# ------------------------------------------------------------------------------

@_define_event
def pre_execute() -> None:
    """Fires before code is executed in response to user/frontend action.

    This includes comm and widget messages and silent execution, as well as user
    code cells.
    """
    pass

@_define_event
def pre_run_cell(info: Any) -> None:
    """Fires before user-entered code runs.

    Parameters
    ----------
    info : :class:`~IPython.core.interactiveshell.ExecutionInfo`
        An object containing information used for the code execution.
    """
    pass

@_define_event
def post_execute() -> None:
    """Fires after code is executed in response to user/frontend action.

    This includes comm and widget messages and silent execution, as well as user
    code cells.
    """
    pass

@_define_event
def post_run_cell(result: Any) -> None:
    """Fires after user-entered code runs.

    Parameters
    ----------
    result : :class:`~IPython.core.interactiveshell.ExecutionResult`
        The object which will be returned as the execution result.
    """
    pass

@_define_event
def shell_initialized(ip: InteractiveShell) -> None:
    """Fires after initialisation of :class:`~IPython.core.interactiveshell.InteractiveShell`.

    This is before extensions and startup scripts are loaded, so it can only be
    set by subclassing.

    Parameters
    ----------
    ip : :class:`~IPython.core.interactiveshell.InteractiveShell`
        The newly initialised shell.
    """
    pass
