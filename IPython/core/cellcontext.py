"""Per-cell execution context for :class:`~IPython.core.interactiveshell.InteractiveShell`.

A single ``run_cell`` / ``run_cell_async`` call owns a
:class:`CellExecutionContext`.  It is published through a
:class:`contextvars.ContextVar` so that the display hook, the display
publisher and the stdout/stderr tees can tell which cell they are serving.

This matters when several cell calls are interleaved on one event loop:
a private cell may be parked at an ``await`` inside user code while an
ordinary cell runs to completion on the same shell.  A shared mutable
``displayhook.exec_result`` attribute would otherwise let the second cell
steal the first cell's result routing and recording attribution.  The
context variable is copied per asyncio task (and restored after nested
synchronous calls), so each cell sees its own context.

The ``private`` flag marks cells that must execute and display normally
but must not leave any trace in history memory/SQLite, the ``In``/``Out``
namespaces, the ``_``/``_N`` aliases or session logs.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional

if TYPE_CHECKING:
    from IPython.core.interactiveshell import ExecutionResult

__all__ = [
    "CellExecutionContext",
    "current_cell_context",
    "cell_execution_context",
    "validate_private",
]


class CellExecutionContext:
    """Routing/attribution state for one cell execution.

    Attributes
    ----------
    result : ExecutionResult or None
        The :class:`ExecutionResult` of the owning cell, used by the display
        hook to fill in ``result.result`` even when another interleaved cell
        has temporarily replaced ``displayhook.exec_result``.
    private : bool
        Whether the owning cell is private (ephemeral): its input, output,
        display data, streams and errors must not be archived or logged.
    echo_code : str or None
        The code whose trailing semicolon decides expression echo
        suppression for this cell.  For private cells this is always the
        cell's own (transformed) code, never the tail of the shared history.
    """

    __slots__ = ("result", "private", "echo_code")

    def __init__(
        self,
        result: "Optional[ExecutionResult]" = None,
        *,
        private: bool = False,
        echo_code: "Optional[str]" = None,
    ) -> None:
        self.result = result
        self.private = private
        self.echo_code = echo_code

    def __repr__(self) -> str:
        return (
            f"<CellExecutionContext private={self.private} "
            f"result={self.result!r} echo_code={self.echo_code!r}>"
        )


#: The context of the cell currently executing in the caller's context.
current_cell_context: "contextvars.ContextVar[Optional[CellExecutionContext]]" = (
    contextvars.ContextVar("ipython_current_cell_context", default=None)
)


@contextmanager
def cell_execution_context(
    ctx: CellExecutionContext,
) -> "Iterator[CellExecutionContext]":
    """Bind ``ctx`` as the current cell context for the duration of a block.

    The previous value is restored on exit, which makes nested cell calls
    (e.g. a cell invoking ``run_cell`` recursively) well behaved.
    """
    token = current_cell_context.set(ctx)
    try:
        yield ctx
    finally:
        current_cell_context.reset(token)


def validate_private(private: object) -> None:
    """Validate the keyword-only ``private`` argument of the cell entry points.

    ``private`` must be an actual :class:`bool`; truthy non-boolean values
    such as ``1`` are rejected so that callers cannot accidentally opt into
    (or out of) private mode through integer coercion.  Raising happens
    before any code is transformed, executed or archived.
    """
    if not isinstance(private, bool):
        raise TypeError(
            "private must be a bool (True or False), got "
            f"{type(private).__name__}: {private!r}"
        )
