.. _history:

=======
History
=======

Origins
=======

IPython was starting in 2001 by Fernando Perez while he was a graduate student
at the University of Colorado, Boulder. IPython as we know it today grew out
of the following three projects:

* ipython by Fernando Pérez. Fernando began using Python and ipython began as
  an outgrowth of his desire for things like Mathematica-style prompts, access
  to previous output (again like Mathematica's % syntax) and a flexible
  configuration system (something better than :envvar:`PYTHONSTARTUP`).
* IPP by Janko Hauser. Very well organized, great usability. Had
  an old help system. IPP was used as the "container" code into
  which Fernando added the functionality from ipython and LazyPython.
* LazyPython by Nathan Gray. Simple but very powerful. The quick
  syntax (auto parens, auto quotes) and verbose/colored tracebacks
  were all taken from here.

Here is how Fernando describes the early history of IPython:

    When I found out about IPP and LazyPython I tried to join all three
    into a unified system. I thought this could provide a very nice
    working environment, both for regular programming and scientific
    computing: shell-like features, IDL/Matlab numerics, Mathematica-type
    prompt history and great object introspection and help facilities. I
    think it worked reasonably well, though it was a lot more work than I
    had initially planned.


History database and independent readers
========================================

IPython stores input history (and, with ``HistoryManager.db_log_output``
enabled, expression output) in an SQLite database, usually
``~/.ipython/profile_<name>/history.sqlite``.  A separate process can read
that database with :class:`~IPython.core.history.HistoryAccessor`::

    from IPython.core.history import HistoryAccessor

    accessor = HistoryAccessor(hist_file="path/to/history.sqlite")
    for session, line, (source, output) in accessor.get_range(
        session=session_number, output=True
    ):
        ...

Because such an independent reader has no access to the running shell's
in-memory state, a cell's history row only becomes **visible after the cell
has finished executing** -- that is, once its
:class:`~IPython.core.interactiveshell.ExecutionResult` has settled, including
when execution raised an error.  While a cell is parked on an ``await``, its
input is present in the running shell's in-memory history (``In``/``_ih``) but
absent from SQLite, even if other, already finished cells have been written in
the meantime.

When the cell finishes, its input row is committed; if output logging is
enabled, the saved expression output is written in the *same transaction*, so
an independent reader always sees input and output together.  Cells without a
saved expression output are visible with an output of ``None`` (the
``output_history`` table simply has no matching row, which the query reports as
``None``).

Rows are normally written by a background saving thread, or explicitly by
:meth:`~IPython.core.history.HistoryManager.writeout_cache` (which also flushes
the cache before queries such as ``%history``).  When ``writeout_cache()``
returns normally, every cell that had finished before the call is queryable.
If another connection holds a write lock (for example an open
``BEGIN IMMEDIATE`` transaction) and SQLite reports the database as busy or
locked, the cached rows are retained rather than partially written: an explicit
``writeout_cache()`` raises :class:`sqlite3.OperationalError`, the background
thread keeps the records and retries after a short backoff, and calling
``writeout_cache()`` again once the lock is released writes the missing rows
without duplicates.  Reopening the database still shows them under their
original session and line numbers.

:meth:`~IPython.core.history.HistoryManager.end_session` refuses to close a
session while one of its cells is still running, raising :class:`RuntimeError`
so the in-flight cell's session and line number are not stranded; a busy or
locked database during the final flush likewise propagates
:class:`sqlite3.OperationalError` while leaving the session open for a retry.
In either case the session is preserved and can be ended again once the
condition has cleared.
