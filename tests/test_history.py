# coding: utf-8
"""Tests for the IPython tab-completion machinery."""
# -----------------------------------------------------------------------------
# Module imports
# -----------------------------------------------------------------------------

# stdlib
import asyncio
import io
import gc
import os
import sqlite3
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from tempfile import TemporaryDirectory

# our own packages
from traitlets.config.loader import Config

from IPython.core.history import HistoryAccessor, HistoryManager, extract_hist_ranges

import pytest


def test_proper_default_encoding():
    assert sys.getdefaultencoding() == "utf-8"


def hmmax_instance_maker(N: int):
    if os.name == "nt":

        @pytest.fixture()
        def inner():
            pass

    else:

        @pytest.fixture()
        def inner():
            assert HistoryManager._max_inst == 1
            HistoryManager._max_inst = N
            lh = len(HistoryManager._instances)
            try:
                yield
                gc.collect()
                assert len(HistoryManager._instances) == lh
            finally:
                HistoryManager._max_inst = 1

    return inner


hmmax2 = hmmax_instance_maker(2)
hmmax3 = hmmax_instance_maker(3)


def test_history(hmmax2):
    ip = get_ipython()
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        hist_manager_ori = ip.history_manager
        hist_file = tmp_path / "history_test_history1.sqlite"
        try:
            ip.history_manager = HistoryManager(shell=ip, hist_file=hist_file)
            hist = ["a=1", "def f():\n    test = 1\n    return test", "b='€Æ¾÷ß'"]
            for i, h in enumerate(hist, start=1):
                ip.history_manager.store_inputs(i, h)

            ip.history_manager.db_log_output = True
            # Doesn't match the input, but we'll just check it's stored.
            ip.history_manager.output_hist_reprs[3] = "spam"
            ip.history_manager.store_output(3)

            assert ip.history_manager.input_hist_raw == [""] + hist

            # Detailed tests for _get_range_session
            grs = ip.history_manager._get_range_session
            assert list(grs(start=2, stop=-1)) == list(zip([0], [2], hist[1:-1]))
            assert list(grs(start=-2)) == list(zip([0, 0], [2, 3], hist[-2:]))
            assert list(grs(output=True)) == list(
                zip([0, 0, 0], [1, 2, 3], zip(hist, [None, None, "spam"]))
            )

            # Check whether specifying a range beyond the end of the current
            # session results in an error (gh-804)
            ip.run_line_magic("hist", "2-500")

            # Check that we can write non-ascii characters to a file
            ip.run_line_magic("hist", "-f %s" % (tmp_path / "test1"))
            ip.run_line_magic("hist", "-pf %s" % (tmp_path / "test2"))
            ip.run_line_magic("hist", "-nf %s" % (tmp_path / "test3"))
            ip.run_line_magic("save", "%s 1-10" % (tmp_path / "test4"))

            # New session
            ip.history_manager.reset()
            newcmds = ["z=5", "class X(object):\n    pass", "k='p'", "z=5"]
            for i, cmd in enumerate(newcmds, start=1):
                ip.history_manager.store_inputs(i, cmd)
            gothist = ip.history_manager.get_range(start=1, stop=4)
            assert list(gothist) == list(zip([0, 0, 0], [1, 2, 3], newcmds))
            # Previous session:
            gothist = ip.history_manager.get_range(-1, 1, 4)
            assert list(gothist) == list(zip([1, 1, 1], [1, 2, 3], hist))

            newhist = [(2, i, c) for (i, c) in enumerate(newcmds, 1)]

            # Check get_hist_tail
            gothist = ip.history_manager.get_tail(5, output=True, include_latest=True)
            expected = [(1, 3, (hist[-1], "spam"))] + [
                (s, n, (c, None)) for (s, n, c) in newhist
            ]
            assert list(gothist) == expected

            gothist = ip.history_manager.get_tail(2)
            expected = newhist[-3:-1]
            assert list(gothist) == expected

            # Check get_hist_search

            gothist = ip.history_manager.search("*test*")
            assert list(gothist) == [(1, 2, hist[1])]

            gothist = ip.history_manager.search("*=*")
            assert list(gothist) == [
                (1, 1, hist[0]),
                (1, 2, hist[1]),
                (1, 3, hist[2]),
                newhist[0],
                newhist[2],
                newhist[3],
            ]

            gothist = ip.history_manager.search("*=*", n=4)
            assert list(gothist) == [
                (1, 3, hist[2]),
                newhist[0],
                newhist[2],
                newhist[3],
            ]

            gothist = ip.history_manager.search("*=*", unique=True)
            assert list(gothist) == [
                (1, 1, hist[0]),
                (1, 2, hist[1]),
                (1, 3, hist[2]),
                newhist[2],
                newhist[3],
            ]

            gothist = ip.history_manager.search("*=*", unique=True, n=3)
            assert list(gothist) == [(1, 3, hist[2]), newhist[2], newhist[3]]

            gothist = ip.history_manager.search("b*", output=True)
            assert list(gothist) == [(1, 3, (hist[2], "spam"))]

            # Cross testing: check that magic %save can get previous session.
            testfilename = (tmp_path / "test.py").resolve()
            ip.run_line_magic("save", str(testfilename) + " ~1/1-3")
            with io.open(testfilename, encoding="utf-8") as testfile:
                assert testfile.read() == "# coding: utf-8\n" + "\n".join(hist) + "\n"

            # Duplicate line numbers - check that it doesn't crash, and
            # gets a new session
            ip.history_manager.store_inputs(1, "rogue")
            ip.history_manager.writeout_cache()
            assert ip.history_manager.session_number == 3

            # Check that session and line values are not just max values
            sessid, lineno, entry = newhist[-1]
            assert lineno > 1
            ip.history_manager.reset()
            lineno = 1
            ip.history_manager.store_inputs(lineno, entry)
            gothist = ip.history_manager.search("*=*", unique=True)
            hist = list(gothist)[-1]
            assert sessid < hist[0]
            assert hist[1:] == (lineno, entry)
        finally:
            # Ensure saving thread is shut down before we try to clean up the files
            ip.history_manager.end_session()
            # Forcibly close database rather than relying on garbage collection
            ip.history_manager.save_thread.stop()
            ip.history_manager.db.close()
            # swap back
            ip.history_manager = hist_manager_ori


def test_extract_hist_ranges():
    instr = "1 2/3 ~4/5-6 ~4/7-~4/9 ~9/2-~7/5 ~10/"
    expected = [
        (0, 1, 2),  # 0 == current session
        (2, 3, 4),
        (-4, 5, 7),
        (-4, 7, 10),
        (-9, 2, None),  # None == to end
        (-8, 1, None),
        (-7, 1, 6),
        (-10, 1, None),
    ]
    actual = list(extract_hist_ranges(instr))
    assert actual == expected


def test_extract_hist_ranges_empty_str():
    instr = ""
    expected = [(0, 1, None)]  # 0 == current session, None == to end
    actual = list(extract_hist_ranges(instr))
    assert actual == expected


@pytest.mark.parametrize(
    "instr,expected,description",
    [
        ("21-23", [(0, 21, 24)], "Just line numbers"),
        ("25-", [(0, 25, None)], "Line start, no end"),
        ("~4/", [(-4, 1, None)], "with trailing slash"),
        # ("~4", [(-4, 1, None)], "without trailing slash"),
        ("~4/1-5", [(-4, 1, 6)], "with line ranges and trailing slash"),
        (
            "~4/1- ~5/ ~6/1-3",
            [(-4, 1, None), (-5, 1, None), (-6, 1, 4)],
            "multiple sessions with mixed syntax",
        ),
        ("~10/ ~20/", [(-10, 1, None), (-20, 1, None)], "larger session numbers"),
        # ("~1", [(-1, 1, None)], "single digit session without slash"),
        ("~1/", [(-1, 1, None)], "single digit session with slash"),
        # ("~2", [(-2, 1, None)], "backward compatibility without slash"),
        ("~2/", [(-2, 1, None)], "backward compatibility with slash"),
        ("4-", [(0, 4, None)], "from line 4 onward in current session"),
        ("~4/4-", [(-4, 4, None)], "from line 4 onward in session 4"),
        ("2/4-", [(2, 4, None)], "from line 4 onward in session 2"),
        ("~5/10-", [(-5, 10, None)], "from line 10 onward in session 5"),
    ],
)
def test_misc_extract_hist_ranges(instr, expected, description):
    actual = list(extract_hist_ranges(instr))
    assert (
        actual == expected
    ), f"Failed for '{instr}' ({description}): expected {expected}, got {actual}"


def test_magic_rerun():
    """Simple test for %rerun (no args -> rerun last line)"""
    ip = get_ipython()
    ip.run_cell("a = 10", store_history=True)
    ip.run_cell("a += 1", store_history=True)
    assert ip.user_ns["a"] == 11
    ip.run_cell("%rerun", store_history=True)
    assert ip.user_ns["a"] == 12


def test_timestamp_type():
    ip = get_ipython()
    info = ip.history_manager.get_session_info()
    assert isinstance(info[1], datetime)


def test_hist_file_config(hmmax3):
    cfg = Config()
    tfile = tempfile.NamedTemporaryFile(delete=False)
    cfg.HistoryManager.hist_file = Path(tfile.name)
    try:
        hm = HistoryManager(shell=get_ipython(), config=cfg)
        assert hm.hist_file == cfg.HistoryManager.hist_file
    finally:
        try:
            Path(tfile.name).unlink()
        except OSError:
            # same catch as in testing.tools.TempFileMixin
            # On Windows, even though we close the file, we still can't
            # delete it.  I have no clue why
            pass
            HistoryManager.__max_inst = 1


def test_histmanager_disabled(hmmax2):
    """Ensure that disabling the history manager doesn't create a database."""
    cfg = Config()
    cfg.HistoryAccessor.enabled = False

    ip = get_ipython()
    with TemporaryDirectory() as tmpdir:
        hist_manager_ori = ip.history_manager
        hist_file = Path(tmpdir) / "history.sqlite"
        cfg.HistoryManager.hist_file = hist_file
        try:
            ip.history_manager = HistoryManager(shell=ip, config=cfg)
            hist = ["a=1", "def f():\n    test = 1\n    return test", "b='€Æ¾÷ß'"]
            for i, h in enumerate(hist, start=1):
                ip.history_manager.store_inputs(i, h)
            assert ip.history_manager.input_hist_raw == [""] + hist
            ip.history_manager.reset()
            ip.history_manager.end_session()
        finally:
            ip.history_manager = hist_manager_ori

    # hist_file should not be created
    assert hist_file.exists() is False


def test_get_tail_session_awareness(hmmax3):
    """Test .get_tail() is:
        - session specific in HistoryManager
        - session agnostic in HistoryAccessor
    same for .get_last_session_id()
    """
    with TemporaryDirectory() as tmpdir:
        ip = get_ipython()
        tmp_path = Path(tmpdir)
        hist_file = tmp_path / "history.sqlite"
        get_source = lambda x: x[2]
        hm1 = None
        hm2 = None
        ha = None
        try:
            # hm1 creates a new session and adds history entries,
            # ha catches up
            hm1 = HistoryManager(shell=ip, hist_file=hist_file)
            hm1_last_sid = hm1.get_last_session_id
            ha = HistoryAccessor(hist_file=hist_file)
            ha_last_sid = ha.get_last_session_id

            hist1 = ["a=1", "b=1", "c=1"]
            for i, h in enumerate(hist1 + [""], start=1):
                hm1.store_inputs(i, h)
            assert list(map(get_source, hm1.get_tail())) == hist1
            assert list(map(get_source, ha.get_tail())) == hist1
            sid1 = hm1_last_sid()
            assert sid1 is not None
            assert ha_last_sid() == sid1

            # hm2 creates a new session and adds entries,
            # ha catches up
            hm2 = HistoryManager(shell=ip, hist_file=hist_file)
            hm2_last_sid = hm2.get_last_session_id

            hist2 = ["a=2", "b=2", "c=2"]
            for i, h in enumerate(hist2 + [""], start=1):
                hm2.store_inputs(i, h)
            tail = hm2.get_tail(n=3)
            assert list(map(get_source, tail)) == hist2
            tail = ha.get_tail(n=3)
            assert list(map(get_source, tail)) == hist2
            sid2 = hm2_last_sid()
            assert sid2 is not None
            assert ha_last_sid() == sid2
            assert sid2 != sid1

            # but hm1 still maintains its point of reference
            # and adding more entries to it doesn't change others
            # immediate perspective
            assert hm1_last_sid() == sid1
            tail = hm1.get_tail(n=3)
            assert list(map(get_source, tail)) == hist1

            hist3 = ["a=3", "b=3", "c=3"]
            for i, h in enumerate(hist3 + [""], start=5):
                hm1.store_inputs(i, h)
            tail = hm1.get_tail(n=7)
            assert list(map(get_source, tail)) == hist1 + [""] + hist3
            tail = hm2.get_tail(n=3)
            assert list(map(get_source, tail)) == hist2
            tail = ha.get_tail(n=3)
            assert list(map(get_source, tail)) == hist2
            assert hm1_last_sid() == sid1
            assert hm2_last_sid() == sid2
            assert ha_last_sid() == sid2
        finally:
            if hm1:
                hm1.save_thread.stop()
                hm1.db.close()
            if hm2:
                hm2.save_thread.stop()
                hm2.db.close()
            if ha:
                ha.db.close()


def test_calling_run_cell(hmmax2):
    ip = get_ipython()
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        hist_manager_ori = ip.history_manager
        hist_file = tmp_path / "history_test_history1.sqlite"
        try:
            ip.history_manager = HistoryManager(shell=ip, hist_file=hist_file)
            import time
    
            session_number = ip.history_manager.session_number
            ip.run_cell(raw_cell="get_ipython().run_cell(raw_cell='1', store_history=True)", store_history=True)
            while ip.history_manager.db_input_cache:
                time.sleep(0)
            new_session_number = ip.history_manager.session_number
        finally:
            # Ensure saving thread is shut down before we try to clean up the files
            ip.history_manager.end_session()
            # Forcibly close database rather than relying on garbage collection
            ip.history_manager.save_thread.stop()
            ip.history_manager.db.close()

            ip.history_manager = hist_manager_ori
    assert session_number == new_session_number, ValueError(f"{session_number} != {new_session_number}")


# -----------------------------------------------------------------------------
# Regression tests for SQLite history visibility and locking semantics.
#
# An independent reader is modelled exactly as an external audit process:
# ``HistoryAccessor(hist_file=path)`` with its own SQLite connection, calling
# ``get_range(session=..., output=True)``.
# -----------------------------------------------------------------------------


@pytest.fixture()
def history_shell(tmp_path):
    """Swap a fresh HistoryManager (and its own sqlite file) onto the shared
    test shell, yielding ``(ip, hm, hist_file)`` and restoring everything
    afterwards.

    The manager uses a zero busy timeout so a write lock held by another
    connection makes flushes fail immediately with
    :class:`sqlite3.OperationalError`, as required by the locking tests.
    """
    ip = get_ipython()
    original_hm = ip.history_manager
    original_count = ip.execution_count
    original_max = HistoryManager._max_inst
    ns = ip.user_ns
    original_aliases = {name: ns.get(name) for name in ("In", "Out", "_ih", "_oh")}
    hist_file = tmp_path / "history_visibility.sqlite"
    HistoryManager._max_inst = max(original_max, 10)
    hm = HistoryManager(
        shell=ip,
        hist_file=hist_file,
        connection_options={"timeout": 0, "check_same_thread": False},
    )
    ip.history_manager = hm
    ns["In"] = hm.input_hist_parsed
    ns["_ih"] = hm.input_hist_parsed
    ns["Out"] = hm.output_hist
    ns["_oh"] = hm.output_hist
    ip.execution_count = 1
    try:
        yield ip, hm, hist_file
    finally:
        ip.execution_count = original_count
        for name, value in original_aliases.items():
            if value is not None:
                ns[name] = value
            else:
                ns.pop(name, None)
        ip.history_manager = original_hm
        try:
            if hm.session_number:
                hm.end_session()
        except (RuntimeError, sqlite3.OperationalError):
            pass
        if hm.save_thread is not None:
            hm.save_thread.stop()
        hm.db.close()
        HistoryManager._max_inst = original_max
        gc.collect()


def _external_rows(hist_file, session, output=True):
    """Query the database the way a separate audit process would."""
    accessor = HistoryAccessor(hist_file=hist_file)
    try:
        return list(accessor.get_range(session=session, output=output))
    finally:
        accessor.db.close()


def _write_locker(hist_file):
    """Open another connection and hold a write lock with BEGIN IMMEDIATE."""
    conn = sqlite3.connect(str(hist_file), timeout=0)
    conn.execute("BEGIN IMMEDIATE")
    return conn


def test_run_cell_writes_history_visible_after_completion(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number
    # Flush explicitly so the row stays in the cache until we assert.
    hm.save_thread.stop()

    result = ip.run_cell("2 * 21", store_history=True)
    assert result.success
    assert result.result == 42

    # Nothing is visible to an independent reader while the row is merely
    # sitting in the cache, but once writeout_cache() returns normally every
    # row whose cell had finished before the call is queryable.
    assert hm.db_input_cache
    assert _external_rows(hist_file, session) == []
    hm.writeout_cache()
    rows = _external_rows(hist_file, session)
    assert rows == [(session, 1, ("2 * 21", None))]


def test_cell_without_saved_output_has_input_and_none_output(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    ip.run_cell("plain_assignment = 1", store_history=True)
    hm.writeout_cache()
    rows = _external_rows(hist_file, session, output=True)
    assert rows == [(session, 1, ("plain_assignment = 1", None))]


def test_errored_cell_is_archived_when_execution_ends(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    result = ip.run_cell("raise RuntimeError('boom')", store_history=True)
    assert not result.success
    assert isinstance(result.error_in_exec, RuntimeError)

    # An execution error still counts as the cell ending: its input row is
    # written, with no output.
    hm.writeout_cache()
    rows = _external_rows(hist_file, session, output=True)
    assert rows == [(session, 1, ("raise RuntimeError('boom')", None))]


def test_syntax_error_cell_is_archived_before_execution(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    result = ip.run_cell("def f(:\n  pass", store_history=True)
    assert not result.success
    assert result.error_before_exec is not None

    hm.writeout_cache()
    rows = _external_rows(hist_file, session, output=True)
    assert len(rows) == 1
    assert rows[0][0] == session and rows[0][1] == 1
    assert "def f(" in rows[0][2][0]


def test_db_log_output_input_and_output_visible_together(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number
    hm.db_log_output = True
    # Drive the flushes explicitly so the visibility ordering is deterministic.
    hm.save_thread.stop()

    result = ip.run_cell("6 * 7", store_history=True)
    assert result.result == 42
    assert hm.output_hist_reprs[1] == "42"

    # Until the row leaves the cache it is absent from SQLite; once
    # writeout_cache() returns, input and the expression output are visible
    # together, committed in a single transaction.
    assert hm.db_input_cache and _external_rows(hist_file, session) == []
    hm.writeout_cache()
    rows = _external_rows(hist_file, session, output=True)
    assert rows == [(session, 1, ("6 * 7", "42"))]

    # A later cell without output keeps a None output, never a stale row.
    ip.run_cell("no_output = object()", store_history=True)
    hm.writeout_cache()
    rows = _external_rows(hist_file, session, output=True)
    assert rows == [
        (session, 1, ("6 * 7", "42")),
        (session, 2, ("no_output = object()", None)),
    ]


def test_memory_history_and_execution_count_unchanged(history_shell):
    ip, hm, _ = history_shell
    ip.run_cell("first = 1", store_history=True)
    ip.run_cell("second = 2", store_history=True)

    assert hm.input_hist_raw == ["", "first = 1", "second = 2"]
    assert hm.input_hist_parsed == ["", "first = 1", "second = 2"]
    assert ip.execution_count == 3
    # The in-memory lists know about the cells even before any SQLite flush.
    assert ip.user_ns["In"][-1] == "second = 2"


def test_parked_await_cell_hidden_until_it_finishes(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number
    parked_marker = "PARKED_AWAIT_MARKER"
    other_marker = "OTHER_FINISHED_MARKER"

    async def scenario():
        ready = asyncio.Event()
        release = asyncio.Event()
        ip.user_ns["_hist_ready"] = ready
        ip.user_ns["_hist_release"] = release

        parked = asyncio.create_task(
            ip.run_cell_async(
                f"_hist_ready.set()\nawait _hist_release.wait()\n{parked_marker!r}",
                store_history=True,
            )
        )
        await ready.wait()
        await asyncio.sleep(0.05)

        # While the first cell sits on its await, an explicit flush must not
        # expose its row, even though other rows are already saved.
        hm.writeout_cache()
        assert _external_rows(hist_file, session) == []
        assert hm.db_input_inflight, "parked cell must remain in flight"

        # A second cell runs to completion and becomes visible while the first
        # one is still parked.
        other = await ip.run_cell_async(repr(other_marker), store_history=True)
        assert other.success
        hm.writeout_cache()
        rows = _external_rows(hist_file, session, output=True)
        assert rows == [(session, 2, (repr(other_marker), None))]
        assert all(parked_marker not in str(row) for row in rows)

        # The shell itself still sees the parked line in its memory history.
        assert any(parked_marker in src for src in hm.input_hist_raw)
        assert parked_marker in ip.user_ns["In"][1]

        release.set()
        result = await parked
        assert result.success and result.result == parked_marker

        # Once the ExecutionResult is settled, the row joins the cache and is
        # visible under the original session and line numbers.
        hm.writeout_cache()
        rows = _external_rows(hist_file, session, output=True)
        assert rows == [
            (
                session,
                1,
                (
                    f"_hist_ready.set()\nawait _hist_release.wait()\n{parked_marker!r}",
                    None,
                ),
            ),
            (session, 2, (repr(other_marker), None)),
        ]

    asyncio.run(scenario())


def test_parked_await_cell_errored_after_resume_is_archived(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    async def scenario():
        ready = asyncio.Event()
        release = asyncio.Event()
        ip.user_ns["_hist_ready2"] = ready
        ip.user_ns["_hist_release2"] = release
        parked = asyncio.create_task(
            ip.run_cell_async(
                "_hist_ready2.set()\n"
                "await _hist_release2.wait()\n"
                "raise ValueError('parked failure')",
                store_history=True,
            )
        )
        await ready.wait()
        await asyncio.sleep(0.05)
        hm.writeout_cache()
        assert _external_rows(hist_file, session) == []

        release.set()
        result = await parked
        assert isinstance(result.error_in_exec, ValueError)

        hm.writeout_cache()
        rows = _external_rows(hist_file, session, output=True)
        assert len(rows) == 1
        assert rows[0][:2] == (session, 1)
        assert "parked failure" in rows[0][2][0]

    asyncio.run(scenario())


def test_writeout_cache_retains_rows_on_locked_database(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    # This test drives writeout_cache() itself; park the background thread so
    # its own connection cannot be the one holding the database write lock.
    hm.save_thread.stop()

    ip.run_cell("locked_one = 1", store_history=True)
    ip.run_cell("locked_two = 2", store_history=True)

    locker = _write_locker(hist_file)
    try:
        with pytest.raises(sqlite3.OperationalError):
            hm.writeout_cache()
        # The busy/locked failure keeps every pending row in the cache and no
        # partial record leaks into the database.
        assert [row[0] for row in hm.db_input_cache] == [1, 2]
        assert _external_rows(hist_file, session) == []
    finally:
        locker.rollback()
        locker.close()

    # After the lock is released, retrying writes the retained rows...
    hm.writeout_cache()
    rows = _external_rows(hist_file, session)
    assert [row[1] for row in rows] == [1, 2]
    # ...and a further flush never duplicates them.
    hm.writeout_cache()
    assert len(_external_rows(hist_file, session)) == 2


def test_background_thread_recovers_after_lock_error(history_shell):
    from IPython.core.history import HistorySavingThread

    ip, hm, hist_file = history_shell
    session = hm.session_number

    ip.run_cell("bg_one = 1", store_history=True)
    ip.run_cell("bg_two = 2", store_history=True)

    # Park the ordinary saving thread, take the external write lock, then start
    # a fresh saving thread whose first flush is guaranteed to hit the lock.
    hm.save_thread.stop()
    locker = _write_locker(hist_file)
    thread = HistorySavingThread(hm)
    hm.save_thread = thread
    thread.start()
    hm.save_flag.set()
    try:
        deadline = 5.0
        while deadline > 0 and not thread._retry_pending:
            time.sleep(0.02)
            deadline -= 0.02
        assert thread._retry_pending is True
        # A busy/locked failure keeps the records for a later save.
        assert len(hm.db_input_cache) == 2
    finally:
        locker.rollback()
        locker.close()

    # The thread retries by itself once unlocked and eventually writes both.
    deadline = 5.0
    while deadline > 0:
        rows = _external_rows(hist_file, session)
        if len(rows) == 2:
            break
        time.sleep(0.05)
        deadline -= 0.05
    rows = _external_rows(hist_file, session)
    assert [row[1] for row in rows] == [1, 2]
    assert thread._retry_pending is False
    assert hm.db_input_cache == []


def test_background_and_explicit_save_leave_single_row(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    ip.run_cell("single_copy = 1", store_history=True)
    # Both the background thread and an explicit flush may try to write this
    # row; committing twice would violate the primary key, so it must land
    # exactly once.
    hm.save_flag.set()
    hm.writeout_cache()

    deadline = 5.0
    while deadline > 0 and hm.db_input_cache:
        time.sleep(0.02)
        deadline -= 0.02
    rows = _external_rows(hist_file, session)
    assert rows == [(session, 1, ("single_copy = 1", None))]
    # Idempotent once everything is settled.
    hm.writeout_cache()
    assert len(_external_rows(hist_file, session)) == 1


def test_end_session_raises_runtime_error_with_inflight_cell(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    async def scenario():
        ready = asyncio.Event()
        release = asyncio.Event()
        ip.user_ns["_hist_ready3"] = ready
        ip.user_ns["_hist_release3"] = release
        parked = asyncio.create_task(
            ip.run_cell_async(
                "_hist_ready3.set()\nawait _hist_release3.wait()",
                store_history=True,
            )
        )
        await ready.wait()
        await asyncio.sleep(0.05)

        with pytest.raises(RuntimeError):
            hm.end_session()
        # The session is preserved for a retry rather than being closed.
        assert hm.session_number == session
        assert hm.db_input_inflight

        release.set()
        await parked

    asyncio.run(scenario())

    # Once the cell completes, ending the session works and a reopened
    # database still exposes every row under the original session/line number.
    hm.end_session()
    assert hm.session_number == 0
    rows = _external_rows(hist_file, session)
    assert rows == [
        (session, 1, ("_hist_ready3.set()\nawait _hist_release3.wait()", None))
    ]


def test_end_session_propagates_lock_error_and_keeps_session(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number

    # Park the background thread so only the explicit end_session() flush
    # contends with the external write lock.
    hm.save_thread.stop()

    ip.run_cell("ending_locked = 1", store_history=True)
    locker = _write_locker(hist_file)
    try:
        with pytest.raises(sqlite3.OperationalError):
            hm.end_session()
        # Neither the rows nor the session were lost.
        assert hm.session_number == session
        assert len(hm.db_input_cache) == 1
    finally:
        locker.rollback()
        locker.close()

    # Retrying after unlock closes the session and persists the row.
    hm.end_session()
    assert hm.session_number == 0
    assert _external_rows(hist_file, session) == [
        (session, 1, ("ending_locked = 1", None))
    ]


def test_reopened_database_keeps_session_and_line_numbers(history_shell):
    ip, hm, hist_file = history_shell
    session = hm.session_number
    for source in ("a = 1", "b = 2", "c = 3"):
        ip.run_cell(source, store_history=True)
    hm.writeout_cache()

    accessor = HistoryAccessor(hist_file=hist_file)
    try:
        assert accessor.get_last_session_id() == session
        rows = list(accessor.get_range(session=session))
        assert [(row[0], row[1]) for row in rows] == [
            (session, 1),
            (session, 2),
            (session, 3),
        ]
    finally:
        accessor.db.close()


def test_rerun_magic_sees_parked_line_through_memory_history(history_shell):
    """%rerun/%recall rely on get_tail()/search(); inflight rows must remain
    visible to the shell's own queries even though SQLite does not have them.
    """
    ip, hm, hist_file = history_shell
    session = hm.session_number
    marker = "RERUN_PARKED_MARKER"

    async def scenario():
        ready = asyncio.Event()
        release = asyncio.Event()
        ip.user_ns["_hist_ready4"] = ready
        ip.user_ns["_hist_release4"] = release
        parked = asyncio.create_task(
            ip.run_cell_async(
                f"_hist_ready4.set()\nawait _hist_release4.wait()\n{marker} = 7",
                store_history=True,
            )
        )
        await ready.wait()
        await asyncio.sleep(0.05)

        # The shell-side queries still surface the unfinished line...
        tail = [entry for _, _, entry in hm.get_tail(n=5, include_latest=True)]
        assert any(marker in src for src in tail)
        found = list(hm.search(f"*{marker}*"))
        assert any(marker in row[2] for row in found)
        # ...while an independent reader still cannot see it.
        assert _external_rows(hist_file, session) == []

        release.set()
        await parked

    asyncio.run(scenario())


def test_history_magic_output_and_rerun_with_inflight(history_shell):
    """The shell's own magics must keep working even though unfinished rows
    are withheld from SQLite: ``%history -o`` reports outputs via the current
    session's memory history, and ``%rerun`` replays the latest line.
    """
    ip, hm, hist_file = history_shell
    session = hm.session_number
    hm.db_log_output = True

    ip.run_cell("magic_value = 111", store_history=True)
    ip.run_cell("magic_value", store_history=True)
    hm.writeout_cache()

    rows = list(hm.get_range_by_str("", raw=True, output=True))
    assert (0, 1, ("magic_value = 111", None)) in rows
    assert (0, 2, ("magic_value", "111")) in rows

    # The external reader sees the same output once flushed.
    ext = _external_rows(hist_file, session, output=True)
    assert (session, 2, ("magic_value", "111")) in ext

    # %rerun replays the most recent stored line rather than the %rerun cell.
    ip.run_cell("%rerun", store_history=True)
    assert ip.user_ns["magic_value"] == 111


def test_background_flush_does_not_duplicate_committed_rows(history_shell):
    """After a partial successful flush followed by a lock error, retrying
    must neither lose nor duplicate the rows already committed."""
    ip, hm, hist_file = history_shell
    session = hm.session_number
    hm.save_thread.stop()

    # First batch writes successfully.
    ip.run_cell("first_batch = 1", store_history=True)
    hm.writeout_cache()
    assert [r[1] for r in _external_rows(hist_file, session)] == [1]

    # A second batch is blocked; its row is retained, the first stays put.
    ip.run_cell("second_batch = 2", store_history=True)
    locker = _write_locker(hist_file)
    try:
        with pytest.raises(sqlite3.OperationalError):
            hm.writeout_cache()
        assert [r[1] for r in _external_rows(hist_file, session)] == [1]
        assert [r[0] for r in hm.db_input_cache] == [2]
    finally:
        locker.rollback()
        locker.close()

    hm.writeout_cache()
    assert [r[1] for r in _external_rows(hist_file, session)] == [1, 2]
    hm.writeout_cache()
    assert [r[1] for r in _external_rows(hist_file, session)] == [1, 2]


def test_disabled_history_end_session_unaffected(tmp_path):
    """History backends that never write a file keep their old behaviour:
    end_session() must not raise even if a (empty) inflight bookkeeping
    structure exists."""
    ip = get_ipython()
    original_hm = ip.history_manager
    original_max = HistoryManager._max_inst
    cfg = Config()
    cfg.HistoryAccessor.enabled = False
    HistoryManager._max_inst = max(original_max, 10)
    hm = HistoryManager(shell=ip, config=cfg, hist_file=tmp_path / "disabled.sqlite")
    ip.history_manager = hm
    try:
        result = ip.run_cell("disabled_cell = 1", store_history=True)
        assert result.success
        assert hm.db_input_inflight == {}
        hm.writeout_cache()  # no-op
        hm.end_session()  # must not raise
    finally:
        ip.history_manager = original_hm
        HistoryManager._max_inst = original_max
        gc.collect()
