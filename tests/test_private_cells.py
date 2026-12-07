# -*- coding: utf-8 -*-
"""Tests for keyword-only ``private=True`` cells.

A private cell (``shell.run_cell(code, private=True)`` or
``await shell.run_cell_async(code, private=True)``) executes and mutates the
user namespace exactly like a normal cell and still returns an
:class:`~IPython.core.interactiveshell.ExecutionResult` with displayed
results and tracebacks, but its raw/transformed input, expression output,
``display()`` payloads, stdout/stderr and exceptions never reach the
HistoryManager memory/SQLite stores, the ``In``/``Out``/``_i*``/``_N``/
``_`` aliases or the session logs (including ``%logstart`` backfill), and
``shell.execution_count`` is not advanced.

The tests use the repository's session shell (created by ``tests/conftest.py``
and exposed as the builtin ``ip``/``get_ipython``), its real SQLite history
and :class:`~IPython.core.logger.Logger`, the
:class:`~IPython.testing.tools.AssertPrints` helpers and
``pytest.mark.asyncio`` for the interleaving scenario.
"""

import asyncio
import contextlib
import gc
import re
import sqlite3
import uuid
from pathlib import Path
from unittest import mock

import pytest

from IPython import get_ipython
from IPython.core.history import HistoryManager
from IPython.core.interactiveshell import ExecutionResult, InteractiveShell
from IPython.testing.tools import AssertNotPrints, AssertPrints


# The session shell is built once by tests/conftest.py (the same ``ip`` the
# rest of the suite uses).  Resolve it lazily through the public API.
@pytest.fixture
def ip():
    return get_ipython()


@pytest.fixture
def isolated_hm(ip, tmp_path):
    """Swap in a fresh, coherently numbered HistoryManager for one test.

    The session shell is shared by the whole test session and earlier suites
    temporarily replace its HistoryManager, so ``execution_count`` can be
    out of alignment with the original ``In`` list indices.  Tests that make
    line-attribution assertions need a clean manager whose lists, ``Out``
    dict and counter start together.  The namespace aliases ``In``/``Out``/
    ``_ih``/``_oh`` are rebound to the fresh containers and restored afterwards.
    """
    old_hm = ip.history_manager
    old_max_inst = HistoryManager._max_inst
    old_count = ip.execution_count
    ns = ip.user_ns
    old_aliases = {name: ns.get(name) for name in ("In", "Out", "_ih", "_oh")}

    HistoryManager._max_inst = max(old_max_inst, 10)
    new_hm = HistoryManager(shell=ip, hist_file=str(tmp_path / "isolated_history.sqlite"))
    ip.history_manager = new_hm
    ns["In"] = new_hm.input_hist_parsed
    ns["_ih"] = new_hm.input_hist_parsed
    ns["Out"] = new_hm.output_hist
    ns["_oh"] = new_hm.output_hist
    ip.execution_count = 1
    try:
        yield new_hm
    finally:
        ip.execution_count = old_count
        for name, value in old_aliases.items():
            if value is not None:
                ns[name] = value
            else:
                ns.pop(name, None)
        ip.history_manager = old_hm
        new_hm.end_session()
        if new_hm.save_thread is not None:
            new_hm.save_thread.stop()
        new_hm.db.close()
        HistoryManager._max_inst = old_max_inst
        gc.collect()


def _marker(prefix):
    return f"{prefix}_{uuid.uuid4().hex}"


def _all_history_blobs(ip):
    """Return every in-memory HistoryManager container as searchable text."""
    hm = ip.history_manager
    blobs = [
        " ".join(str(x) for x in hm.input_hist_raw),
        " ".join(str(x) for x in hm.input_hist_parsed),
        " ".join(str(v) for v in hm.output_hist.values()),
        " ".join(str(v) for v in hm.output_hist_reprs.values()),
        " ".join(str(o.bundle) for outs in hm.outputs.values() for o in outs),
        " ".join(str(v) for v in hm.exceptions.values()),
        " ".join(str(row) for row in hm.db_input_cache),
        " ".join(str(row) for row in hm.db_output_cache),
        " ".join(
            str(getattr(hm, name, ""))
            for name in ("_i00", "_i", "_ii", "_iii")
        ),
    ]
    return "\n".join(blobs)


def _assert_marker_absent_from_namespace_aliases(ip, marker):
    ns = ip.user_ns
    assert marker not in " ".join(str(x) for x in ns["In"])
    assert marker not in " ".join(str(v) for v in ns["Out"].values())
    for name in ("_", "__", "___", "_i", "_ii", "_iii", "_i00"):
        assert marker not in str(ns.get(name)), name
    for name, value in ns.items():
        # _1, _i1, _ii-ish dynamic aliases created by store_inputs/displayhook
        if re.fullmatch(r"_i?\d+", name):
            assert marker not in str(value), name


def _assert_marker_absent_from_sqlite(ip, marker):
    hm = ip.history_manager
    hm.writeout_cache()
    hist_file = hm.hist_file
    if str(hist_file) == ":memory:":
        con = hm.db
        rows = con.execute("SELECT source, source_raw FROM history").fetchall()
        out_rows = con.execute("SELECT output FROM output_history").fetchall()
    else:
        con = sqlite3.connect(str(Path(hist_file)))
        try:
            rows = con.execute(
                "SELECT source, source_raw FROM history"
            ).fetchall()
            out_rows = con.execute("SELECT output FROM output_history").fetchall()
        finally:
            con.close()
    blob = " ".join(map(str, rows + out_rows))
    assert marker not in blob


def _start_log(ip, log_path, output=False):
    options = "-o " if output else ""
    ip.run_line_magic("logstart", f"{options}{log_path}")


# ---------------------------------------------------------------------------
# API surface and validation
# ---------------------------------------------------------------------------


def test_private_is_keyword_only_on_both_entries():
    import inspect

    for method in (InteractiveShell.run_cell, InteractiveShell.run_cell_async):
        sig = inspect.signature(method)
        param = sig.parameters["private"]
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
        assert param.default is False


@pytest.mark.parametrize("bad_value", [1, 0, "yes", None, object()])
def test_run_cell_rejects_non_bool_private_before_execution(ip, bad_value):
    marker = _marker("PRIV_BAD_TYPE")
    var = f"priv_bad_type_var_{uuid.uuid4().hex[:8]}"
    code = f"{var} = {marker!r}"
    count_before = ip.execution_count

    with pytest.raises(TypeError):
        ip.run_cell(code, private=bad_value)

    # Nothing ran and nothing was archived.
    assert var not in ip.user_ns
    assert ip.execution_count == count_before
    assert marker not in _all_history_blobs(ip)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", [1, "true", None])
async def test_run_cell_async_rejects_non_bool_private_before_execution(
    ip, bad_value
):
    marker = _marker("PRIV_BAD_TYPE_ASYNC")
    var = f"priv_bad_type_async_var_{uuid.uuid4().hex[:8]}"
    code = f"{var} = {marker!r}"
    count_before = ip.execution_count

    with pytest.raises(TypeError):
        await ip.run_cell_async(code, private=bad_value)

    assert var not in ip.user_ns
    assert ip.execution_count == count_before
    assert marker not in _all_history_blobs(ip)


def test_private_false_and_omitted_keep_ordinary_behavior(ip):
    """No private call: omitting ``private`` or passing False is unchanged."""
    marker_nohist = _marker("PUBLIC_NOHIST")
    marker_a = _marker("PUBLIC_DEFAULT")
    marker_b = _marker("PUBLIC_FALSE")
    count_before = ip.execution_count
    in_len_before = len(ip.user_ns["In"])

    # A default call (store_history=False, private omitted) runs and does
    # not advance the prompt counter.  Its echoed result follows the historical
    # semicolon-tail rule (the last *stored* cell), which is intentionally
    # unchanged for non-private calls, so only execution/count are asserted
    # here; value routing is covered by the explicit store_history calls.
    result_c = ip.run_cell(f"{marker_nohist!r}")
    assert result_c.success
    assert ip.execution_count == count_before
    assert len(ip.user_ns["In"]) == in_len_before

    # The two explicit store_history calls each consume one prompt line.
    result_a = ip.run_cell(f"{marker_a!r}", store_history=True)
    result_b = ip.run_cell(f"{marker_b!r}", store_history=True, private=False)

    assert result_a.success and result_a.result == marker_a
    assert result_b.success and result_b.result == marker_b
    assert ip.execution_count == count_before + 2
    assert len(ip.user_ns["In"]) == in_len_before + 2
    assert marker_a in ip.user_ns["In"][-2]
    assert marker_b in ip.user_ns["In"][-1]
    assert ip.user_ns["Out"][result_a.execution_count] == marker_a
    assert ip.user_ns["Out"][result_b.execution_count] == marker_b


# ---------------------------------------------------------------------------
# Both entry points execute, mutate the namespace and return results
# ---------------------------------------------------------------------------


def test_run_cell_private_usage_example(ip):
    """Usage of the synchronous entry: ``shell.run_cell(code, private=True)``."""
    secret = _marker("PRIV_SYNC_RESULT")
    var = f"priv_sync_var_{uuid.uuid4().hex[:8]}"
    cell = f"{var} = {secret!r}\n{var}"
    count_before = ip.execution_count

    with AssertPrints(secret):
        result = ip.run_cell(cell, store_history=True, private=True)

    assert isinstance(result, ExecutionResult)
    assert result.success is True
    assert result.result == secret
    assert result.error_before_exec is None
    assert result.error_in_exec is None
    # The cell really executed and changed the user namespace.
    assert ip.user_ns[var] == secret
    # ... but it did not consume a history line despite store_history=True.
    assert ip.execution_count == count_before
    assert result.execution_count == count_before


@pytest.mark.asyncio
async def test_run_cell_async_private_usage_example(ip):
    """Usage of the async entry: ``await shell.run_cell_async(code, private=True)``."""
    secret = _marker("PRIV_ASYNC_RESULT")
    var = f"priv_async_var_{uuid.uuid4().hex[:8]}"
    cell = f"{var} = {secret!r}\n{var}"
    count_before = ip.execution_count

    result = await ip.run_cell_async(cell, store_history=True, private=True)

    assert result.success is True
    assert result.result == secret
    assert ip.user_ns[var] == secret
    assert ip.execution_count == count_before


def test_private_sync_entry_supports_top_level_await(ip):
    """The synchronous entry still runs auto-await cells privately."""
    marker = _marker("PRIV_SYNC_AWAIT")
    cell = (
        "import asyncio\n"
        "await asyncio.sleep(0)\n"
        f"{marker!r}"
    )
    with AssertPrints(marker):
        result = ip.run_cell(cell, private=True)
    assert result.success
    assert result.result == marker


def test_private_respects_silent(ip):
    marker = _marker("PRIV_SILENT")
    with AssertNotPrints(marker):
        result = ip.run_cell(f"{marker!r}", silent=True, private=True)
    assert result.success
    assert result.result is None
    assert marker not in _all_history_blobs(ip)


# ---------------------------------------------------------------------------
# Semicolon suppression is decided from this cell's own trailing ';'
# ---------------------------------------------------------------------------


def test_private_semicolon_uses_only_own_code_after_public_semi_tail(ip):
    """History tail ends with ';' but this private cell has no ';' -> echo."""
    ip.run_cell(f"priv_semi_seed_{uuid.uuid4().hex[:8]} = 1;", store_history=True)
    marker = _marker("PRIV_NO_SEMI_AFTER_SEMI_TAIL")

    with AssertPrints(marker):
        result = ip.run_cell(f"{marker!r}", private=True)

    assert result.result == marker


def test_private_semicolon_suppresses_even_when_history_tail_has_no_semi(ip):
    """History tail has no ';' but this private cell ends with ';' -> quiet."""
    ip.run_cell(
        f"priv_nosemi_seed_{uuid.uuid4().hex[:8]} = 2", store_history=True
    )
    marker = _marker("PRIV_SEMI_AFTER_NO_SEMI_TAIL")

    with AssertNotPrints(marker):
        result = ip.run_cell(f"{marker!r};", private=True)

    assert result.result is None


def test_private_semicolon_variants_tokenize_like_normal_cells(ip):
    shown = _marker("PRIV_SEMI_COMMENT_SHOWN")
    suppressed = _marker("PRIV_SEMI_COMMENT_SUPPRESSED")

    # A semicolon inside a trailing comment is not a suppressing token.
    with AssertPrints(shown):
        r1 = ip.run_cell(f"{shown!r}  # comment with a semicolon;", private=True)
    assert r1.result == shown

    # A real trailing semicolon after the expression suppresses echo.
    with AssertNotPrints(suppressed):
        r2 = ip.run_cell(
            f"{suppressed!r};  # comment with a semicolon", private=True
        )
    assert r2.result is None


# ---------------------------------------------------------------------------
# Full archiving contract: history memory, SQLite, aliases, logs, errors
# ---------------------------------------------------------------------------


def test_private_cell_bundle_never_persisted(ip, tmp_path, capsys):
    raw_marker = _marker("PRIV_RAW_INPUT")
    expr_marker = _marker("PRIV_EXPR_RESULT")
    display_marker = _marker("PRIV_DISPLAY")
    stdout_marker = _marker("PRIV_STDOUT")
    stderr_marker = _marker("PRIV_STDERR")
    raise_marker = _marker("PRIV_RAISE")
    syntax_name = f"priv_syntax_broken_{uuid.uuid4().hex[:8]}"
    log_path = tmp_path / "private_active.log"

    ip.logger.logstop()
    _start_log(ip, log_path, output=True)

    # A public cell recorded while logging is active must survive the private
    # burst and keep being logged (proving ordinary recording still works).
    public_seed = _marker("PUBLIC_SEED_PRESERVED")
    ip.run_cell(f"public_seed_var = {public_seed!r}", store_history=True)

    count_after_seed = ip.execution_count
    in_len_after_seed = len(ip.user_ns["In"])

    try:
        # 1. assignment with sensitive raw input (also mutates the namespace)
        var = f"priv_bundle_var_{uuid.uuid4().hex[:8]}"
        r_assign = ip.run_cell(
            f"{var} = {raw_marker!r}", store_history=True, private=True
        )
        assert r_assign.success
        assert ip.user_ns[var] == raw_marker

        # 2. echoable expression result
        r_expr = ip.run_cell(f"{expr_marker!r}", store_history=True, private=True)
        assert r_expr.result == expr_marker

        # 3. explicit display() payload
        r_display = ip.run_cell(f"display({display_marker!r})", private=True)
        assert r_display.success

        # 4/5. stdout and stderr
        ip.run_cell(f"print({stdout_marker!r})", private=True)
        ip.run_cell(
            f"import sys; print({stderr_marker!r}, file=sys.stderr)",
            private=True,
        )

        # 6. runtime error (traceback must be shown, not archived)
        r_raise = ip.run_cell(
            f"raise RuntimeError({raise_marker!r})", private=True
        )
        assert isinstance(r_raise.error_in_exec, RuntimeError)
        assert raise_marker in str(r_raise.error_in_exec)

        # 7. syntax error (same archiving rules)
        r_syntax = ip.run_cell(f"def {syntax_name}(:", private=True)
        assert isinstance(r_syntax.error_before_exec, SyntaxError)

        # 8. suppressed expression
        semi_marker = _marker("PRIV_SEMI_BUNDLE")
        r_semi = ip.run_cell(f"{semi_marker!r};", private=True)
        assert r_semi.result is None
    finally:
        ip.logger.logstop()

    captured = capsys.readouterr()
    shown_output = captured.out + captured.err

    # Everything is still displayed on the spot ...
    for marker in (
        expr_marker,
        display_marker,
        stdout_marker,
        stderr_marker,
        raise_marker,
        syntax_name,
    ):
        assert marker in shown_output, f"private output missing from display: {marker}"
    # ... while the semicolon-suppressed value is not echoed.
    assert semi_marker not in captured.out

    # execution_count and In did not move for the private burst.
    assert ip.execution_count == count_after_seed
    assert len(ip.user_ns["In"]) == in_len_after_seed

    # HistoryManager memory is clean ...
    all_blobs = _all_history_blobs(ip)
    for marker in (
        raw_marker,
        expr_marker,
        display_marker,
        stdout_marker,
        stderr_marker,
        raise_marker,
        syntax_name,
        semi_marker,
    ):
        assert marker not in all_blobs, marker
    _assert_marker_absent_from_namespace_aliases(ip, raw_marker)
    _assert_marker_absent_from_namespace_aliases(ip, expr_marker)

    # ... and SQLite is clean.
    for marker in (raw_marker, expr_marker, display_marker, raise_marker, syntax_name):
        _assert_marker_absent_from_sqlite(ip, marker)

    # The active log recorded the earlier public cell and none of the private
    # burst's input or output.
    log_text = log_path.read_text(encoding="utf-8")
    assert public_seed in log_text  # public logging still works
    for marker in (
        raw_marker,
        expr_marker,
        display_marker,
        stdout_marker,
        stderr_marker,
        raise_marker,
        syntax_name,
        semi_marker,
    ):
        assert marker not in log_text, marker

    # Existing public history was not cleared or rewritten.
    assert public_seed in " ".join(str(x) for x in ip.user_ns["In"])
    hm = ip.history_manager
    hm.writeout_cache()
    con = sqlite3.connect(str(Path(hm.hist_file))) if str(hm.hist_file) != ":memory:" else hm.db
    try:
        db_blob = " ".join(
            map(str, con.execute("SELECT source_raw FROM history").fetchall())
        )
        assert public_seed in db_blob
    finally:
        if str(hm.hist_file) != ":memory:":
            con.close()


def test_private_cells_excluded_from_later_logstart_backfill(ip, isolated_hm, tmp_path):
    """A ``%logstart`` started after private calls backfills only public history."""
    private_input = _marker("PRIV_BACKFILL_INPUT")
    private_expr = _marker("PRIV_BACKFILL_EXPR")
    private_display = _marker("PRIV_BACKFILL_DISPLAY")
    private_error = _marker("PRIV_BACKFILL_ERR")
    public_expr = _marker("PUB_BACKFILL_EXPR")
    public_tail = _marker("PUB_BACKFILL_TAIL")

    # Make sure no logger from another test is still active.
    ip.logger.logstop()

    ip.run_cell(f"priv_backfill_var = {private_input!r}", private=True)
    ip.run_cell(f"{private_expr!r}", private=True)
    ip.run_cell(f"display({private_display!r})", private=True)
    ip.run_cell(f"raise RuntimeError({private_error!r})", private=True)

    # Public records: the expression is the second-to-last stored entry so the
    # output-interleaved backfill (which skips the newest line by design)
    # includes it with its Out value; the trailing assignment is the newest
    # entry and is covered by the plain backfill below.
    r_pub = ip.run_cell(f"{public_expr!r}", store_history=True)
    ip.run_cell(f"pub_backfill_tail = {public_tail!r}", store_history=True)
    assert r_pub.result == public_expr
    pub_line = r_pub.execution_count
    assert ip.user_ns["Out"][pub_line] == public_expr

    # --- output-interleaved backfill (%logstart -o) ---
    log_path = tmp_path / "backfill_output.log"
    _start_log(ip, log_path, output=True)
    try:
        pass
    finally:
        ip.logger.logstop()

    log_text = log_path.read_text(encoding="utf-8")
    assert public_expr in log_text
    # Output is logged via repr(), so the text/plain value is quoted.
    assert f"#[Out]# {public_expr!r}" in log_text
    for marker in (
        private_input,
        private_expr,
        private_display,
        private_error,
    ):
        assert marker not in log_text, marker
    assert "priv_backfill_var" not in log_text
    assert "PRIV_BACKFILL" not in log_text

    # --- plain input backfill (%logstart without -o writes every entry) ---
    plain_path = tmp_path / "backfill_plain.log"
    _start_log(ip, plain_path, output=False)
    try:
        pass
    finally:
        ip.logger.logstop()

    plain_text = plain_path.read_text(encoding="utf-8")
    assert public_expr in plain_text
    assert public_tail in plain_text
    for marker in (
        private_input,
        private_expr,
        private_display,
        private_error,
    ):
        assert marker not in plain_text, marker
    assert "priv_backfill_var" not in plain_text
    assert "PRIV_BACKFILL" not in plain_text


# ---------------------------------------------------------------------------
# Interleaved private and public async calls on one shell
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interleaved_private_and_public_async_calls(
    ip, isolated_hm, tmp_path
):
    """One private call parked at await while a public call completes.

    Both expression values land in their own ExecutionResult; the public
    call is recorded on its own line (history + active log); the private
    call stays out of every recorder, and once it resumes In/Out already
    contain the public record added during the wait.  Recorder spies verify
    attribution at the recording boundary.
    """
    hm = isolated_hm
    priv_marker = _marker("PRIV_INTERLEAVE")
    pub_marker = _marker("PUB_INTERLEAVE")
    log_path = tmp_path / "interleaved.log"

    ready = asyncio.Event()
    release = asyncio.Event()
    ip.user_ns["_priv_interleave_ready"] = ready
    ip.user_ns["_priv_interleave_release"] = release

    ip.logger.logstop()
    _start_log(ip, log_path, output=True)

    count_before = ip.execution_count
    in_before = list(ip.user_ns["In"])
    private_task = None

    with mock.patch.object(
        hm, "store_inputs", wraps=hm.store_inputs
    ) as store_inputs_spy, mock.patch.object(
        ip.logger, "log", wraps=ip.logger.log
    ) as logger_log_spy:
        try:
            private_code = (
                "_priv_interleave_ready.set()\n"
                "await _priv_interleave_release.wait()\n"
                f"{priv_marker!r}"
            )
            private_task = asyncio.create_task(
                ip.run_cell_async(
                    private_code, store_history=True, private=True
                )
            )

            # Wait until the private cell is parked inside its await.
            await ready.wait()
            await asyncio.sleep(0.05)

            # A normal public call runs to completion while P is suspended.
            public_result = await ip.run_cell_async(
                f"{pub_marker!r}", store_history=True
            )
            assert public_result.success
            assert public_result.result == pub_marker
            pub_line = public_result.execution_count

            # The public record is already visible in In/Out during the wait,
            # attributed to its own prompt line.
            assert ip.execution_count == count_before + 1
            assert pub_marker in ip.user_ns["In"][pub_line]
            assert ip.user_ns["Out"][pub_line] == pub_marker

            # Let the private cell resume and finish.
            release.set()
            private_result = await private_task
            assert private_result.success
            assert private_result.result == priv_marker

            # The private call did not consume another line.
            assert ip.execution_count == count_before + 1

            # In/Out grew by exactly the public call; the private value never
            # overwrote the public line or appeared anywhere.
            assert len(ip.user_ns["In"]) == len(in_before) + 1
            assert ip.user_ns["In"][pub_line] == ip.user_ns["In"][-1]
            assert ip.user_ns["Out"][pub_line] == pub_marker
            assert priv_marker not in " ".join(
                str(x) for x in ip.user_ns["In"]
            )
            assert priv_marker not in " ".join(
                str(v) for v in ip.user_ns["Out"].values()
            )

            # Recorder-side attribution: store_inputs / logger.log were only
            # ever invoked for the public cell.
            stored_raw = [
                str(c.args[2]) if len(c.args) > 2 else str(c.args)
                for c in store_inputs_spy.call_args_list
            ]
            logged_raw = [str(c.args[1]) for c in logger_log_spy.call_args_list]
            assert any(pub_marker in raw for raw in stored_raw)
            assert all(priv_marker not in raw for raw in stored_raw)
            assert any(pub_marker in raw for raw in logged_raw)
            assert all(priv_marker not in raw for raw in logged_raw)
        finally:
            # Never leave the parked private task to be cancelled by the loop
            # teardown, even if an assertion above failed.
            release.set()
            if private_task is not None and not private_task.done():
                private_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await private_task
            ip.user_ns.pop("_priv_interleave_ready", None)
            ip.user_ns.pop("_priv_interleave_release", None)
            ip.logger.logstop()

    log_text = log_path.read_text(encoding="utf-8")
    assert pub_marker in log_text
    assert f"#[Out]# {pub_marker!r}" in log_text
    assert priv_marker not in log_text

    # SQLite agrees with the in-memory attribution.
    _assert_marker_absent_from_sqlite(ip, priv_marker)
    hm.writeout_cache()
    con = sqlite3.connect(str(Path(hm.hist_file))) if str(hm.hist_file) != ":memory:" else hm.db
    try:
        db_blob = " ".join(
            map(str, con.execute("SELECT source_raw FROM history").fetchall())
        )
        assert pub_marker in db_blob
        assert priv_marker not in db_blob
    finally:
        if str(hm.hist_file) != ":memory:":
            con.close()


@pytest.mark.asyncio
async def test_interleaved_public_error_recorded_on_its_own_line(ip, isolated_hm):
    """A failing public call during a private wait records its exception to
    its own line; the resumed private call still returns its value and adds
    no exception record."""
    hm = isolated_hm
    priv_marker = _marker("PRIV_ERR_INTERLEAVE")
    pub_err_marker = _marker("PUB_ERR_INTERLEAVE")

    ready = asyncio.Event()
    release = asyncio.Event()
    ip.user_ns["_priv_err_ready"] = ready
    ip.user_ns["_priv_err_release"] = release

    count_before = ip.execution_count
    private_task = asyncio.create_task(
        ip.run_cell_async(
            "_priv_err_ready.set()\n"
            "await _priv_err_release.wait()\n"
            f"{priv_marker!r}",
            store_history=True,
            private=True,
        )
    )
    try:
        await ready.wait()
        await asyncio.sleep(0.05)

        public = await ip.run_cell_async(
            f"raise RuntimeError({pub_err_marker!r})", store_history=True
        )
        assert not public.success
        assert isinstance(public.error_in_exec, RuntimeError)
        pub_line = public.execution_count

        # The public failure consumed exactly one line and its exception and
        # input are attributed to that line.
        assert ip.execution_count == count_before + 1
        assert pub_err_marker in ip.user_ns["In"][pub_line]
        assert pub_line in hm.exceptions
        assert pub_err_marker in str(hm.exceptions[pub_line])

        release.set()
        private_result = await private_task
        assert private_result.success
        assert private_result.result == priv_marker

        # The public exception record is untouched and no private exception
        # or input was archived.
        assert pub_line in hm.exceptions
        assert pub_err_marker in str(hm.exceptions[pub_line])
        assert priv_marker not in str(hm.exceptions)
        assert priv_marker not in " ".join(
            str(x) for x in ip.user_ns["In"]
        )
        assert ip.execution_count == count_before + 1
    finally:
        release.set()
        if not private_task.done():
            private_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await private_task
        ip.user_ns.pop("_priv_err_ready", None)
        ip.user_ns.pop("_priv_err_release", None)
