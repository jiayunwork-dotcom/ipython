"""Usage examples for private (ephemeral) cells.

A private cell is executed exactly like a normal cell -- it can read and
mutate the user namespace, its expression value is returned in
``ExecutionResult.result`` and its output/traceback is printed -- but it
leaves no trace in IPython's history (memory or SQLite), the ``In``/``Out``
and ``_``/``_N`` aliases, or session logs.  ``execution_count`` is not
advanced even when ``store_history=True`` is passed.

Two entry points are demonstrated:

1. ``shell.run_cell(code, private=True)`` -- synchronous, returns an
   ``ExecutionResult`` directly.
2. ``await shell.run_cell_async(code, private=True)`` -- coroutine entry
   point, useful inside an already running event loop (for example a
   pytest-asyncio test or a Jupyter-like frontend).

Run it with the repository's environment, e.g.::

    python examples/private_cell_usage.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

# Keep the example self-contained: never touch the user's real IPython profile.
_IPY_DIR = tempfile.mkdtemp(prefix="ipython-private-example-")
os.environ.setdefault("IPYTHONDIR", _IPY_DIR)

from traitlets.config import Config  # noqa: E402

from IPython.terminal.interactiveshell import TerminalInteractiveShell  # noqa: E402


def build_shell() -> TerminalInteractiveShell:
    config = Config()
    config.TerminalInteractiveShell.simple_prompt = True
    config.TerminalInteractiveShell.colors = "nocolor"
    # In-memory history database so the example leaves no SQLite file behind.
    config.HistoryManager.hist_file = ":memory:"
    return TerminalInteractiveShell.instance(config=config)


def demo_sync_entry(ip: TerminalInteractiveShell, log_path: Path) -> None:
    print("\n=== 1) shell.run_cell(code, private=True) ===")

    # Start an active log first; the ordinary public cell below is recorded
    # live (input plus its expression output when it produces one).
    ip.run_line_magic("logstart", f"-o {log_path}")

    # A normal public cell records as usual and advances the prompt counter.
    public = ip.run_cell(
        "public_setting = 'visible-in-history'\n'public-expression'",
        store_history=True,
    )
    print("public result:", public.result, "| execution_count:", ip.execution_count)

    secret = "sk-live-9f3a7c2e-sensitive-parameter"
    count_before = ip.execution_count

    # The sensitive parameter is used, the namespace is mutated, and the
    # expression value is returned and displayed -- but nothing is archived.
    result = ip.run_cell(
        "api_token = " + repr(secret) + "\n"
        "len(api_token)",
        store_history=True,  # ignored for private cells
        private=True,
    )

    print("private success:", result.success)
    print("private result (ExecutionResult.result):", result.result)
    print("namespace was updated, api_token =", ip.user_ns["api_token"])
    print(
        "execution_count unchanged:",
        ip.execution_count == count_before,
        f"({ip.execution_count})",
    )
    print("In tail:", list(ip.user_ns["In"]))
    print("Out:", dict(ip.user_ns["Out"]))

    # A trailing semicolon on *this* cell suppresses its expression echo.
    quiet = ip.run_cell("'this-secret-is-not-echoed';", private=True)
    print("semicolon-private result is None:", quiet.result is None)

    # Errors are displayed and returned too, but not stored as exceptions.
    failed = ip.run_cell("raise RuntimeError('private failure detail')", private=True)
    print(
        "private error recorded on result:",
        type(failed.error_in_exec).__name__,
        failed.error_in_exec,
    )
    print("stored exception lines:", dict(ip.history_manager.exceptions))

    ip.logger.logstop()
    log_text = log_path.read_text(encoding="utf-8")
    print("log contains the public setting:", "public_setting" in log_text)
    print("log contains the private token:", secret in log_text)
    print("log contains the private failure:", "private failure detail" in log_text)

    # A non-bool private flag is a programming error: TypeError before run.
    try:
        ip.run_cell("should_not_run = True", private=1)  # type: ignore[arg-type]
    except TypeError as exc:
        print("invalid private raised TypeError:", exc)
    print("cell after failed validation did not run:", "should_not_run" not in ip.user_ns)


async def demo_async_entry(ip: TerminalInteractiveShell) -> None:
    print("\n=== 2) await shell.run_cell_async(code, private=True) ===")

    # The async entry is the same contract; it is the right entry point when
    # the caller already lives in an event loop.
    result = await ip.run_cell_async(
        "import asyncio\n"
        "await asyncio.sleep(0)\n"
        "'async-private-result'",
        store_history=True,
        private=True,
    )
    print("async private success:", result.success)
    print("async private result:", result.result)
    print("execution_count:", ip.execution_count)
    print("private marker in In:", any("async-private-result" in str(x) for x in ip.user_ns["In"]))

    # The keyword is validated on this entry as well, before execution.
    try:
        await ip.run_cell_async("x = 1", private="yes")  # type: ignore[arg-type]
    except TypeError as exc:
        print("invalid private (async) raised TypeError:", exc)


def main() -> None:
    ip = build_shell()
    log_path = Path(_IPY_DIR) / "private_session.log"
    demo_sync_entry(ip, log_path)
    asyncio.run(demo_async_entry(ip))
    print("\nDone. Private content stayed out of history and logs.")


if __name__ == "__main__":
    main()
