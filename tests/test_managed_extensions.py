"""Tests for managed extension loading, unloading and reloading.

Loading an extension with ``ExtensionManager.load_extension(name,
managed=True)`` tracks the magics and event callbacks the extension registers
through ``shell.register_magic_function`` and ``shell.events.register`` while
its load hook runs.  The batch of registrations takes effect atomically once
the hook returns, and is revoked when the extension is unloaded or reloaded.
"""

import os
import sys
import threading
from tempfile import TemporaryDirectory

import pytest

from IPython.core.error import UsageError
from IPython.utils.syspathcontext import prepended_to_syspath


@pytest.fixture
def ip():
    return get_ipython()


@pytest.fixture
def em(ip):
    return ip.extension_manager


@pytest.fixture
def ext_dir():
    with TemporaryDirectory() as td:
        with prepended_to_syspath(td):
            yield td


@pytest.fixture(autouse=True)
def _cleanup_test_extensions():
    yield
    ip = get_ipython()
    em = ip.extension_manager
    for name in list(em.loaded):
        if name.startswith("managed_test_"):
            try:
                em.unload_extension(name)
            except RuntimeError:
                # A managed operation was somehow left in progress; don't
                # mask the actual test result.
                pass
    for name in list(sys.modules):
        if name.startswith("managed_test_"):
            del sys.modules[name]


def write_ext(td, name, content):
    with open(os.path.join(td, name + ".py"), "w", encoding="utf-8") as f:
        f.write(content)


def drop_magic(ip, magic_kind, magic_name):
    """Remove every trace of a magic registered directly by a test."""
    mm = ip.magics_manager
    mm.magics[magic_kind].pop(magic_name, None)
    mm._magic_registrations.pop((magic_kind, magic_name), None)
    if getattr(mm.user_magics, magic_name, None) is not None:
        try:
            delattr(mm.user_magics, magic_name)
        except AttributeError:
            pass


SIMPLE_EXT = """
calls = []

def simple_magic(line):
    return "simple:" + line

def simple_cell(line, cell):
    return "cell:" + line + "|" + cell

def simple_callback(*args):
    calls.append(args)

def load_ipython_extension(ip):
    ip.register_magic_function(simple_magic, "line", "simple_magic")
    ip.register_magic_function(simple_cell, "cell", "simple_cell")
    ip.events.register("pre_execute", simple_callback)

def unload_ipython_extension(ip):
    calls.append("unloaded")
"""

NO_UNLOAD_HOOK_EXT = """
def hookless_magic(line):
    return "hookless"

def load_ipython_extension(ip):
    ip.register_magic_function(hookless_magic, "line", "hookless_magic")
"""

FAILING_LOAD_EXT = """
def failing_magic(line):
    return "never"

def failing_callback(*args):
    pass

def load_ipython_extension(ip):
    ip.register_magic_function(failing_magic, "line", "failing_magic")
    ip.events.register("pre_execute", failing_callback)
    raise ValueError("load failed")
"""

FAILING_UNLOAD_EXT = """
def doomed_magic(line):
    return "doomed"

def load_ipython_extension(ip):
    ip.register_magic_function(doomed_magic, "line", "doomed_magic")

def unload_ipython_extension(ip):
    raise ValueError("unload failed")
"""

BLOCKING_LOAD_SYNC = """
import threading

hook_entered = threading.Event()
hook_release = threading.Event()
"""

BLOCKING_LOAD_EXT = """
from managed_test_load_sync import hook_entered, hook_release

calls = []

def blocked_magic(line):
    return "blocked:" + line

def blocked_callback(*args):
    calls.append(args)

def load_ipython_extension(ip):
    ip.register_magic_function(blocked_magic, "line", "blocked_magic")
    ip.events.register("pre_execute", blocked_callback)
    hook_entered.set()
    hook_release.wait(30)
"""

REENTRANT_EXT = """
outcomes = []

def reentrant_magic(line):
    return "reentrant"

def load_ipython_extension(ip):
    em = ip.extension_manager
    for op in (em.load_extension, em.unload_extension, em.reload_extension):
        try:
            op("managed_test_reentrant")
        except RuntimeError:
            outcomes.append("RuntimeError")
        else:
            outcomes.append("no error")
    ip.register_magic_function(reentrant_magic, "line", "reentrant_magic")
"""

BLOCKING_UNLOAD_SYNC = """
import threading

unload_entered = threading.Event()
unload_release = threading.Event()
"""

BLOCKING_UNLOAD_EXT = """
from managed_test_unload_sync import unload_entered, unload_release

def departing_magic(line):
    return "departing"

def load_ipython_extension(ip):
    ip.register_magic_function(departing_magic, "line", "departing_magic")

def unload_ipython_extension(ip):
    unload_entered.set()
    unload_release.wait(30)
"""

BLOCKING_RELOAD_V2 = """
from managed_test_load_sync import hook_entered, hook_release

def reload_magic(line):
    return "v2:" + line  # note: different size from v1 to bust the .pyc cache

def load_ipython_extension(ip):
    hook_entered.set()
    ip.register_magic_function(reload_magic, "line", "reload_magic")
    hook_release.wait(30)
"""

SHADOW_EXT_A = """
def shadow_magic(line):
    return "A:" + line

def load_ipython_extension(ip):
    ip.register_magic_function(shadow_magic, "line", "shadow_magic")
"""

SHADOW_EXT_B = """
def shadow_magic(line):
    return "B:" + line

def load_ipython_extension(ip):
    ip.register_magic_function(shadow_magic, "line", "shadow_magic")
"""

SHARED_CALLBACK_EXT = """
hits = []

def shared_callback(*args):
    hits.append("hit")

def load_ipython_extension(ip):
    ip.events.register("pre_execute", shared_callback)
"""

BLOCKING_CALLBACK_SYNC = """
import threading

entered = threading.Event()
release = threading.Event()
"""

BLOCKING_CALLBACK_EXT = """
from managed_test_cb_sync import entered, release

called = []

def first_callback(*args):
    called.append("first")
    entered.set()
    release.wait(30)

def second_callback(*args):
    called.append("second")

def load_ipython_extension(ip):
    ip.events.register("pre_execute", first_callback)
    ip.events.register("pre_execute", second_callback)
"""

RELOAD_EXT_V1 = """
def reload_magic(line):
    return "v1:" + line

def load_ipython_extension(ip):
    ip.register_magic_function(reload_magic, "line", "reload_magic")
"""

RELOAD_EXT_V2 = """
seen_at_load = []

def reload_magic(line):
    return "v2:" + line  # note: different size from v1 to bust the .pyc cache

def load_ipython_extension(ip):
    seen_at_load.append(ip.find_line_magic("reload_magic"))
    ip.register_magic_function(reload_magic, "line", "reload_magic")
"""

FAIL_RELOAD_V1 = """
def fail_reload_magic(line):
    return "ok:" + line

def load_ipython_extension(ip):
    ip.register_magic_function(fail_reload_magic, "line", "fail_reload_magic")
"""

FAIL_RELOAD_V2 = """
def load_ipython_extension(ip):
    raise ValueError("boom while reloading")
"""


def test_managed_must_be_bool(em):
    for bad_value in (0, 1, "yes", None, 0.0):
        with pytest.raises(TypeError):
            em.load_extension("managed_test_bool", managed=bad_value)


def test_managed_load_and_unload(ip, em, ext_dir):
    name = "managed_test_simple"
    write_ext(ext_dir, name, SIMPLE_EXT)

    assert em.load_extension(name, managed=True) is None
    assert name in em.loaded
    # Loading again is a no-op, as for unmanaged extensions.
    assert em.load_extension(name, managed=True) == "already loaded"

    # Magics are available for lookup and execution.
    assert ip.run_line_magic("simple_magic", "x") == "simple:x"
    assert ip.run_cell_magic("simple_cell", "a", "b") == "cell:a|b"
    line_magic = ip.find_line_magic("simple_magic")
    cell_magic = ip.find_cell_magic("simple_cell")
    assert line_magic is not None
    assert cell_magic is not None

    # Event callbacks fire.
    mod = sys.modules[name]
    ip.events.trigger("pre_execute")
    assert mod.calls == [()]

    assert em.unload_extension(name) is None
    assert name not in em.loaded

    # The unload hook ran, and the batch was revoked: the magics are gone
    # from lookup and execution, and the callback no longer fires.
    assert mod.calls == [(), "unloaded"]
    assert ip.find_line_magic("simple_magic") is None
    assert ip.find_cell_magic("simple_cell") is None
    with pytest.raises(UsageError):
        ip.run_line_magic("simple_magic", "x")
    ip.events.trigger("pre_execute")
    assert mod.calls == [(), "unloaded"]

    # Magics obtained before the unload now raise RuntimeError.
    with pytest.raises(RuntimeError):
        line_magic("x")
    with pytest.raises(RuntimeError):
        cell_magic("a", "b")

    # Unloading again reports "not loaded".
    assert em.unload_extension(name) == "not loaded"


def test_managed_no_load_function(ip, em, ext_dir):
    name = "managed_test_no_load_func"
    write_ext(ext_dir, name, "X = 1\n")
    assert em.load_extension(name, managed=True) == "no load function"
    assert name not in em.loaded


def test_managed_unload_without_unload_hook(ip, em, ext_dir):
    name = "managed_test_no_unload"
    write_ext(ext_dir, name, NO_UNLOAD_HOOK_EXT)
    assert em.load_extension(name, managed=True) is None
    assert ip.find_line_magic("hookless_magic") is not None

    # No unload hook: the batch is still revoked and None is returned.
    assert em.unload_extension(name) is None
    assert name not in em.loaded
    assert ip.find_line_magic("hookless_magic") is None


def test_managed_load_hook_failure(ip, em, ext_dir):
    name = "managed_test_failing_load"
    write_ext(ext_dir, name, FAILING_LOAD_EXT)

    with pytest.raises(ValueError):
        em.load_extension(name, managed=True)

    # The exception propagated, the batch never took effect and the
    # extension is not loaded.
    assert name not in em.loaded
    assert ip.find_line_magic("failing_magic") is None
    ip.events.trigger("pre_execute")  # must not call the captured callback

    # The failed load leaves no managed operation behind: a fixed version of
    # the extension loads fine (dropping the cached module object first, as
    # the failed one is still in sys.modules).
    del sys.modules[name]
    write_ext(ext_dir, name, NO_UNLOAD_HOOK_EXT.replace("hookless", "fixed"))
    assert em.load_extension(name, managed=True) is None
    assert ip.run_line_magic("fixed_magic", "") == "fixed"
    assert em.unload_extension(name) is None


def test_managed_unload_hook_failure(ip, em, ext_dir):
    name = "managed_test_failing_unload"
    write_ext(ext_dir, name, FAILING_UNLOAD_EXT)
    assert em.load_extension(name, managed=True) is None
    stale_magic = ip.find_line_magic("doomed_magic")

    with pytest.raises(ValueError):
        em.unload_extension(name)

    # The exception propagated, but the extension still counts as unloaded
    # and the batch was revoked before the hook ran.
    assert name not in em.loaded
    assert ip.find_line_magic("doomed_magic") is None
    with pytest.raises(RuntimeError):
        stale_magic("")


def test_managed_load_atomicity_and_reentrancy(ip, em, ext_dir):
    """While the load hook is blocked, the batch is not yet effective, other
    threads can still run existing magics and dispatch events, and reentrant
    load/unload/reload of the same extension raise RuntimeError."""
    name = "managed_test_blocking"
    write_ext(ext_dir, "managed_test_load_sync", BLOCKING_LOAD_SYNC)
    write_ext(ext_dir, name, BLOCKING_LOAD_EXT)
    import managed_test_load_sync as sync

    outcome = {}

    def loader():
        try:
            outcome["result"] = em.load_extension(name, managed=True)
        except Exception as e:  # pragma: no cover - should not happen
            outcome["error"] = e

    t = threading.Thread(target=loader)
    t.start()
    try:
        assert sync.hook_entered.wait(10)

        # The hook registered things, but the batch only takes effect once
        # the hook returns.
        assert ip.find_line_magic("blocked_magic") is None
        ip.events.trigger("pre_execute")
        mod = sys.modules[name]
        assert mod.calls == []

        # Other threads can still run existing magics and dispatch events.
        assert ip.run_line_magic("pwd", "") is not None

        # Reentrant load/unload/reload of the same extension all raise.
        with pytest.raises(RuntimeError):
            em.load_extension(name)
        with pytest.raises(RuntimeError):
            em.load_extension(name, managed=True)
        with pytest.raises(RuntimeError):
            em.unload_extension(name)
        with pytest.raises(RuntimeError):
            em.reload_extension(name)
    finally:
        sync.hook_release.set()
        t.join(10)

    assert not t.is_alive()
    assert outcome.get("result") is None
    # Once the hook returned, the whole batch took effect.
    assert ip.run_line_magic("blocked_magic", "x") == "blocked:x"
    ip.events.trigger("pre_execute")
    assert mod.calls == [()]
    assert em.unload_extension(name) is None
    assert ip.find_line_magic("blocked_magic") is None


def test_reentrant_operations_raise_runtime_error(ip, em, ext_dir):
    """A managed load hook calling back into the three entry points for the
    same extension gets RuntimeError."""
    name = "managed_test_reentrant"
    write_ext(ext_dir, name, REENTRANT_EXT)
    assert em.load_extension(name, managed=True) is None
    mod = sys.modules[name]
    assert mod.outcomes == ["RuntimeError"] * 3
    # The hook completed, so the batch took effect.
    assert ip.run_line_magic("reentrant_magic", "") == "reentrant"
    assert em.unload_extension(name) is None


def test_reentrancy_guard_during_managed_unload(ip, em, ext_dir):
    """The batch is revoked before the unload hook runs, and the reentrancy
    guard holds while a managed unload is in progress."""
    name = "managed_test_blocking_unload"
    write_ext(ext_dir, "managed_test_unload_sync", BLOCKING_UNLOAD_SYNC)
    write_ext(ext_dir, name, BLOCKING_UNLOAD_EXT)
    import managed_test_unload_sync as sync

    assert em.load_extension(name, managed=True) is None
    stale_magic = ip.find_line_magic("departing_magic")
    assert stale_magic is not None

    outcome = {}

    def unloader():
        try:
            outcome["result"] = em.unload_extension(name)
        except Exception as e:  # pragma: no cover - should not happen
            outcome["error"] = e

    t = threading.Thread(target=unloader)
    t.start()
    try:
        assert sync.unload_entered.wait(10)
        # The unload hook is still blocked, but the batch is already revoked.
        assert ip.find_line_magic("departing_magic") is None
        with pytest.raises(RuntimeError):
            stale_magic("")
        # Reentrant operations on the same extension raise RuntimeError.
        with pytest.raises(RuntimeError):
            em.load_extension(name, managed=True)
        with pytest.raises(RuntimeError):
            em.unload_extension(name)
        with pytest.raises(RuntimeError):
            em.reload_extension(name)
    finally:
        sync.unload_release.set()
        t.join(10)

    assert not t.is_alive()
    assert outcome.get("result") is None
    assert name not in em.loaded


def test_reentrancy_guard_during_managed_reload(ip, em, ext_dir):
    """The reentrancy guard holds while a managed reload is in progress."""
    name = "managed_test_blocking_reload"
    write_ext(ext_dir, "managed_test_load_sync", BLOCKING_LOAD_SYNC)
    write_ext(ext_dir, name, RELOAD_EXT_V1)
    import managed_test_load_sync as sync

    assert em.load_extension(name, managed=True) is None
    assert ip.run_line_magic("reload_magic", "x") == "v1:x"

    write_ext(ext_dir, name, BLOCKING_RELOAD_V2)
    outcome = {}

    def reloader():
        try:
            outcome["result"] = em.reload_extension(name)
        except Exception as e:  # pragma: no cover - should not happen
            outcome["error"] = e

    t = threading.Thread(target=reloader)
    t.start()
    try:
        assert sync.hook_entered.wait(10)
        # The old batch is already revoked, the new one not yet effective.
        assert ip.find_line_magic("reload_magic") is None
        with pytest.raises(RuntimeError):
            em.load_extension(name, managed=True)
        with pytest.raises(RuntimeError):
            em.unload_extension(name)
        with pytest.raises(RuntimeError):
            em.reload_extension(name)
    finally:
        sync.hook_release.set()
        t.join(10)

    assert not t.is_alive()
    assert outcome.get("result") is None
    assert ip.run_line_magic("reload_magic", "x") == "v2:x"
    assert em.unload_extension(name) is None
    assert ip.find_line_magic("reload_magic") is None


def test_magic_shadowing_order(ip, em, ext_dir):
    """For same-kind same-name magics, the last effective and still valid
    registration wins; unmanaged registrations take part in the order."""
    write_ext(ext_dir, "managed_test_shadow_a", SHADOW_EXT_A)
    write_ext(ext_dir, "managed_test_shadow_b", SHADOW_EXT_B)

    def unmanaged_shadow(line):
        return "unmanaged:" + line

    ip.register_magic_function(unmanaged_shadow, "line", "shadow_magic")
    try:
        assert ip.run_line_magic("shadow_magic", "x") == "unmanaged:x"
        assert em.load_extension("managed_test_shadow_a", managed=True) is None
        assert ip.run_line_magic("shadow_magic", "x") == "A:x"
        assert em.load_extension("managed_test_shadow_b", managed=True) is None
        assert ip.run_line_magic("shadow_magic", "x") == "B:x"

        # Revoking the most recent batch restores the previous registration.
        assert em.unload_extension("managed_test_shadow_b") is None
        assert ip.run_line_magic("shadow_magic", "x") == "A:x"
        assert em.unload_extension("managed_test_shadow_a") is None
        assert ip.run_line_magic("shadow_magic", "x") == "unmanaged:x"
    finally:
        em.unload_extension("managed_test_shadow_b")
        em.unload_extension("managed_test_shadow_a")
        drop_magic(ip, "line", "shadow_magic")
    assert ip.find_line_magic("shadow_magic") is None


def test_same_callback_called_once_and_other_sources_kept(ip, em, ext_dir):
    """A dispatch calls the same callback at most once, and revoking the
    managed batch keeps registrations of it from other sources."""
    name = "managed_test_shared_cb"
    write_ext(ext_dir, name, SHARED_CALLBACK_EXT)
    assert em.load_extension(name, managed=True) is None
    mod = sys.modules[name]
    callback = mod.shared_callback

    # Register the very same function again, unmanaged.
    ip.events.register("pre_execute", callback)
    try:
        assert ip.events.callbacks["pre_execute"].count(callback) == 1
        ip.events.trigger("pre_execute")
        assert mod.hits == ["hit"]  # called once, not twice

        # Revoking the managed batch keeps the unmanaged registration.
        assert em.unload_extension(name) is None
        assert callback in ip.events.callbacks["pre_execute"]
        ip.events.trigger("pre_execute")
        assert mod.hits == ["hit", "hit"]
    finally:
        ip.events.unregister("pre_execute", callback)
        em.unload_extension(name)
    assert callback not in ip.events.callbacks["pre_execute"]


def test_trigger_skips_revoked_callbacks(ip, em, ext_dir):
    """If a dispatch is blocked in an earlier callback, callbacks whose
    registration was revoked meanwhile are skipped when it resumes; unloading
    does not wait for the running callback to finish."""
    name = "managed_test_blocking_cb"
    write_ext(ext_dir, "managed_test_cb_sync", BLOCKING_CALLBACK_SYNC)
    write_ext(ext_dir, name, BLOCKING_CALLBACK_EXT)
    import managed_test_cb_sync as sync

    assert em.load_extension(name, managed=True) is None
    mod = sys.modules[name]

    t = threading.Thread(target=ip.events.trigger, args=("pre_execute",))
    t.start()
    try:
        assert sync.entered.wait(10)
        # Revoke the batch while the dispatch is blocked in the first
        # callback.  This returns without waiting for it.
        assert em.unload_extension(name) is None
        assert name not in em.loaded
    finally:
        sync.release.set()
        t.join(10)

    assert not t.is_alive()
    # The first callback ran to completion; the second was skipped because
    # its registration had been revoked by the time the dispatch resumed.
    assert mod.called == ["first"]


def test_managed_reload(ip, em, ext_dir):
    """Reloading a managed extension stays managed; the old batch is revoked
    before the new load hook runs."""
    name = "managed_test_reload"
    write_ext(ext_dir, name, RELOAD_EXT_V1)
    assert em.load_extension(name, managed=True) is None
    assert ip.run_line_magic("reload_magic", "x") == "v1:x"
    old_magic = ip.find_line_magic("reload_magic")

    write_ext(ext_dir, name, RELOAD_EXT_V2)
    em.reload_extension(name)
    assert name in em.loaded

    # The new batch took effect...
    assert ip.run_line_magic("reload_magic", "x") == "v2:x"
    # ...and the old batch was already revoked when the new hook ran.
    mod = sys.modules[name]
    assert mod.seen_at_load == [None]
    with pytest.raises(RuntimeError):
        old_magic("x")

    # The extension is still managed: unloading revokes the new batch.
    assert em.unload_extension(name) is None
    assert ip.find_line_magic("reload_magic") is None


def test_managed_reload_failure_leaves_extension_unloaded(ip, em, ext_dir):
    name = "managed_test_reload_fail"
    write_ext(ext_dir, name, FAIL_RELOAD_V1)
    assert em.load_extension(name, managed=True) is None
    assert ip.find_line_magic("fail_reload_magic") is not None

    write_ext(ext_dir, name, FAIL_RELOAD_V2)
    with pytest.raises(ValueError):
        em.reload_extension(name)

    # The reload failed after it started: the extension stays unloaded and
    # the old batch stays revoked.
    assert name not in em.loaded
    assert ip.find_line_magic("fail_reload_magic") is None
    assert em.unload_extension(name) == "not loaded"
