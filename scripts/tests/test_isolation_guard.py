"""Module: scripts/tests/test_isolation_guard.py

Purpose: prove the live-store write guard in scripts/tests/_isolation.py fires.

Run: env/bin/python scripts/tests/test_isolation_guard.py

Every write probe aims at the real live store paths with a file name that does
not exist, so a guard that failed to fire would create a stray file; the suite
checks none appears. Reads of live files must keep working.
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _isolation as ISO

_fail = 0


def check(cond, msg):
    """Print PASS/FAIL for one assertion and count failures."""
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


def raises_violation(fn):
    """True when ``fn`` raises LiveStoreWriteError (and nothing else)."""
    try:
        fn()
    except ISO.LiveStoreWriteError:
        return True
    except BaseException:
        return False
    return False


def test_guard_on_the_real_live_paths():
    """Every kind of write to a real live path raises before touching disk."""
    registry, library, clip_index = ISO.live_store_paths()
    probe = "zz_isolation_probe_never_created"
    paths = {"registry": os.path.join(registry, probe),
             "library": os.path.join(library, probe),
             "clip index": os.path.join(clip_index, probe)}
    ISO.install_guard()
    try:
        for label, path in paths.items():
            check(raises_violation(lambda p=path: open(p, "w")), f"open(w) on the {label} is blocked")
            check(raises_violation(lambda p=path: open(p, "a")), f"open(a) on the {label} is blocked")
            check(raises_violation(lambda p=path: open(p, "r+")), f"open(r+) on the {label} is blocked")
            check(raises_violation(lambda p=path: os.open(p, os.O_WRONLY | os.O_CREAT)),
                  f"os.open(write) on the {label} is blocked")
            check(raises_violation(lambda p=path: os.replace(p + ".tmp", p)),
                  f"os.replace into the {label} is blocked")
            check(raises_violation(lambda p=path: os.remove(p)), f"os.remove in the {label} is blocked")
            check(raises_violation(lambda p=path: os.mkdir(p)), f"os.mkdir in the {label} is blocked")
        check(raises_violation(lambda: open(os.path.join(registry, "..", "_mask_registry", probe), "w")),
              "a '..' detour into the registry is blocked")
        manifest = os.path.join(registry, "manifest.csv")
        with open(manifest, "rb") as fh:
            check(len(fh.read(16)) > 0, "reading the live manifest still works")
        check(len(ISO.check_unchanged()) >= 22, "every blocked write is recorded as a violation")
    finally:
        ISO.uninstall_guard()
        ISO._state["violations"].clear()
    for label, path in paths.items():
        check(not os.path.exists(path), f"no stray probe file appeared in the {label}")


def test_rmtree_and_dir_fd_deletes_are_blocked():
    """shutil.rmtree on a live path, and deletes relative to an open live folder, raise."""
    import shutil
    registry = ISO.live_store_paths()[0]
    probe = "zz_isolation_probe_never_created"
    ISO.install_guard()
    try:
        check(raises_violation(lambda: shutil.rmtree(registry)), "shutil.rmtree of the live registry is blocked")
        check(raises_violation(lambda: shutil.rmtree(os.path.join(registry, probe))),
              "shutil.rmtree inside the live registry is blocked")
        fd = os.open(registry, os.O_RDONLY)
        try:
            check(raises_violation(lambda: os.unlink(probe, dir_fd=fd)), "os.unlink relative to an open live folder is blocked")
            check(raises_violation(lambda: os.rmdir(probe, dir_fd=fd)), "os.rmdir relative to an open live folder is blocked")
        finally:
            os.close(fd)
        check(os.path.isdir(registry) and os.path.isfile(os.path.join(registry, "manifest.csv")),
              "the live registry is intact")
        tmp = tempfile.mkdtemp(prefix="isolation_rm_")
        os.makedirs(os.path.join(tmp, "a", "b"))
        shutil.rmtree(tmp)
        check(not os.path.exists(tmp), "shutil.rmtree of a temp tree still works")
    finally:
        ISO.uninstall_guard()
        ISO._state["violations"].clear()


def test_guard_ignores_other_paths_and_is_not_an_exception():
    """Temp-dir writes pass, and the error cannot be swallowed by 'except Exception'."""
    tmp = tempfile.mkdtemp(prefix="isolation_guard_")
    live = os.path.join(tmp, "live")
    os.makedirs(live)
    ISO.install_guard([live])
    try:
        other = os.path.join(tmp, "other.txt")
        with open(other, "w") as fh:
            fh.write("ok")
        check(os.path.exists(other), "a write outside the live store succeeds")
        swallowed = False
        try:
            try:
                open(os.path.join(live, "x"), "w")
            except Exception:
                swallowed = True
        except ISO.LiveStoreWriteError:
            pass
        check(not swallowed, "a broad 'except Exception' does not swallow the guard error")
        check(isinstance(ISO.LiveStoreWriteError("x"), BaseException)
              and not isinstance(ISO.LiveStoreWriteError("x"), Exception),
              "LiveStoreWriteError is a BaseException, not an Exception")
    finally:
        ISO.uninstall_guard()
        ISO._state["violations"].clear()
        shutil.rmtree(tmp, ignore_errors=True)


def test_install_isolates_env_and_exits_nonzero_on_violation():
    """A child that installs, then writes to the live store, exits 97; a clean child exits 0."""
    registry = ISO.live_store_paths()[0]
    body = ("import sys; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
            "import os; assert all(os.path.isdir(v) for v in d.values()), d;"
            "assert not any(v.startswith(%r) for v in d.values());" % (HERE, os.path.dirname(registry)))
    clean = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True)
    check(clean.returncode == 0, f"a clean child exits 0 (got {clean.returncode}: {clean.stderr[-200:]})")
    swallow = body + ("\ntry:\n open(%r, 'w')\nexcept BaseException:\n pass\n"
                      % os.path.join(registry, "zz_isolation_probe_never_created"))
    bad = subprocess.run([sys.executable, "-c", swallow], capture_output=True, text=True)
    check(bad.returncode == ISO.EXIT_CODE_VIOLATION,
          f"a child that wrote and swallowed the error still exits {ISO.EXIT_CODE_VIOLATION} (got {bad.returncode})")
    check("ISOLATION FAILURE" in bad.stderr, "the failure is announced on stderr")
    check(not os.path.exists(os.path.join(registry, "zz_isolation_probe_never_created")),
          "the child created no file in the live registry")


def test_install_keeps_a_board_provided_dir_and_replaces_a_live_one():
    """A non-live value set by the board is kept; a value pointing into a live store is replaced."""
    registry = ISO.live_store_paths()[0]
    tmp = tempfile.mkdtemp(prefix="isolation_keep_")
    body = ("import sys, os; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
            "print(d['TCRMP_MASK_REGISTRY_DIR']); print(d['TCRMP_CLIP_INDEX_DIR'])" % HERE)
    env = dict(os.environ, TCRMP_MASK_REGISTRY_DIR=tmp, TCRMP_CLIP_INDEX_DIR=registry)
    out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, env=env)
    lines = out.stdout.split()
    check(lines[:1] == [tmp], "a board-provided temp dir is kept")
    check(len(lines) == 2 and lines[1] != registry and not os.path.exists(lines[1]),
          "a value pointing at a live store is replaced, and the temp dir is removed at exit")
    shutil.rmtree(tmp, ignore_errors=True)


# ── round 2 (2026-11-05 review, N10): the live event database ──────────────
# The live install is always the real one (_DEFAULT_LIVE_VICARIUS_ROOT),
# whatever VICARIUS_ROOT a caller set. A probe that must see a change to "the
# live database" builds its OWN scratch install with a minimal events table
# and, inside a child process, assigns it to _isolation._LIVE_VICARIUS_ROOT
# before install(): that child treats the scratch copy as the live install to
# protect. Nothing in this file ever opens the real live database for writing.

# Child prologue: import the helper and make ``fake`` the stand-in live install.
_STAND_IN_PROLOGUE = ("import sys; sys.path.insert(0, %r); import _isolation as I;"
                      "I._LIVE_VICARIUS_ROOT = %r;")


def _env_without_root(**extra):
    """The test environment with VICARIUS_ROOT removed, plus ``extra``."""
    env = {k: v for k, v in os.environ.items() if k != "VICARIUS_ROOT"}
    env.update(extra)
    return env

def _make_fake_vicarius_root_with_db(n_events=3):
    """A scratch VICARIUS_ROOT with a minimal _logging/db/vicarius_events.db
    (event_id, timestamp columns only), for a child process to treat as the
    live install via its own VICARIUS_ROOT. Returns (root, db_path)."""
    import sqlite3
    root = tempfile.mkdtemp(prefix="isolation_fake_vicarius_root_")
    db_dir = os.path.join(root, "_logging", "db")
    os.makedirs(db_dir)
    db_path = os.path.join(db_dir, "vicarius_events.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE events (event_id TEXT PRIMARY KEY, timestamp TEXT)")
        for i in range(n_events):
            conn.execute("INSERT INTO events (event_id, timestamp) VALUES (?, ?)", (f"e{i}", "2026-01-01"))
        conn.commit()
    return root, db_path


def test_live_event_db_path_joins_the_captured_live_root():
    """live_event_db_path() builds its path from _LIVE_VICARIUS_ROOT, the
    value this process's VICARIUS_ROOT held at import time (captured once,
    a module-level constant: later changes to os.environ cannot move what
    this guard considers live mid-process, which is the point). The
    env-var-sensitivity of that capture itself is proved by the subprocess
    tests below, each of which starts a fresh process with its own
    VICARIUS_ROOT already set before _isolation is ever imported there."""
    expected = os.path.realpath(os.path.join(ISO._LIVE_VICARIUS_ROOT, "_logging", "db", "vicarius_events.db"))
    check(ISO.live_event_db_path() == expected, f"joins _LIVE_VICARIUS_ROOT correctly: {ISO.live_event_db_path()}")


def test_db_fingerprint_reads_size_count_and_max_rowid_and_detects_a_change():
    root, db_path = _make_fake_vicarius_root_with_db(3)
    try:
        before = ISO._db_fingerprint(db_path)
        check(before[1] == 3, f"row count read correctly: {before}")
        import sqlite3
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT INTO events (event_id, timestamp) VALUES ('e99', 'x')")
            conn.commit()
        after = ISO._db_fingerprint(db_path)
        check(after != before, f"a real change is detected: before={before} after={after}")
        check(after[1] == 4, f"the new row count is read: {after}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_db_fingerprint_missing_file_is_stable_all_none():
    missing = os.path.join(tempfile.mkdtemp(prefix="isolation_missing_db_"), "nope.db")
    try:
        first = ISO._db_fingerprint(missing)
        second = ISO._db_fingerprint(missing)
        check(first == (None, None, None), f"a missing database fingerprints as all-None: {first}")
        check(first == second, "stable across repeated calls, never flagged as a change by itself")
    finally:
        shutil.rmtree(os.path.dirname(missing), ignore_errors=True)


def test_a_child_that_changes_its_own_fake_live_database_exits_nonzero():
    """The detection fires end to end: a child process makes a scratch
    install its stand-in live install, installs isolation with VICARIUS_ROOT
    unset, then writes to the stand-in's database, and must exit with
    EXIT_CODE_VIOLATION."""
    root, db_path = _make_fake_vicarius_root_with_db(2)
    try:
        body = (
            _STAND_IN_PROLOGUE % (HERE, root) + "d = I.install();"
            "import sqlite3; conn = sqlite3.connect(%r);"
            "conn.execute(\"INSERT INTO events (event_id, timestamp) VALUES ('e-child', 'x')\");"
            "conn.commit(); conn.close()" % db_path
        )
        bad = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root())
        check(bad.returncode == ISO.EXIT_CODE_VIOLATION,
              f"a child that changed its own (fake) live database exits {ISO.EXIT_CODE_VIOLATION} "
              f"(got {bad.returncode}): {bad.stderr[-400:]}")
        check("live platform event database changed" in bad.stderr,
              f"the failure names the database: {bad.stderr[-400:]}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_child_that_never_touches_its_fake_live_database_exits_clean():
    """A fake VICARIUS_ROOT that is not the real install is kept, not
    redirected again (test_install_keeps_a_board_provided_vicarius_root
    covers that contract); what this proves is the other half: when
    nothing writes to the database the fingerprint is watching, the
    process exits 0, no false positive from the mere act of fingerprinting."""
    root, db_path = _make_fake_vicarius_root_with_db(2)
    try:
        body = ("import sys; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
                "print(d['VICARIUS_ROOT'])" % HERE)
        env = dict(os.environ, VICARIUS_ROOT=root)
        clean = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, env=env)
        check(clean.returncode == 0, f"a clean child exits 0 (got {clean.returncode}: {clean.stderr[-300:]})")
        new_root = clean.stdout.strip()
        check(new_root == root, f"a non-default VICARIUS_ROOT is kept as-is, exactly like the label stores: {new_root!r}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_install_keeps_a_board_provided_vicarius_root():
    """A VICARIUS_ROOT the board already pointed at a safe scratch
    directory (not the real install) before this process started is kept,
    the same contract the three label-store variables already have."""
    safe = tempfile.mkdtemp(prefix="isolation_board_vicarius_root_")
    body = ("import sys; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
            "print(d['VICARIUS_ROOT'])" % HERE)
    env = dict(os.environ, VICARIUS_ROOT=safe)
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, env=env)
        check(out.stdout.strip() == safe, f"a board-provided safe VICARIUS_ROOT is kept: {out.stdout!r}")
    finally:
        shutil.rmtree(safe, ignore_errors=True)


def test_install_redirects_an_explicit_real_vicarius_root():
    """VICARIUS_ROOT explicitly set to the real install, not merely left
    unset, must still be redirected: the danger is the value, not whether
    it was typed out."""
    body = ("import sys; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
            "print(d['VICARIUS_ROOT'])" % HERE)
    env = dict(os.environ, VICARIUS_ROOT="/mnt/rip/vicarius_drive/vicarius")
    out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, env=env)
    check(out.returncode == 0, f"exits clean: {out.returncode}: {out.stderr[-300:]}")
    result = out.stdout.strip()
    check(result != "/mnt/rip/vicarius_drive/vicarius", f"an explicit real VICARIUS_ROOT is redirected too: {result!r}")
    check(result.startswith(tempfile.gettempdir()), f"redirected to a fresh temp dir, not kept: {result!r}")


# ── 2026-12-24: the root already on a scratch folder ───────────────────────
# A board, or a person, may point VICARIUS_ROOT at an empty scratch folder
# before any suite starts. That folder is where the code under test writes,
# never "the live install": the live paths stay the real ones.

def test_with_the_root_on_scratch_a_write_there_exits_clean():
    """VICARIUS_ROOT on an empty scratch folder: the code under test creating
    the event database there (as VEGA's app does through the platform logging
    library) is the redirect working, so the child exits 0 and keeps the root."""
    scratch = tempfile.mkdtemp(prefix="isolation_scratch_root_")
    body = ("import sys, os, sqlite3; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
            "db = os.path.join(os.environ['VICARIUS_ROOT'], '_logging', 'db');"
            "os.makedirs(db, exist_ok=True);"
            "conn = sqlite3.connect(os.path.join(db, 'vicarius_events.db'));"
            "conn.execute('CREATE TABLE events (event_id TEXT PRIMARY KEY, timestamp TEXT)');"
            "conn.execute(\"INSERT INTO events VALUES ('e-scratch', 'x')\"); conn.commit(); conn.close();"
            "print(d['VICARIUS_ROOT'])" % HERE)
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root(VICARIUS_ROOT=scratch))
        check(out.returncode == 0, f"a write under the scratch root exits 0 (got {out.returncode}): {out.stderr[-300:]}")
        check(out.stdout.strip() == scratch, f"the scratch root is kept: {out.stdout.strip()!r}")
        check(os.path.isfile(os.path.join(scratch, "_logging", "db", "vicarius_events.db")),
              "the child's database went to the scratch root")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_with_the_root_on_scratch_the_live_paths_stay_the_real_install():
    """VICARIUS_ROOT on a scratch folder moves nothing the guard watches: the
    live database and the three live label stores are still the real ones."""
    scratch = tempfile.mkdtemp(prefix="isolation_scratch_root_")
    body = ("import sys, json; sys.path.insert(0, %r); import _isolation as I;"
            "print(json.dumps([I.live_event_db_path()] + I.live_store_paths()))" % HERE)
    real = os.path.realpath(ISO._DEFAULT_LIVE_VICARIUS_ROOT)
    module = os.path.join(real, "modules", "reef_point_seg")
    expected = [os.path.join(real, "_logging", "db", "vicarius_events.db"),
                os.path.join(module, "inprocess", "_mask_registry"),
                os.path.join(module, "inprocess", "_expert_id_library"),
                os.path.join(module, "github_repo", "supporting_data", "clip_index")]
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root(VICARIUS_ROOT=scratch))
        import json
        got = json.loads(out.stdout or "[]")
        check(got == [os.path.realpath(p) for p in expected],
              f"the live database and stores are the real install's: {got}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_with_the_root_on_scratch_a_write_to_the_real_label_store_is_caught():
    """VICARIUS_ROOT on a scratch folder: a write aimed at the REAL mask
    registry is still blocked before it happens, and the child exits 97."""
    scratch = tempfile.mkdtemp(prefix="isolation_scratch_root_")
    real_registry = os.path.realpath(os.path.join(
        ISO._DEFAULT_LIVE_VICARIUS_ROOT, "modules", "reef_point_seg", "inprocess", "_mask_registry"))
    probe = os.path.join(real_registry, "zz_isolation_probe_never_created")
    body = ("import sys; sys.path.insert(0, %r); import _isolation as I; d = I.install();"
            "\ntry:\n open(%r, 'w')\nexcept BaseException:\n pass\n" % (HERE, probe))
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root(VICARIUS_ROOT=scratch))
        check(out.returncode == ISO.EXIT_CODE_VIOLATION,
              f"the child exits {ISO.EXIT_CODE_VIOLATION} (got {out.returncode}): {out.stderr[-300:]}")
        check("ISOLATION FAILURE" in out.stderr and real_registry in out.stderr,
              "the failure names the real registry")
        check(not os.path.exists(probe), "no probe file appeared in the real registry")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_with_the_root_on_scratch_a_change_to_the_live_database_is_caught():
    """VICARIUS_ROOT on a scratch folder: a change to the live install's
    database (a scratch stand-in, never the real one) still exits 97."""
    scratch = tempfile.mkdtemp(prefix="isolation_scratch_root_")
    live, db_path = _make_fake_vicarius_root_with_db(2)
    body = (_STAND_IN_PROLOGUE % (HERE, live) + "d = I.install();"
            "import sqlite3; conn = sqlite3.connect(%r);"
            "conn.execute(\"INSERT INTO events VALUES ('e-child', 'x')\"); conn.commit(); conn.close()"
            % db_path)
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root(VICARIUS_ROOT=scratch))
        check(out.returncode == ISO.EXIT_CODE_VIOLATION,
              f"the child exits {ISO.EXIT_CODE_VIOLATION} (got {out.returncode}): {out.stderr[-300:]}")
        check("live platform event database changed" in out.stderr, "the failure names the database")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(live, ignore_errors=True)


# ── 2026-12-25: the temp root still reaches the platform code ──────────────
# The model card writer, the sidecar generator and the descriptors it reads
# are code the suites import from VICARIUS_ROOT/_METADATA. A temp root made
# by install() links them from the live install, and the write guard covers
# every link's live target, so the imports resolve and no write gets through.

def _make_stand_in_with_platform_code():
    """A scratch stand-in live install holding small fake platform code folders.
    Returns the root."""
    live = tempfile.mkdtemp(prefix="isolation_stand_in_code_")
    for folder, name in (("model_card", "build.py"), ("sidecar", "generate.py")):
        os.makedirs(os.path.join(live, "_METADATA", folder))
        with open(os.path.join(live, "_METADATA", folder, name), "w") as fh:
            fh.write("VALUE = %r\n" % folder)
    os.makedirs(os.path.join(live, "_METADATA", "dictionary", "datasets"))
    with open(os.path.join(live, "_METADATA", "dictionary", "datasets", "d.yaml"), "w") as fh:
        fh.write("name: d\n")
    return live


def test_a_made_temp_root_reaches_the_platform_code_folders():
    """VICARIUS_ROOT unset: the temp root install() makes resolves the model
    card, sidecar and dictionary folders of the live install, and Python's
    bytecode cache for them is written in the temp root."""
    live = _make_stand_in_with_platform_code()
    body = (_STAND_IN_PROLOGUE % (HERE, live)) + (
        "import os; d = I.install(); r = d['VICARIUS_ROOT'];"
        "sys.path.insert(0, os.path.join(r, '_METADATA', 'model_card')); import build;"
        "print(r); print(build.VALUE);"
        "print(os.path.isfile(os.path.join(r, '_METADATA', 'sidecar', 'generate.py')));"
        "print(os.path.isfile(os.path.join(r, '_METADATA', 'dictionary', 'datasets', 'd.yaml')))")
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root())
        lines = out.stdout.split()
        check(out.returncode == 0, f"exits clean: {out.returncode}: {out.stderr[-300:]}")
        check(len(lines) == 4 and lines[0].startswith(tempfile.gettempdir()),
              f"VICARIUS_ROOT moves to a fresh temp dir: {lines[:1]!r}")
        check(lines[1:] == ["model_card", "True", "True"],
              f"the model card writer imports, the sidecar generator and descriptors resolve: {lines[1:]!r}")
        check(not os.path.exists(os.path.join(live, "_METADATA", "model_card", "__pycache__")),
              "no bytecode cache is written beside the live code")
        check("live store file changed" not in out.stderr,
              f"the linked code folders are not reported as changed stores: {out.stderr[-300:]}")
    finally:
        shutil.rmtree(live, ignore_errors=True)


def test_a_write_through_a_platform_code_link_is_caught():
    """A write that resolves into a linked live code folder is a violation:
    the child exits nonzero and the live file is unchanged."""
    live = _make_stand_in_with_platform_code()
    target = os.path.join(live, "_METADATA", "dictionary", "datasets", "d.yaml")
    body = (_STAND_IN_PROLOGUE % (HERE, live)) + (
        "import os; d = I.install(); r = d['VICARIUS_ROOT'];"
        "p = os.path.join(r, '_METADATA', 'dictionary', 'datasets', 'd.yaml');\n"
        "try:\n    open(p, 'w').write('changed')\nexcept I.LiveStoreWriteError:\n    pass\n")
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root())
        check(out.returncode == ISO.EXIT_CODE_VIOLATION,
              f"the child exits {ISO.EXIT_CODE_VIOLATION} (got {out.returncode}): {out.stderr[-300:]}")
        with open(target) as fh:
            check(fh.read() == "name: d\n", "the live descriptor is unchanged")
    finally:
        shutil.rmtree(live, ignore_errors=True)


def test_a_caller_set_root_gets_no_links():
    """A VICARIUS_ROOT the caller pointed at a scratch folder is kept exactly
    as given: install() adds nothing to it."""
    live = _make_stand_in_with_platform_code()
    scratch = tempfile.mkdtemp(prefix="isolation_caller_root_")
    body = (_STAND_IN_PROLOGUE % (HERE, live)) + "import os; I.install(); print(sorted(os.listdir(%r)))" % scratch
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root(VICARIUS_ROOT=scratch))
        check(out.returncode == 0 and out.stdout.strip() == "[]",
              f"the caller's folder stays empty: {out.stdout.strip()!r} {out.stderr[-200:]}")
    finally:
        shutil.rmtree(live, ignore_errors=True)
        shutil.rmtree(scratch, ignore_errors=True)


def test_a_second_install_in_one_process_adds_no_links_or_roots():
    """VICARIUS_ROOT unset, install() called twice in one process (a suite
    that installs, then imports a suite that installs again at import): the
    child exits 0, both calls return the one temp root, and the second call
    adds no link, no temp root and no guard root."""
    live = _make_stand_in_with_platform_code()
    body = (_STAND_IN_PROLOGUE % (HERE, live)) + (
        "import json; a = I.install(); n = (len(I._state['links']), len(I._state['tmp_dirs']),"
        " len(I._state['roots'])); b = I.install();"
        "m = (len(I._state['links']), len(I._state['tmp_dirs']), len(I._state['roots']));"
        "print(json.dumps([a['VICARIUS_ROOT'], b['VICARIUS_ROOT'], n, m,"
        " len(set(I._state['links'])) == len(I._state['links'])]))")
    try:
        out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True,
                             env=_env_without_root())
        check(out.returncode == 0, f"two installs exit 0 (got {out.returncode}): {out.stderr[-300:]}")
        import json
        got = json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else None
        check(got is not None and got[0] == got[1] and got[0].startswith(tempfile.gettempdir()),
              f"both calls return the one temp root: {got!r}")
        check(got is not None and got[2] == got[3],
              f"the second call adds no link, temp root or guard root: {got!r}")
        check(got is not None and got[4] is True, f"no link is listed twice: {got!r}")
        check(got is not None and not os.path.exists(got[0]), "the temp root is gone after exit")
    finally:
        shutil.rmtree(live, ignore_errors=True)


if __name__ == "__main__":
    test_guard_on_the_real_live_paths()
    test_rmtree_and_dir_fd_deletes_are_blocked()
    test_guard_ignores_other_paths_and_is_not_an_exception()
    test_install_isolates_env_and_exits_nonzero_on_violation()
    test_install_keeps_a_board_provided_dir_and_replaces_a_live_one()
    test_live_event_db_path_joins_the_captured_live_root()
    test_db_fingerprint_reads_size_count_and_max_rowid_and_detects_a_change()
    test_db_fingerprint_missing_file_is_stable_all_none()
    test_a_child_that_changes_its_own_fake_live_database_exits_nonzero()
    test_a_child_that_never_touches_its_fake_live_database_exits_clean()
    test_install_keeps_a_board_provided_vicarius_root()
    test_install_redirects_an_explicit_real_vicarius_root()
    test_with_the_root_on_scratch_a_write_there_exits_clean()
    test_with_the_root_on_scratch_the_live_paths_stay_the_real_install()
    test_with_the_root_on_scratch_a_write_to_the_real_label_store_is_caught()
    test_with_the_root_on_scratch_a_change_to_the_live_database_is_caught()
    test_a_made_temp_root_reaches_the_platform_code_folders()
    test_a_write_through_a_platform_code_link_is_caught()
    test_a_caller_set_root_gets_no_links()
    test_a_second_install_in_one_process_adds_no_links_or_roots()
    print("FAILED: %d" % _fail if _fail else "ALL PASS")
    sys.exit(1 if _fail else 0)
