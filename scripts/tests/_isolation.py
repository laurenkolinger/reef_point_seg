"""Module: scripts/tests/_isolation.py

Purpose: keep every test suite that can reach the shared label stores, or the
platform event database, off the live copies when the suite is run alone
(outside scripts/run_all_tests.sh).

The three live label stores:
  * the mask registry   <module>/inprocess/_mask_registry/
  * the expert library  <module>/inprocess/_expert_id_library/
  * the clip index      <repo>/supporting_data/clip_index/

The live platform event database:
  * VICARIUS_ROOT/_logging/db/vicarius_events.db

All four sit under the real platform install, _DEFAULT_LIVE_VICARIUS_ROOT
(T20261103-224609 round 2, N10): the label stores under
<install>/modules/reef_point_seg (the module root) and
<install>/modules/reef_point_seg/github_repo (the clone), and the database
directly under <install>. Every live path is derived from that fixed install,
never from the VICARIUS_ROOT a caller set (2026-12-24: a caller that pointed
VICARIUS_ROOT at an empty scratch folder made the guard call that folder live,
so a suite creating the event database there failed with exit 97 and the
label store guard watched the scratch folder instead of the real stores), and
never from this file's own location, which is what makes
the guard correct when this file runs from a worktree that does not nest
under vicarius_drive/vicarius/modules/reef_point_seg/github_repo the way the
live clone does: before this fix, a worktree run computed a live_store_paths()
that pointed nowhere, so the guard watched paths that could never be hit and
only the (accidental) env-var redirect kept the three label stores safe. The
database had no redirect and no guard at all: a suite that imports app.py
(which imports vicarius_bridge, which reads config/pipeline.yaml's
vicarius_logging_lib, a hardcoded absolute path to the real platform's
logging library) wrote process_start / process_end / user_note rows straight
into the live database, because vicarius_log.py's own DB_PATH is
VICARIUS_ROOT / "_logging" / "db" / "vicarius_events.db" and VICARIUS_ROOT
defaults to the real install when the variable is unset.

``install()`` does three things, in this order, before the code under test is
imported:

  1. Points TCRMP_MASK_REGISTRY_DIR, TCRMP_EXPERT_LIBRARY_DIR and
     TCRMP_CLIP_INDEX_DIR at fresh temp directories (the same variables the
     board sets), removed when the process exits. A value the board already
     set is kept, unless it points inside a live store.
  2. Points VICARIUS_ROOT itself at a fresh temp directory, on the same
     terms, so every platform code path keyed off VICARIUS_ROOT (the event
     database, the module-lock registry, the sidecar generator, the model
     card writer) reads and writes there instead of the real platform tree.
     A temp root made here gets links to the live platform code folders the
     code under test imports from it (the model card writer, the sidecar
     generator, the descriptors that generator reads and the species table
     the card builder reads), and the write guard
     covers each link's live target, so those imports resolve while every
     write still goes to the temp root. A VICARIUS_ROOT the caller pointed at
     another folder is kept as given, with nothing added to it.
  3. Installs a write guard over the label stores, and a strict before/after
     fingerprint over the live event database specifically. Any attempt to
     open a file for writing, or to create, rename, replace, remove or touch
     anything, under a live label store raises ``LiveStoreWriteError`` before
     the operation happens. The database gets a fingerprint, not a function
     guard, because sqlite3 writes through its own C extension, never through
     Python's ``open``/``os.open``, so no amount of wrapping those catches a
     write there; the fingerprint compares the file's size and the table's
     row count and max rowid before and after the run and fails the process
     (EXIT_CODE_VIOLATION) the moment either changed, every time, not only
     when TCRMP_ISOLATION_STRICT_FINGERPRINT=1 (unlike the three label
     stores' own fingerprint check below, which stays a note by default: a
     live annotator or the UI may legitimately touch those while a suite
     runs, but nothing should ever touch the live event database from a test
     process).

Why a guard on the file functions and not only a before/after hash for the
label stores: the hash cannot say which line did it and cannot stop it, and a
live annotator or the UI may legitimately change the stores while a suite
runs. The guard stops the write at the call and names the path and the
caller. A before/after fingerprint of the live stores is kept as a second,
independent check for writes the patched functions cannot see (a C
extension, a child process started without the isolating variables). It only
prints a note by default, because a live annotator or another process may
change the stores at the same moment; set
TCRMP_ISOLATION_STRICT_FINGERPRINT=1 to make it fail the run too.

``LiveStoreWriteError`` derives from BaseException so a suite's broad
``except Exception`` cannot swallow it. Every violation is also recorded and
turns the process exit code into EXIT_CODE_VIOLATION.

Inputs: VICARIUS_ROOT (only to decide whether install() redirects it: the
real install or an unset variable is redirected, any other folder is kept).
The live paths come from _DEFAULT_LIVE_VICARIUS_ROOT alone.
Outputs: environment variables, a patched ``builtins.open`` / ``io.open`` /
``os`` surface, an atexit hook.
"""
import atexit
import builtins
import hashlib
import io
import os
import shutil
import sqlite3
import sys
import tempfile
import traceback

EXIT_CODE_VIOLATION = 97
ENV_REGISTRY = "TCRMP_MASK_REGISTRY_DIR"
ENV_LIBRARY = "TCRMP_EXPERT_LIBRARY_DIR"
ENV_CLIP_INDEX = "TCRMP_CLIP_INDEX_DIR"
ENV_VICARIUS_ROOT = "VICARIUS_ROOT"
ENV_VIOLATION_LOG = "TCRMP_ISOLATION_VIOLATION_LOG"
ENV_STRICT_FINGERPRINT = "TCRMP_ISOLATION_STRICT_FINGERPRINT"   # "1": a changed live file fails the run
_WRITE_MODE_CHARS = frozenset("wax+")
_WRITE_OS_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_FINGERPRINT_HASH_LIMIT = 4 * 1024 * 1024   # hash files up to this size
# Platform code folders, under VICARIUS_ROOT, that the code under test imports
# or reads (the card builder reads the species table in library/definitions):
# a temp root made by install() links each one from the live install.
_LINKED_PLATFORM_FOLDERS = (("_METADATA", "model_card"), ("_METADATA", "sidecar"),
                            ("_METADATA", "dictionary"), ("_METADATA", "library", "definitions"))
# Folders inside a linked code folder that are never linked: Python writes
# its bytecode cache, and pytest its own cache, in the temp root instead.
_UNLINKED_ENTRIES = frozenset({"__pycache__", ".pytest_cache"})

# The real platform install, used only to resolve the live paths this guard
# protects; never written to directly by this module. Every other file in
# this codebase that falls back on a hardcoded VICARIUS_ROOT (vicarius_log.py,
# lock_status.py, model_card_hook.py, vicarius_bridge.py) uses this same path.
_DEFAULT_LIVE_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"


class LiveStoreWriteError(BaseException):
    """A suite tried to write to a live label store."""


class LiveDatabaseWriteError(BaseException):
    """A suite's run changed the live platform event database."""


# The live install this guard protects: always the real one, whatever
# VICARIUS_ROOT the caller set (a caller's folder is where the code under test
# writes, never what is protected). A test of this guard alone may assign a
# scratch stand-in here before install(), so it never writes the real database.
_LIVE_VICARIUS_ROOT = _DEFAULT_LIVE_VICARIUS_ROOT


def _live_module_root():
    """The live reef_point_seg module folder under the live install."""
    return os.path.join(_LIVE_VICARIUS_ROOT, "modules", "reef_point_seg")


def live_store_paths():
    """Return the three live label store directories (real paths, as strings).

    Derived from the live install (``_LIVE_VICARIUS_ROOT``, the real one),
    never from a caller's VICARIUS_ROOT, and not from this file's own location: this file's
    location is the worktree it happens to run from, which does not nest
    under vicarius_drive/vicarius/modules/reef_point_seg/github_repo the way
    the live clone does, so a path built from ``__file__`` resolves to
    nothing from a worktree and the guard ends up watching paths that can
    never be hit."""
    return [
        os.path.realpath(os.path.join(_live_module_root(), "inprocess", "_mask_registry")),
        os.path.realpath(os.path.join(_live_module_root(), "inprocess", "_expert_id_library")),
        os.path.realpath(os.path.join(_live_module_root(), "github_repo", "supporting_data", "clip_index")),
    ]


def _inside(path, roots):
    """True when ``path`` resolves to one of ``roots`` or below it."""
    try:
        real = os.path.realpath(os.fspath(path))
    except (TypeError, ValueError):
        return False
    return any(real == r or real.startswith(r + os.sep) for r in roots)


def _fingerprint(roots):
    """Map every file under ``roots`` to (size, mtime_ns, sha256 or None)."""
    prints = {}
    for root in roots:
        for base, _dirs, names in os.walk(root):
            for name in names:
                path = os.path.join(base, name)
                try:
                    st = os.stat(path)
                    digest = None
                    if st.st_size <= _FINGERPRINT_HASH_LIMIT:
                        with _REAL_OPEN(path, "rb") as fh:
                            digest = hashlib.sha256(fh.read()).hexdigest()
                    prints[path] = (st.st_size, st.st_mtime_ns, digest)
                except OSError as exc:
                    prints[path] = ("unreadable", str(exc), None)
    return prints


def live_event_db_path():
    """Return the live platform event database's real path (a string).

    Derived from the live install (``_LIVE_VICARIUS_ROOT``, the real one),
    joined the way vicarius_log.py builds its own DB_PATH: VICARIUS_ROOT /
    "_logging" / "db" / "vicarius_events.db".
    """
    return os.path.realpath(os.path.join(_LIVE_VICARIUS_ROOT, "_logging", "db", "vicarius_events.db"))


def _db_fingerprint(path):
    """(file size, table row count, max rowid) of the live event database,
    read through a read-only sqlite URI so the check itself never creates a
    journal or WAL file beside a database that does not yet exist at the
    redirected path. None in every slot when the file is absent (the normal
    case once VICARIUS_ROOT is redirected: nothing should ever create it)."""
    if not os.path.isfile(path):
        return (None, None, None)
    size = os.path.getsize(path)
    try:
        uri = f"file:{path}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=5) as conn:
            row = conn.execute("SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM events").fetchone()
            return (size, row[0], row[1])
    except sqlite3.Error:
        # A locked or unreadable database still has a size; size alone is
        # enough to catch a write, and a read failure must never crash a
        # suite that was not touching the database at all.
        return (size, None, None)


_REAL_OPEN = builtins.open
_state = {"violations": [], "installed": False, "originals": {}, "fingerprint": None,
          "roots": [], "fingerprint_roots": [], "tmp_dirs": [], "links": [],
          "db_path": None, "db_before": None}
# Captured before the guard patches os: removing a platform code link at exit
# is not a write to its live target, so it goes past the guard.
_REAL_UNLINK = os.unlink


def _violation(action, path):
    """Record, log and raise for a blocked write."""
    caller = "".join(traceback.format_stack(limit=6)[:-2])
    msg = f"LIVE STORE WRITE BLOCKED: {action} {os.fspath(path)!r}\n{caller}"
    _state["violations"].append(msg)
    sys.stderr.write(msg + "\n")
    log = os.environ.get(ENV_VIOLATION_LOG)
    if log:
        with _REAL_OPEN(log, "a") as fh:
            fh.write(f"{os.getpid()}\t{action}\t{os.fspath(path)}\n")
    raise LiveStoreWriteError(msg)


def _is_path_arg(value):
    """True for str/bytes/PathLike (not an int file descriptor)."""
    return isinstance(value, (str, bytes, os.PathLike))


def _wrap_open(real):
    """Wrap open/io.open: a write mode on a live path raises."""
    def guarded(file, mode="r", *args, **kwargs):
        if _is_path_arg(file) and _WRITE_MODE_CHARS & set(str(mode)) \
                and _inside(file, _state["roots"]):
            _violation(f"open(mode={mode!r})", file)
        return real(file, mode, *args, **kwargs)
    return guarded


def _wrap_os_open(real):
    """Wrap os.open: write flags on a live path raise."""
    def guarded(path, flags, *args, **kwargs):
        if _is_path_arg(path) and (flags & _WRITE_OS_FLAGS) \
                and _inside(path, _state["roots"]):
            _violation(f"os.open(flags={flags})", path)
        return real(path, flags, *args, **kwargs)
    return guarded


def _resolve_against_fd(path, dir_fd):
    """Absolute form of ``path`` when it is relative to the open directory ``dir_fd``."""
    if dir_fd is None or not _is_path_arg(path) or os.path.isabs(os.fsdecode(path)):
        return path
    try:
        base = os.readlink("/proc/self/fd/%d" % dir_fd)
    except OSError:
        return path
    return os.path.join(base, os.fsdecode(path))


def _wrap_path_op(name, real, path_args=(0,)):
    """Wrap an os function whose path arguments (by index) must stay off live roots.

    Paths given relative to an open directory (``dir_fd``, ``src_dir_fd``,
    ``dst_dir_fd``) are resolved against that directory first, which is how
    ``shutil.rmtree`` deletes entries.
    """
    fd_kwargs = {0: ("dir_fd", "src_dir_fd"), 1: ("dst_dir_fd", "dir_fd")}

    def guarded(*args, **kwargs):
        for i in path_args:
            if i >= len(args) or not _is_path_arg(args[i]):
                continue
            fd = next((kwargs[k] for k in fd_kwargs.get(i, ("dir_fd",)) if kwargs.get(k) is not None), None)
            if _inside(_resolve_against_fd(args[i], fd), _state["roots"]):
                _violation(f"os.{name}", args[i])
        return real(*args, **kwargs)
    guarded.__name__ = name
    return guarded


def _wrap_rmtree(real):
    """Wrap shutil.rmtree: removing a live path (or a tree inside one) raises up front."""
    def guarded(path, *args, **kwargs):
        if _is_path_arg(path) and _inside(path, _state["roots"]):
            _violation("shutil.rmtree", path)
        return real(path, *args, **kwargs)
    return guarded


def _wrap_mkdir(real):
    """Wrap os.mkdir: creating a missing directory in a live store raises."""
    def guarded(path, *args, **kwargs):
        if _is_path_arg(path) and not os.path.exists(path) \
                and _inside(path, _state["roots"]):
            _violation("os.mkdir", path)
        return real(path, *args, **kwargs)
    return guarded


def install_guard(live_roots=None):
    """Install the write guard (idempotent). ``live_roots`` overrides the stores.

    Also takes the before-fingerprint used by the exit check.
    """
    if _state["installed"]:
        return
    roots = [os.path.realpath(r) for r in (live_roots or live_store_paths())]
    _state["roots"] = roots
    # The label stores only: platform code folders added to the roots later
    # are guarded against writes but never fingerprinted.
    _state["fingerprint_roots"] = [r for r in roots if os.path.isdir(r)]
    _state["fingerprint"] = _fingerprint(_state["fingerprint_roots"])
    orig = _state["originals"]
    orig["builtins.open"], orig["io.open"] = builtins.open, io.open
    orig["os.open"] = os.open
    guarded_open = _wrap_open(builtins.open)
    builtins.open, io.open = guarded_open, guarded_open
    os.open = _wrap_os_open(os.open)
    for name, idx in (("replace", (0, 1)), ("rename", (0, 1)), ("remove", (0,)),
                      ("unlink", (0,)), ("rmdir", (0,)), ("utime", (0,)),
                      ("chmod", (0,)), ("truncate", (0,))):
        if hasattr(os, name):
            orig["os." + name] = getattr(os, name)
            setattr(os, name, _wrap_path_op(name, getattr(os, name), idx))
    orig["os.mkdir"] = os.mkdir
    os.mkdir = _wrap_mkdir(os.mkdir)
    orig["shutil.rmtree"] = shutil.rmtree
    shutil.rmtree = _wrap_rmtree(shutil.rmtree)
    _state["installed"] = True


def uninstall_guard():
    """Remove the guard (used by the guard's own test only)."""
    for key, real in _state["originals"].items():
        mod, attr = key.split(".", 1)
        setattr({"builtins": builtins, "io": io, "os": os, "shutil": shutil}[mod], attr, real)
    _state["originals"].clear()
    _state["installed"] = False
    _state["roots"] = []


def fingerprint_changes():
    """Return one line per live-store file that differs from the install-time fingerprint."""
    if _state["fingerprint"] is None:
        return []
    now = _fingerprint(_state["fingerprint_roots"])
    before = _state["fingerprint"]
    return [f"live store file changed during the run: {path}"
            for path in sorted(set(before) | set(now))
            if before.get(path) != now.get(path)]


def db_fingerprint_changed():
    """True when the live event database's size, row count or max rowid
    differ from the value install() captured before the suite ran. The only
    legitimate reason this check runs at all is that nothing under test
    should ever reach VICARIUS_ROOT/_logging/db/vicarius_events.db once
    install() has redirected VICARIUS_ROOT; unlike fingerprint_changes()
    above, there is no "another process touched it at the same time" case to
    excuse, because a temp VICARIUS_ROOT only this process's pid knows about
    has no other legitimate writer."""
    if _state["db_path"] is None:
        return False
    return _db_fingerprint(_state["db_path"]) != _state["db_before"]


def check_unchanged():
    """Return the recorded guard violations (each one is a blocked live write)."""
    return list(_state["violations"])


def _exit_check():
    """atexit hook: fail the process when the live stores, or the live event
    database, were touched. The database check is unconditional (not gated
    behind TCRMP_ISOLATION_STRICT_FINGERPRINT): a test process has no
    legitimate reason to change it at all once VICARIUS_ROOT is redirected."""
    problems = check_unchanged()
    changed = fingerprint_changes()
    strict = os.environ.get(ENV_STRICT_FINGERPRINT) == "1"
    db_changed = db_fingerprint_changed()
    if changed and not problems:
        sys.stderr.write(
            "\nISOLATION NOTE: a live label store changed while this suite ran, but the "
            "guard saw no write from this process (a live annotator, the UI or another "
            "suite run at the same time can do this):\n")
        for line in changed:
            sys.stderr.write("  " + line + "\n")
    if db_changed:
        sys.stderr.write(
            "\nISOLATION FAILURE: the live platform event database changed while this "
            f"suite ran ({_state['db_path']}): before {_state['db_before']}, "
            f"after {_db_fingerprint(_state['db_path'])}. VICARIUS_ROOT was not kept off "
            "the live install.\n")
    if problems or db_changed or (changed and strict):
        sys.stderr.write("\nISOLATION FAILURE: this suite touched a live store:\n")
        for p in problems + (changed if strict else []):
            sys.stderr.write("  " + p.splitlines()[0] + "\n")
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(EXIT_CODE_VIOLATION)


def _remove_tmp_dirs():
    """atexit hook: delete the temp stores this module created, after removing
    the platform code links in them (the links only; their live targets stay)."""
    for link in _state["links"]:
        try:
            _REAL_UNLINK(link)
        except FileNotFoundError:
            pass
    for path in _state["tmp_dirs"]:
        shutil.rmtree(path, ignore_errors=True)


def _isolate_env(var, prefix, roots):
    """Point ``var`` at a fresh temp dir unless it already names a non-live dir."""
    current = os.environ.get(var)
    if current and not _inside(current, roots):
        return current
    path = tempfile.mkdtemp(prefix=prefix)
    _state["tmp_dirs"].append(path)
    os.environ[var] = path
    return path


def _link_platform_code(temp_root):
    """Link the live platform code folders into a temp VICARIUS_ROOT.

    Each folder of _LINKED_PLATFORM_FOLDERS becomes a real folder in
    ``temp_root`` holding one symbolic link per entry of the live folder, so
    imports resolve while Python's bytecode cache is written in the temp root,
    never beside the live code. The live folders join the write guard's roots,
    so a write through a link is a violation like a write to a label store.
    A folder the live install lacks is skipped.

    Parameters:
        temp_root: the temp VICARIUS_ROOT install() just made.
    Returns:
        The live folders linked (real paths), possibly empty.
    """
    linked = []
    for parts in _LINKED_PLATFORM_FOLDERS:
        live = os.path.realpath(os.path.join(_LIVE_VICARIUS_ROOT, *parts))
        if not os.path.isdir(live):
            continue
        dest = os.path.join(temp_root, *parts)
        os.makedirs(dest, exist_ok=True)
        for name in sorted(os.listdir(live)):
            if name not in _UNLINKED_ENTRIES:
                link = os.path.join(dest, name)
                os.symlink(os.path.join(live, name), link)
                _state["links"].append(link)
        linked.append(live)
    _state["roots"].extend(linked)
    return linked


def install():
    """Isolate the three label stores and the platform event database, and
    install the guard. Call before importing app code.

    Returns a dict of the four isolating directories/paths (the three label
    store variables, plus VICARIUS_ROOT).
    """
    roots = live_store_paths()
    # Registered first so it runs last: the cleanup below must not look like a write.
    atexit.register(_exit_check)
    atexit.register(_remove_tmp_dirs)
    dirs = {
        ENV_REGISTRY: _isolate_env(ENV_REGISTRY, "mask_registry_iso_", roots),
        ENV_LIBRARY: _isolate_env(ENV_LIBRARY, "expert_library_iso_", roots),
        ENV_CLIP_INDEX: _isolate_env(ENV_CLIP_INDEX, "clip_index_iso_", roots),
    }
    install_guard(roots)

    # The live event database (N10, round 2): fingerprint it before the
    # redirect below so a later change, from any writer, under any path this
    # process still resolves to the live file, is caught. Then redirect
    # VICARIUS_ROOT itself, the same way the three label stores are
    # redirected above, so vicarius_log.py's own DB_PATH (and the module-lock
    # registry, the sidecar generator, the model-card writer, all keyed off
    # VICARIUS_ROOT) stop resolving to the live tree for the rest of the
    # process. The fingerprint is captured against the LIVE path, which
    # _LIVE_VICARIUS_ROOT fixes whatever the caller set; db_fingerprint_changed()
    # at exit re-reads that same fixed live path, so the check holds even
    # though the running code now sees a different VICARIUS_ROOT.
    live_db = live_event_db_path()
    _state["db_path"] = live_db
    _state["db_before"] = _db_fingerprint(live_db)
    # The comparison root for THIS redirect decision is the hardcoded real
    # install (_DEFAULT_LIVE_VICARIUS_ROOT), deliberately not
    # _LIVE_VICARIUS_ROOT, which a test of this guard may have replaced with
    # a stand-in. Comparing against the hardcoded default
    # means a board that has already pointed VICARIUS_ROOT at a safe
    # scratch directory before this process started (a shared fixture
    # across many suites, say) is trusted and kept, on the same terms the
    # three label-store variables already get; only the real install
    # itself, or an unset variable defaulting to it, is redirected.
    # The platform code is linked only into a temp root THIS call made: a
    # second install() in the same process gets back the root the first call
    # made and linked, and linking it again would fail on the existing links.
    made_before = len(_state["tmp_dirs"])
    dirs[ENV_VICARIUS_ROOT] = _isolate_env(
        ENV_VICARIUS_ROOT, "vicarius_root_iso_", [os.path.realpath(_DEFAULT_LIVE_VICARIUS_ROOT)])
    if len(_state["tmp_dirs"]) > made_before:
        _link_platform_code(dirs[ENV_VICARIUS_ROOT])
    return dirs


def _install_from_sitecustomize():
    """Guard-only install for the discovery sweep (no env changes)."""
    install_guard()
    atexit.register(_exit_check)
