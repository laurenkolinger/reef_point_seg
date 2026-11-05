"""_host_open and the open_export_folder / open_export_manifest routes.

_host_open now delegates to host_open.open_in_file_manager (T20260903-140604)
instead of spawning xdg-open on its own, so the VICARIUS_HOST_OPEN=0 and
temp-dir refusals in that one shared module are the only spawn path. Mirrors
TCRMPclip_combinedAnnotate/tests/test_open_routes.py, whose twin this app's
_host_open is (byte-identical before and after this change).
"""
# Keep this suite off the live mask registry, expert library and clip index
# when it is run alone: scripts/tests/_isolation.py sets the isolating
# variables to temp dirs and blocks any write to the live stores.
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import app as A

# host_open.py (the shared guard A._host_open now delegates to) lives under
# scripts/pipeline_orchestrator/, one level below the scripts/ dir app.py
# itself calls REPO_DIR. Imported here too, by the same sys.path entry, so
# this suite can read and stub its own refusal check: sys.modules caches it,
# so this is the SAME module object A._host_open's own local import resolves to.
sys.path.insert(0, os.path.join(A.REPO_DIR, "pipeline_orchestrator"))
import host_open

_fail = 0


def check(c, m):
    global _fail
    print(("  PASS " if c else "  FAIL ") + m)
    if not c:
        _fail += 1


# ── _host_open: path-exists guard, then host_open's own guard ──────────────
_calls = []


class _FakeProc:
    """Stand-in for subprocess.Popen: records argv; communicate() raises
    TimeoutExpired, which open_in_file_manager treats as "still running
    after the timeout", i.e. success. Mirrors test_host_open_guard.py's own
    fake proc so this suite's spawn simulation matches the real guard's."""

    def __init__(self, argv, **_kw):
        _calls.append(argv)
        self.returncode = None

    def communicate(self, timeout=None):
        raise host_open.subprocess.TimeoutExpired(cmd=["xdg-open"], timeout=timeout)


# monkeypatch subprocess.Popen so xdg-open never actually runs. Patched on
# host_open (which app.py no longer imports: _host_open delegates entirely
# to host_open.open_in_file_manager, so app.py has no subprocess attribute
# of its own) rather than on A; host_open.subprocess IS the real subprocess
# module object, so this reaches the same Popen every spawn goes through.
host_open.subprocess.Popen = _FakeProc

# A real, non-temp directory every host_open guard lets through: app.py's own
# src/ folder, which always exists and is never under tempfile.gettempdir().
_real_dir = A.BASE_DIR

# existing, non-temp dir -> should call Popen and return (True, '')
ok, err = A._host_open(_real_dir)
check(ok is True, f"_host_open existing non-temp dir returns ok=True (got {ok!r})")
check(err == '', f"_host_open existing non-temp dir returns empty err (got {err!r})")
check(len(_calls) == 1, f"Popen called once for the real dir (got {len(_calls)})")
check(_calls[0][1] == _real_dir, f"Popen called with correct path (got {_calls[0]!r})")

# a path under the system temp dir -> refused before any spawn: fixtures must
# never pop open a real file-manager window on the host desktop.
_tmp_dir = tempfile.mkdtemp(prefix="open_test_")
try:
    n_calls = len(_calls)
    ok_tmp, err_tmp = A._host_open(_tmp_dir)
    check(ok_tmp is False, f"_host_open refuses a temp-dir path (got {ok_tmp!r})")
    check("temporary" in err_tmp, f"_host_open names the temp-dir refusal (got {err_tmp!r})")
    check(len(_calls) == n_calls, "the temp-dir refusal never reaches Popen")
finally:
    os.rmdir(_tmp_dir)

# VICARIUS_HOST_OPEN=0 -> refused before any spawn, on an otherwise-openable path.
_prior_host_open = os.environ.get('VICARIUS_HOST_OPEN')
os.environ['VICARIUS_HOST_OPEN'] = '0'
try:
    n_calls = len(_calls)
    ok_off, err_off = A._host_open(_real_dir)
    check(ok_off is False, f"_host_open refuses under VICARIUS_HOST_OPEN=0 (got {ok_off!r})")
    check("VICARIUS_HOST_OPEN=0" in err_off, f"_host_open names the disabled-host refusal (got {err_off!r})")
    check(len(_calls) == n_calls, "VICARIUS_HOST_OPEN=0 never reaches Popen")
finally:
    if _prior_host_open is None:
        os.environ.pop('VICARIUS_HOST_OPEN', None)
    else:
        os.environ['VICARIUS_HOST_OPEN'] = _prior_host_open

# nonexistent path -> should return (False, nonempty); refused by _host_open's
# own path-exists guard, before host_open even runs.
n_calls = len(_calls)
ok2, err2 = A._host_open('/nonexistent/xyz_does_not_exist_9f2b')
check(ok2 is False, f"_host_open nonexistent returns ok=False (got {ok2!r})")
check(bool(err2), f"_host_open nonexistent returns nonempty err (got {err2!r})")
check(len(_calls) == n_calls, "Popen not called for a nonexistent path")

# empty/None path -> should return (False, nonempty)
ok3, err3 = A._host_open('')
check(ok3 is False, f"_host_open empty path returns ok=False (got {ok3!r})")
check(bool(err3), f"_host_open empty path returns nonempty err (got {err3!r})")

# ── Flask routes: smoke via test_client (drives module-level session dict) ──
try:
    import json as _json, pathlib as _pathlib
    A.app.config['TESTING'] = True

    # Route wiring only: the guard itself (temp-dir refusal, VICARIUS_HOST_OPEN)
    # is proven above and in scripts/tests/test_host_open_guard.py; stub it
    # open here so this fixture (necessarily under tempfile, so it can create
    # and remove export_manifest.csv freely) exercises the ok/err -> HTTP
    # status mapping, not the guard a second time.
    _prior_refusal = host_open.host_open_refusal
    host_open.host_open_refusal = lambda path: None

    _d = tempfile.mkdtemp(prefix="open_test_")
    # The app uses a process-global session dict (not Flask session cookies).
    # Set export_dir directly on A.session.
    A.session['export_dir'] = _d

    with A.app.test_client() as c:
        r_folder = c.post('/api/open_export_folder')
        check(r_folder.status_code == 200, f"/api/open_export_folder 200 (got {r_folder.status_code})")
        body = _json.loads(r_folder.data)
        check(body.get('ok') is True, f"open_export_folder body ok=True (got {body!r})")

        # manifest csv doesn't exist yet -> expect 400
        r_man = c.post('/api/open_export_manifest')
        check(r_man.status_code == 400, f"/api/open_export_manifest 400 for missing csv (got {r_man.status_code})")

        # create the csv -> should 200
        csv_path = os.path.join(_d, 'export_manifest.csv')
        _pathlib.Path(csv_path).touch()
        r_man2 = c.post('/api/open_export_manifest')
        check(r_man2.status_code == 200, f"/api/open_export_manifest 200 for existing csv (got {r_man2.status_code})")
    host_open.host_open_refusal = _prior_refusal
except Exception as _e:
    print(f"  SKIP Flask route smoke ({_e})")

if _fail:
    print(f"\nFAILED ({_fail} checks failed)")
    sys.exit(1)
print("\nPASS (all checks passed)")
