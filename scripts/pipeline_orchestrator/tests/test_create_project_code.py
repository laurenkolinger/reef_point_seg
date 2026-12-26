"""A new VEGA project records the code that made it.

create_project writes the `code` block (repository, branch, commit, dirty,
module_version, desktop_commit) into the project.json it makes, and every
later save keeps it.

No pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_create_project_code.py
"""

# Keep this suite off the live mask registry, expert library and clip index:
# scripts/tests/_isolation.py redirects them (and VICARIUS_ROOT) to temp dirs.
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import json
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

os.environ.setdefault("VICARIUS_LOCK_BYPASS", "1")

import code_record as cr  # noqa: E402
import project_manager as pm  # noqa: E402

RULE_KEYS = ("repository", "branch", "commit", "dirty", "module_version", "desktop_commit")
FULL_COMMIT = "d" * 40
_RESULTS = []
_FIXTURES = []


def check(cond, msg):
    """Raise AssertionError with msg when cond is false."""
    if not cond:
        raise AssertionError(msg)


def run(fn):
    """Run one test function and record PASS or FAIL with its traceback."""
    import traceback
    try:
        fn()
        _RESULTS.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Exception as e:
        _RESULTS.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")


def _new_project(name):
    """Make a project under a fresh temp base folder and return (state, project_dir)."""
    base = tempfile.mkdtemp(prefix="vega_code_")
    _FIXTURES.append(base)
    state = pm.create_project(name, base)
    return state, state["project_dir"]


def _stored(project_dir):
    """The project.json of project_dir, parsed."""
    with open(os.path.join(project_dir, "project.json"), encoding="utf-8") as fh:
        return json.load(fh)


def test_create_project_stores_the_six_code_keys():
    os.environ[cr.DESKTOP_COMMIT_ENV] = FULL_COMMIT
    try:
        _, project_dir = _new_project("code_keys")
    finally:
        del os.environ[cr.DESKTOP_COMMIT_ENV]
    code = _stored(project_dir)["code"]
    check(all(key in code for key in RULE_KEYS), f"missing a rule key in {sorted(code)}")
    check(code["desktop_commit"] == FULL_COMMIT, "desktop_commit not taken from the environment")


def test_a_later_save_keeps_the_code_block():
    state, project_dir = _new_project("code_kept")
    before = _stored(project_dir)["code"]
    state["description"] = "edited"
    pm.save_project(state)
    check(_stored(project_dir)["code"] == before, "save_project dropped or changed the code block")


def test_a_hostile_desktop_commit_is_taken_as_absent():
    os.environ[cr.DESKTOP_COMMIT_ENV] = FULL_COMMIT + "\n; rm -rf /"
    try:
        _, project_dir = _new_project("code_hostile")
    finally:
        del os.environ[cr.DESKTOP_COMMIT_ENV]
    check(_stored(project_dir)["code"]["desktop_commit"] is None, "a non-hex desktop commit was stored")


def test_a_real_desktop_commit_keeps_the_error_empty():
    record = {"code": {"desktop_commit": FULL_COMMIT, "error": None}}
    cr.merge_code_block(record, cr.build_code_block(environ={}))
    check(record["code"]["error"] in (None, "") or cr.DESKTOP_UNKNOWN not in record["code"]["error"],
          "the not-started-by-the-desktop sentence was written beside a real desktop_commit")


def test_a_missing_desktop_commit_gets_the_sentence():
    record = {"code": {"desktop_commit": None, "error": None}}
    cr.merge_code_block(record, cr.build_code_block(environ={}))
    check(cr.DESKTOP_UNKNOWN in (record["code"]["error"] or ""), "the sentence is missing")


def test_other_errors_survive_the_dropped_sentence():
    record = {"code": {"desktop_commit": FULL_COMMIT}}
    cr.merge_code_block(record, {"error": "the code reader x failed; " + cr.DESKTOP_UNKNOWN})
    check(record["code"]["error"] == "the code reader x failed", f"got {record['code']['error']!r}")


if __name__ == "__main__":
    print("VEGA create_project records the code block\n")
    run(test_create_project_stores_the_six_code_keys)
    run(test_a_later_save_keeps_the_code_block)
    run(test_a_hostile_desktop_commit_is_taken_as_absent)
    run(test_a_real_desktop_commit_keeps_the_error_empty)
    run(test_a_missing_desktop_commit_gets_the_sentence)
    run(test_other_errors_survive_the_dropped_sentence)
    n_pass = sum(1 for _, ok, _ in _RESULTS if ok)
    n_fail = len(_RESULTS) - n_pass
    print(f"\n{n_pass}/{len(_RESULTS)} passed" + (f", {n_fail} FAILED:" if n_fail else ""))
    for name, ok, tb in _RESULTS:
        if not ok:
            print(f"  --- {name} ---\n{tb}")
    for f in _FIXTURES:
        shutil.rmtree(f, ignore_errors=True)
    print(f"fixtures removed: {all(not os.path.exists(f) for f in _FIXTURES)}")
    sys.exit(1 if n_fail else 0)
