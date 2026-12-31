"""Step 3 reads the tested position table: the main window's side.

No-pytest harness: run with env/bin/python <this file>.

Covers:
  config key       - config/pipeline.yaml names the tested table as
                     paths.point_positions_csv, and the file is on disk.
  step 3 command   - _run_step3 passes --positions with that path and
                     --clip-dir with paths.tcrmp_clip_local_dir, and no
                     longer passes --all-points; without the key it passes
                     no --positions (select_images.py then reads the same
                     table at its own default path).
  skip warnings    - routing_skip_warnings turns Place Points' configure
                     counts (table_missing, size_mismatch, cpc_missing,
                     image_missing) into one warning naming each reason, and
                     survives missing, non-numeric and malformed fields.
  copy             - the Choose Images and Place + Segment panels and the
                     routing popup no longer say every selection reads
                     letters on the GPU or depends on CPC coordinates.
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

import os
import sys
import shutil
import tempfile
import subprocess
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
sys.path.insert(0, _ORCH)

_TMP_ROOT = tempfile.mkdtemp(prefix="step3_positions_")
os.environ["TCRMP_MASK_REGISTRY_DIR"] = os.path.join(_TMP_ROOT, "_mask_registry")
os.environ["TCRMP_CLIP_INDEX_DIR"] = os.path.join(_TMP_ROOT, "_clip_index")
os.makedirs(os.environ["TCRMP_MASK_REGISTRY_DIR"], exist_ok=True)
os.makedirs(os.environ["TCRMP_CLIP_INDEX_DIR"], exist_ok=True)
# The step 3 run route records a process start in VICARIUS's event database;
# point it at a throwaway platform tree so the live database is never written.
os.environ["VICARIUS_ROOT"] = os.path.join(_TMP_ROOT, "vicarius_root")
os.makedirs(os.environ["VICARIUS_ROOT"], exist_ok=True)


class _FakeCompleted:
    returncode = 0
    stdout = ""
    stderr = ""


# Never reach a live process from a test: stub every spawn before app.py loads.
subprocess.run = lambda *a, **k: _FakeCompleted()
subprocess.Popen = lambda *a, **k: (_ for _ in ()).throw(
    RuntimeError("test_step3_positions: no process may be spawned"))

import app as appmod  # noqa: E402
import _revision_client  # noqa: E402 - saves and Starts carry the revision, as the page's do
_revision_client.install(appmod)
import project_manager as pm  # noqa: E402

POSITIONS_SUFFIX = os.path.join("supporting_data", "point_positions_v1", "positions_v1.csv")
_RESULTS = []


def check(cond, msg):
    """Raise AssertionError with msg when cond is false."""
    if not cond:
        raise AssertionError(msg)


def run(fn):
    """Run one test function and record PASS or FAIL with its traceback."""
    try:
        fn()
        _RESULTS.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Exception as e:  # noqa: BLE001 - every failure is reported below
        _RESULTS.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")


def _client_with_project():
    """A test client with a fresh scratch project loaded as the current one."""
    project_dir = tempfile.mkdtemp(dir=_TMP_ROOT)
    steps = {}
    for s in pm.STEP_KEYS:
        d = os.path.join(project_dir, pm.STEP_DIRS[s])
        os.makedirs(d, exist_ok=True)
        steps[s] = {"status": "pending", "name": pm.STEP_NAMES[s], "dir": d,
                    "config": {}, "outputs": {}}
    appmod.current_project = {
        "id": os.path.basename(project_dir), "name": "t", "project_dir": project_dir,
        "created_at": "x", "updated_at": "x", "current_step": 3, "steps": steps,
    }
    return appmod.create_app().test_client(), project_dir


def _step3_command(paths_override=None):
    """Run Step 3 through the API with the stage runner stubbed; return its command."""
    client, project_dir = _client_with_project()
    captured = {}
    orig_runner = appmod.runner.run_cli_stage
    orig_paths = dict(appmod.PATHS)

    def _fake(step, cmd, cwd=None, env_extra=None):
        captured["cmd"] = cmd
        return {"pid": 1}

    appmod.runner.run_cli_stage = _fake
    if paths_override is not None:
        appmod.PATHS.clear()
        appmod.PATHS.update(paths_override)
    try:
        r = client.put("/api/project/config/3", json={"target_species": "PA",
                                                      "all_points": "/nowhere/all_points.csv"})
        check(r.status_code == 200, f"config PUT failed: {r.get_json()}")
        r = client.post("/api/step/3/run")
        check(r.status_code == 200, f"run failed: {r.get_json()}")
        return captured.get("cmd") or []
    finally:
        appmod.runner.run_cli_stage = orig_runner
        appmod.PATHS.clear()
        appmod.PATHS.update(orig_paths)
        appmod.current_project = None
        shutil.rmtree(project_dir, ignore_errors=True)


# ── config key ─────────────────────────────────────────────────────────────

def test_pipeline_yaml_names_the_tested_table():
    path = appmod.PATHS.get("point_positions_csv", "")
    check(path.endswith(POSITIONS_SUFFIX), f"point_positions_csv is {path!r}")
    check(os.path.isfile(path), f"the tested table is not on disk at {path}")


# ── step 3 command ─────────────────────────────────────────────────────────

def test_step3_passes_positions_and_no_all_points():
    cmd = _step3_command()
    check("--positions" in cmd, f"--positions missing: {cmd}")
    i = cmd.index("--positions")
    check(cmd[i + 1] == appmod.PATHS["point_positions_csv"],
          f"--positions value {cmd[i + 1]!r} is not the configured table")
    check("--all-points" not in cmd, f"--all-points must no longer be passed: {cmd}")
    check("/nowhere/all_points.csv" not in cmd, f"the step's all_points leaked into the command: {cmd}")


def test_step3_passes_the_configured_clip_tree():
    cmd = _step3_command()
    check("--clip-dir" in cmd, f"--clip-dir missing: {cmd}")
    i = cmd.index("--clip-dir")
    check(cmd[i + 1] == appmod.PATHS["tcrmp_clip_local_dir"],
          f"--clip-dir value {cmd[i + 1]!r} is not paths.tcrmp_clip_local_dir")


def test_step3_without_the_key_passes_no_positions():
    paths = {k: v for k, v in appmod.PATHS.items() if k != "point_positions_csv"}
    cmd = _step3_command(paths_override=paths)
    check("--positions" not in cmd, f"--positions passed without a configured table: {cmd}")
    check("--species" in cmd and "--master-codes" in cmd, f"the rest of the command changed: {cmd}")


# ── skip warnings ──────────────────────────────────────────────────────────

def test_no_drops_no_warning():
    warnings, dropped = appmod.routing_skip_warnings({"table_loaded": 12, "dropped": []})
    check(warnings == [] and dropped == [], f"expected nothing, got {warnings} {dropped}")


def test_table_reasons_are_named():
    data = {"dropped": [{"basename": "a"}, {"basename": "b"}, {"basename": "c"}],
            "table_missing": 2, "size_mismatch": 1}
    warnings, dropped = appmod.routing_skip_warnings(data)
    check(len(warnings) == 1, f"one warning expected: {warnings}")
    w = warnings[0]
    check(w.startswith("3 frame(s) skipped during routing"), w)
    check("2 without tested positions" in w, w)
    check("1 with a photo size other than the tested table's" in w, w)
    check("routing_report.json" in w, w)
    check(len(dropped) == 3, f"dropped list lost: {dropped}")


def test_old_reasons_still_named():
    warnings, _ = appmod.routing_skip_warnings({"cpc_missing": 1, "image_missing": 4})
    check(warnings and warnings[0].startswith("5 frame(s)"), warnings)
    check("1 missing CPC points" in warnings[0] and "4 missing images" in warnings[0], warnings)


def test_malformed_fields_read_as_zero():
    data = {"dropped": "not a list", "table_missing": "two", "size_mismatch": None,
            "cpc_missing": [], "image_missing": -3}
    warnings, dropped = appmod.routing_skip_warnings(data)
    check(warnings == [] and dropped == [], f"malformed counts must not warn: {warnings} {dropped}")


def test_dropped_without_counts_still_warns():
    warnings, _ = appmod.routing_skip_warnings({"dropped": [{"basename": "x"}]})
    check(warnings == ["1 frame(s) skipped during routing; see routing_report.json."], warnings)


# ── copy ───────────────────────────────────────────────────────────────────

def _read(rel):
    """Text of a file under the orchestrator folder."""
    with open(os.path.join(_ORCH, rel), encoding="utf-8") as fh:
        return fh.read()


def test_choose_images_copy():
    html = _read(os.path.join("templates", "index.html"))
    check("Pre-2020 frames without point coordinates" not in html, "old CPC reason still shown")
    check("Frames without tested positions." in html, "new reason missing")
    check("the chosen points and the diagnostic plots" in html, "Open Folder tooltip not updated")


def test_routing_copy():
    html = _read(os.path.join("templates", "index.html"))
    js = _read(os.path.join("static", "orchestrator.js"))
    check("is running in the background and is holding the GPU" not in html,
          "the route hint still says every pass holds the GPU")
    check("A selection from the tested position table takes seconds" in html, "route hint not updated")
    check("This runs about one image per second, so a large" not in js, "routing popup not updated")
    check("selected_frames.csv and the route files" not in js, "Step 3 reset text not updated")
    for text in (html, js):
        check("—" not in text and "–" not in text, "an em or en dash appeared")


if __name__ == "__main__":
    print("Step 3 reads the tested position table (main window)\n")
    try:
        run(test_pipeline_yaml_names_the_tested_table)
        run(test_step3_passes_positions_and_no_all_points)
        run(test_step3_passes_the_configured_clip_tree)
        run(test_step3_without_the_key_passes_no_positions)
        run(test_no_drops_no_warning)
        run(test_table_reasons_are_named)
        run(test_old_reasons_still_named)
        run(test_malformed_fields_read_as_zero)
        run(test_dropped_without_counts_still_warns)
        run(test_choose_images_copy)
        run(test_routing_copy)
    finally:
        shutil.rmtree(_TMP_ROOT, ignore_errors=True)
        if os.path.exists(_TMP_ROOT):
            print(f"  WARN temp root still present: {_TMP_ROOT}")

    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed.")
    if failed:
        print("\nFAILURES:")
        for name, _, detail in failed:
            print(f"--- {name} ---\n{detail}")
    sys.exit(1 if failed else 0)
