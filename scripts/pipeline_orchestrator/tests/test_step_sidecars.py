"""T20260422-204006: VEGA writes a .meta.json sidecar beside each declared
step output when the step ends, through the platform sidecar generator
(vicarius/_METADATA/sidecar/generate.py).

VEGA is a launcher module (module.yaml ui.launch), so its steps never reach
the generic runner's own _finalize_job sidecar pass; vicarius_bridge.sidecars_for
is the equivalent hook for this module, called from app.py's _vic_end_step on
a successful step.

No pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_step_sidecars.py

Layers:
    bridge  - vicarius_bridge.sidecars_for against a real tmp project (the
              test_project_atomic_write.py pattern: pm.create_project gives a
              real project_dir with every step folder made)
    wiring  - app.py's _vic_end_step calls it only when status is "success"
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

import json
import os
import shutil
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
sys.path.insert(0, _ORCH)

os.environ.setdefault("VICARIUS_LOCK_BYPASS", "1")


class _FakeCompleted:
    returncode = 0
    stdout = ""
    stderr = ""


# Standing rule: no orchestrator test may reach a real subprocess. Nothing
# here launches a step, but app.py is imported for the wiring test below.
subprocess.run = lambda *a, **k: _FakeCompleted()


def _blocked_popen(*_a, **_k):
    raise RuntimeError("subprocess.Popen blocked in tests")


subprocess.Popen = _blocked_popen

import app as appmod  # noqa: E402
import project_manager as pm  # noqa: E402
import vicarius_bridge as vb  # noqa: E402

_RESULTS = []
_FIXTURES = []
_TMP_ROOT = os.environ.get("TMPDIR") or tempfile.gettempdir()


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


class _RecordingVic:
    """vicarius_bridge stand-in: records every sidecars_for call, writes nothing."""

    def __init__(self):
        self.sidecar_calls = []

    def process_start(self, *_a, **_k):
        return None

    def process_end(self, *_a, **_k):
        return None

    def note(self, *_a, **_k):
        return None

    def sidecars_for(self, step, step_folder, project_dir, project_id):
        self.sidecar_calls.append((step, step_folder, project_dir, project_id))


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _make_project(name="t_sidecars"):
    """A real project.json-backed project, every step folder made on disk."""
    base = tempfile.mkdtemp(prefix="t_sidecars_", dir=_TMP_ROOT)
    _FIXTURES.append(base)
    return pm.create_project(name, base)


def _close(state):
    shutil.rmtree(os.path.dirname(state["project_dir"]), ignore_errors=True)


def _sidecar_json(path):
    with open(path + ".meta.json", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# bridge: vicarius_bridge.sidecars_for
# ---------------------------------------------------------------------------

def test_step1_all_points_gets_a_sidecar_beside_it():
    state = _make_project()
    try:
        ap = os.path.join(state["steps"]["1"]["dir"], "all_points.csv")
        _write(ap, "image,x,y\nimg0.jpg,1,2\n")
        vb.sidecars_for("1", pm.STEP_DIRS["1"], state["project_dir"], state["id"])
        check(os.path.isfile(ap + ".meta.json"), f"sidecar written beside {ap}")
        sidecar = _sidecar_json(ap)
        check(sidecar["descriptor_name"] == "reef_point_seg_all_points",
              f"the step 1 dataset, from module.yaml: {sidecar.get('descriptor_name')}")
        check(sidecar["module"] == "reef_point_seg", f"module name: {sidecar.get('module')}")
        check(sidecar["step"] == 1, f"step number, as an int: {sidecar.get('step')!r}")
        check(sidecar["job_id"] == f"{state['id']}-step1", f"job id names the project and step: {sidecar.get('job_id')}")
        check(sidecar["file_path"] == "all_points.csv", "sidecar names the file by its basename")
        # master_codes.csv lives in the same folder per module.yaml but was never written here.
        check(not os.path.isfile(os.path.join(state["steps"]["1"]["dir"], "master_codes.csv.meta.json")),
              "an undeclared-on-disk sibling output gets no sidecar")
    finally:
        _close(state)


def test_a_folder_output_is_skipped():
    state = _make_project()
    try:
        # Step 5's only declared output (reef_point_seg_yolo_training_set) is the
        # folder itself (path_template ends in "/"): no sidecar for the folder,
        # and nothing inside it either, since no output entry names a file there.
        data_yaml = os.path.join(state["steps"]["5"]["dir"], "data.yaml")
        _write(data_yaml, "names: [PA]\n")
        vb.sidecars_for("5", pm.STEP_DIRS["5"], state["project_dir"], state["id"])
        check(not os.path.isfile(state["steps"]["5"]["dir"] + ".meta.json"), "no sidecar for the folder itself")
        check(not os.path.isfile(data_yaml + ".meta.json"), "no sidecar for a file inside an undeclared folder output")
    finally:
        _close(state)


def test_a_missing_descriptor_never_raises():
    state = _make_project()
    real = vb._module_yaml_outputs
    try:
        ghost = os.path.join(state["steps"]["1"]["dir"], "ghost.csv")
        _write(ghost, "a,b\n1,2\n")
        vb._module_yaml_outputs = lambda _repo_dir: [
            {"dataset": "no_such_descriptor_xyz",
             "path_template": "${projects_dir}/{project_id}/step1_makeAllPoints/ghost.csv"}
        ]
        threw = False
        try:
            vb.sidecars_for("1", pm.STEP_DIRS["1"], state["project_dir"], state["id"])
        except Exception:
            threw = True
        check(not threw, "an unknown dataset name never raises out of sidecars_for")
        check(not os.path.isfile(ghost + ".meta.json"), "and no sidecar is written for it")
    finally:
        vb._module_yaml_outputs = real
        _close(state)


def test_a_generator_load_failure_never_raises():
    state = _make_project()
    real = vb._load_sidecar_generator
    try:
        ap = os.path.join(state["steps"]["1"]["dir"], "all_points.csv")
        _write(ap, "image,x,y\n")

        def _broken():
            raise ImportError("simulated: the sidecar generator will not load")

        vb._load_sidecar_generator = _broken
        threw = False
        try:
            vb.sidecars_for("1", pm.STEP_DIRS["1"], state["project_dir"], state["id"])
        except Exception:
            threw = True
        check(not threw, "a generator import failure never raises out of sidecars_for")
        check(not os.path.isfile(ap + ".meta.json"), "and no sidecar is written")
    finally:
        vb._load_sidecar_generator = real
        _close(state)


def test_no_step_folder_or_project_dir_is_a_quiet_no_op():
    threw = False
    try:
        vb.sidecars_for("1", "", "/tmp/nonexistent-for-this-test", "x")
        vb.sidecars_for("1", "step1_makeAllPoints", "", "x")
    except Exception:
        threw = True
    check(not threw, "a blank step_folder or project_dir never raises")


# ---------------------------------------------------------------------------
# wiring: app.py's _vic_end_step calls sidecars_for only on success
# ---------------------------------------------------------------------------

def test_vic_end_step_calls_sidecars_for_only_on_success():
    state = _make_project()
    real_vic = appmod.vic
    recorder = _RecordingVic()
    appmod.vic = recorder
    try:
        appmod._vic_end_step("1", "success", state=state)
        check(len(recorder.sidecar_calls) == 1, f"one call on success: {recorder.sidecar_calls}")
        step, step_folder, project_dir, project_id = recorder.sidecar_calls[0]
        check(step == "1" and step_folder == pm.STEP_DIRS["1"] and project_dir == state["project_dir"]
              and project_id == state["id"], f"called with this step's own folder and project: {recorder.sidecar_calls[0]}")
        appmod._vic_end_step("1", "failed", state=state)
        check(len(recorder.sidecar_calls) == 1, "a failed step calls sidecars_for zero additional times")
        appmod._vic_end_step("1", "cancelled", state=state)
        check(len(recorder.sidecar_calls) == 1, "a cancelled step calls sidecars_for zero additional times")
    finally:
        appmod.vic = real_vic
        _close(state)


if __name__ == "__main__":
    print("T20260422-204006 -- VEGA step-output sidecars\n")
    print("bridge: vicarius_bridge.sidecars_for")
    run(test_step1_all_points_gets_a_sidecar_beside_it)
    run(test_a_folder_output_is_skipped)
    run(test_a_missing_descriptor_never_raises)
    run(test_a_generator_load_failure_never_raises)
    run(test_no_step_folder_or_project_dir_is_a_quiet_no_op)
    print("wiring: app.py's _vic_end_step")
    run(test_vic_end_step_calls_sidecars_for_only_on_success)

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
