"""An Open whose project's label set differs from the one the running
annotator was started with never hands that annotator out (A03b).

The annotator folds its label set into every frame revision, so a window
opened on an annotator started with the old labels shows the old label bar
and has every save refused. VEGA records the label set it starts each
annotator with, and an Open that would reuse a running annotator (the reuse
of a healthy combined annotator, or a launch that finds the annotator
already running, in the combined annotator, the refine loop and Edit Masks)
answers 409 with a sentence naming both label sets and the one safe action:
press Stop Service (which saves the annotator's work, then stops it), then
Open, which starts it on the new labels.

Cases: the reuse path with the same labels reuses; with other labels, or the
same labels in another order, it refuses and launches nothing; the
already-running paths of the combined annotator and Edit Masks refuse on
other labels and still reuse on the same ones; an annotator with no recorded
label set is handed out as before; a launch records the label set it
started with.

No-pytest harness: run with github_repo/env/bin/python <this file>.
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
import socket as _socket
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import app as appmod  # noqa: E402
import project_manager as pm  # noqa: E402


# _kill_all_annotators() pkills every annotator process on the box and frees
# the annotator ports: neuter subprocess.run for the whole module so this
# suite never reaches a live annotator, and stub the flush it does first.
class _FakeCompleted:
    returncode = 0
    stdout = ""
    stderr = ""


subprocess.run = lambda *a, **k: _FakeCompleted()
appmod._flush_annotator = lambda port: (True, None)

# Any code path that still tries the orchestrator or the annotator ports
# fails the suite instead of making a live call.
_REAL_SOCKET = _socket.socket
_GUARDED_PORTS = {5050} | set(range(5080, 5090))


class _NoLivePortSocket(_REAL_SOCKET):
    def connect(self, address, *a, **k):
        if (isinstance(address, tuple) and len(address) >= 2
                and address[0] in {"127.0.0.1", "localhost", "0.0.0.0"} and address[1] in _GUARDED_PORTS):
            raise AssertionError(f"test tried a real socket to {address[0]}:{address[1]}")
        return super().connect(address, *a, **k)


_socket.socket = _NoLivePortSocket

OLD_LABELS = "PA, OA"
NEW_LABELS = "PA, OA, OFAV"
PORT = 5080

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


def make_project(tmp, labels):
    """A project whose Choose Images saved `labels`, with a selected-frames
    CSV, routed prompts and a segmentations.json on disk, so Open goes
    straight for the annotator."""
    steps = {}
    for s in pm.STEP_KEYS:
        d = os.path.join(tmp, pm.STEP_DIRS[s])
        os.makedirs(d, exist_ok=True)
        steps[s] = {"status": "pending", "name": pm.STEP_NAMES[s], "dir": d, "config": {}, "outputs": {}}
    steps["3"]["config"] = {"target_species": labels}
    sel = os.path.join(steps["3"]["dir"], "selected_frames.csv")
    with open(sel, "w") as fh:
        fh.write("basename,year\nTCRMP20180225_clip_BIX_T111,2018\n")
    steps["3"]["outputs"]["selected_frames"] = sel
    export_dir = os.path.join(tmp, pm.STEP_DIRS["step4test"])
    ids = os.path.join(export_dir, "routed_input", "ids")
    os.makedirs(ids, exist_ok=True)
    with open(os.path.join(ids, "sam_click_prompts.json"), "w") as fh:
        fh.write("{}")
    os.makedirs(os.path.join(export_dir, "segmentations"), exist_ok=True)
    with open(os.path.join(export_dir, "segmentations", "segmentations.json"), "w") as fh:
        json.dump({}, fh)
    return {"id": os.path.basename(tmp), "name": "t", "project_dir": tmp, "created_at": "x",
            "updated_at": "x", "current_step": 4, "steps": steps}


class Rig:
    """One project, one test client and the runner stubs, undone by close()."""

    def __init__(self, labels):
        self.tmp = tempfile.mkdtemp(prefix="label_set_guard_")
        appmod.current_project = make_project(self.tmp, labels)
        appmod.step4test_cfg = {}
        self.client = appmod.create_app().test_client()
        self.runner = appmod.runner
        self.saved = {"rfs": self.runner.run_flask_stage, "health": self.runner.health_check,
                      "ports": dict(self.runner.ports), "free": appmod.find_free_port,
                      "s4t": appmod.step4test_state, "em": appmod.editmasks_state}
        self.launches = []
        appmod.find_free_port = lambda preferred: PORT
        self.runner.health_check = lambda port: True
        self.runner.ports.clear()

    def routed_dir(self):
        return os.path.join(self.tmp, pm.STEP_DIRS["step4test"], "routed_input")

    def running(self, key, labels, **extra):
        """A running annotator under runner key `key`, started with `labels`
        (None: started before VEGA recorded label sets)."""
        state = {"running": True, "port": PORT, "started_at": "x", "out_dir": None,
                 "project_id": appmod.current_project["id"], "input_dir": self.routed_dir()}
        if labels is not None:
            state["label_set"] = labels
        state.update(extra)
        self.runner.ports[key] = PORT
        if key == "editmasks":
            appmod.editmasks_state = state
        else:
            appmod.step4test_state = state

    def launch_answers(self, answer):
        """Every launch the route makes is recorded and answered with `answer`."""
        def fake(step, cmd, port, cwd=None, env_extra=None):
            self.launches.append((step, dict(env_extra or {})))
            return answer
        self.runner.run_flask_stage = fake

    def close(self):
        self.runner.run_flask_stage = self.saved["rfs"]
        self.runner.health_check = self.saved["health"]
        self.runner.ports.clear()
        self.runner.ports.update(self.saved["ports"])
        appmod.find_free_port = self.saved["free"]
        appmod.step4test_state = self.saved["s4t"]
        appmod.editmasks_state = self.saved["em"]
        appmod.current_project = None
        shutil.rmtree(self.tmp, ignore_errors=True)


def says_both(data):
    """The refusal names both label sets and the safe action."""
    text = str(data.get("error") or "")
    return OLD_LABELS in text and NEW_LABELS in text and "Stop Service" in text and "Open" in text


def reuse_with_the_same_labels():
    rig = Rig(OLD_LABELS)
    try:
        rig.running("step4test", OLD_LABELS)
        rig.launch_answers({"error": "nothing may launch on a reuse"})
        r = rig.client.post("/api/step/step4test/run", json={})
        data = r.get_json() or {}
        check(r.status_code == 200 and data.get("phase") == "ui_ready" and data.get("ui_port") == PORT,
              f"same labels: the running combined annotator is reused ({r.status_code} {data})")
        check(not rig.launches, "and nothing is launched")
    finally:
        rig.close()


def reuse_with_other_labels():
    rig = Rig(NEW_LABELS)
    try:
        rig.running("step4test", OLD_LABELS)
        rig.launch_answers({"error": "nothing may launch"})
        r = rig.client.post("/api/step/step4test/run", json={})
        data = r.get_json() or {}
        check(r.status_code == 409, f"other labels: the Open is refused with 409 (got {r.status_code} {data})")
        check(not data.get("ui_port") and data.get("phase") != "ui_ready",
              "no annotator port is handed out")
        check(says_both(data), f"the sentence names both label sets and Stop Service then Open: {data.get('error')!r}")
        check(not rig.launches, "nothing is killed or launched behind it")
    finally:
        rig.close()
    rig = Rig("OA, PA")
    try:
        rig.running("step4test", OLD_LABELS)
        rig.launch_answers({"error": "nothing may launch"})
        r = rig.client.post("/api/step/step4test/run", json={})
        check(r.status_code == 409, f"the same labels in another order are another label set ({r.status_code})")
    finally:
        rig.close()


def already_running_combined():
    rig = Rig(NEW_LABELS)
    try:
        rig.running("step4test", OLD_LABELS, input_dir="elsewhere")
        rig.launch_answers({"error": "Step step4test is already running"})
        r = rig.client.post("/api/step/step4test/run", json={})
        data = r.get_json() or {}
        check(r.status_code == 409 and not data.get("ui_port") and says_both(data),
              f"combined annotator already running on other labels: refused, no port ({r.status_code} {data})")
    finally:
        rig.close()
    rig = Rig(OLD_LABELS)
    try:
        rig.running("step4test", OLD_LABELS, input_dir="elsewhere")
        rig.launch_answers({"error": "Step step4test is already running"})
        r = rig.client.post("/api/step/step4test/run", json={})
        data = r.get_json() or {}
        check(r.status_code == 200 and data.get("ui_port") == PORT,
              f"already running on the same labels: handed out as before ({r.status_code} {data})")
    finally:
        rig.close()


def already_running_edit_masks():
    rig = Rig(NEW_LABELS)
    try:
        rig.running("editmasks", OLD_LABELS)
        rig.launch_answers({"error": "already running (pid 123)"})
        r = rig.client.post("/api/step/editmasks/run", json={})
        data = r.get_json() or {}
        check(r.status_code == 409 and not data.get("ui_port") and says_both(data),
              f"Edit Masks already running on other labels: refused, no port ({r.status_code} {data})")
    finally:
        rig.close()
    rig = Rig(OLD_LABELS)
    try:
        rig.running("editmasks", None)
        rig.launch_answers({"error": "already running (pid 123)"})
        r = rig.client.post("/api/step/editmasks/run", json={})
        data = r.get_json() or {}
        check(r.status_code == 200 and data.get("ui_port") == PORT,
              f"an annotator with no recorded label set is handed out as before ({r.status_code} {data})")
    finally:
        rig.close()


def launch_records_the_labels():
    rig = Rig(NEW_LABELS)
    try:
        appmod.step4test_state = {"running": False, "port": None}
        rig.launch_answers({"success": True})
        r = rig.client.post("/api/step/step4test/run", json={})
        check(r.status_code == 200 and rig.launches, f"a fresh Open launches the annotator ({r.status_code})")
        check(appmod.step4test_state.get("label_set") == NEW_LABELS,
              f"and VEGA records the labels it started it with: {appmod.step4test_state.get('label_set')!r}")
        check(rig.launches and rig.launches[0][1].get("TCRMP_TARGET_SPECIES") == NEW_LABELS,
              "the same labels the annotator was given")
    finally:
        rig.close()


def main():
    """Run every case; exit 1 on any failure."""
    for case in (reuse_with_the_same_labels, reuse_with_other_labels, already_running_combined,
                 already_running_edit_masks, launch_records_the_labels):
        print(case.__name__)
        try:
            case()
        except Exception as exc:  # noqa: BLE001 - a raised case is one failure, the rest still run
            check(False, f"{case.__name__} raised {type(exc).__name__}: {exc}")
    print("PASS" if _fail == 0 else f"{_fail} FAILED")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
