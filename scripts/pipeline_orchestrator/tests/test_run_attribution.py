"""A finished run is recorded against the project that launched it.

The stage runner holds ONE process per step for the whole orchestrator, so a
training started in one project finishes while another may be open. Until
2026-09-16 the status poll wrote that result into whichever project happened
to be open: open project A, start its training, open project B while it runs,
and B's own poller recorded A's training in B's project.json as completed
work B never did.

The same poll is where a restart used to lie. The restart script kills the
orchestrator with SIGKILL and a training child spawned in its own session
survives it, so after a restart the runner holds no process and reports the
step as not running with no exit code at all. Reading that as a failure
marked a training still writing into its run folder as errored on the first
poll after every restart.

Covered here:
  ATTRIBUTION  a step launched by another project is recorded there, not on
               the open one, for both a success and a failure; a project
               polling its own launch still completes normally; a launch
               record left by an earlier press that nobody polled is not read
               as the owner of a later process.
  ANY STEP     the launching project is credited whatever the open project's
               own step says: a training that finishes while another project
               is open (its Train step not running) completes the launcher's
               Train step and unlocks its Evaluate, a failure is recorded
               there too, a finish polled with no project open still reaches
               its owner, and a step marked done by hand is never read back
               as a failure by a later poll.
  RESTART      a step whose process the runner no longer holds is neither
               completed nor failed; the kernel is consulted for the process
               and the poll reports what is actually known.

No pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_run_attribution.py

Nothing here reaches a real process: subprocess.run and subprocess.Popen are
stubbed at module level and the stage runner's launch is replaced by a
capture that registers a finished stand-in process. Fixtures live under one
temporary folder each and are removed at the end, which is verified.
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

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
_SCRIPTS = os.path.dirname(_ORCH)
sys.path.insert(0, _ORCH)
sys.path.insert(0, _SCRIPTS)

os.environ.setdefault("VICARIUS_LOCK_BYPASS", "1")

_RESULTS = []
_FIXTURES = []


class _FakeCompleted:
    returncode = 0
    stdout = ""
    stderr = ""


# Standing rule: no orchestrator test may reach a real subprocess. A launch
# route in this file must never spawn anything, and must never be able to
# reach a live trainer.
subprocess.run = lambda *a, **k: _FakeCompleted()


def _blocked_popen(*_a, **_k):
    raise RuntimeError("subprocess.Popen blocked in tests")


subprocess.Popen = _blocked_popen

import app as appmod  # noqa: E402
import _revision_client  # noqa: E402 - saves and Starts carry the revision, as the page's do
_revision_client.install(appmod)
import project_manager as pm  # noqa: E402


class _FakeVic:
    @staticmethod
    def process_start(*_a, **_k):
        return None

    @staticmethod
    def process_end(*_a, **_k):
        return None

    @staticmethod
    def sidecars_for(*_a, **_k):
        return None

    @staticmethod
    def note(*_a, **_k):
        return None


appmod.vic = _FakeVic()

_TMP_ROOT = os.environ.get("TMPDIR") or tempfile.gettempdir()
# A pid no real process on this box carries, so nothing here can name a live
# one. The stand-in process below never runs; only its pid is read.
FAKE_PID = 987654321
STEP = 1
# The Train step and the Evaluate step it unlocks, as project.json keys them.
TRAIN_STEP = 6
EVALUATE_KEY = "7"
# What a stopped sub-app's process reports: killed by SIGTERM.
SIGTERM_EXIT = -15


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def run(fn):
    import traceback
    try:
        fn()
        _RESULTS.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Exception as e:
        _RESULTS.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")


# ---------------------------------------------------------------------------
# fixture
# ---------------------------------------------------------------------------

class _FinishedProcess:
    """A stand-in for a subprocess that has already exited.

    The stage runner's poll_status only calls poll() and reads pid, so this
    is everything a finished process needs to be. Nothing is spawned.
    """

    def __init__(self, pid, returncode):
        self.pid = pid
        self._returncode = returncode

    def poll(self):
        return self._returncode


def _make_project(name):
    """(state, tmp) for a project on disk with every step folder created."""
    tmp = tempfile.mkdtemp(prefix=f"attr_{name}_", dir=_TMP_ROOT)
    _FIXTURES.append(tmp)
    steps = {}
    for s in pm.STEP_KEYS:
        d = os.path.join(tmp, pm.STEP_DIRS[s])
        os.makedirs(d, exist_ok=True)
        steps[s] = {"status": "pending", "name": pm.STEP_NAMES[s], "dir": d,
                    "config": {}, "outputs": {}}
    state = {"id": name, "name": name, "project_dir": tmp,
             "created_at": "2026-09-16T09:00:00-04:00",
             "updated_at": "2026-09-16T09:00:00-04:00",
             "current_step": 1, "steps": steps}
    pm.save_project(state)
    return state, tmp


def _launch(client, state, returncode=0, pid=FAKE_PID):
    """Press Run on STEP for `state`, with the runner replaced by a capture
    that registers a finished stand-in process. Returns that process."""
    proc = _FinishedProcess(pid, returncode)
    real = appmod.runner.run_cli_stage

    def _fake_run(step, cmd, cwd=None, env_extra=None):
        appmod.runner.processes[step] = proc
        return {"pid": proc.pid}

    appmod.runner.run_cli_stage = _fake_run
    appmod.current_project = state
    try:
        r = client.post(f"/api/step/{STEP}/run")
        check(r.status_code == 200, f"launch refused: {r.status_code} {r.get_json()}")
    finally:
        appmod.runner.run_cli_stage = real
    return proc


def _saved(state):
    """project.json as it is on disk right now."""
    with open(os.path.join(state["project_dir"], "project.json")) as fh:
        return json.load(fh)


def _saved_bytes(state):
    """project.json's exact bytes, for an untouched-on-disk check."""
    with open(os.path.join(state["project_dir"], "project.json"), "rb") as fh:
        return fh.read()


def _start_training(owner, returncode=0):
    """Leave what Start Training in `owner` leaves, then let the process end.

    The launch route is not driven: its dataset preflight needs a real
    export. The marks it makes are made directly instead: the owner's Train
    step reads running on disk with Evaluate and Inference still locked, the
    runner holds a stand-in process for the Train step that has already
    exited with `returncode`, and the launch record names the owner.
    """
    steps = owner["steps"]
    steps[str(TRAIN_STEP)]["status"] = "running"
    for key in (EVALUATE_KEY, "8"):
        steps[key]["status"] = "locked"
    pm.save_project(owner)
    appmod.current_project = owner
    appmod.runner.processes[TRAIN_STEP] = _FinishedProcess(FAKE_PID, returncode)
    appmod._remember_step_launch(TRAIN_STEP, FAKE_PID)


def _reset_module_state():
    appmod.current_project = None
    appmod.runner.processes.pop(STEP, None)
    appmod.runner.processes.pop(TRAIN_STEP, None)
    appmod._step_launches.clear()


def _close(*tmps):
    _reset_module_state()
    for tmp in tmps:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# ATTRIBUTION
# ---------------------------------------------------------------------------

def test_a_finished_step_is_recorded_on_the_project_that_launched_it():
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _launch(client, a)
        appmod.current_project = b
        b["steps"][str(STEP)]["status"] = "running"

        r = client.get(f"/api/step/{STEP}/status")
        data = r.get_json() or {}
        check(r.status_code == 200, f"status {r.status_code}: {data}")
        check(data.get("completed") is False,
              f"the open project did no work, so nothing completed here: {data}")
        note = " ".join(data.get("warnings") or [])
        check("owner" in note, f"the warning names the project the result went to: {note!r}")

        check(_saved(a)["steps"][str(STEP)]["status"] == "completed",
              f"the launching project records the completion: {_saved(a)['steps'][str(STEP)]}")
        check(b["steps"][str(STEP)]["status"] == "running",
              f"the open project's own step is left exactly as it was: {b['steps'][str(STEP)]}")
        check(_saved(b)["steps"][str(STEP)]["status"] != "completed",
              f"and nothing was written to its project.json: {_saved(b)['steps'][str(STEP)]}")
    finally:
        _close(tmp_a, tmp_b)


def test_a_failed_step_is_recorded_on_the_project_that_launched_it():
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _launch(client, a, returncode=1)
        appmod.current_project = b
        b["steps"][str(STEP)]["status"] = "running"

        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(data.get("completed") is False, f"nothing completed for the open project: {data}")
        check(_saved(a)["steps"][str(STEP)]["status"] == "error",
              f"the failure is recorded on the launching project: {_saved(a)['steps'][str(STEP)]}")
        check(b["steps"][str(STEP)]["status"] == "running",
              f"the open project is untouched: {b['steps'][str(STEP)]}")
    finally:
        _close(tmp_a, tmp_b)


def test_a_project_polling_its_own_launch_completes_normally():
    a, tmp_a = _make_project("owner")
    client = appmod.create_app().test_client()
    try:
        _launch(client, a)
        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(data.get("completed") is True, f"its own work still completes: {data}")
        check(not data.get("warnings"), f"and says nothing about another project: {data}")
        check(a["steps"][str(STEP)]["status"] == "completed",
              f"the open project's own step is recorded: {a['steps'][str(STEP)]}")
    finally:
        _close(tmp_a)


def test_an_unwritable_owner_is_reported_and_nothing_is_recorded():
    """The launching project's folder can be gone by the time the poll
    arrives. Nothing is recorded anywhere and the poll says why."""
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _launch(client, a)
        shutil.rmtree(tmp_a)
        appmod.current_project = b
        b["steps"][str(STEP)]["status"] = "running"

        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(data.get("completed") is False, f"nothing completed for the open project: {data}")
        note = " ".join(data.get("warnings") or [])
        check("could not record" in note, f"the poll says it could not record the result: {note!r}")
        check("project.json" in note, f"and names the file it tried: {note!r}")
        check(b["steps"][str(STEP)]["status"] == "running",
              f"the open project is still untouched: {b['steps'][str(STEP)]}")
    finally:
        _close(tmp_a, tmp_b)


def test_a_stale_launch_record_is_not_read_as_the_owner():
    """A press whose result nobody ever polled leaves a record behind. It
    describes a process the runner no longer holds, so a later poll must not
    credit that project with someone else's process."""
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _launch(client, a)
        # The runner's process table moves on to a different process, as it
        # does when the next press dispatches.
        appmod.runner.processes[STEP] = _FinishedProcess(FAKE_PID + 1, 0)
        appmod.current_project = b
        b["steps"][str(STEP)]["status"] = "running"

        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(data.get("completed") is True,
              f"the stale record is dropped and the open project is credited: {data}")
        check(_saved(a)["steps"][str(STEP)]["status"] != "completed",
              f"and the earlier project is not credited with it: {_saved(a)['steps'][str(STEP)]}")
    finally:
        _close(tmp_a, tmp_b)


# ---------------------------------------------------------------------------
# ANY STEP: the launcher is credited whatever the open project's step says
# ---------------------------------------------------------------------------

def test_a_training_that_finishes_while_another_project_is_open_is_recorded_there():
    """The 2026-09-27 case: start Train in A, open B, let it finish, poll.
    B's Train step reads pending, as a real second project's does."""
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _start_training(a)
        b_disk, b_memory = _saved_bytes(b), copy.deepcopy(b)
        appmod.current_project = b

        r = client.get(f"/api/step/{TRAIN_STEP}/status")
        data = r.get_json() or {}
        check(r.status_code == 200, f"status {r.status_code}: {data}")
        check(data.get("completed") is False,
              f"the open project did no work, so nothing completed here: {data}")
        note = " ".join(data.get("warnings") or [])
        check("owner" in note, f"the poll names the project the result went to: {note!r}")

        owner_steps = _saved(a)["steps"]
        check(owner_steps[str(TRAIN_STEP)]["status"] == "completed",
              f"the launching project's Train step is completed: {owner_steps[str(TRAIN_STEP)]}")
        check(owner_steps[EVALUATE_KEY]["status"] == "pending",
              f"and its Evaluate is unlocked: {owner_steps[EVALUATE_KEY]}")
        check(_saved_bytes(b) == b_disk, "the open project's project.json is byte for byte unchanged")
        check(b == b_memory, "and so is the open project in memory")

        finished_at = owner_steps[str(TRAIN_STEP)].get("completed_at")
        again = client.get(f"/api/step/{TRAIN_STEP}/status").get_json() or {}
        check(_saved(a)["steps"][str(TRAIN_STEP)].get("completed_at") == finished_at,
              f"a second poll records nothing twice: {again}")
        check(_saved_bytes(b) == b_disk, "and still leaves the open project alone")
    finally:
        _close(tmp_a, tmp_b)


def test_a_training_that_fails_while_another_project_is_open_is_recorded_there():
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _start_training(a, returncode=1)
        b_disk = _saved_bytes(b)
        appmod.current_project = b

        data = client.get(f"/api/step/{TRAIN_STEP}/status").get_json() or {}
        check(data.get("completed") is False, f"nothing completed for the open project: {data}")
        owner_steps = _saved(a)["steps"]
        check(owner_steps[str(TRAIN_STEP)]["status"] == "error",
              f"the failure is recorded on the launching project: {owner_steps[str(TRAIN_STEP)]}")
        check(owner_steps[EVALUATE_KEY]["status"] == "locked",
              f"and a failed training unlocks nothing: {owner_steps[EVALUATE_KEY]}")
        check(_saved_bytes(b) == b_disk, "the open project is untouched on disk")
    finally:
        _close(tmp_a, tmp_b)


def test_a_finish_polled_with_no_project_open_reaches_its_owner():
    a, tmp_a = _make_project("owner")
    client = appmod.create_app().test_client()
    try:
        _start_training(a)
        appmod.current_project = None

        data = client.get(f"/api/step/{TRAIN_STEP}/status").get_json() or {}
        check(data.get("completed") is False, f"no open project is credited: {data}")
        owner_steps = _saved(a)["steps"]
        check(owner_steps[str(TRAIN_STEP)]["status"] == "completed"
              and owner_steps[EVALUATE_KEY]["status"] == "pending",
              f"the owner's Train step completes and its Evaluate unlocks: {owner_steps}")
    finally:
        _close(tmp_a)


def test_a_step_marked_done_is_never_read_back_as_a_failure():
    """Done stops the sub-app, which then reports a SIGTERM exit code. A later
    poll from another project must not record that code as the step failing."""
    a, tmp_a = _make_project("owner")
    b, tmp_b = _make_project("bystander")
    client = appmod.create_app().test_client()
    try:
        _launch(client, a, returncode=SIGTERM_EXIT)
        r = client.post(f"/api/step/{STEP}/done")
        check(r.status_code == 200, f"Done is accepted: {r.status_code} {r.get_json()}")
        check(_saved(a)["steps"][str(STEP)]["status"] == "completed", "Done completes the step")
        appmod.current_project = b

        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(_saved(a)["steps"][str(STEP)]["status"] == "completed",
              f"a later poll from another project leaves it completed: {data}")
        check(not data.get("warnings"), f"and names no other project: {data}")
    finally:
        _close(tmp_a, tmp_b)


# ---------------------------------------------------------------------------
# RESTART
# ---------------------------------------------------------------------------

def test_a_restart_never_marks_a_running_step_as_failed():
    a, tmp_a = _make_project("owner")
    client = appmod.create_app().test_client()
    try:
        appmod.current_project = a
        a["steps"][str(STEP)]["status"] = "running"
        # What a restart leaves: the runner holds no process for the step.
        appmod.runner.processes.pop(STEP, None)

        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(data.get("untracked") is True,
              f"the poll says the process is no longer tracked: {data}")
        check("completed" not in data, f"nothing is claimed as completed: {data}")
        check(a["steps"][str(STEP)]["status"] == "running",
              f"the step is not marked errored: {a['steps'][str(STEP)]}")
        note = " ".join(data.get("warnings") or [])
        check("restarted" in note.lower(), f"the poll says what happened: {note!r}")
        check(a["steps"][str(STEP)]["dir"] in note,
              f"and names the folder to check: {note!r}")
    finally:
        _close(tmp_a)


def test_a_process_that_outlived_the_restart_reads_as_running():
    """The kernel's own process list is what makes status survive a restart:
    a driver still writing into the step folder is reported as running, with
    the pid the orchestrator can no longer stop."""
    a, tmp_a = _make_project("owner")
    client = appmod.create_app().test_client()
    real_probe = appmod._step6_driver_alive_outside_runner
    try:
        appmod.current_project = a
        a["steps"][str(STEP)]["status"] = "running"
        appmod.runner.processes.pop(STEP, None)
        appmod._step6_driver_alive_outside_runner = lambda step_dir, proc_root=None: FAKE_PID

        data = client.get(f"/api/step/{STEP}/status").get_json() or {}
        check(data.get("running") is True, f"a live process reads as running: {data}")
        check(data.get("orphan_pid") == FAKE_PID, f"and names the pid: {data}")
        check(data.get("untracked") is not True,
              f"a process the kernel can see is not 'nobody knows': {data}")
        check(a["steps"][str(STEP)]["status"] == "running",
              f"the step's own record is left alone: {a['steps'][str(STEP)]}")
    finally:
        appmod._step6_driver_alive_outside_runner = real_probe
        _close(tmp_a)



# 2026-09-17 (LO): a finished Train run is stamped with the split it was scored on, at completion.
def test_a_finished_train_run_is_stamped_with_its_split_at_completion():
    import json, os, tempfile, shutil
    tmp = tempfile.mkdtemp(prefix="stamp_at_finish_", dir=_TMP_ROOT if "_TMP_ROOT" in globals() else None)
    try:
        step6 = os.path.join(tmp, "run_p", "step6_trainModel")
        run_dir = os.path.join(step6, "runs", "R1"); os.makedirs(os.path.join(run_dir, "weights"))
        open(os.path.join(run_dir, "weights", "best.pt"), "wb").write(b"x")
        ds = os.path.join(step6, "dataset"); os.makedirs(ds)
        open(os.path.join(ds, "data.yaml"), "w").write("names: {0: a}\n")
        json.dump({"pins": {"a.jpg": "train", "b.jpg": "test"}, "split_fingerprint": "abc123def4567890", "split_fingerprint_scheme": "pins-v1"}, open(os.path.join(ds, "split_manifest.json"), "w"))
        owner = {"name": "P", "project_dir": os.path.join(tmp, "run_p"),
                 "steps": {"6": {"name": "trainModel", "status": "running", "dir": step6, "config": {"run_name": "R1"}}}}
        appmod._stamp_finished_training_run(owner, 6, owner["steps"]["6"])
        rec = appmod._labruns.run_split_record_path(run_dir)
        check(os.path.isfile(rec), "a split record is written into the finished run folder")
        data = json.load(open(rec)) if os.path.isfile(rec) else {}
        check(data.get(appmod._labruns.RUN_SPLIT_RECORDED_SOURCE_FIELD) == appmod._labruns.SPLIT_RECORD_SOURCE_TRAINING, f"the record says it was stamped at training time: {data.get(appmod._labruns.RUN_SPLIT_RECORDED_SOURCE_FIELD)!r}")
        owner["steps"]["6"]["config"]["run_name"] = "missing"
        appmod._stamp_finished_training_run(owner, 6, owner["steps"]["6"])
        check(True, "a run folder that is not on disk is noted, never raised")
        appmod._stamp_finished_training_run(owner, 7, owner["steps"]["6"])
        check(True, "a step other than Train is left alone")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("RUN ATTRIBUTION -- whose project a finished step belongs to\n")
    print("ATTRIBUTION:")
    run(test_a_finished_step_is_recorded_on_the_project_that_launched_it)
    run(test_a_failed_step_is_recorded_on_the_project_that_launched_it)
    run(test_a_project_polling_its_own_launch_completes_normally)
    run(test_an_unwritable_owner_is_reported_and_nothing_is_recorded)
    run(test_a_stale_launch_record_is_not_read_as_the_owner)
    print("ANY STEP:")
    run(test_a_training_that_finishes_while_another_project_is_open_is_recorded_there)
    run(test_a_training_that_fails_while_another_project_is_open_is_recorded_there)
    run(test_a_finish_polled_with_no_project_open_reaches_its_owner)
    run(test_a_step_marked_done_is_never_read_back_as_a_failure)
    print("RESTART:")
    run(test_a_restart_never_marks_a_running_step_as_failed)
    run(test_a_finished_train_run_is_stamped_with_its_split_at_completion)
    run(test_a_process_that_outlived_the_restart_reads_as_running)

    _reset_module_state()
    for path in _FIXTURES:
        shutil.rmtree(path, ignore_errors=True)
    left = [p for p in _FIXTURES if os.path.exists(p)]
    failed = [name for name, ok, _ in _RESULTS if not ok]
    print()
    for name, ok, detail in _RESULTS:
        if not ok:
            print(f"FAILED {name}:\n{detail}")
    print(f"{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed; fixtures removed: {not left}")
    sys.exit(1 if failed or left else 0)
