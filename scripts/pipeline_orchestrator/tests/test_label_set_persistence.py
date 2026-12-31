"""A refused label set change leaves every saved file byte for byte as it was.

No-pytest harness: run with env/bin/python <this file>.

The label set of a VEGA project is Step 3's target labels (target_species in
project.json) and, once annotation has produced an
export, the export's class_map.json. Every test below starts from a made-up
project in a temporary folder whose saved label set is MC, asks for a change
through one of the server's interfaces, makes that request fail, and compares
the SHA-256 of every file in the project before and after. It also checks the
configuration the annotator would be launched with (GET /api/project/state).

Covers:
  start press      - POST /api/step/<n>/run carrying the panel settings saves
                     them and runs in one request; every launch check runs on
                     the requested settings in memory, so a refusal before the
                     spawn never writes project.json (same inode, mtime and
                     bytes, and no writer called), and the in-memory project
                     still holds MC.
  pre-launch       - the GPU right-of-way gate, the runner's busy check and
                     the own checks of Choose Images, Train, Evaluate and
                     Inference each refuse with project.json never written.
  prepared file    - Choose Images' prior_screening_input.json is written only
                     once the launch is accepted: a refusal leaves it absent
                     or byte for byte as it was; a spawn that raises after
                     acceptance puts it and project.json back; an acceptance
                     write that fails spawns nothing.
  two Starts       - two Starts at once from one revision: one is saved and
                     runs, the other writes nothing.
  annotation lock  - once the export holds class_map.json, data.yaml or label
                     files, a change of target labels is refused before any
                     write, including a reorder of the fixed codes (each
                     class id follows the order codes were first exported,
                     so the whole set is fixed once ids exist).
  refusal paths    - stale revision, missing revision, malformed body, a body
                     that is not an object, wrong types, duplicate codes,
                     duplicate class ids, an oversized body, an unknown step.
  write error      - a failing rename answers 409, leaves no temporary file
                     and keeps both the file and the in-memory project.
  crash            - a writer process killed between the temporary write and
                     the rename leaves the old project.json readable and whole.
  second writer    - two concurrent saves from one revision: one is saved, the
                     other refused; a change made on disk by another process
                     is never overwritten by a stale save.
  accepted path    - a run that is accepted keeps the new settings and hands
                     back the new revision.
  launch errors    - a step folder that cannot be made is refused before any
                     write; a failing running-stamp save, a failing event
                     record and a lock check that raises inside the launch
                     answer 500 with settings_saved false and change nothing.
  killed Start     - an orchestrator killed before acceptance wrote nothing;
                     one killed after acceptance, before the spawn, leaves a
                     rollback record; the next open puts the earlier
                     project.json back byte for byte and removes the record.
                     Killed after an accepted launch, or with a record that
                     cannot be removed, the next open keeps the accepted
                     labels and the finished run's status and outputs, and
                     later Starts are not blocked. Recovery undoes only the
                     Start's own keys.
  side effects     - an access stamp another process wrote after the window
                     opened the project survives a refused Start on Steps 2
                     to 8, byte for byte; a rename made during a refused Start
                     survives; a refused
                     Start leaves no step folder it made; a Refine that
                     raises keeps the earlier Refine settings.
  annotator        - a refused Place + Segment or Refine launch keeps the
                     annotator settings that were in force.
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

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
sys.path.insert(0, _ORCH)

_TMP_ROOT = tempfile.mkdtemp(prefix="label_set_persistence_")
os.environ["TCRMP_MASK_REGISTRY_DIR"] = os.path.join(_TMP_ROOT, "_mask_registry")
os.environ["TCRMP_CLIP_INDEX_DIR"] = os.path.join(_TMP_ROOT, "_clip_index")
os.makedirs(os.environ["TCRMP_MASK_REGISTRY_DIR"], exist_ok=True)
os.makedirs(os.environ["TCRMP_CLIP_INDEX_DIR"], exist_ok=True)
# A run route records a process start in VICARIUS's event database; point it
# at a throwaway platform tree so the live database is never written.
os.environ["VICARIUS_ROOT"] = os.path.join(_TMP_ROOT, "vicarius_root")
os.makedirs(os.environ["VICARIUS_ROOT"], exist_ok=True)

# The crash test needs one real child process (a Python writer that kills
# itself); keep the real spawn for that before every other spawn is stubbed.
_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen
# The file Choose Images prepares for its process in its own step folder.
PRIOR_SCREENING_REL = "step3_chooseImages/prior_screening_input.json"


class _FakeCompleted:
    """What the stubbed subprocess.run answers: a finished process, no output."""
    returncode = 0
    stdout = ""
    stderr = ""


# Never reach a live process from a test: stub every spawn before app.py loads.
subprocess.run = lambda *a, **k: _FakeCompleted()
subprocess.Popen = lambda *a, **k: (_ for _ in ()).throw(
    RuntimeError("test_label_set_persistence: no process may be spawned"))
_NO_POPEN = subprocess.Popen

import app as appmod  # noqa: E402
import project_manager as pm  # noqa: E402

SAVED_LABELS = "MC"
REQUESTED_LABELS = "PA"
OVERSIZED_BODY_BYTES = 2 * 1024 * 1024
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


def tree_digest(root):
    """Map every file under root (relative path) to the SHA-256 of its bytes."""
    out = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def make_project(labels=SAVED_LABELS, class_map=None, step_status="completed"):
    """A made-up project whose Step 3 saved label set is labels.

    labels: the saved target_species string. class_map: when given, written as
    the export's class_map.json (annotation has begun). step_status: the
    status of every step.
    Returns (test client, project folder).
    """
    project_dir = tempfile.mkdtemp(dir=_TMP_ROOT)
    steps = {}
    for s in pm.STEP_KEYS:
        d = os.path.join(project_dir, pm.STEP_DIRS[s])
        os.makedirs(d, exist_ok=True)
        steps[s] = {"status": step_status, "name": pm.STEP_NAMES[s], "dir": d,
                    "config": {}, "outputs": {}}
    steps["3"]["config"] = {"target_species": labels, "target_instances": 1000}
    steps["6"]["config"] = {"include_classes": [0]}
    if class_map is not None:
        export = Path(project_dir) / pm.STEP_DIRS["step4test"]
        export.mkdir(parents=True, exist_ok=True)
        (export / "class_map.json").write_text(json.dumps(class_map, indent=2), encoding="utf-8")
    appmod.current_project = {
        "id": os.path.basename(project_dir), "name": "t", "project_dir": project_dir,
        "created_at": "x", "updated_at": "x", "current_step": 3, "steps": steps,
    }
    pm.save_project(appmod.current_project)
    return appmod.create_app().test_client(), project_dir


def revision():
    """The open project's config revision, as the page holds it."""
    return appmod._config_revision(appmod.current_project)


def served_labels(client):
    """Step 3's target labels as GET /api/project/state serves them (what the
    page shows and what the annotator is launched with)."""
    return client.get("/api/project/state").get_json()["state"]["steps"]["3"]["config"]["target_species"]


def assert_unchanged(client, project_dir, before, rev_before, what):
    """Every file, the served label set and the revision are as before."""
    after = tree_digest(project_dir)
    changed = sorted(k for k in before if before[k] != after.get(k))
    check(not changed, f"{what}: files changed or removed on a refusal: {changed}")
    added = sorted(set(after) - set(before))
    check(not added, f"{what}: files added on a refusal: {added}")
    check(served_labels(client) == SAVED_LABELS,
          f"{what}: the open project now serves {served_labels(client)!r}")
    check(revision() == rev_before, f"{what}: the in-memory revision moved")


def _done(project_dir):
    """Close the made-up project and remove its folder."""
    appmod.current_project = None
    shutil.rmtree(project_dir, ignore_errors=True)


class _RefusingRunner:
    """Stand in for runner.run_cli_stage / run_flask_stage and refuse."""

    def __init__(self, error="The input table is missing.", status=400):
        """error: the refusal text; status: the HTTP status it asks for."""
        self.error, self.status, self.calls = error, status, 0

    def __call__(self, *args, **kwargs):
        """Refuse every launch the way a stage helper does."""
        self.calls += 1
        return {"error": self.error, "http_status": self.status}


def _with_runner(fake, body):
    """Run body() with every runner launch replaced by fake."""
    saved = {n: getattr(appmod.runner, n) for n in ("run_cli_stage", "run_flask_stage")}
    for n in saved:
        setattr(appmod.runner, n, fake)
    try:
        return body()
    finally:
        for n, f in saved.items():
            setattr(appmod.runner, n, f)


# Every writer of project.json and of its rollback records in project_manager.
_PROJECT_WRITERS = ("update_project_file", "save_project", "begin_settings_change",
                    "roll_back_project_file", "_write_json_atomic", "_write_bytes_atomic")


class _WriteWatch:
    """Watch project.json through a block: every writer call, and its inode, mtime and bytes.

    Used as a context manager around one request. A writer call counts when its
    first argument is the project folder, a path inside it, or a project state
    whose folder it is.
    """

    def __init__(self, project_dir):
        """project_dir: the made-up project's folder."""
        self.project_dir = os.path.abspath(project_dir)
        self.path = Path(project_dir, "project.json")
        self.calls = []
        self._saved = {}

    def _stamp(self):
        """(inode, mtime in nanoseconds, bytes) of project.json now."""
        st = self.path.stat()
        return st.st_ino, st.st_mtime_ns, self.path.read_bytes()

    def _ours(self, first):
        """True when a writer's first argument points into the project folder."""
        if isinstance(first, dict):
            first = first.get("project_dir", "")
        return isinstance(first, (str, os.PathLike)) and os.path.abspath(str(first)).startswith(self.project_dir)

    def _wrap(self, name, real):
        """real, recording name whenever it is called for this project."""
        def counted(*args, **kwargs):
            """Record the call, then make it."""
            if args and self._ours(args[0]):
                self.calls.append(name)
            return real(*args, **kwargs)
        return counted

    def __enter__(self):
        self.before = self._stamp()
        self._saved = {n: getattr(pm, n) for n in _PROJECT_WRITERS}
        for name, real in self._saved.items():
            setattr(pm, name, self._wrap(name, real))
        return self

    def __exit__(self, *exc):
        for name, real in self._saved.items():
            setattr(pm, name, real)
        return False

    def assert_never_written(self, what):
        """No writer ran for the project and project.json is the same file, unchanged."""
        check(not self.calls, f"{what}: project.json writers ran: {self.calls}")
        check(self._stamp() == self.before,
              f"{what}: project.json changed inode, mtime or bytes")


def _accept_like_runner(step, pid=4242):
    """Accept a launch the way StageRunner does: ask the acceptance hook, then 'spawn'.

    Returns the hook's refusal, or {"pid": pid} once the hook accepted.
    """
    hook = getattr(appmod.runner, "before_spawn", None)
    refusal = hook(step) if hook is not None else None
    return refusal if refusal is not None else {"pid": pid}


def _accept_like_runner_cli(step, cmd, cwd=None, env_extra=None):
    """A stand-in for run_cli_stage / run_flask_stage that accepts like the real one."""
    return _accept_like_runner(step)


class _FakeProcess:
    """What a stubbed Popen hands back: a live process with no output streams."""

    def __init__(self, pid=4242):
        """pid: the process id the runner records."""
        self.pid, self.stdout, self.stderr = pid, None, None

    def poll(self):
        """Answer None: the process has not exited."""
        return None


def _with_popen(fake, body):
    """Run body() with subprocess.Popen replaced by fake, as the real runner calls it."""
    subprocess.Popen = fake
    try:
        return body()
    finally:
        subprocess.Popen = _NO_POPEN


# ── start press: settings and run in one request ───────────────────────────

def test_refused_start_with_new_labels_changes_nothing():
    """Start on Choose Images with PA, refused at launch: project.json is never written."""
    client, project_dir = make_project()
    try:
        before, rev = tree_digest(project_dir), revision()
        fake = _RefusingRunner()
        with _WriteWatch(project_dir) as watch:
            r = _with_runner(fake, lambda: client.post(
                "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 400, f"the refusal answers 400 (got {r.status_code} {r.get_json()})")
        check(r.get_json().get("settings_saved") is False, "the answer says nothing was saved")
        check(fake.calls == 1, "the launch was checked once")
        watch.assert_never_written("refused Start on step 3")
        check(not pm.rollback_record_paths(project_dir), "no rollback record was ever needed")
        assert_unchanged(client, project_dir, before, rev, "refused Start on step 3")
    finally:
        _done(project_dir)


def test_refused_start_is_decided_on_the_requested_labels_in_memory():
    """The refusal is decided on PA in memory: the launch check saw PA while project.json held MC."""
    client, project_dir = make_project()
    seen = {}

    def fake(step, cmd, cwd=None, env_extra=None):
        """Record the labels the check was given and the labels on disk, then refuse."""
        seen["species"] = cmd[cmd.index("--species") + 1]
        seen["on_disk"] = json.loads(Path(project_dir, "project.json").read_text())[
            "steps"]["3"]["config"]["target_species"]
        return {"error": "refused", "http_status": 409}
    try:
        rev = revision()
        with _WriteWatch(project_dir) as watch:
            r = _with_runner(fake, lambda: client.post(
                "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 409, f"refusal status (got {r.status_code})")
        check(seen.get("species") == REQUESTED_LABELS, f"the check ran on {seen.get('species')!r}")
        check(seen.get("on_disk") == SAVED_LABELS, f"project.json held {seen.get('on_disk')!r} during the check")
        watch.assert_never_written("refused Start checked on PA")
        check(appmod.current_project["steps"]["3"]["config"]["target_species"] == SAVED_LABELS,
              "the in-memory project is back on MC")
    finally:
        _done(project_dir)


def test_refused_train_start_keeps_the_class_selection():
    """Train refused after a class selection change: include_classes and the file stay."""
    client, project_dir = make_project()
    try:
        before, rev = tree_digest(project_dir), revision()
        r = _with_runner(_RefusingRunner(), lambda: client.post(
            "/api/step/6/run", json={"_revision": rev, "config": {"include_classes": [0, 1]}}))
        check(r.status_code >= 400, f"Train is refused (got {r.status_code} {r.get_json()})")
        assert_unchanged(client, project_dir, before, rev, "refused Start on step 6")
        check(appmod.current_project["steps"]["6"]["config"]["include_classes"] == [0],
              "the in-memory class selection is unchanged")
    finally:
        _done(project_dir)


def test_start_with_invalid_settings_writes_nothing_and_launches_nothing():
    """Invalid settings inside a Start request are refused before any write or launch."""
    bad = [(3, {"target_species": "PA, pa"}), (3, {"target_species": ["PA"]}),
           (3, {"target_species": " "}), (6, {"include_classes": [1, 1]}),
           (6, {"include_classes": "0"}), (3, ["PA"]), (3, "PA")]
    for step, cfg in bad:
        client, project_dir = make_project()
        try:
            before, rev = tree_digest(project_dir), revision()
            fake = _RefusingRunner()
            r = _with_runner(fake, lambda: client.post(
                f"/api/step/{step}/run", json={"_revision": rev, "config": cfg}))
            check(r.status_code == 400, f"{cfg!r}: answers 400 (got {r.status_code} {r.get_json()})")
            check(fake.calls == 0, f"{cfg!r}: nothing was launched")
            assert_unchanged(client, project_dir, before, rev, f"Start with {cfg!r}")
        finally:
            _done(project_dir)


def test_accepted_start_keeps_the_new_settings():
    """A run that is accepted saves its settings and hands back the new revision."""
    client, project_dir = make_project(labels="", step_status="pending")
    try:
        rev = revision()

        def ok(step, cmd, cwd=None, env_extra=None):
            """Accept the launch the way run_cli_stage does."""
            return _accept_like_runner(step)
        r = _with_runner(ok, lambda: client.post(
            "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        body = r.get_json()
        check(r.status_code == 200, f"accepted (got {r.status_code} {body})")
        check(body.get("config_revision") == revision() != rev, "the answer carries the new revision")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["steps"]["3"]["config"]["target_species"] == REQUESTED_LABELS, "PA is on disk")
        check(served_labels(client) == REQUESTED_LABELS, "PA is served")
    finally:
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


# ── annotation lock: the label set freezes once an export exists ──────────

def test_label_change_refused_once_class_map_exists():
    """class_map.json gives MC a class id: PA is refused before any write."""
    client, project_dir = make_project(class_map={"MC": 0})
    try:
        before, rev = tree_digest(project_dir), revision()
        r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
        check(r.status_code == 409, f"refused with 409 (got {r.status_code} {r.get_json()})")
        check("class" in r.get_json().get("error", "").lower(), f"the error names the class map: {r.get_json()}")
        assert_unchanged(client, project_dir, before, rev, "PUT PA over a class map")
    finally:
        _done(project_dir)


def test_reorder_of_fixed_codes_is_refused():
    """MC, PA reordered to PA, MC once class ids exist: refused, nothing written."""
    global SAVED_LABELS
    saved, SAVED_LABELS = SAVED_LABELS, "MC, PA"
    client, project_dir = make_project(labels="MC, PA", class_map={"MC": 0, "PA": 1})
    try:
        before, rev = tree_digest(project_dir), revision()
        for put in (lambda: client.put("/api/project/config/3", json={"_revision": rev, "target_species": "PA, MC"}),
                    lambda: _with_runner(_RefusingRunner(), lambda: client.post(
                        "/api/step/3/run", json={"_revision": rev, "config": {"target_species": "PA, MC"}}))):
            r = put()
            check(r.status_code == 409, f"refused with 409 (got {r.status_code} {r.get_json()})")
            assert_unchanged(client, project_dir, before, rev, "reorder over a class map")
    finally:
        SAVED_LABELS = saved
        _done(project_dir)


def test_same_labels_resaved_over_a_class_map_is_allowed():
    """Saving the label set already in force (other Step 3 settings changed) is not a label change."""
    client, project_dir = make_project(class_map={"MC": 0})
    try:
        r = client.put("/api/project/config/3", json={"_revision": revision(), "target_species": " MC ",
                                                      "target_instances": 500})
        check(r.status_code == 200, f"accepted (got {r.status_code} {r.get_json()})")
    finally:
        _done(project_dir)


def test_label_change_refused_when_export_has_labels_but_no_map():
    """An export with data.yaml or label files but no class map is frozen too."""
    for name, text in (("data.yaml", "nc: 1\nnames: ['MC']\n"), ("all_labels/f.txt", "0 0.1 0.1 0.2 0.2 0.3 0.1\n")):
        client, project_dir = make_project()
        try:
            path = Path(project_dir) / pm.STEP_DIRS["step4test"] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            before, rev = tree_digest(project_dir), revision()
            r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
            check(r.status_code == 409, f"{name}: refused with 409 (got {r.status_code} {r.get_json()})")
            assert_unchanged(client, project_dir, before, rev, f"PUT PA over {name}")
        finally:
            _done(project_dir)


# ── every refusal path of the settings save ───────────────────────────────

def test_every_refused_save_leaves_the_project_unchanged():
    """Stale or missing revision, bad body, wrong types, duplicates: 4xx, no byte moves."""
    cases = [
        ("stale revision", 3, lambda rev: {"_revision": "0" * 64, "target_species": "PA"}, 409),
        ("missing revision", 3, lambda rev: {"target_species": "PA"}, 409),
        ("list body", 3, lambda rev: ["PA"], 400),
        ("string body", 3, lambda rev: "PA", 400),
        ("labels as a list", 3, lambda rev: {"_revision": rev, "target_species": ["PA"]}, 400),
        ("labels as a number", 3, lambda rev: {"_revision": rev, "target_species": 0}, 400),
        ("labels null", 3, lambda rev: {"_revision": rev, "target_species": None}, 400),
        ("duplicate codes", 3, lambda rev: {"_revision": rev, "target_species": "PA, MC, pa"}, 400),
        ("reserved code", 3, lambda rev: {"_revision": rev, "target_species": "REVIEW"}, 400),
        ("empty code", 3, lambda rev: {"_revision": rev, "target_species": "PA,,MC"}, 400),
        ("duplicate class ids", 6, lambda rev: {"_revision": rev, "include_classes": [0, 0]}, 400),
        ("class ids as text", 6, lambda rev: {"_revision": rev, "include_classes": ["0"]}, 400),
        ("class id true", 6, lambda rev: {"_revision": rev, "include_classes": [True]}, 400),
        ("negative class id", 6, lambda rev: {"_revision": rev, "include_classes": [-1]}, 400),
        ("revision as a number", 3, lambda rev: {"_revision": 7, "target_species": "PA"}, 409),
    ]
    for what, step, body, status in cases:
        client, project_dir = make_project()
        try:
            before, rev = tree_digest(project_dir), revision()
            r = client.put(f"/api/project/config/{step}", json=body(rev))
            check(r.status_code == status, f"{what}: answers {status} (got {r.status_code} {r.get_json()})")
            assert_unchanged(client, project_dir, before, rev, what)
        finally:
            _done(project_dir)


def test_malformed_json_and_unknown_step_are_refused():
    """A body that is not JSON, and a step that does not exist, write nothing."""
    client, project_dir = make_project()
    try:
        before, rev = tree_digest(project_dir), revision()
        r = client.put("/api/project/config/3", data=b'{"target_species": "PA"',
                       content_type="application/json")
        check(r.status_code == 400, f"malformed JSON answers 400 (got {r.status_code})")
        r = client.put("/api/project/config/99", json={"_revision": rev, "x": 1})
        check(r.status_code == 400, f"unknown step answers 400 (got {r.status_code})")
        r = client.post("/api/step/3/run", data=b'{"config": ', content_type="application/json")
        check(r.status_code in (400, 409), f"malformed Start answers 4xx (got {r.status_code})")
        assert_unchanged(client, project_dir, before, rev, "malformed bodies")
    finally:
        _done(project_dir)


def test_oversized_body_is_refused_before_it_is_read():
    """A body of megabytes is refused with 413 on both routes; nothing is written."""
    client, project_dir = make_project()
    try:
        before, rev = tree_digest(project_dir), revision()
        filler = "x" * OVERSIZED_BODY_BYTES
        r = client.put("/api/project/config/4", json={"_revision": rev, "notes": filler})
        check(r.status_code == 413, f"PUT answers 413 (got {r.status_code})")
        r = _with_runner(_RefusingRunner(), lambda: client.post(
            "/api/step/4/run", json={"_revision": rev, "config": {"notes": filler}}))
        check(r.status_code == 413, f"Start answers 413 (got {r.status_code})")
        assert_unchanged(client, project_dir, before, rev, "oversized body")
    finally:
        _done(project_dir)


# ── write error and crash ─────────────────────────────────────────────────

def test_write_error_keeps_file_and_memory():
    """os.replace fails: 409, project.json unchanged, no temporary file, MC in memory."""
    client, project_dir = make_project(step_status="pending")
    real_replace = pm.os.replace

    def broken(src, dst):
        """A rename that fails as a full disk does."""
        raise OSError(28, "No space left on device")
    try:
        before, rev = tree_digest(project_dir), revision()
        pm.os.replace = broken
        try:
            r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
            r2 = _with_runner(_accept_like_runner_cli, lambda: client.post(
                "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        finally:
            pm.os.replace = real_replace
        check(r.status_code == 409, f"PUT answers 409 (got {r.status_code} {r.get_json()})")
        check(r2.status_code == 409, f"Start answers 409 (got {r2.status_code} {r2.get_json()})")
        check("No space" in r.get_json().get("error", ""), f"the error says why: {r.get_json()}")
        leftovers = [n for n in os.listdir(project_dir) if pm._is_temp_file_name(n)]
        check(not leftovers, f"no temporary file is left: {leftovers}")
        assert_unchanged(client, project_dir, before, rev, "write error")
    finally:
        pm.os.replace = real_replace
        _done(project_dir)


_CRASH_WRITER = r"""
import os, sys, signal
sys.path.insert(0, sys.argv[1])
import project_manager as pm
def die(src, dst):
    os.kill(os.getpid(), signal.SIGKILL)
pm.os.replace = die
def mutate(state):
    state["steps"]["3"]["config"]["target_species"] = "PA"
pm.update_project_file(sys.argv[2], mutate)
"""


def test_crash_between_temp_write_and_rename():
    """A writer killed just before the rename leaves the old file whole and readable."""
    client, project_dir = make_project()
    try:
        before = Path(project_dir, "project.json").read_bytes()
        script = Path(_TMP_ROOT) / "crash_writer.py"
        script.write_text(_CRASH_WRITER, encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        subprocess.Popen = _REAL_POPEN
        try:
            done = _REAL_RUN([sys.executable, "-B", str(script), _ORCH, project_dir],
                             env=env, capture_output=True, timeout=120, text=True)
        finally:
            subprocess.Popen = _NO_POPEN
        check(done.returncode == -signal.SIGKILL, f"the writer was killed (rc {done.returncode}, {done.stderr[-400:]!r})")
        check(Path(project_dir, "project.json").read_bytes() == before, "project.json is byte for byte the old one")
        temps = [n for n in os.listdir(project_dir) if pm._is_temp_file_name(n)]
        check(len(temps) == 1, f"the killed writer left its one temporary file: {temps}")
        reread = pm.read_project_file(project_dir)
        check(reread["steps"]["3"]["config"]["target_species"] == SAVED_LABELS, "the file still reads MC")
        old = 2 * pm.TEMP_FILE_STALE_SECONDS
        os.utime(Path(project_dir, temps[0]), (os.path.getmtime(project_dir) - old,) * 2)
        r = client.put("/api/project/config/4", json={"_revision": revision(), "notes": "next save"})
        check(r.status_code == 200, f"the next save works (got {r.status_code} {r.get_json()})")
        check(not [n for n in os.listdir(project_dir) if pm._is_temp_file_name(n)],
              "the next save swept the abandoned temporary file")
    finally:
        _done(project_dir)


# ── a second writer ───────────────────────────────────────────────────────

def test_two_saves_from_one_revision():
    """Two windows save from the same revision at once: one wins, one is refused."""
    client, project_dir = make_project(step_status="pending")
    try:
        rev = revision()
        answers = []
        gate = threading.Barrier(2)

        def save(labels):
            """One window saving labels at the shared start signal."""
            c = appmod.create_app().test_client()
            gate.wait()
            r = c.put("/api/project/config/3", json={"_revision": rev, "target_species": labels})
            answers.append((labels, r.status_code))
        threads = [threading.Thread(target=save, args=(x,)) for x in ("PA", "SS")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        codes = sorted(code for _l, code in answers)
        check(codes == [200, 409], f"one save, one refusal (got {answers})")
        winner = next(lbl for lbl, code in answers if code == 200)
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["steps"]["3"]["config"]["target_species"] == winner, "the disk holds the accepted save")
        check(served_labels(client) == winner, "memory holds the accepted save")
    finally:
        _done(project_dir)


def test_stale_save_never_overwrites_another_process():
    """Another process changed project.json: this window's save is refused and the other change stays."""
    client, project_dir = make_project(step_status="pending")
    try:
        rev = revision()

        def other(state):
            """Another process changing the labels on disk."""
            state["steps"]["3"]["config"]["target_species"] = "SS"
        pm.update_project_file(project_dir, other)
        theirs = Path(project_dir, "project.json").read_bytes()
        r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
        check(r.status_code == 409, f"refused (got {r.status_code} {r.get_json()})")
        r = _with_runner(_accept_like_runner_cli, lambda: client.post(
            "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 409, f"Start refused at acceptance (got {r.status_code} {r.get_json()})")
        check(r.get_json().get("settings_saved") is False, "the answer says nothing was saved")
        check(Path(project_dir, "project.json").read_bytes() == theirs, "the other process's bytes stay")
        check(not pm.rollback_record_paths(project_dir), "no record is left")
    finally:
        _done(project_dir)


def test_rollback_keeps_a_change_another_writer_made_meanwhile():
    """Between the refused request's write and its rollback another process stamped
    project.json: the rollback undoes only the refused step and keeps the stamp."""
    client, project_dir = make_project()
    try:
        previous = pm.read_project_bytes(project_dir)

        def ours(state):
            """The refused request's own write."""
            state["steps"]["3"]["config"]["target_species"] = REQUESTED_LABELS
            state["steps"]["3"]["status"] = "error"

        def theirs(state):
            """Another process's write in the meantime."""
            state["access_log"] = [{"by": "XX", "at": "2026-12-31 04:00 AST"}]
        pm.update_project_file(project_dir, ours)
        pm.update_project_file(project_dir, theirs)
        how = pm.roll_back_project_file(project_dir, previous, "3")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        before = json.loads(previous)
        check(how == pm.ROLLBACK_MERGED, f"a merge, not a blind restore ({how})")
        check(on_disk.get("access_log") == [{"by": "XX", "at": "2026-12-31 04:00 AST"}],
              "the other writer's stamp survives the rollback")
        check(on_disk["steps"]["3"] == before["steps"]["3"], "step 3 is exactly as before")
        check(on_disk["updated_at"] == before["updated_at"], "updated_at is as before")
    finally:
        _done(project_dir)



def test_rollback_keeps_a_rename_another_writer_made_meanwhile():
    """Another process renamed the project after the refused write: the rename stays."""
    client, project_dir = make_project()
    try:
        previous = pm.read_project_bytes(project_dir)

        def ours(state):
            """The refused request's own write, which also rebuilt the name."""
            state["steps"]["3"]["config"]["target_species"] = REQUESTED_LABELS
            state["name"] = "auto_PA"

        def rename(state):
            """Another process renaming the project."""
            state["name"] = "renamed by hand"
        pm.update_project_file(project_dir, ours)
        pm.update_project_file(project_dir, rename)
        pm.roll_back_project_file(project_dir, previous, "3", written_name="auto_PA")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["name"] == "renamed by hand", f"the other writer's name survives ({on_disk['name']!r})")
        check(on_disk["steps"]["3"]["config"]["target_species"] == SAVED_LABELS, "step 3 is back to MC")
        pm.update_project_file(project_dir, ours)
        pm.roll_back_project_file(project_dir, previous, "3", written_name="auto_PA")
        check(Path(project_dir, "project.json").read_bytes() == previous,
              "a name only the refused request wrote is put back, byte for byte")
    finally:
        _done(project_dir)

def test_rollback_restores_exact_bytes_and_refuses_bad_input():
    """roll_back_project_file writes the earlier bytes exactly, and refuses what is not a project."""
    client, project_dir = make_project()
    try:
        path = Path(project_dir, "project.json")
        # Unusual but valid formatting: a rollback must not re-serialise it.
        odd = path.read_bytes().replace(b"\n", b"\r\n") + b"\n\n"
        path.write_bytes(odd)

        def change(state):
            """A later write that the rollback must undo."""
            state["steps"]["3"]["config"]["target_species"] = "PA"
        pm.update_project_file(project_dir, change)
        how = pm.roll_back_project_file(project_dir, odd, "3")
        check(how == pm.ROLLBACK_RESTORED and path.read_bytes() == odd, f"exact bytes back ({how})")
        for bad, err in (("text", TypeError), (b"{", ValueError), (b"[]", ValueError), (odd, ValueError)):
            key = "99" if bad is odd else "3"
            try:
                pm.roll_back_project_file(project_dir, bad, key)
            except err:
                pass
            else:
                raise AssertionError(f"{bad[:8]!r} with step {key} was accepted")
        check(path.read_bytes() == odd, "a refused rollback wrote nothing")
    finally:
        _done(project_dir)


def test_error_after_the_process_started_keeps_its_settings():
    """A 500 after the step's process started: the settings it runs with stay saved."""
    client, project_dir = make_project(step_status="pending")

    class _Alive:
        """A process handle that is still running."""

        def poll(self):
            """Answer None: the process has not exited."""
            return None
    try:
        rev = revision()

        def started_then_failed(step, cmd, cwd=None, env_extra=None):
            """Register a live process, then fail as a launch error does."""
            appmod.runner.processes[3] = _Alive()
            raise RuntimeError("log file could not be opened")
        r = _with_runner(started_then_failed, lambda: client.post(
            "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 500, f"the error answers 500 (got {r.status_code})")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["steps"]["3"]["config"]["target_species"] == REQUESTED_LABELS,
              "the running process's settings stay on disk")
    finally:
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


def test_refused_annotator_launch_keeps_its_settings():
    """Place + Segment refused: the annotator's launch settings and the project stay as they were."""
    client, project_dir = make_project()
    prior = {"target_species_only": True, "lores_mode": True}
    appmod.step4test_cfg = dict(prior)
    try:
        before, rev = tree_digest(project_dir), revision()
        r = _with_runner(_RefusingRunner(), lambda: client.post(
            "/api/step/step4test/run",
            json={"_revision": rev, "config": {"target_species_only": False, "lores_mode": False}}))
        check(r.status_code >= 400, f"the launch is refused (got {r.status_code} {r.get_json()})")
        check(appmod.step4test_cfg == prior, f"the annotator settings are unchanged ({appmod.step4test_cfg})")
        check(served_labels(client) == SAVED_LABELS, "the served label set is unchanged")
        after = tree_digest(project_dir)
        check(all(after.get(k) == v for k, v in before.items()), "every earlier file is unchanged")
    finally:
        appmod.step4test_cfg = {}
        _done(project_dir)


# ── a launch that fails after the settings write, or a killed orchestrator ──

def _start_with_new_labels(client):
    """Press Start on Choose Images with the requested labels; the response."""
    return client.post("/api/step/3/run",
                       json={"_revision": revision(), "config": {"target_species": REQUESTED_LABELS}})


def _check_refused_and_unchanged(client, project_dir, before, rev, r, what, status):
    """The press answered status with settings_saved false and changed nothing."""
    body = r.get_json() or {}
    check(r.status_code == status, f"{what}: answers {status} (got {r.status_code} {body})")
    check(body.get("settings_saved") is False, f"{what}: says the settings were not saved ({body})")
    check(not pm.rollback_record_paths(project_dir),
          f"{what}: the rollback record is gone once the refusal is settled")
    assert_unchanged(client, project_dir, before, rev, what)


def test_step_folder_that_cannot_be_made_is_refused_before_any_write():
    """The step folder sits under a regular file: refused in memory, nothing written."""
    client, project_dir = make_project()
    try:
        blocker = Path(project_dir, "blocker")
        blocker.write_text("not a folder", encoding="utf-8")
        appmod.current_project["steps"]["3"]["dir"] = str(blocker / "step3")
        pm.save_project(appmod.current_project)
        before, rev = tree_digest(project_dir), revision()
        fake = _RefusingRunner()
        r = _with_runner(fake, lambda: _start_with_new_labels(client))
        _check_refused_and_unchanged(client, project_dir, before, rev, r,
                                     "step folder under a file", appmod.HTTP_CONFLICT)
        check(fake.calls == 0, "the stage was never asked")
    finally:
        _done(project_dir)


def test_running_stamp_save_that_fails_puts_the_settings_back():
    """The running-stamp save raises ENOSPC after the settings write: 500, MC byte for byte."""
    client, project_dir = make_project()
    real_save = appmod._save_step_entry

    def full_disk(step):
        """Fail as a full disk does."""
        raise OSError(28, "No space left on device")
    try:
        before, rev = tree_digest(project_dir), revision()
        appmod._save_step_entry = full_disk
        try:
            r = _with_runner(_RefusingRunner(), lambda: _start_with_new_labels(client))
        finally:
            appmod._save_step_entry = real_save
        _check_refused_and_unchanged(client, project_dir, before, rev, r,
                                     "stamp save ENOSPC", appmod.HTTP_SERVER_ERROR)
    finally:
        appmod._save_step_entry = real_save
        _done(project_dir)


def test_event_record_that_fails_puts_the_settings_back():
    """Recording the process start raises: 500, MC byte for byte."""
    client, project_dir = make_project()
    real_start = appmod.vic.process_start

    def broken(*args, **kwargs):
        """Fail as an unreachable event database does."""
        raise RuntimeError("event database is locked")
    try:
        before, rev = tree_digest(project_dir), revision()
        appmod.vic.process_start = broken
        try:
            r = _with_runner(_RefusingRunner(), lambda: _start_with_new_labels(client))
        finally:
            appmod.vic.process_start = real_start
        _check_refused_and_unchanged(client, project_dir, before, rev, r,
                                     "event record raises", appmod.HTTP_SERVER_ERROR)
    finally:
        appmod.vic.process_start = real_start
        _done(project_dir)


def test_lock_check_that_raises_inside_the_launch_puts_the_settings_back():
    """The annotation lock check passes before the write, then raises in the launch: 500, MC kept."""
    client, project_dir = make_project()
    real_block = appmod.step3_block_message
    calls = {"n": 0}

    def second_call_raises(*args, **kwargs):
        """Pass on the first call, raise on the second."""
        calls["n"] += 1
        if calls["n"] >= 2:
            raise PermissionError(13, "Permission denied", "step4test export")
        return None
    try:
        before, rev = tree_digest(project_dir), revision()
        appmod.step3_block_message = second_call_raises
        try:
            r = _with_runner(_RefusingRunner(), lambda: _start_with_new_labels(client))
        finally:
            appmod.step3_block_message = real_block
        check(calls["n"] == 2, f"the lock check ran before and inside the launch ({calls['n']} calls)")
        _check_refused_and_unchanged(client, project_dir, before, rev, r,
                                     "lock check raises", appmod.HTTP_SERVER_ERROR)
    finally:
        appmod.step3_block_message = real_block
        _done(project_dir)


KILL_CHILD_FLAG = "--killed-start"
KILLED_EXIT_CODE = 137
# How the child orchestrator dies: inside the launch before it is accepted,
# so nothing was written; inside the launch after acceptance wrote the
# settings and before the process spawned; after an accepted launch, where
# the record is removed; or after an accepted launch whose acceptance could
# not be marked either.
KILL_BEFORE_ACCEPT = "before-accept"
KILL_INSIDE_LAUNCH = "inside"
KILL_AFTER_ACCEPT = "accepted"
KILL_AFTER_UNMARKED_ACCEPT = "accepted-unmarked"
# Stops after acceptance that leave a stage's prepared change behind: Choose
# Images after its prior screening file is written, Choose Images after the
# file is noted in the record and before it is written, and Inference after
# its output folder is made.
KILL_PREPARED_FILE = "prepared-file"
KILL_BEFORE_FILE_WRITE = "before-file-write"
KILL_PREPARED_FOLDER = "prepared-folder"
ACCEPTED_PID = 4242


def _killed_start(project_dir, mode):
    """Child process: hold the project open as saved, press Start with PA, die as mode says.

    The project is read as saved, not reconciled by load_project (which
    rewrites the file), so the bytes before the press are the parent's.
    """
    state = pm.read_project_file(project_dir)
    state["project_dir"] = os.path.abspath(project_dir)
    appmod.current_project = state
    client = appmod.create_app().test_client()

    def die(*args, **kwargs):
        """Stop the orchestrator the way a kill does: no cleanup, no answer."""
        os._exit(KILLED_EXIT_CODE)

    def accept_then_die(step, *args, **kwargs):
        """Pass the acceptance the runner asks for, then die before the spawn."""
        _accept_like_runner(step)
        os._exit(KILLED_EXIT_CODE)

    def accept(step, *args, **kwargs):
        """Accept the launch the way run_cli_stage does."""
        return _accept_like_runner(step, ACCEPTED_PID)
    appmod._screening.screened_by_stem = _screened
    if mode in (KILL_PREPARED_FILE, KILL_BEFORE_FILE_WRITE, KILL_PREPARED_FOLDER):
        appmod.runner.run_cli_stage = accept_then_die
        appmod.runner.run_flask_stage = accept_then_die
        if mode == KILL_BEFORE_FILE_WRITE:
            appmod._write_file_atomic = die
        if mode == KILL_PREPARED_FOLDER:
            appmod.PYTHON_PATHS[8] = sys.executable
            run_dir = os.path.join(state["steps"]["6"]["dir"], "runs", "r1")
            client.post("/api/step/8/run", json={"_revision": revision(), "config": {
                "run_dir": run_dir, "source_type": "dir", "source_dir": project_dir}})
            os._exit(1)
    elif mode == KILL_BEFORE_ACCEPT:
        appmod.runner.run_cli_stage = die
        appmod.runner.run_flask_stage = die
    elif mode == KILL_INSIDE_LAUNCH:
        appmod.runner.run_cli_stage = accept_then_die
        appmod.runner.run_flask_stage = accept_then_die
    else:
        appmod.runner.run_cli_stage = accept
        pm.end_settings_change = die
        if mode == KILL_AFTER_UNMARKED_ACCEPT:
            pm.accept_settings_change = die
    _start_with_new_labels(client)
    os._exit(1)  # the press returned: the stub was never reached


def _run_killed_child(project_dir, mode):
    """Run _killed_start in a child process and check that it was killed."""
    child_tmp = Path(_TMP_ROOT, "killed_child_tmp")
    child_tmp.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(child_tmp))
    subprocess.Popen = _REAL_POPEN
    try:
        done = _REAL_RUN([sys.executable, "-B", os.path.abspath(__file__), KILL_CHILD_FLAG, mode, project_dir],
                         env=env, capture_output=True, timeout=300, text=True)
    finally:
        subprocess.Popen = _NO_POPEN
    check(done.returncode == KILLED_EXIT_CODE,
          f"the child was killed ({mode}; rc {done.returncode}, {done.stderr[-600:]!r})")


def _finish_step3(project_dir):
    """The accepted run of Step 3 finishes: its status and outputs are recorded."""
    pm.update_project_file(project_dir, lambda st: st["steps"]["3"].update(
        status="completed", outputs={"selected_frames": "selected_frames.csv"}))


def test_killed_before_acceptance_wrote_nothing():
    """The orchestrator dies inside the launch before acceptance: project.json was never written."""
    client, project_dir = make_project()
    try:
        path = Path(project_dir, "project.json")
        st = path.stat()
        before = (st.st_ino, st.st_mtime_ns, path.read_bytes())
        _run_killed_child(project_dir, KILL_BEFORE_ACCEPT)
        st = path.stat()
        check((st.st_ino, st.st_mtime_ns, path.read_bytes()) == before,
              "project.json is the same file, unwritten")
        check(not pm.rollback_record_paths(project_dir), "no rollback record was written")
        check(not Path(project_dir, PRIOR_SCREENING_REL).exists(), "no prepared Step 3 file was written")
    finally:
        _done(project_dir)


def test_killed_orchestrator_is_put_back_on_the_next_open():
    """The orchestrator dies after acceptance, before the spawn: the next open restores MC byte for byte."""
    client, project_dir = make_project()
    try:
        path = Path(project_dir, "project.json")
        before_bytes = path.read_bytes()
        _run_killed_child(project_dir, KILL_INSIDE_LAUNCH)
        on_disk = json.loads(path.read_text())
        check(on_disk["steps"]["3"]["config"]["target_species"] == REQUESTED_LABELS,
              "the killed Start had written PA (the case the record exists for)")
        check(len(pm.rollback_record_paths(project_dir)) == 1, "the rollback record survived the kill")
        check(pm.recover_settings_change(project_dir) == pm.RECOVERY_RESTORED, "the next open restores")
        check(path.read_bytes() == before_bytes, "project.json is byte for byte the earlier file")
        check(not pm.rollback_record_paths(project_dir), "the record is removed")
        r = client.post("/api/project/open", json={"project_dir": project_dir})
        check(r.status_code == 200, f"the project opens (got {r.status_code} {r.get_json()})")
        check(served_labels(client) == SAVED_LABELS, f"the reopened project serves {served_labels(client)!r}")
    finally:
        _done(project_dir)


def test_killed_after_an_accepted_start_keeps_the_finished_run():
    """Killed after an accepted launch, before the record is removed: the next open keeps PA and the run."""
    for mode in (KILL_AFTER_ACCEPT, KILL_AFTER_UNMARKED_ACCEPT):
        client, project_dir = make_project()
        try:
            _run_killed_child(project_dir, mode)
            check(pm.rollback_record_paths(project_dir), f"{mode}: a record is left by the kill")
            _finish_step3(project_dir)
            pm._ACTIVE_CHANGES.clear()
            state = pm.load_project(project_dir)
            s3 = state["steps"]["3"]
            check(s3["config"]["target_species"] == REQUESTED_LABELS,
                  f"{mode}: the accepted labels stay ({s3['config']['target_species']!r})")
            check(s3["status"] == "completed" and s3["outputs"] == {"selected_frames": "selected_frames.csv"},
                  f"{mode}: the finished run's status and outputs stay ({s3['status']!r}, {s3['outputs']})")
            check(not pm.rollback_record_paths(project_dir), f"{mode}: the record is removed")
        finally:
            pm._ACTIVE_CHANGES.clear()
            _done(project_dir)


def test_accepted_start_whose_record_cannot_be_removed():
    """Accepted, the record not removable: later Starts are not blocked and the reopen keeps PA."""
    real_end, real_accept = pm.end_settings_change, pm.accept_settings_change

    def read_only(*args, **kwargs):
        """Fail as a folder remounted read only does."""
        raise OSError(30, "Read-only file system")

    def accept(step, *args, **kwargs):
        """Accept the launch the way run_cli_stage does."""
        return _accept_like_runner(step, ACCEPTED_PID)
    for broken in (("end_settings_change",), ("end_settings_change", "accept_settings_change")):
        what = " and ".join(broken)
        client, project_dir = make_project()
        try:
            for name in broken:
                setattr(pm, name, read_only)
            try:
                r = _with_runner(accept, lambda: _start_with_new_labels(client))
            finally:
                pm.end_settings_change, pm.accept_settings_change = real_end, real_accept
            check(r.status_code == 200, f"{what}: the Start is accepted (got {r.status_code} {r.get_json()})")
            check(pm.rollback_record_paths(project_dir), f"{what}: the record could not be removed")
            appmod.runner.processes.pop(3, None)
            r2 = _with_runner(_RefusingRunner(), lambda: client.post(
                "/api/step/6/run", json={"_revision": revision(), "config": {"include_classes": [0]}}))
            check(r2.status_code >= 400 and "interrupted" not in str(r2.get_json()),
                  f"{what}: the next Start is judged on its own ({r2.status_code} {r2.get_json()})")
            _finish_step3(project_dir)
            r3 = client.post("/api/project/open", json={"project_dir": project_dir})
            check(r3.status_code == 200, f"{what}: the project reopens ({r3.status_code})")
            check(served_labels(client) == REQUESTED_LABELS, f"{what}: the reopen keeps PA ({served_labels(client)!r})")
            check(appmod.current_project["steps"]["3"]["outputs"] == {"selected_frames": "selected_frames.csv"},
                  f"{what}: the run's outputs stay")
        finally:
            pm.end_settings_change, pm.accept_settings_change = real_end, real_accept
            appmod.runner.processes.pop(3, None)
            pm._ACTIVE_CHANGES.clear()
            pm._ACCEPTED_CHANGES.clear()
            _done(project_dir)


def test_open_restores_a_leftover_record_through_load_project():
    """A record left by a dead orchestrator is put back by load_project itself."""
    client, project_dir = make_project()
    try:
        path = Path(project_dir, "project.json")
        previous = path.read_bytes()
        pm.begin_settings_change(project_dir, previous, "3", {"target_species": REQUESTED_LABELS})
        pm.update_project_file(project_dir, lambda st: st["steps"]["3"]["config"].update(
            target_species=REQUESTED_LABELS))
        pm._ACTIVE_CHANGES.clear()  # as after a restart: no request in flight here
        state = pm.load_project(project_dir)
        check(state["steps"]["3"]["config"]["target_species"] == SAVED_LABELS, "load_project serves MC")
        check(not pm.rollback_record_paths(project_dir), "the record is removed")
    finally:
        pm._ACTIVE_CHANGES.clear()
        _done(project_dir)


def test_recovery_restores_only_what_the_start_wrote():
    """Recovery puts back the Start's own keys; later changes by others stay."""
    client, project_dir = make_project()
    try:
        previous = Path(project_dir, "project.json").read_bytes()
        pm.begin_settings_change(project_dir, previous, "3", {"target_species": REQUESTED_LABELS})

        def start_then_others(state):
            """The Start's write, then another process's changes."""
            state["steps"]["3"]["config"]["target_species"] = REQUESTED_LABELS
            state["steps"]["3"]["config"]["target_instances"] = 500
            state["steps"]["4"]["notes"] = "kept"
            state["name"] = "renamed by hand"
        pm.update_project_file(project_dir, start_then_others)
        pm._ACTIVE_CHANGES.clear()
        check(pm.recover_settings_change(project_dir) == pm.RECOVERY_RESTORED, "the record is applied")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["steps"]["3"]["config"]["target_species"] == SAVED_LABELS, "the labels are MC again")
        check(on_disk["steps"]["3"]["config"]["target_instances"] == 500, "another key of the step stays")
        check(on_disk["steps"]["4"].get("notes") == "kept", "another step stays")
        check(on_disk["name"] == "renamed by hand", "a hand rename stays")
    finally:
        pm._ACTIVE_CHANGES.clear()
        _done(project_dir)


def test_rollback_record_rules():
    """In flight and unreadable records are left alone and never block a Start; bad input is refused."""
    client, project_dir = make_project()
    try:
        previous = Path(project_dir, "project.json").read_bytes()
        record = Path(pm.begin_settings_change(project_dir, previous, "3", {"target_species": "SS"}))
        check(pm.recover_settings_change(project_dir) == pm.RECOVERY_IN_FLIGHT,
              "a request in flight in this process is not undone")
        pm._ACTIVE_CHANGES.clear()
        meta = json.loads(record.read_text())
        meta["pid"] = os.getppid()
        record.write_text(json.dumps(meta), encoding="utf-8")
        check(pm.recover_settings_change(project_dir) == pm.RECOVERY_IN_FLIGHT,
              "a fresh record of another live process is left for it")
        record.write_bytes(b"\x00 not json")
        check(pm.recover_settings_change(project_dir) == pm.RECOVERY_UNREADABLE, "an unreadable record is named")
        check(record.read_bytes() == b"\x00 not json", "and left in place, never deleted")
        before, rev = tree_digest(project_dir), revision()
        r = _with_runner(_RefusingRunner(), lambda: _start_with_new_labels(client))
        check(r.status_code == 400 and r.get_json().get("settings_saved") is False,
              f"a Start beside a leftover record is judged on its own (got {r.status_code} {r.get_json()})")
        after = tree_digest(project_dir)
        moved = sorted(k for k in set(before) | set(after)
                       if before.get(k) != after.get(k))
        check(not moved and revision() == rev, f"and the refusal wrote nothing ({moved})")
        for bad in ((None, {}), ("text", {}), (previous, "settings"), (previous, None)):
            try:
                pm.begin_settings_change(project_dir, bad[0], "3", bad[1])
            except TypeError:
                continue
            raise AssertionError(f"begin_settings_change accepted {bad!r}")
    finally:
        pm._ACTIVE_CHANGES.clear()
        _done(project_dir)


def test_rename_during_a_refused_start_survives():
    """Another writer renames the project during a refused Start: the rename stays, MC is back."""
    client, project_dir = make_project()

    def rename_then_refuse(*args, **kwargs):
        """Another process renames the project, then the stage refuses."""
        pm.update_project_file(project_dir, lambda st: st.__setitem__("name", "renamed elsewhere"))
        return {"error": "refused", "http_status": 409}
    try:
        r = _with_runner(rename_then_refuse, lambda: _start_with_new_labels(client))
        check(r.status_code == 409 and r.get_json().get("settings_saved") is False, f"refused ({r.status_code})")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["name"] == "renamed elsewhere", f"the rename survives ({on_disk['name']!r})")
        check(on_disk["steps"]["3"]["config"]["target_species"] == SAVED_LABELS, "the labels are MC")
        check(not pm.rollback_record_paths(project_dir), "no record is left")
    finally:
        _done(project_dir)


def test_refused_start_leaves_no_new_step_folder():
    """A refused Start on a step whose folder is missing leaves no empty folder behind."""
    client, project_dir = make_project()
    try:
        step_dir = Path(appmod.current_project["steps"]["3"]["dir"])
        shutil.rmtree(step_dir)
        entries = sorted(os.listdir(project_dir))
        r = _with_runner(_RefusingRunner(), lambda: _start_with_new_labels(client))
        check(r.status_code == 400, f"refused ({r.status_code} {r.get_json()})")
        check(sorted(os.listdir(project_dir)) == entries, f"no new entry: {sorted(os.listdir(project_dir))}")
    finally:
        _done(project_dir)


def test_refine_exception_keeps_its_settings():
    """Refine raises inside the seeding: the seeding settings stay as they were."""
    client, project_dir = make_project()
    prior = {"predictions_dir": "/earlier"}
    appmod.step4loop_cfg = dict(prior)
    real_makedirs = appmod.os.makedirs

    def no_export(path, *args, **kwargs):
        """Refuse to make the annotator's export folder."""
        if "step4test" in str(path):
            raise PermissionError(13, "Permission denied", str(path))
        return real_makedirs(path, *args, **kwargs)
    try:
        run_dir = Path(appmod.current_project["steps"]["8"]["dir"], "run1")
        run_dir.mkdir(parents=True)
        (run_dir / "predictions.json").write_text("{}", encoding="utf-8")
        split = Path(appmod.current_project["steps"]["6"]["dir"], "dataset")
        split.mkdir(parents=True)
        (split / "split_manifest.json").write_text("{}", encoding="utf-8")
        appmod.os.makedirs = no_export
        try:
            try:
                client.post("/api/step/step4loop/run", json={"config": {"predictions_dir": str(run_dir)}})
            except PermissionError:
                pass  # the test client re-raises a route exception; the settings are what matter
        finally:
            appmod.os.makedirs = real_makedirs
        check(appmod.step4loop_cfg == prior, f"the seeding settings are unchanged ({appmod.step4loop_cfg})")
    finally:
        appmod.os.makedirs = real_makedirs
        appmod.step4loop_cfg = {}
        _done(project_dir)


def test_refused_start_keeps_another_writers_access_stamp():
    """Another process stamps project.json after the window opened it; a refused Start keeps the stamp, byte for byte."""
    cases = ((3, {"target_species": REQUESTED_LABELS}), (6, {"include_classes": [0]}),
             (4, {"notes": "route"}), (5, {"notes": "segment"}), (2, {"notes": "recode"}),
             (7, {"notes": "evaluate"}), (8, {"notes": "infer"}))
    for step, config in cases:
        client, project_dir = make_project()
        try:
            pm.update_project_file(project_dir, lambda st: st.setdefault("access_log", []).append(
                {"initials": "AT", "action": "open"}))
            path = Path(project_dir, "project.json")
            before = path.read_bytes()
            r = _with_runner(_RefusingRunner(), lambda: client.post(
                f"/api/step/{step}/run", json={"_revision": revision(), "config": config}))
            body = r.get_json() or {}
            check(r.status_code >= 400 and body.get("settings_saved") is False,
                  f"step {step}: the Start is refused unsaved ({r.status_code} {body})")
            on_disk = json.loads(path.read_text())
            check(on_disk.get("access_log") == [{"initials": "AT", "action": "open"}],
                  f"step {step}: the other process's access stamp survives ({on_disk.get('access_log')})")
            check(path.read_bytes() == before, f"step {step}: project.json is byte for byte as before the press")
        finally:
            _done(project_dir)


def test_refused_refine_seeding_keeps_its_settings():
    """Refine with a missing predictions folder: the seeding settings stay as they were."""
    client, project_dir = make_project()
    prior = {"predictions_dir": "/earlier", "conf_min": 0.5}
    appmod.step4loop_cfg = dict(prior)
    try:
        r = client.post("/api/step/step4loop/run",
                        json={"config": {"predictions_dir": os.path.join(project_dir, "absent")}})
        check(r.status_code == appmod.HTTP_BAD_REQUEST, f"refused (got {r.status_code} {r.get_json()})")
        check(appmod.step4loop_cfg == prior, f"the seeding settings are unchanged ({appmod.step4loop_cfg})")
    finally:
        appmod.step4loop_cfg = {}
        _done(project_dir)


# ── every pre-launch refusal is decided before project.json is written ─────

def _gpu_refused(*args, **kwargs):
    """What the GPU right-of-way gate answers while a higher tier holds the cards."""
    return {"decision": "refused", "message": "A Metashape run holds every card."}


def test_gpu_gate_refusal_is_decided_before_any_write():
    """Point fetch (a GPU stage) refused by the GPU gate: project.json is never written."""
    import stage_runner
    client, project_dir = make_project()
    real_check = stage_runner.gpu_claim.check
    try:
        before, rev = tree_digest(project_dir), revision()
        stage_runner.gpu_claim.check = _gpu_refused
        try:
            with _WriteWatch(project_dir) as watch:
                r = client.post("/api/step/4/run",
                                json={"_revision": rev, "config": {"review_batch_size": "20"}})
        finally:
            stage_runner.gpu_claim.check = real_check
        body = r.get_json() or {}
        check(r.status_code == appmod.HTTP_CONFLICT and body.get(stage_runner.GPU_REFUSED_KEY),
              f"the GPU gate refuses (got {r.status_code} {body})")
        check(body.get("settings_saved") is False, f"nothing was saved ({body})")
        watch.assert_never_written("GPU gate refusal")
        assert_unchanged(client, project_dir, before, rev, "GPU gate refusal")
    finally:
        stage_runner.gpu_claim.check = real_check
        _done(project_dir)


def test_runner_busy_refusal_is_decided_before_any_write():
    """The runner finds the step's process alive after the in-memory checks passed: nothing is written."""
    client, project_dir = make_project()
    real_is_running = appmod.runner.is_running
    try:
        before, rev = tree_digest(project_dir), revision()
        appmod.runner.processes[3] = _FakeProcess()
        appmod.runner.is_running = lambda step: False  # the in-memory probe misses it
        try:
            with _WriteWatch(project_dir) as watch:
                r = _start_with_new_labels(client)
        finally:
            appmod.runner.is_running = real_is_running
        body = r.get_json() or {}
        check(r.status_code == appmod.HTTP_CONFLICT and body.get("busy"),
              f"the runner refuses as busy (got {r.status_code} {body})")
        check(body.get("settings_saved") is False, f"nothing was saved ({body})")
        watch.assert_never_written("runner busy refusal")
        assert_unchanged(client, project_dir, before, rev, "runner busy refusal")
    finally:
        appmod.runner.is_running = real_is_running
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


def test_each_steps_own_precondition_refusal_writes_nothing():
    """Train, Evaluate and Inference refuse on their own checks: project.json is never written."""
    cases = ((6, {"task": "not-a-task"}, appmod.HTTP_BAD_REQUEST),
             (7, {"run_dir": ""}, appmod.HTTP_BAD_REQUEST),
             (8, {"run_dir": ""}, None),
             (3, {"target_species": REQUESTED_LABELS}, appmod.HTTP_BAD_REQUEST))
    for step, config, status in cases:
        client, project_dir = make_project()
        try:
            before, rev = tree_digest(project_dir), revision()
            with _WriteWatch(project_dir) as watch:
                r = _with_runner(_RefusingRunner(), lambda: client.post(
                    f"/api/step/{step}/run", json={"_revision": rev, "config": config}))
            body = r.get_json() or {}
            check(r.status_code >= 400 and (status is None or r.status_code == status),
                  f"step {step}: refused (got {r.status_code} {body})")
            check(body.get("settings_saved") is False, f"step {step}: nothing was saved ({body})")
            watch.assert_never_written(f"step {step} precondition refusal")
            assert_unchanged(client, project_dir, before, rev, f"step {step} precondition refusal")
        finally:
            _done(project_dir)


# ── Choose Images: the prepared prior_screening_input.json ────────────────

PRIOR_SCREENING_EARLIER = b'{\n  "IMG_earlier": [\n    "MC"\n  ]\n}'


def _screened(*args, **kwargs):
    """A screening matrix that names one frame screened elsewhere."""
    return {"IMG_x": ["PA"]}


def _with_screening(body):
    """Run body() with the screening matrix answering _screened."""
    real = appmod._screening.screened_by_stem
    appmod._screening.screened_by_stem = _screened
    try:
        return body()
    finally:
        appmod._screening.screened_by_stem = real


def _prior_file(project_dir, present):
    """Make Step 3's prepared file present with earlier bytes, or absent; its path."""
    path = Path(project_dir, PRIOR_SCREENING_REL)
    if present:
        path.write_bytes(PRIOR_SCREENING_EARLIER)
    elif path.exists():
        path.unlink()
    return path


def test_refused_choose_images_leaves_prior_screening_input_as_it_was():
    """Choose Images refused, with the prepared file absent and then present: it stays absent or byte for byte."""
    for present in (False, True):
        client, project_dir = make_project()
        try:
            path = _prior_file(project_dir, present)
            stamp = (path.stat().st_ino, path.stat().st_mtime_ns) if present else None
            before, rev = tree_digest(project_dir), revision()
            r = _with_screening(lambda: _with_runner(_RefusingRunner(), lambda: _start_with_new_labels(client)))
            what = f"prepared file {'present' if present else 'absent'}"
            check(r.status_code == 400, f"{what}: refused (got {r.status_code} {r.get_json()})")
            if present:
                check(path.read_bytes() == PRIOR_SCREENING_EARLIER, f"{what}: the bytes are unchanged")
                check((path.stat().st_ino, path.stat().st_mtime_ns) == stamp, f"{what}: never rewritten")
            else:
                check(not path.exists(), f"{what}: the file was not added")
            assert_unchanged(client, project_dir, before, rev, what)
        finally:
            _done(project_dir)


def test_bare_choose_images_start_refused_leaves_prior_screening_input():
    """A Start with no settings refused by the stage leaves the prepared file absent."""
    client, project_dir = make_project()
    try:
        path = _prior_file(project_dir, False)
        r = _with_screening(lambda: _with_runner(_RefusingRunner(), lambda: client.post("/api/step/3/run")))
        check(r.status_code == 400, f"refused (got {r.status_code} {r.get_json()})")
        check(not path.exists(), "the file was not added")
    finally:
        _done(project_dir)


def test_accepted_choose_images_writes_settings_and_file_before_the_spawn():
    """An accepted Start writes PA and the prepared file before its process is spawned."""
    client, project_dir = make_project()
    seen = {}

    def spawn(*args, **kwargs):
        """Record what is on disk at the moment of the spawn."""
        seen["labels"] = json.loads(Path(project_dir, "project.json").read_text())[
            "steps"]["3"]["config"]["target_species"]
        prior = Path(project_dir, PRIOR_SCREENING_REL)
        seen["prior"] = json.loads(prior.read_text()) if prior.exists() else None
        return _FakeProcess()
    try:
        r = _with_screening(lambda: _with_popen(spawn, lambda: _start_with_new_labels(client)))
        check(r.status_code == 200, f"accepted (got {r.status_code} {r.get_json()})")
        check(seen.get("labels") == REQUESTED_LABELS, f"PA was on disk at the spawn ({seen})")
        check(seen.get("prior") == {"IMG_x": ["PA"]}, f"the prepared file was on disk at the spawn ({seen})")
        check(not pm.rollback_record_paths(project_dir), "the record is removed once accepted")
    finally:
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


def test_spawn_that_raises_after_acceptance_is_rolled_back():
    """Accepted, then the spawn raises: project.json and the prepared file are put back byte for byte."""
    for present in (False, True):
        client, project_dir = make_project()
        seen = {}

        def broken_spawn(*args, **kwargs):
            """Record what acceptance wrote, then fail as a missing interpreter does."""
            seen["labels"] = json.loads(Path(project_dir, "project.json").read_text())[
                "steps"]["3"]["config"]["target_species"]
            raise FileNotFoundError(2, "No such file or directory", "python3")
        try:
            path = _prior_file(project_dir, present)
            before, rev = tree_digest(project_dir), revision()
            r = _with_screening(lambda: _with_popen(broken_spawn, lambda: _start_with_new_labels(client)))
            what = f"spawn raises, prepared file {'present' if present else 'absent'}"
            _check_refused_and_unchanged(client, project_dir, before, rev, r, what, appmod.HTTP_SERVER_ERROR)
            check(seen.get("labels") == REQUESTED_LABELS, f"{what}: acceptance had written PA ({seen})")
            if present:
                check(path.read_bytes() == PRIOR_SCREENING_EARLIER, f"{what}: earlier bytes back")
            else:
                check(not path.exists(), f"{what}: the added file is removed")
        finally:
            _done(project_dir)


def test_acceptance_write_that_fails_spawns_nothing():
    """The settings write at acceptance fails: nothing is spawned, 409, and nothing changes."""
    client, project_dir = make_project()
    real_replace = pm.os.replace
    spawned = []

    def broken(src, dst):
        """A rename that fails as a full disk does."""
        raise OSError(28, "No space left on device")
    try:
        path = _prior_file(project_dir, False)
        before, rev = tree_digest(project_dir), revision()
        pm.os.replace = broken
        try:
            r = _with_screening(lambda: _with_popen(lambda *a, **k: spawned.append(a) or _FakeProcess(),
                                                    lambda: _start_with_new_labels(client)))
        finally:
            pm.os.replace = real_replace
        _check_refused_and_unchanged(client, project_dir, before, rev, r, "acceptance write fails",
                                     appmod.HTTP_CONFLICT)
        check(not spawned, "no process was spawned")
        check(not path.exists(), "the prepared file was not written")
    finally:
        pm.os.replace = real_replace
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


def test_two_starts_at_once():
    """Two Starts from one revision at the same moment: one is saved and runs, the other writes nothing."""
    client, project_dir = make_project()
    rev = revision()
    gate = threading.Barrier(2)
    answers = {}
    records = []
    real_begin = pm.begin_settings_change

    def counted_begin(*args, **kwargs):
        """Count every rollback record a Start writes."""
        records.append(args[2])
        return real_begin(*args, **kwargs)

    def press(labels):
        """Press Start with labels from a second window."""
        other = client.application.test_client()
        gate.wait()
        r = other.post("/api/step/3/run", json={"_revision": rev, "config": {"target_species": labels}})
        answers[labels] = (r.status_code, r.get_json() or {})
    try:
        pm.begin_settings_change = counted_begin
        subprocess.Popen = lambda *a, **k: _FakeProcess()
        threads = [threading.Thread(target=press, args=(labels,)) for labels in ("PA", "SS")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        subprocess.Popen = _NO_POPEN
        statuses = sorted(code for code, _ in answers.values())
        check(statuses == [200, appmod.HTTP_CONFLICT], f"one is accepted, one refused ({answers})")
        winner = next(k for k, (code, _) in answers.items() if code == 200)
        loser = next(k for k, (code, _) in answers.items() if code != 200)
        check(answers[loser][1].get("settings_saved") is False, f"the refused one saved nothing ({answers})")
        on_disk = json.loads(Path(project_dir, "project.json").read_text())
        check(on_disk["steps"]["3"]["config"]["target_species"] == winner, f"the winner's labels are saved ({on_disk['steps']['3']['config']})")
        check(len(records) == 1, f"only the accepted Start wrote a rollback record ({records})")
        check(not pm.rollback_record_paths(project_dir), "no record is left")
    finally:
        subprocess.Popen = _NO_POPEN
        pm.begin_settings_change = real_begin
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


def test_runner_acceptance_hook_refuses_the_spawn():
    """StageRunner asks before_spawn after its own checks: a refusal or a raise spawns nothing."""
    import stage_runner
    spawned = []
    fresh = stage_runner.StageRunner()
    fresh.gpu_stages = {"8": "vega"}
    real_check, real_claim = stage_runner.gpu_claim.check, stage_runner.gpu_claim.claim

    def raises(step):
        """A hook that fails outright."""
        raise OSError(28, "No space left on device")
    try:
        stage_runner.gpu_claim.check = lambda *a, **k: {"decision": "granted"}
        stage_runner.gpu_claim.claim = lambda *a, **k: {"decision": "unregistered"}
        subprocess.Popen = lambda *a, **k: spawned.append(a) or _FakeProcess()
        for hook, what in ((lambda step: {"error": "not now", "http_status": 409}, "refuses"),
                           (raises, "raises")):
            fresh.before_spawn = hook
            r = fresh.run_cli_stage(8, ["python3", "x.py"], cwd=_TMP_ROOT)
            check("error" in r and not spawned, f"a hook that {what} spawns nothing ({r}, {spawned})")
            check(8 not in fresh._gpu_answers, f"a hook that {what} drops the GPU answer")
            r = fresh.run_flask_stage(8, ["python3", "x.py"], 5999, cwd=_TMP_ROOT)
            check("error" in r and not spawned and 8 not in fresh.ports,
                  f"a Flask stage whose hook {what} spawns nothing ({r})")
        fresh.before_spawn = None
        r = fresh.run_cli_stage(8, ["python3", "x.py"], cwd=_TMP_ROOT)
        check(r.get("pid") == 4242 and len(spawned) == 1, f"no hook: the stage spawns ({r})")
    finally:
        fresh.processes.clear()  # its atexit kill_all must find no stand-in process
        stage_runner.gpu_claim.check, stage_runner.gpu_claim.claim = real_check, real_claim
        subprocess.Popen = _NO_POPEN


# ── Evaluate and Inference: the output folder is made only at acceptance ──

def tree_entries(root):
    """Every folder and file under root, as relative paths (a refusal adds none)."""
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*"))


def _evaluate_fixture(project_dir):
    """A trained run of the project's own and its dataset; the run's folder."""
    step6 = Path(appmod.current_project["steps"]["6"]["dir"])
    run_dir = step6 / "runs" / "r1"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"weights")
    (step6 / "dataset").mkdir()
    return str(run_dir)


def _with_step8_python(body):
    """Run body() with Inference's interpreter set to one that exists."""
    real = appmod.PYTHON_PATHS.get(8)
    appmod.PYTHON_PATHS[8] = sys.executable
    try:
        return body()
    finally:
        if real is None:
            appmod.PYTHON_PATHS.pop(8, None)
        else:
            appmod.PYTHON_PATHS[8] = real


def _with_gpu_answer(answer, body):
    """Run body() with the GPU right-of-way gate answering answer."""
    import stage_runner
    real = stage_runner.gpu_claim.check
    stage_runner.gpu_claim.check = lambda *a, **k: answer
    try:
        return body()
    finally:
        stage_runner.gpu_claim.check = real


def test_refused_evaluate_and_inference_make_no_output_folder():
    """Evaluate and Inference refused after their own checks or at the GPU gate: no folder, no file, no write."""
    granted_gate = {"decision": "granted"}
    refused_gate = {"decision": "refused", "message": "A Metashape run holds every card."}
    cases = (("evaluate, bad image size", 7, lambda run, src: {"run_dir": run, "imgsz": "abc"},
              granted_gate, appmod.HTTP_BAD_REQUEST),
             ("evaluate, GPU gate", 7, lambda run, src: {"run_dir": run}, refused_gate, appmod.HTTP_CONFLICT),
             ("inference, no source folder", 8, lambda run, src: {"run_dir": run, "source_type": "dir"},
              granted_gate, appmod.HTTP_SERVER_ERROR),
             ("inference, GPU gate", 8, lambda run, src: {"run_dir": run, "source_type": "dir", "source_dir": src},
              refused_gate, appmod.HTTP_CONFLICT))
    for what, step, config, gate, status in cases:
        client, project_dir = make_project()
        try:
            run_dir = _evaluate_fixture(project_dir)
            entries, before, rev = tree_entries(project_dir), tree_digest(project_dir), revision()
            with _WriteWatch(project_dir) as watch:
                r = _with_gpu_answer(gate, lambda: _with_step8_python(lambda: client.post(
                    f"/api/step/{step}/run",
                    json={"_revision": rev, "config": config(run_dir, project_dir)})))
            body = r.get_json() or {}
            check(r.status_code == status, f"{what}: refused with {status} (got {r.status_code} {body})")
            check(body.get("settings_saved") is False, f"{what}: nothing was saved ({body})")
            check(tree_entries(project_dir) == entries,
                  f"{what}: folders added {sorted(set(tree_entries(project_dir)) - set(entries))}")
            watch.assert_never_written(what)
            assert_unchanged(client, project_dir, before, rev, what)
        finally:
            appmod.runner.processes.pop(step, None)
            _done(project_dir)


def test_inference_spawn_that_raises_removes_the_folder_it_made():
    """Inference accepted, then the spawn raises: the output folder it made is gone, the project as it was."""
    client, project_dir = make_project()
    seen = {}

    def broken_spawn(*args, **kwargs):
        """Record the folders at the spawn, then fail as a missing interpreter does."""
        seen["entries"] = tree_entries(project_dir)
        raise FileNotFoundError(2, "No such file or directory", "python3")
    try:
        run_dir = _evaluate_fixture(project_dir)
        entries, before, rev = tree_entries(project_dir), tree_digest(project_dir), revision()
        config = {"run_dir": run_dir, "source_type": "dir", "source_dir": project_dir}
        r = _with_gpu_answer({"decision": "granted"}, lambda: _with_step8_python(lambda: _with_popen(
            broken_spawn, lambda: client.post("/api/step/8/run", json={"_revision": rev, "config": config}))))
        _check_refused_and_unchanged(client, project_dir, before, rev, r, "inference spawn raises",
                                     appmod.HTTP_SERVER_ERROR)
        made = sorted(set(seen.get("entries", [])) - set(entries))
        check(any(m.startswith("step8_") and "infer_" in m for m in made),
              f"the output folder existed at the spawn ({made})")
        check(tree_entries(project_dir) == entries,
              f"the folder is removed ({sorted(set(tree_entries(project_dir)) - set(entries))})")
    finally:
        appmod.runner.processes.pop(8, None)
        _done(project_dir)


# ── a Start with no settings: refused, it writes nothing either ───────────

def test_bare_start_refusals_write_nothing():
    """Starts with no settings, as the Coral Intel driver sends them, refused three ways: nothing written."""
    import stage_runner
    cases = ("point fetch at the GPU gate", "choose images by its stage", "choose images as busy")
    for what in cases:
        client, project_dir = make_project()
        real_check, real_is_running = stage_runner.gpu_claim.check, appmod.runner.is_running
        try:
            entries, before, rev = tree_entries(project_dir), tree_digest(project_dir), revision()
            with _WriteWatch(project_dir) as watch:
                if what.startswith("point fetch"):
                    stage_runner.gpu_claim.check = _gpu_refused
                    r = client.post("/api/step/4/run", json={"_revision": rev})
                elif what.endswith("stage"):
                    r = _with_screening(lambda: _with_runner(_RefusingRunner(), lambda: client.post(
                        "/api/step/3/run", json={"_revision": rev})))
                else:
                    appmod.runner.processes[3] = _FakeProcess()
                    appmod.runner.is_running = lambda step: False
                    r = _with_screening(lambda: client.post("/api/step/3/run"))
            check(r.status_code >= 400, f"{what}: refused (got {r.status_code} {r.get_json()})")
            watch.assert_never_written(what)
            check(tree_entries(project_dir) == entries, f"{what}: folders or files added")
            assert_unchanged(client, project_dir, before, rev, what)
        finally:
            stage_runner.gpu_claim.check, appmod.runner.is_running = real_check, real_is_running
            appmod.runner.processes.pop(3, None)
            _done(project_dir)


def test_accepted_bare_start_records_its_launch():
    """A Start with no settings that is accepted still records its launch stamp, before the spawn."""
    client, project_dir = make_project(step_status="pending")
    seen = {}

    def accept(step, cmd, cwd=None, env_extra=None):
        """Accept like the runner, then read what is on disk at the spawn."""
        refusal = _accept_like_runner(step)
        seen["status"] = json.loads(Path(project_dir, "project.json").read_text())["steps"]["3"]["status"]
        return refusal
    try:
        r = _with_runner(accept, lambda: client.post("/api/step/3/run", json={"_revision": revision()}))
        check(r.status_code == 200, f"accepted (got {r.status_code} {r.get_json()})")
        check(seen.get("status") == "running", f"the launch stamp was on disk at the spawn ({seen})")
        check(not pm.rollback_record_paths(project_dir), "the record is removed")
    finally:
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


# ── a stop after acceptance: the reopen undoes every prepared change ──────

def _recover_after_kill(project_dir, mode, what):
    """Run the killed child, check its record, then recover as a reopen does."""
    _run_killed_child(project_dir, mode)
    records = pm.rollback_record_paths(project_dir)
    check(len(records) == 1, f"{what}: one record survived the kill ({records})")
    pm._ACTIVE_CHANGES.clear()
    check(pm.recover_settings_change(project_dir) == pm.RECOVERY_RESTORED, f"{what}: the reopen restores")
    check(not pm.rollback_record_paths(project_dir), f"{what}: the record is removed")


def test_stop_after_acceptance_undoes_the_prepared_file():
    """Killed after the prior screening file is written, or before: the reopen puts it back, absent or byte for byte."""
    for mode in (KILL_PREPARED_FILE, KILL_BEFORE_FILE_WRITE):
        for present in (False, True):
            client, project_dir = make_project()
            what = f"{mode}, file {'present' if present else 'absent'}"
            try:
                path = _prior_file(project_dir, present)
                entries, before = tree_entries(project_dir), tree_digest(project_dir)
                _recover_after_kill(project_dir, mode, what)
                check(tree_entries(project_dir) == entries,
                      f"{what}: entries differ {sorted(set(tree_entries(project_dir)) ^ set(entries))}")
                after = tree_digest(project_dir)
                check(after == before, f"{what}: files differ {sorted(k for k in before if before[k] != after.get(k))}")
                if present:
                    check(path.read_bytes() == PRIOR_SCREENING_EARLIER, f"{what}: the earlier bytes are back")
            finally:
                pm._ACTIVE_CHANGES.clear()
                _done(project_dir)


def test_stop_after_acceptance_removes_the_output_folder():
    """Inference killed after its output folder is made: the reopen removes the folder and puts project.json back."""
    client, project_dir = make_project()
    try:
        _evaluate_fixture(project_dir)
        entries, before = tree_entries(project_dir), tree_digest(project_dir)
        _recover_after_kill(project_dir, KILL_PREPARED_FOLDER, "inference folder")
        check(tree_entries(project_dir) == entries,
              f"the folder is gone ({sorted(set(tree_entries(project_dir)) ^ set(entries))})")
        check(tree_digest(project_dir) == before, "every file is as before")
    finally:
        pm._ACTIVE_CHANGES.clear()
        _done(project_dir)


# ── the undo of a box dataset swap, from every point a stop can leave ─────

def _swap_fixture():
    """A step folder with an earlier dataset and a staged build; (folder, final, staged, aside)."""
    root = Path(tempfile.mkdtemp(dir=_TMP_ROOT))
    final, staged, aside = root / "dataset", root / ".dataset_build_x", root / ".dataset_old_y"
    for folder, names in ((final, ("a.jpg", "a.txt")), (staged, ("b.jpg", "b.txt"))):
        (folder / "train").mkdir(parents=True)
        for name in names:
            (folder / "train" / name).write_bytes(name.encode() * 3)
    return root, str(final), str(staged), str(aside)


def _folder_state(root):
    """Every folder and file under root: files by bytes and inode."""
    out = {}
    for path in sorted(Path(root).rglob("*")):
        rel = str(path.relative_to(root))
        out[rel] = (path.read_bytes(), path.stat().st_ino) if path.is_file() else "folder"
    return out


def test_dataset_swap_undo_from_every_stop():
    """Each state a stop can leave mid swap is undone to the earlier dataset, the same files; twice is the same."""
    def nothing_done(final, staged, aside):
        """The stop came before the swap."""

    def aside_made(final, staged, aside):
        """The stop came after the aside folder was made."""
        os.mkdir(aside)

    def old_moved_aside(final, staged, aside):
        """The stop came after the earlier dataset was moved aside."""
        os.mkdir(aside)
        os.rename(final, os.path.join(aside, "dataset"))

    def swapped(final, staged, aside):
        """The stop came after the build was moved in."""
        old_moved_aside(final, staged, aside)
        os.rename(staged, final)
    for stop in (nothing_done, aside_made, old_moved_aside, swapped):
        root, final, staged, aside = _swap_fixture()
        try:
            earlier = _folder_state(final)
            entry = {"kind": "dataset", "final": final, "staged": staged, "aside": aside, "had_previous": True}
            stop(final, staged, aside)
            for attempt in (1, 2):
                errors = pm.undo_prepared_changes([entry])
                check(not errors, f"{stop.__name__}, attempt {attempt}: no error ({errors})")
                check(_folder_state(final) == earlier, f"{stop.__name__}, attempt {attempt}: the earlier dataset is back")
                check(sorted(os.listdir(root)) == ["dataset"], f"{stop.__name__}: nothing else is left ({os.listdir(root)})")
        finally:
            shutil.rmtree(root, ignore_errors=True)


def test_dataset_swap_undo_with_no_earlier_dataset():
    """No earlier dataset: before or after the build moved in, the undo leaves no dataset and no build."""
    for moved in (False, True):
        root, final, staged, aside = _swap_fixture()
        try:
            shutil.rmtree(final)
            if moved:
                os.rename(staged, final)
            entry = {"kind": "dataset", "final": final, "staged": staged, "aside": aside, "had_previous": False}
            for attempt in (1, 2):
                check(not pm.undo_prepared_changes([entry]), f"moved {moved}, attempt {attempt}: no error")
                check(not os.listdir(root), f"moved {moved}: the folder is empty again ({os.listdir(root)})")
        finally:
            shutil.rmtree(root, ignore_errors=True)


def test_dataset_swap_undo_whose_build_removal_fails_keeps_the_dataset():
    """The unused build cannot be removed: the earlier dataset is still back in place, the build left as a stray folder."""
    root, final, staged, aside = _swap_fixture()
    real_rmtree = pm.shutil.rmtree

    def busy(path, *args, **kwargs):
        """Fail as a busy file does."""
        raise OSError(16, "Device or resource busy", str(path))
    try:
        earlier = _folder_state(final)
        os.mkdir(aside)
        os.rename(final, os.path.join(aside, "dataset"))
        os.rename(staged, final)
        pm.shutil.rmtree = busy
        try:
            errors = pm.undo_prepared_changes([{"kind": "dataset", "final": final, "staged": staged,
                                                "aside": aside, "had_previous": True}])
        finally:
            pm.shutil.rmtree = real_rmtree
        check(errors and "busy" in errors[0], f"the failed removal is reported ({errors})")
        check(_folder_state(final) == earlier, "the earlier dataset is in place, the same files")
        check(os.path.isdir(staged), "the unused build is left beside it, never in its place")
    finally:
        pm.shutil.rmtree = real_rmtree
        shutil.rmtree(root, ignore_errors=True)


def test_spawn_marks_the_record_accepted_at_once():
    """The moment the process exists, the Start's record is marked accepted, so a stop then undoes nothing."""
    client, project_dir = make_project()
    seen = {}
    real_claim = appmod.runner._gpu_claim_after_spawn

    def after_spawn(step, pid):
        """Read the records right after the spawn, as a stop there would leave them."""
        seen["records"] = [os.path.basename(p) for p in pm.rollback_record_paths(project_dir)]
        return real_claim(step, pid)
    try:
        appmod.runner._gpu_claim_after_spawn = after_spawn
        r = _with_screening(lambda: _with_popen(lambda *a, **k: _FakeProcess(),
                                                lambda: _start_with_new_labels(client)))
        check(r.status_code == 200, f"accepted (got {r.status_code} {r.get_json()})")
        records = seen.get("records") or []
        check(len(records) == 1 and records[0].endswith(pm.ROLLBACK_ACCEPTED_SUFFIX),
              f"the record was marked accepted at the spawn ({records})")
        check(not pm.rollback_record_paths(project_dir), "and removed once the Start was answered")
    finally:
        appmod.runner._gpu_claim_after_spawn = real_claim
        appmod.runner.processes.pop(3, None)
        _done(project_dir)


def main():
    """Run every test, print a summary and return the process exit code."""
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for fn in tests:
        run(fn)
    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed.")
    if failed:
        print("\nFAILURES:")
        for name, _ok, detail in failed:
            print(f"--- {name} ---\n{detail}")
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == KILL_CHILD_FLAG:
        _killed_start(sys.argv[3], sys.argv[2])
    sys.exit(main())
