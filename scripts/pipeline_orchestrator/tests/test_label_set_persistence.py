"""A refused label set change leaves every saved file byte for byte as it was.

No-pytest harness: run with env/bin/python <this file>.

The label set of a VEGA project is Step 3's target labels (target_species in
project.json; the first code is class 0) and, once annotation has produced an
export, the export's class_map.json. Every test below starts from a made-up
project in a temporary folder whose saved label set is MC, asks for a change
through one of the server's interfaces, makes that request fail, and compares
the SHA-256 of every file in the project before and after. It also checks the
configuration the annotator would be launched with (GET /api/project/state).

Covers:
  start press      - POST /api/step/<n>/run carrying the panel settings saves
                     them and runs in one request; when the run is refused the
                     project is byte for byte unchanged and the in-memory
                     project still holds MC.
  annotation lock  - once the export holds class_map.json, data.yaml or label
                     files, a change of target labels is refused before any
                     write, including a reorder that would change what class 0
                     means.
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
# Files a stage prepares for itself in its own step folder before its launch
# is refused. They are rebuilt on every press and are not the label set, so a
# refusal may leave one behind; every file that existed before must still be
# byte for byte the same.
STAGE_PREPARED_FILES = {"step3_chooseImages/prior_screening_input.json"}


class _FakeCompleted:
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
    added = sorted(set(after) - set(before) - STAGE_PREPARED_FILES)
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


# ── start press: settings and run in one request ───────────────────────────

def test_refused_start_with_new_labels_changes_nothing():
    """Start on Choose Images with PA, refused by the stage: MC stays, byte for byte."""
    client, project_dir = make_project()
    try:
        before, rev = tree_digest(project_dir), revision()
        fake = _RefusingRunner()
        r = _with_runner(fake, lambda: client.post(
            "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 400, f"the refusal answers 400 (got {r.status_code} {r.get_json()})")
        check(fake.calls == 1, "the stage was asked once, with the new labels in place")
        assert_unchanged(client, project_dir, before, rev, "refused Start on step 3")
    finally:
        _done(project_dir)


def test_refused_start_saw_the_requested_labels():
    """The refused stage was launched with PA, so the refusal is about PA, then MC is put back."""
    client, project_dir = make_project()
    seen = {}

    def fake(step, cmd, cwd=None, env_extra=None):
        seen["species"] = cmd[cmd.index("--species") + 1]
        return {"error": "refused", "http_status": 409}
    try:
        rev = revision()
        r = _with_runner(fake, lambda: client.post(
            "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 409, f"refusal status (got {r.status_code})")
        check(seen.get("species") == REQUESTED_LABELS, f"the stage saw {seen.get('species')!r}")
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
            return {"pid": 4242}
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
    """class_map.json names MC as class 0: PA is refused before any write."""
    client, project_dir = make_project(class_map={"MC": 0})
    try:
        before, rev = tree_digest(project_dir), revision()
        r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
        check(r.status_code == 409, f"refused with 409 (got {r.status_code} {r.get_json()})")
        check("class" in r.get_json().get("error", "").lower(), f"the error names the class map: {r.get_json()}")
        assert_unchanged(client, project_dir, before, rev, "PUT PA over a class map")
    finally:
        _done(project_dir)


def test_reorder_that_moves_class_zero_is_refused():
    """MC, PA reordered to PA, MC would make PA class 0: refused, nothing written."""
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
        raise OSError(28, "No space left on device")
    try:
        before, rev = tree_digest(project_dir), revision()
        pm.os.replace = broken
        try:
            r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
            r2 = _with_runner(_RefusingRunner(), lambda: client.post(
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
            state["steps"]["3"]["config"]["target_species"] = "SS"
        pm.update_project_file(project_dir, other)
        theirs = Path(project_dir, "project.json").read_bytes()
        r = client.put("/api/project/config/3", json={"_revision": rev, "target_species": REQUESTED_LABELS})
        check(r.status_code == 409, f"refused (got {r.status_code} {r.get_json()})")
        r = _with_runner(_RefusingRunner(), lambda: client.post(
            "/api/step/3/run", json={"_revision": rev, "config": {"target_species": REQUESTED_LABELS}}))
        check(r.status_code == 409, f"Start refused (got {r.status_code} {r.get_json()})")
        check(Path(project_dir, "project.json").read_bytes() == theirs, "the other process's bytes stay")
    finally:
        _done(project_dir)


def test_rollback_keeps_a_change_another_writer_made_meanwhile():
    """Between the refused request's write and its rollback another process stamped
    project.json: the rollback undoes only the refused step and keeps the stamp."""
    client, project_dir = make_project()
    try:
        previous = pm.read_project_bytes(project_dir)

        def ours(state):
            state["steps"]["3"]["config"]["target_species"] = REQUESTED_LABELS
            state["steps"]["3"]["status"] = "error"

        def theirs(state):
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


def test_rollback_restores_exact_bytes_and_refuses_bad_input():
    """roll_back_project_file writes the earlier bytes exactly, and refuses what is not a project."""
    client, project_dir = make_project()
    try:
        path = Path(project_dir, "project.json")
        # Unusual but valid formatting: a rollback must not re-serialise it.
        odd = path.read_bytes().replace(b"\n", b"\r\n") + b"\n\n"
        path.write_bytes(odd)

        def change(state):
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
        def poll(self):
            return None
    try:
        rev = revision()

        def started_then_failed(step, cmd, cwd=None, env_extra=None):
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
    sys.exit(main())
