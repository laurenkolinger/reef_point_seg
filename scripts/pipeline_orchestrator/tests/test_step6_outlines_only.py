"""Task C: "Train only on images with outlines" (D1-D12, plan
docs/superpowers/plans/2026-11-06-vega-train-outlines-only.md).

No pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_step6_outlines_only.py

Covers:
  LAUNCH   _launch_step6 validates cfg["outlines_only"] before anything is
           written (D12), forwards TCRMP_STEP6_OUTLINES_ONLY for an outline
           source (D1), refuses a bad value with 400 naming the field and
           launches nothing, and never forwards the var for a box source
           (D7).
  SUMMARY  GET /api/step/6/source_summary's outlines_only query (D9): ticked
           (the default) counts only images carrying an included outline and
           the Pictures sentence names the rest as left out; unticked counts
           every image and names the rest as background; zero images with no
           outline add no clause; narrowing the class picker can turn an
           outlined image into one with none; a bad value answers 400.
  UI       templates/index.html carries the checkbox, checked by default,
           with the exact tooltip, inside its own group, beside Holdout
           split; orchestrator.js collects, restores and presets it, and
           hides its group for a box source (D7, D11).
  CONFIG   config/pipeline.yaml's step 6 default is '1' (D1).

Nothing here reaches a real process: subprocess.run and subprocess.Popen are
stubbed at module level, and the dataset builder and the stage runner are
replaced per launch test, as every orchestrator suite does.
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

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
_SCRIPTS = os.path.dirname(_ORCH)
_REPO = os.path.dirname(_SCRIPTS)
sys.path.insert(0, _ORCH)
sys.path.insert(0, _SCRIPTS)

os.environ.setdefault("VICARIUS_LOCK_BYPASS", "1")

_RESULTS = []
# Every fixture root this run created outside a per-test tempdir, checked for
# removal at the end.
_FIXTURES = []


class _FakeCompleted:
    returncode = 0
    stdout = ""
    stderr = ""


# Standing rule: no orchestrator test may reach a real subprocess.
subprocess.run = lambda *a, **k: _FakeCompleted()


def _blocked_popen(*_a, **_k):
    raise RuntimeError("subprocess.Popen blocked in tests")


subprocess.Popen = _blocked_popen

import app as appmod  # noqa: E402
import _revision_client  # noqa: E402 - saves and Starts carry the revision, as the page's do
_revision_client.install(appmod)
import project_manager as pm  # noqa: E402
from _reefreview.training_projects import mint_training_project  # noqa: E402

_TPL = os.path.join(_ORCH, "templates", "index.html")
_JS = os.path.join(_ORCH, "static", "orchestrator.js")
_PIPELINE_YAML = os.path.join(_REPO, "config", "pipeline.yaml")

# Verbatim from templates/index.html's s6-outlines-only tooltip (plan D1).
# Kept as one constant so a wording slip in either place fails this suite.
_TOOLTIP = (
    "Tick this to include only images with an outline of a ticked class in "
    "training, validation and test. Untick to include images with no outline "
    "as background examples."
)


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
# LAUNCH fixtures
# ---------------------------------------------------------------------------

def _make_project_state(tmp):
    """An ordinary (outline-source) project state, every step dir on disk,
    opened on Train, with a one-class outline export at its step4test dir."""
    steps = {}
    for s in pm.STEP_KEYS:
        d = os.path.join(tmp, pm.STEP_DIRS[s])
        os.makedirs(d, exist_ok=True)
        steps[s] = {"status": "pending", "name": pm.STEP_NAMES[s], "dir": d,
                    "config": {}, "outputs": {}}
    export_dir = os.path.join(tmp, pm.STEP_DIRS["step4test"])
    os.makedirs(os.path.join(export_dir, "all_images"), exist_ok=True)
    os.makedirs(os.path.join(export_dir, "all_labels"), exist_ok=True)
    with open(os.path.join(export_dir, "data.yaml"), "w") as f:
        f.write("path: x\ntrain: all_images\nval: all_images\nnc: 1\nnames:\n  0: MC\n")
    with open(os.path.join(export_dir, "all_images", "a.jpg"), "w") as f:
        f.write("x")
    with open(os.path.join(export_dir, "all_labels", "a.txt"), "w") as f:
        f.write("0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    return {"id": os.path.basename(tmp), "name": "t", "project_dir": tmp,
            "created_at": "x", "updated_at": "x", "current_step": 6, "steps": steps}


def _client():
    """(client, tmp) with an ordinary outline-source project open."""
    tmp = tempfile.mkdtemp(prefix="step6_outlines_only_")
    appmod.current_project = _make_project_state(tmp)
    return appmod.create_app().test_client(), tmp


def _close(tmp):
    appmod.current_project = None
    shutil.rmtree(tmp, ignore_errors=True)


def _launch(client, config):
    """PUT the Step 6 config, POST /api/step/6/run, return (response, the
    env_extra the stage runner would have received). The runner is stubbed
    so nothing trains; a refused launch never reaches it, leaving env {}."""
    captured = {}
    real = appmod.runner.run_cli_stage

    def _fake(step, cmd, cwd=None, env_extra=None):
        captured["env"] = dict(env_extra or {})
        return {"pid": 4242}

    appmod.runner.run_cli_stage = _fake
    try:
        r = client.put("/api/project/config/6", json=config)
        check(r.status_code == 200, f"config PUT failed: {r.get_json()}")
        r = client.post("/api/step/6/run")
        return r, captured.get("env") or {}
    finally:
        appmod.runner.run_cli_stage = real


def _stage_bbox_dataset(root, name="set_a", pairs=2):
    """A minimal staged box dataset under root/name: images/, labels/,
    classes.txt, data.yaml, ingest_manifest.json, the files
    mint_training_project and _validate_bbox_source both require."""
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    os.makedirs(os.path.join(d, "labels"), exist_ok=True)
    for i in range(pairs):
        bn = f"{name}_{i:03d}.jpg"
        with open(os.path.join(d, "images", bn), "w") as f:
            f.write("x")
        with open(os.path.join(d, "labels", os.path.splitext(bn)[0] + ".txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.2\n")
    with open(os.path.join(d, "classes.txt"), "w") as f:
        f.write("Alpha\n")
    with open(os.path.join(d, "data.yaml"), "w") as f:
        f.write(f"path: {d}\ntrain: images\nval: images\nnc: 1\nnames:\n  0: Alpha\n")
    with open(os.path.join(d, "ingest_manifest.json"), "w") as f:
        json.dump({"n_images": pairs, "n_boxes": pairs, "classes": ["Alpha"]}, f)
    return d


def _fake_build_detect_dataset(source_dir, dataset_dir, seed_name, **_fractions):
    """Builder stand-in: writes one file into dataset_dir, copies nothing, so
    a launch test never touches a real image. Matches the real builder's
    (source_dir, dataset_dir, seed_name, **fractions) -> dict shape."""
    os.makedirs(dataset_dir, exist_ok=True)
    with open(os.path.join(dataset_dir, "data.yaml"), "w") as fh:
        fh.write(f"path: {dataset_dir}\n")
    return {"n_pairs": 1, "n_unlabelled": 0,
            "counts": {"train": 1, "valid": 0, "test": 0}}


@contextlib.contextmanager
def _bbox_client():
    """(client, run_dir) with a real bbox_training project minted by
    mint_training_project and opened, the dataset builder and the stage
    runner stubbed so a launch never reaches a real process or copies a real
    image."""
    tmp = tempfile.mkdtemp(prefix="step6_outlines_only_bbox_")
    _FIXTURES.append(tmp)
    inprocess = os.path.join(tmp, "inprocess")
    os.makedirs(inprocess, exist_ok=True)
    dataset = _stage_bbox_dataset(tmp)
    res = mint_training_project(inprocess, "bbox", "set_a", dataset, "LO",
                                extra={"task_default": "detect"})
    client = appmod.create_app().test_client()
    r = client.post("/api/project/open", json={"project_dir": res["run_dir"]})
    check(r.status_code == 200, f"open failed: {r.status_code} {r.get_json()}")
    real_build = appmod._build_detect_dataset
    appmod._build_detect_dataset = _fake_build_detect_dataset
    try:
        yield client
    finally:
        appmod._build_detect_dataset = real_build
        appmod.current_project = None
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# LAUNCH
# ---------------------------------------------------------------------------

def test_launch_default_forwards_outlines_only_1():
    client, tmp = _client()
    try:
        r, env = _launch(client, {"run_name": "r1"})
        check(r.status_code == 200, f"launch refused: {r.get_json()}")
        check(env.get("TCRMP_STEP6_OUTLINES_ONLY") == "1",
              f"a config with no outlines_only key must forward 1 (the default): {env}")
    finally:
        _close(tmp)


def test_launch_explicit_zero_forwards_outlines_only_0():
    client, tmp = _client()
    try:
        r, env = _launch(client, {"run_name": "r2", "outlines_only": "0"})
        check(r.status_code == 200, f"launch refused: {r.get_json()}")
        check(env.get("TCRMP_STEP6_OUTLINES_ONLY") == "0",
              f"outlines_only='0' must forward 0: {env}")
    finally:
        _close(tmp)


def test_launch_bad_value_answers_400_and_launches_nothing():
    client, tmp = _client()
    try:
        r, env = _launch(client, {"run_name": "r3", "outlines_only": "maybe"})
        check(r.status_code == 400,
              f"a bad outlines_only must answer 400: {r.status_code} {r.get_json()}")
        body = r.get_json() or {}
        error = str(body.get("error", ""))
        check("Train only on images with outlines" in error,
              f"the error must name the field: {body}")
        check("maybe" in error, f"the error must name the bad value: {body}")
        check(env == {}, f"a refused launch must never reach the stage runner: {env}")
    finally:
        _close(tmp)


def test_launch_box_source_forwards_nothing():
    """A bbox_training project's launch must never carry
    TCRMP_STEP6_OUTLINES_ONLY: a box dataset holds no outline to filter on
    (D7), and the var would simply go unused by the detection builder."""
    with _bbox_client() as client:
        # device/batch set explicitly: a minted project's config seeds from
        # DEFAULT_STEP_CONFIGS, whose step 6 default is device="0,1" with
        # batch=-1 (auto), and ultralytics refuses auto-batch under DDP
        # (test_step6_task.py's own MODEL section hits the same guard). That
        # refusal is unrelated to this feature, so it is avoided here rather
        # than asserted on.
        r, env = _launch(client, {"run_name": "r4", "outlines_only": "0",
                                  "device": "0", "batch": 8})
        check(r.status_code == 200, f"launch refused: {r.get_json()}")
        check("TCRMP_STEP6_OUTLINES_ONLY" not in env,
              f"a box source must never carry the outline filter: {env}")


# ---------------------------------------------------------------------------
# SUMMARY fixtures (mirrors test_step6_source_summary.py)
# ---------------------------------------------------------------------------

def _write_outline_export(d, images_labels, names):
    """Populate an existing directory d as an outline export: all_images/,
    all_labels/, data.yaml.

    images_labels: {basename: [class_id, ...]}; an empty list writes the
    image with no label file at all.
    names: {class_id: name} for data.yaml.
    """
    os.makedirs(os.path.join(d, "all_images"), exist_ok=True)
    os.makedirs(os.path.join(d, "all_labels"), exist_ok=True)
    lines = ["path: x", "train: all_images", "val: all_images", f"nc: {len(names)}", "names:"]
    lines += [f"  {i}: {n}" for i, n in names.items()]
    with open(os.path.join(d, "data.yaml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for bn, classes in images_labels.items():
        with open(os.path.join(d, "all_images", bn), "w", encoding="utf-8") as f:
            f.write("x")
        if classes:
            stem = os.path.splitext(bn)[0]
            with open(os.path.join(d, "all_labels", stem + ".txt"), "w") as f:
                for cid in classes:
                    f.write(f"{cid} 0.1 0.1 0.2 0.2 0.3 0.3\n")


def _make_outline_source(root, name, images_labels, names=None):
    d = os.path.join(root, name)
    _write_outline_export(d, images_labels, names or {0: "MC"})
    return d


@contextlib.contextmanager
def _project_client():
    tmp = tempfile.mkdtemp(prefix="step6_outlines_only_summary_")
    appmod.current_project = _make_project_state(tmp)
    try:
        yield appmod.create_app().test_client()
    finally:
        appmod.current_project = None
        shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _composite_root():
    tmp = tempfile.mkdtemp(prefix="step6_outlines_only_roots_")
    orig = appmod._composite_root
    try:
        appmod._composite_root = lambda: tmp
        yield tmp
    finally:
        appmod._composite_root = orig
        shutil.rmtree(tmp, ignore_errors=True)


def _get_summary(client, **query):
    r = client.get("/api/step/6/source_summary", query_string=query)
    return r.status_code, (r.get_json() or {})


# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------

def test_summary_on_default_counts_only_outlined_and_names_left_out():
    """2 outlined images + 2 with no label, outlines_only omitted (reads as
    ticked, the default): only the outlined images count, and the Pictures
    sentence names the rest as left out."""
    with _composite_root() as root:
        images = {"a.jpg": [0], "b.jpg": [0], "empty_1.jpg": [], "empty_2.jpg": []}
        src = _make_outline_source(root, "set_on", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["outlines_only"] is True, f"default must read as ticked: {data}")
            check(data["n_images"] == 2, f"only the outlined images count: {data}")
            check(data["n_no_outline"] == 2, f"two images carry no outline: {data}")
            check(data["pictures_sentence"] == "2 images, 2 outlines, 1 class, 2 with no outline left out",
                  f"pictures_sentence: {data}")


def test_summary_on_singular_left_out():
    with _composite_root() as root:
        images = {"a.jpg": [0], "empty_1.jpg": []}
        src = _make_outline_source(root, "set_on_one", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_no_outline"] == 1, f"{data}")
            check(data["pictures_sentence"] == "1 image, 1 outline, 1 class, 1 with no outline left out",
                  f"pictures_sentence: {data}")


def test_summary_off_counts_all_and_names_with_no_outline():
    """Same fixture, outlines_only=0 (unticked): every image under
    all_images/ counts, and the Pictures sentence names the empty ones
    without the 'left out' clause, since they are still counted."""
    with _composite_root() as root:
        images = {"a.jpg": [0], "b.jpg": [0], "empty_1.jpg": [], "empty_2.jpg": []}
        src = _make_outline_source(root, "set_off", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, outlines_only="0")
            check(status == 200, f"status {status}: {data}")
            check(data["outlines_only"] is False, f"{data}")
            check(data["n_images"] == 4, f"every image under all_images/ must count: {data}")
            check(data["n_no_outline"] == 2, f"{data}")
            check(data["pictures_sentence"] == "4 images, 2 outlines, 1 class, 2 with no outline",
                  f"pictures_sentence: {data}")
            check("left out" not in data["pictures_sentence"],
                  f"an unticked box never says left out: {data}")


def test_summary_zero_empties_add_no_clause():
    """No image carries zero outlines: the extra clause is absent, on or
    off, rather than reading ', 0 with no outline'."""
    with _composite_root() as root:
        images = {"a.jpg": [0], "b.jpg": [0]}
        src = _make_outline_source(root, "set_full", images)
        with _project_client() as client:
            for outlines_only in ("1", "0"):
                status, data = _get_summary(client, source_dir=src, outlines_only=outlines_only)
                check(status == 200, f"status {status}: {data}")
                check(data["n_no_outline"] == 0, f"{data}")
                check(data["pictures_sentence"] == "2 images, 2 outlines, 1 class",
                      f"outlines_only={outlines_only}: pictures_sentence must add no clause: {data}")


def test_summary_include_classes_narrowing_counts_as_no_outline():
    """img_b's only line is class 1 (PA); narrowing the picker to class 0
    (MC) only must make img_b count as carrying no outline, the same way an
    image with no label file does."""
    with _composite_root() as root:
        images = {"img_a.jpg": [0], "img_b.jpg": [1], "img_c.jpg": []}
        src = _make_outline_source(root, "set_narrow", images, names={0: "MC", 1: "PA"})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, outlines_only="0")
            check(status == 200, f"status {status}: {data}")
            check(data["n_no_outline"] == 1,
                  f"every class ticked: only img_c has no outline: {data}")

            status, data = _get_summary(client, source_dir=src, outlines_only="0",
                                        include_classes="0")
            check(status == 200, f"status {status}: {data}")
            check(data["n_no_outline"] == 2,
                  f"narrowed to class 0: img_b's only line (class 1) no longer counts, "
                  f"so img_b and img_c both carry no outline: {data}")


def test_summary_bad_value_answers_400():
    with _composite_root() as root:
        src = _make_outline_source(root, "set_bad", {"a.jpg": [0]})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, outlines_only="maybe")
            check(status == 400, f"a bad outlines_only must answer 400: {status} {data}")
            check("Train only on images with outlines" in data.get("error", ""), f"{data}")


def _tname(transect, seq):
    """A TCRMP frame basename on ``transect`` (1-6), sequence ``seq``."""
    return f"TCRMP20200101_clip_AAA_T{transect}{seq:02d}.jpeg"


def test_summary_split_counts_follow_the_counted_set():
    """D9: with the box ticked the Split line counts only outlined images,
    by the transect each sits on; unticked it counts every image."""
    with _composite_root() as root:
        images = {_tname(1, 0): [0], _tname(1, 1): [], _tname(5, 0): [0], _tname(5, 1): [],
                  _tname(6, 0): [0], _tname(6, 1): []}
        src = _make_outline_source(root, "set_split", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            sp = data["split"]
            check((sp["rule"], sp["n_train"], sp["n_valid"], sp["n_test"]) == ("transect", 1, 1, 1),
                  f"ticked: one outlined image per split: {sp}")
            status, data = _get_summary(client, source_dir=src, outlines_only="0")
            sp = data["split"]
            check((sp["n_train"], sp["n_valid"], sp["n_test"]) == (2, 2, 2),
                  f"unticked: every image counts: {sp}")


def test_summary_warns_when_the_filter_empties_a_holdout_split():
    """Transect 5 holds only images with no outline: the holdout is still
    decided over every image (a clean transect split, as the splitter
    decides it), and a warning says Start Training will stop."""
    with _composite_root() as root:
        images = {_tname(1, 0): [0], _tname(1, 1): [0], _tname(5, 0): [], _tname(5, 1): [],
                  _tname(6, 0): [0]}
        src = _make_outline_source(root, "set_empty_valid", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            sp = data["split"]
            check(sp["rule"] == "transect" and sp["n_valid"] == 0,
                  f"the rule follows every image, the count follows the outlined ones: {sp}")
            joined = " ".join(data["warnings"])
            check("Start Training will stop" in joined and "transect 5" in joined,
                  f"the warning names the stop and transect 5: {data['warnings']}")
            status, data = _get_summary(client, source_dir=src, outlines_only="0")
            check(not any("Start Training will stop" in w for w in data["warnings"]),
                  f"unticked, nothing stops: {data['warnings']}")


def test_summary_unnamed_class_is_no_outline():
    """A line of a class data.yaml leaves unnamed is never an outline, as the
    launch strips unnamed classes before the splitter runs."""
    with _composite_root() as root:
        images = {"a.jpg": [0], "b.jpg": [0], "c.jpg": [1], "d.jpg": [1], "e.jpg": [0]}
        src = _make_outline_source(root, "set_unnamed", images, names={0: "SS", 1: "(unnamed)"})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 3 and data["n_no_outline"] == 2,
                  f"the two unnamed-class images carry no outline: {data}")


def test_summary_models_the_min_samples_drop():
    """With Min samples per class sent, a class under it is dropped the way
    the splitter drops it: its outlines leave the counts, its images count
    as having no outline, and a warning names it by full name."""
    with _composite_root() as root:
        images = {_tname(1, i): [0] for i in range(4)}
        images.update({_tname(2, 0): [1], _tname(5, 0): [0], _tname(6, 0): [0]})
        src = _make_outline_source(root, "set_min", images, names={0: "MC", 1: "Porites astreoides"})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, min_samples="3")
            check(status == 200, f"status {status}: {data}")
            check(data["n_classes"] == 1 and data["n_no_outline"] == 1 and data["n_images"] == 6,
                  f"class 1 (one train image, under 3) is dropped: {data}")
            check(any("Porites astreoides" in w and "Min samples per class (3)" in w
                      for w in data["warnings"]), f"the warning names the class: {data['warnings']}")
            status, data = _get_summary(client, source_dir=src)
            check(data["n_classes"] == 2 and data["n_no_outline"] == 0,
                  f"omitted, nothing is modelled: {data}")
            status, data = _get_summary(client, source_dir=src, min_samples="many")
            check(status == 400 and "Min samples per class" in data.get("error", ""),
                  f"a bad min_samples answers 400: {status} {data}")


def test_launch_accepts_json_booleans_and_numbers():
    """D12: a saved config may carry the box as JSON true/false or 1/0."""
    for value, want in ((True, "1"), (False, "0"), (1, "1"), (0, "0")):
        client, tmp = _client()
        try:
            r, env = _launch(client, {"run_name": f"r_{want}", "outlines_only": value})
            check(r.status_code == 200, f"{value!r}: launch refused: {r.get_json()}")
            check(env.get("TCRMP_STEP6_OUTLINES_ONLY") == want, f"{value!r} must forward {want}: {env}")
        finally:
            _close(tmp)


def test_summary_warning_names_the_drop_when_it_empties_a_holdout():
    """Every transect 6 image carries only a class Min samples per class
    drops: the warning names Min samples per class and never asks for
    outlines that already exist."""
    with _composite_root() as root:
        images = {_tname(1, i): [0] for i in range(5)}
        images.update({_tname(2, i): [1] for i in range(3)})
        images.update({_tname(5, 0): [0], _tname(6, 0): [1], _tname(6, 1): [1]})
        src = _make_outline_source(root, "set_drop_test", images, names={0: "MC", 1: "PA"})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, min_samples="4")
            check(status == 200, f"status {status}: {data}")
            joined = " ".join(data["warnings"])
            check("Min samples per class drops leave transect 6 (test)" in joined
                  and "outline at least one there" not in joined,
                  f"the warning names the drop, not missing outlines: {data['warnings']}")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

_RENDERED = {}


def _html():
    if "html" not in _RENDERED:
        client = appmod.create_app().test_client()
        resp = client.get("/")
        _RENDERED["html"] = resp.get_data(as_text=True)
    return _RENDERED["html"]


def _js_source():
    with open(_JS, encoding="utf-8") as fh:
        return fh.read()


def test_template_checkbox_present_checked_with_tooltip_in_group():
    html = _html()
    check('id="s6-outlines-only-group"' in html, "s6-outlines-only-group missing")
    start = html.index('id="s6-outlines-only-group"')
    end = html.index('id="s6-valid-group"', start)
    check(end > start, "s6-outlines-only-group must sit before s6-valid-group in the same form-row")
    group = html[start:end]
    m = re.search(r'<input type="checkbox" id="s6-outlines-only"([^>]*)>', group)
    check(m is not None, "s6-outlines-only input tag not found inside its group")
    attrs = m.group(1)
    check("checked" in attrs, "s6-outlines-only must be checked by default")
    check(f'title="{_TOOLTIP}"' in attrs,
          f"s6-outlines-only's title must equal the tooltip verbatim, got: {attrs!r}")
    check("Train only on images with outlines" in group,
          "the checkbox's own label text is missing")
    check(f'title="{_TOOLTIP}"' in group,
          "the field-head tooltip glyph must carry the same tooltip text")


def test_class_picker_tooltip_drops_the_retired_clause():
    """D10: the clause that used to describe the class picker's own drop
    rule is gone from its heading tooltip, now that the outline-filter box
    owns that behaviour and names it itself."""
    html = _html()
    check("s6-classes-label" in html, "the class-picker heading is missing")
    start = html.index("s6-classes-label")
    end = html.index("</div>", start)
    region = html[start:end]
    check("drops an image that would be left with no target at all" not in region,
          f"the retired clause must be gone from the class-picker tooltip: {region!r}")
    check("VEGA removes the labels of unticked classes from the split" in region,
          f"the rest of the tooltip must survive: {region!r}")


def test_js_mentions_outlines_only_in_collect_restore_and_preset_paths():
    js = _js_source()
    check("cfg.outlines_only" in js,
          "collectConfig(6) must collect outlines_only the way it collects pin_split")
    check("s6.outlines_only" in js,
          "populateConfigs must restore outlines_only from a saved config")
    m = re.search(r"outlines_only:\s*v => \{[^}]*s6-outlines-only[^}]*\}", js)
    check(m is not None,
          "STEP6_PRESET_APPLIERS must carry an outlines_only entry writing #s6-outlines-only")
    check("'s6-outlines-only'" in js,
          "STEP6_DATA_SUMMARY_TRIGGER_IDS must re-read the summary when the box changes")
    check("params.set('outlines_only'" in js,
          "step6DataSummaryQuery must send outlines_only to the summary route")


def test_js_hides_outlines_only_group_for_box_dataset():
    js = _js_source()
    m = re.search(r"const BOX_ONLY_HIDDEN_IDS = \[(.*?)\];", js)
    check(m is not None, "BOX_ONLY_HIDDEN_IDS not found")
    check("'s6-outlines-only-group'" in m.group(1),
          f"BOX_ONLY_HIDDEN_IDS must hide s6-outlines-only-group for a box source: {m.group(1)!r}")


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

def test_pipeline_yaml_step6_default_is_1():
    import yaml
    with open(_PIPELINE_YAML, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    value = doc["step_defaults"]["6"]["outlines_only"]
    check(value == "1", f"config/pipeline.yaml step 6 outlines_only must default to '1', got {value!r}")


if __name__ == "__main__":
    print("Step 6 outline filter (\"Train only on images with outlines\")\n")
    print("LAUNCH:")
    run(test_launch_default_forwards_outlines_only_1)
    run(test_launch_explicit_zero_forwards_outlines_only_0)
    run(test_launch_bad_value_answers_400_and_launches_nothing)
    run(test_launch_box_source_forwards_nothing)
    run(test_launch_accepts_json_booleans_and_numbers)
    print("SUMMARY:")
    run(test_summary_on_default_counts_only_outlined_and_names_left_out)
    run(test_summary_on_singular_left_out)
    run(test_summary_off_counts_all_and_names_with_no_outline)
    run(test_summary_zero_empties_add_no_clause)
    run(test_summary_include_classes_narrowing_counts_as_no_outline)
    run(test_summary_bad_value_answers_400)
    run(test_summary_split_counts_follow_the_counted_set)
    run(test_summary_warns_when_the_filter_empties_a_holdout_split)
    run(test_summary_unnamed_class_is_no_outline)
    run(test_summary_models_the_min_samples_drop)
    run(test_summary_warning_names_the_drop_when_it_empties_a_holdout)
    print("UI:")
    run(test_template_checkbox_present_checked_with_tooltip_in_group)
    run(test_class_picker_tooltip_drops_the_retired_clause)
    run(test_js_mentions_outlines_only_in_collect_restore_and_preset_paths)
    run(test_js_hides_outlines_only_group_for_box_dataset)
    print("CONFIG:")
    run(test_pipeline_yaml_step6_default_is_1)

    for tmp in _FIXTURES:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed.")
    if failed:
        print("\nFAILURES:")
        for name, _, detail in failed:
            print(f"--- {name} ---\n{detail}")
        sys.exit(1)
    sys.exit(0)
