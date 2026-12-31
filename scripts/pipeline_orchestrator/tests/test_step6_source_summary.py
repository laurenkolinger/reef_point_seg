"""GET /api/step/6/source_summary: the Train panel's training-data preview.

Spec: docs/superpowers/specs/2026-09-21-vega-starting-model-and-training-
data-design.md section 7. The route is read-only (it never builds a dataset)
and answers how many images and labels a source holds and what its train,
validation and test split would look like.

No pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_step6_source_summary.py

Covers:
  OUTLINE   a segmentation export's Pictures and Split lines: the transect
            rule (parse_transect), the random fallback when no transect 5 or
            6 image is present, pin_split=0 forcing random without a
            fallback warning, include_classes filtering, an image with no
            label excluded from the count, hostile basenames (spaces,
            quotes, a control character), and a 1,500-image timing check.
  BBOX      a staged box dataset's counts (every image counts; n_background
            is the count with no box) and split: the pinned rule
            (split_pins.json), an unreadable pins file falling back to
            random with a warning, and no pins file at all.
  ERRORS    a missing folder, an empty all_images/, a path outside the
            allowed roots, no project loaded, an unknown task value, and a
            box source asked to preview a segmentation split.
  DEFAULT   a blank source_dir resolves to the open project's own export, or
            (on a bbox_training project) its recorded box dataset.

Nothing here reaches a real process: subprocess.run and subprocess.Popen are
stubbed at module level, as every orchestrator suite does.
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
import io
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
sys.path.insert(0, _ORCH)

os.environ.setdefault("VICARIUS_LOCK_BYPASS", "1")

_RESULTS = []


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
import project_manager as pm  # noqa: E402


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
# fixtures
# ---------------------------------------------------------------------------

def _make_project_state(tmp):
    """An ordinary (non-training) project state, every step dir on disk,
    opened on Train."""
    steps = {}
    for s in pm.STEP_KEYS:
        d = os.path.join(tmp, pm.STEP_DIRS[s])
        os.makedirs(d, exist_ok=True)
        steps[s] = {"status": "pending", "name": pm.STEP_NAMES[s], "dir": d,
                    "config": {}, "outputs": {}}
    return {"id": os.path.basename(tmp), "name": "t", "project_dir": tmp,
            "created_at": "x", "updated_at": "x", "current_step": 6, "steps": steps}


@contextlib.contextmanager
def _project_client():
    """(client) with an ordinary project open; the project dir is removed and
    current_project cleared on exit."""
    tmp = tempfile.mkdtemp(prefix="step6_summary_proj_")
    appmod.current_project = _make_project_state(tmp)
    try:
        yield appmod.create_app().test_client()
    finally:
        appmod.current_project = None
        shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _no_project_client():
    """(client) with no project open."""
    appmod.current_project = None
    try:
        yield appmod.create_app().test_client()
    finally:
        appmod.current_project = None


@contextlib.contextmanager
def _bbox_project_client(dataset_dir):
    """(client) with a bbox_training project open, recorded as training from
    dataset_dir (the way _reefreview/training_projects.py mints one)."""
    tmp = tempfile.mkdtemp(prefix="step6_summary_bboxproj_")
    state = _make_project_state(tmp)
    state["project_type"] = appmod.BBOX_PROJECT_TYPE
    state["training_source"] = {"kind": "bbox", "name": os.path.basename(dataset_dir),
                                "path": dataset_dir, "task_default": "detect"}
    appmod.current_project = state
    try:
        yield appmod.create_app().test_client()
    finally:
        appmod.current_project = None
        shutil.rmtree(tmp, ignore_errors=True)


class _Roots:
    """Points appmod's composite/standalone/bbox root helpers at one tmp
    tree, the same monkeypatch pattern test_step6_source.py and
    test_step6_all_runs.py use, and restores them on exit."""

    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="step6_summary_roots_")
        self.composite = os.path.join(self.tmp, "_composite")
        self.standalone = os.path.join(self.tmp, "_standalone")
        self.bbox = os.path.join(self.tmp, "bbox_datasets")
        for d in (self.composite, self.standalone, self.bbox):
            os.makedirs(d, exist_ok=True)
        self._orig = (appmod._composite_root, appmod._standalone_root, appmod._bbox_root)

    def __enter__(self):
        appmod._composite_root = lambda: self.composite
        appmod._standalone_root = lambda: self.standalone
        appmod._bbox_root = lambda: self.bbox
        return self

    def __exit__(self, *exc):
        appmod._composite_root, appmod._standalone_root, appmod._bbox_root = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)
        return False


def _write_outline_export(d, images_labels, names):
    """Populate an existing directory d as an outline export: all_images/,
    all_labels/, data.yaml.

    images_labels: {basename: [class_id, ...]}, one label line per class id;
    an empty list writes the image with no label file at all.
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
    """A composite/standalone-shaped outline export under root/name.
    Returns the export directory."""
    d = os.path.join(root, name)
    _write_outline_export(d, images_labels, names or {0: "MC"})
    return d


def _make_bbox_source(root, name, n_images, *, pins=None, pins_text=None,
                      background_indices=()):
    """A staged detection dataset under root/name: images/, labels/,
    classes.txt, data.yaml, ingest_manifest.json (required by
    _validate_bbox_source), and split_pins.json when pins or pins_text is
    given.

    pins: {basename: split} written as split_pins.json's pins object.
    pins_text: raw text written verbatim to split_pins.json (a hostile or
        malformed file); mutually exclusive with pins.
    background_indices: image indices that get an empty label file (a
        background frame with no box) instead of one box line.
    Returns the dataset directory.
    """
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    os.makedirs(os.path.join(d, "labels"), exist_ok=True)
    for i in range(n_images):
        bn = f"{name}_{i:03d}.jpg"
        with open(os.path.join(d, "images", bn), "w") as f:
            f.write("x")
        label_path = os.path.join(d, "labels", os.path.splitext(bn)[0] + ".txt")
        with open(label_path, "w") as f:
            if i not in background_indices:
                f.write("0 0.5 0.5 0.2 0.2\n")
    with open(os.path.join(d, "classes.txt"), "w") as f:
        f.write("Alpha\n")
    with open(os.path.join(d, "data.yaml"), "w") as f:
        f.write(f"path: {d}\ntrain: images\nval: images\nnc: 1\nnames:\n  0: Alpha\n")
    with open(os.path.join(d, "ingest_manifest.json"), "w") as f:
        json.dump({"n_images": n_images, "n_boxes": n_images, "classes": ["Alpha"]}, f)
    if pins is not None:
        with open(os.path.join(d, "split_pins.json"), "w") as f:
            json.dump({"schema_version": 1, "source": "the original experiment", "pins": pins}, f)
    elif pins_text is not None:
        with open(os.path.join(d, "split_pins.json"), "w") as f:
            f.write(pins_text)
    return d


def _get_summary(client, **query):
    r = client.get("/api/step/6/source_summary", query_string=query)
    return r.status_code, (r.get_json() or {})


# ---------------------------------------------------------------------------
# OUTLINE
# ---------------------------------------------------------------------------

def test_outline_transect_rule():
    """4 transects (1-4) train, transect 5 validation, transect 6 test: the
    real names of the query params, no image whose transect cannot be
    parsed."""
    with _Roots() as roots:
        images = {
            "clip_T105.jpg": [0], "clip_T205.jpg": [0], "clip_T310.jpg": [0], "clip_T410.jpg": [0],
            "clip_T512.jpg": [0], "clip_T534.jpg": [0],
            "clip_T601.jpg": [0], "clip_T650.jpg": [0],
        }
        src = _make_outline_source(roots.composite, "set_a", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["ok"] is True, f"ok must be true: {data}")
            check(data["kind"] == "composite", f"kind must be composite: {data}")
            check(os.path.basename(data["path"]) == "set_a", f"path: {data}")
            check(data["n_images"] == 8, f"n_images: {data}")
            check(data["n_labels"] == 8, f"n_labels: {data}")
            check(data["n_classes"] == 1, f"n_classes: {data}")
            check(data["n_background"] == 0, f"n_background is always 0 for an outline source: {data}")
            check(data["label_noun"] == "outlines", f"label_noun: {data}")
            check(data["pictures_sentence"] == "8 images, 8 outlines, 1 class",
                  f"pictures_sentence: {data}")
            split = data["split"]
            check(split["rule"] == "transect", f"rule: {split}")
            check((split["n_train"], split["n_valid"], split["n_test"]) == (4, 2, 2), f"{split}")
            check(split["approximate"] is True, f"transect counts are approximate: {split}")
            check(split["sentence"] == (
                "Split by transect: transects 1 to 4 train, transect 5 validation, "
                "transect 6 test, about 4 / 2 / 2 images."), f"sentence: {split['sentence']!r}")
            check(data["warnings"] == [], f"no warning on a clean transect split: {data}")


def test_outline_random_fallback_when_no_transect_5_or_6():
    """Basenames that carry no _T<3 digits> at all: parse_transect returns
    None for every one, so the pinned split degrades to random, exactly as
    pinned_split.py's own main() degrades, and the summary says so."""
    with _Roots() as roots:
        images = {f"photo_{i:03d}.jpg": [0] for i in range(10)}
        src = _make_outline_source(roots.composite, "set_b", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 10, f"n_images: {data}")
            split = data["split"]
            check(split["rule"] == "random", f"rule must degrade to random: {split}")
            check((split["n_train"], split["n_valid"], split["n_test"]) == (7, 2, 1), f"{split}")
            check(split["approximate"] is True, f"{split}")
            check(data["warnings"] and "transect 5" in data["warnings"][0]
                  and "transect 6" in data["warnings"][0],
                  f"the fallback must be named: {data['warnings']}")


def test_outline_pin_split_zero_is_random_with_no_warning():
    """Holdout split unticked (pin_split=0): random by the operator's own
    choice, not a degrade, so no fallback warning, even over the same
    transect-shaped basenames test_outline_transect_rule uses."""
    with _Roots() as roots:
        images = {
            "clip_T105.jpg": [0], "clip_T205.jpg": [0], "clip_T310.jpg": [0], "clip_T410.jpg": [0],
            "clip_T512.jpg": [0], "clip_T534.jpg": [0],
            "clip_T601.jpg": [0], "clip_T650.jpg": [0],
        }
        src = _make_outline_source(roots.composite, "set_c", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, pin_split="0",
                                        valid_ratio="0.25", test_ratio="0.125")
            check(status == 200, f"status {status}: {data}")
            split = data["split"]
            check(split["rule"] == "random", f"pin_split=0 must read as random: {split}")
            check((split["n_train"], split["n_valid"], split["n_test"]) == (5, 2, 1), f"{split}")
            check(data["warnings"] == [], f"an operator's own random choice carries no warning: {data}")
            check(split["sentence"] == (
                "Random split: 63% train, 25% validation, 12% test, about 5 / 2 / 1 images."),
                  f"sentence: {split['sentence']!r}")


def test_outline_transect_degraded_manifest_warns_before_auto_upgrading():
    """A project whose own split degraded to random because transect 5 or 6
    had no labeled image, now looking at a source that has both: the real
    Train run would auto-upgrade it and re-draw every photo into the clean
    transect split (pinned_split.can_auto_upgrade), so the preview says so
    even though the split it shows already reads clean on this source."""
    with _Roots() as roots:
        images = {
            "clip_T105.jpg": [0], "clip_T205.jpg": [0], "clip_T310.jpg": [0], "clip_T410.jpg": [0],
            "clip_T512.jpg": [0], "clip_T601.jpg": [0],
        }
        src = _make_outline_source(roots.composite, "set_upgrade", images)
        with _project_client() as client:
            dataset_dir = os.path.join(appmod.current_project["steps"]["6"]["dir"], "dataset")
            os.makedirs(dataset_dir, exist_ok=True)
            with open(os.path.join(dataset_dir, "split_manifest.json"), "w") as f:
                json.dump({"holdout_mode": "transect-degraded"}, f)

            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["split"]["rule"] == "transect", f"the source itself splits clean: {data['split']}")
            check(data["warnings"] and "re-draw every photo" in data["warnings"][0],
                  f"the auto-upgrade is named before it happens: {data['warnings']}")


def test_outline_transect_mode_manifest_carries_no_upgrade_warning():
    """The same source and project, but the project's own manifest already
    reads holdout_mode=transect (not degraded): nothing to upgrade, so no
    warning, proving the check is not satisfied by a manifest merely
    existing."""
    with _Roots() as roots:
        images = {
            "clip_T105.jpg": [0], "clip_T205.jpg": [0], "clip_T310.jpg": [0], "clip_T410.jpg": [0],
            "clip_T512.jpg": [0], "clip_T601.jpg": [0],
        }
        src = _make_outline_source(roots.composite, "set_clean", images)
        with _project_client() as client:
            dataset_dir = os.path.join(appmod.current_project["steps"]["6"]["dir"], "dataset")
            os.makedirs(dataset_dir, exist_ok=True)
            with open(os.path.join(dataset_dir, "split_manifest.json"), "w") as f:
                json.dump({"holdout_mode": "transect"}, f)

            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["warnings"] == [], f"a clean manifest carries no upgrade warning: {data}")


def test_outline_include_classes_filtering():
    """An image counts only when it has at least one line of an included
    class; classes.txt/data.yaml's own name count is restricted the same
    way."""
    with _Roots() as roots:
        images = {
            "img_a.jpg": [0],       # class 0 only
            "img_b.jpg": [1],       # class 1 only
            "img_c.jpg": [0, 1],    # both
        }
        src = _make_outline_source(roots.composite, "set_d", images, names={0: "MC", 1: "PA"})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 3, f"every class counted: {data}")
            check(data["n_labels"] == 4, f"1+1+2 lines: {data}")
            check(data["n_classes"] == 2, f"{data}")

            status, data = _get_summary(client, source_dir=src, include_classes="0")
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 2, f"only img_a and img_c carry class 0: {data}")
            check(data["n_labels"] == 2, f"one class-0 line each: {data}")
            check(data["n_classes"] == 1, f"only the included class counts: {data}")


def test_outline_image_with_no_label_is_excluded():
    with _Roots() as roots:
        images = {"has_a.jpg": [0], "has_b.jpg": [0], "no_label.jpg": []}
        src = _make_outline_source(roots.composite, "set_e", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 2,
                  f"an image with no label file must not count: {data}")
            check(data["n_labels"] == 2, f"{data}")


def test_outline_counts_only_what_the_release_names():
    """A05: the preview counts the files Train reads, which are only those the
    source's release.json, or an older export_manifest.csv, names."""
    with _Roots() as roots:
        images = {"named_a.jpg": [0], "named_b.jpg": [0], "stray.jpg": [0]}
        src = _make_outline_source(roots.composite, "set_rel", images)
        with open(os.path.join(src, "release.json"), "w") as f:
            json.dump({"schema_version": 1, "images": {"named_a.jpg": "named_a.txt",
                                                       "named_b.jpg": "named_b.txt"}}, f)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 2, f"a picture the release does not name is not counted: {data}")
        os.unlink(os.path.join(src, "release.json"))
        with open(os.path.join(src, "export_manifest.csv"), "w") as f:
            f.write("basename,n_masks,label_file,image_file,outcome,preview_file,batch_name,image_path\n"
                    "named_a,1,named_a.txt,named_a.jpg,exported_with_masks,,b,\n"
                    "stray,0,,,left_out_unanswered,,b,\n")
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200 and data["n_images"] == 1,
                  f"an older export is counted by the rows its manifest marks exported: {data}")


def test_left_out_and_read_whole_lines_reach_the_panel():
    """A05: the lines Train writes to its log about files it leaves out, or a
    source it reads whole, show on the Train panel before Start Training, as
    plain sentences with proper plurals and one term (image) for the thing."""
    other_terms = re.compile(r"\b(frames?|pictures?)\b", re.IGNORECASE)
    with _Roots() as roots:
        images = {"named_a.jpg": [0], "named_b.jpg": [0], "stray.jpg": [0], "stray2.jpg": [0]}
        src = _make_outline_source(roots.composite, "set_rel", images)
        with open(os.path.join(src, "release.json"), "w") as f:
            json.dump({"schema_version": 1, "images": {"named_a.jpg": "named_a.txt",
                                                       "named_b.jpg": "named_b.txt"}}, f)
        want = (f"2 images in {os.path.join(src, 'all_images')} are not named by the source's release, "
                f"so Train does not read them.")
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            notes = data.get("source_notes") or []
            check(status == 200 and want in notes, f"the left-out line is on the panel, a plain sentence: {notes}")
            check(not any(n.startswith("WARNING") or "(s)" in n or other_terms.search(n) for n in notes),
                  f"no log prefix, no (s) plural, and image as the one term: {notes}")
            check(want not in (data.get("warnings") or []),
                  f"and kept apart from the split's warnings: {data.get('warnings')}")
        os.unlink(os.path.join(src, "all_images", "stray2.jpg"))
        os.unlink(os.path.join(src, "all_labels", "stray2.txt"))
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            notes = data.get("source_notes") or []
            one = (f"1 image in {os.path.join(src, 'all_images')} is not named by the source's release, "
                   f"so Train does not read it.")
            check(one in notes, f"one image reads singular: {notes}")
        whole = _make_outline_source(roots.composite, "set_whole", {"a.jpg": [0]})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=whole)
            notes = data.get("source_notes") or []
            check(status == 200 and any("names no files" in n and "Train reads every image in" in n
                                        and whole in n and not other_terms.search(n) for n in notes),
                  f"a source that names nothing says it is read whole, naming the source: {notes}")
        os.unlink(os.path.join(src, "release.json"))
        with open(os.path.join(src, "export_manifest.csv"), "w") as f:
            f.write("basename,n_masks,label_file,image_file,outcome,preview_file,batch_name,image_path\n"
                    "named_a,1,named_a.txt,named_a.jpg,exported_with_masks,,b,\n"
                    "named_b,1,named_b.txt,named_b.jpg,exported_with_masks,,b,\n"
                    "stray,1,stray.txt,stray.jpg,exported_with_masks,,b,\n")
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200 and data.get("source_notes") == [],
                  f"a source whose files are all named carries no line: {data.get('source_notes')}")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "static", "orchestrator.js"), encoding="utf-8") as f:
        js = f.read()
    with open(os.path.join(here, "..", "templates", "index.html"), encoding="utf-8") as f:
        tpl = f.read()
    check(tpl.count('id="s6-data-notes"') == 1 and "data.source_notes" in js and "s6-data-notes" in js,
          "the Train panel draws the lines under the picture count")
    check("showNotes((data && data.source_notes || []).concat(data && data.warnings || []))" in js,
          "and the summary's own warnings (a class Min samples drops, a split that falls back) after them")
    tip = ("VICARIUS counts the images that carry at least one ticked class. It also says how many files "
           "Train leaves out because the source's release does not name them, and when a source names no "
           "files, that Train reads it whole.")
    check(tpl.count(tip) == 1, "and the Images tooltip says what the lines mean, in the reviewed words")
    row_at = tpl.find('id="s6-data-pictures"')
    row = tpl[tpl.rfind('<div class="form-group">', 0, row_at):tpl.find('id="s6-data-notes"', row_at)]
    check('<span class="field-label">Images</span>' in row and 'q(t, "the image count")' in row,
          "the row is labelled Images and its tooltip glyph is about the image count")
    # The element ids (s6-data-pictures) are code, kept so the script and the
    # older tests still find the row; only the words a person reads change.
    words = re.sub(r'id="s6-data-[a-z]+"', "", row)
    check(not re.search(r"\bpictures?\b", words, re.IGNORECASE),
          "the row says image, never picture, in its label and tooltip")
    sec_at = tpl.find('id="s6-section-data"')
    check("release is the list of images and label files" in tpl[sec_at:sec_at + 1200] and "release.json" in tpl[sec_at:sec_at + 1200],
          "the Training data heading's glyph says once what a release is")
    check(not other_terms.search(tpl[sec_at:sec_at + 1200]),
          "and that tooltip says image, never frame or picture")
    g = js.find("function appendPathText(")
    helper = js[g:js.find("\n}", g)]
    check(g > 0 and "createElement('wbr')" in helper and "path-seg" in helper,
          "a path breaks only after a slash: each segment whole, a break opportunity after each slash")
    check("appendPathText(div, line)" in js, "and every Train panel line is drawn through it")
    with open(os.path.join(here, "..", "static", "style.css"), encoding="utf-8") as f:
        css = f.read()
    check(".path-seg" in css and "white-space: nowrap" in css[css.find(".path-seg"):][:120],
          "a path segment never breaks inside")


def test_outline_hostile_basenames():
    """Spaces, a quote, an apostrophe and a control character in the file
    name must not crash the route."""
    with _Roots() as roots:
        images = {
            "img with spaces.jpg": [0],
            'img"quote.jpg': [0],
            "img'apostrophe.jpg": [0],
            "img\x01ctrl.jpg": [0],
        }
        src = _make_outline_source(roots.composite, "set_f", images)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"hostile basenames must not crash the route: {status} {data}")
            check(data["n_images"] == 4, f"every hostile basename still counts: {data}")
            check(data["n_labels"] == 4, f"{data}")


def test_outline_1500_image_timing_sanity():
    """A 1,500-image source answers in a reasonable time: the route reads
    every basename and its label file once, never a dataset build."""
    with _Roots() as roots:
        images = {f"img_{i:04d}.jpg": [0] for i in range(1500)}
        src = _make_outline_source(roots.composite, "set_big", images)
        with _project_client() as client:
            start = time.monotonic()
            status, data = _get_summary(client, source_dir=src)
            elapsed = time.monotonic() - start
            check(status == 200, f"status {status}: {str(data)[:400]}")
            check(data["n_images"] == 1500, f"n_images: {data.get('n_images')}")
            check(elapsed < 8.0, f"1,500 images took {elapsed:.2f}s, expected well under 8s")


def test_outline_default_source_is_the_project_export():
    """A blank source_dir on an ordinary project resolves to its own
    step4test export, kind 'export'."""
    tmp = tempfile.mkdtemp(prefix="step6_summary_export_")
    try:
        state = _make_project_state(tmp)
        export_dir = os.path.join(tmp, pm.STEP_DIRS["step4test"])
        _write_outline_export(export_dir, {"a.jpg": [0], "b.jpg": [0]}, {0: "MC"})
        appmod.current_project = state
        client = appmod.create_app().test_client()
        status, data = _get_summary(client)
        check(status == 200, f"status {status}: {data}")
        check(data["kind"] == "export", f"kind: {data}")
        check(data["name"] == "t", f"name falls back to the project name: {data}")
        check(data["n_images"] == 2, f"{data}")
    finally:
        appmod.current_project = None
        shutil.rmtree(tmp, ignore_errors=True)


def test_outline_singular_pictures_sentence():
    """One image, one label line, one named class: every count in the
    Pictures sentence reads singular ('1 image, 1 outline, 1 class'), not
    '1 images, 1 outlines, 1 classes'."""
    with _Roots() as roots:
        src = _make_outline_source(roots.composite, "set_one", {"only.jpg": [0]}, names={0: "MC"})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check((data["n_images"], data["n_labels"], data["n_classes"]) == (1, 1, 1), f"{data}")
            check(data["pictures_sentence"] == "1 image, 1 outline, 1 class",
                  f"pictures_sentence: {data}")


# ---------------------------------------------------------------------------
# A SOURCE WHOSE RECORD CANNOT BE READ (code check of d288951, D2b)
# ---------------------------------------------------------------------------

_OTHER_TERMS = re.compile(r"\b(frames?|pictures?)\b", re.IGNORECASE)


def _tree(root):
    """{relative path: file bytes, or None for a folder} for every entry under root."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            out[os.path.relpath(os.path.join(dirpath, d), root)] = None
        for fn in filenames:
            path = os.path.join(dirpath, fn)
            try:
                with open(path, "rb") as f:
                    out[os.path.relpath(path, root)] = f.read()
            except OSError:
                out[os.path.relpath(path, root)] = "unreadable"
    return out


@contextlib.contextmanager
def _saved_project_client():
    """(client, project_dir) with an ordinary project open and its project.json on disk."""
    tmp = tempfile.mkdtemp(prefix="step6_summary_saved_")
    state = _make_project_state(tmp)
    with open(os.path.join(tmp, "project.json"), "w") as f:
        json.dump(state, f)
    appmod.current_project = state
    try:
        yield appmod.create_app().test_client(), tmp
    finally:
        appmod.current_project = None
        shutil.rmtree(tmp, ignore_errors=True)


def _press_start_training(client, source):
    """Press Start Training on source with the stage runner stubbed.
    Returns (status, body, launched): launched holds the command when a run was started."""
    launched = {}
    orig = appmod.runner.run_cli_stage
    appmod.runner.run_cli_stage = (
        lambda step, cmd, cwd=None, env_extra=None: launched.update(cmd=cmd) or {"pid": 1})
    try:
        appmod.current_project["steps"]["6"]["config"]["source_dir"] = source
        r = client.post("/api/step/6/run")
    finally:
        appmod.runner.run_cli_stage = orig
    return r.status_code, (r.get_json() or {}), launched


def _plain_sentence(text):
    """True for one plain sentence: a capital or a count first, a full stop last, no log wording,
    image as the term."""
    return (bool(text) and (text[0].isupper() or text[0].isdigit()) and text.endswith(".")
            and "WARNING" not in text
            and "(s)" not in text and not _OTHER_TERMS.search(text) and "\n" not in text)


def _check_said_and_refused(src, what, *words, status=409):
    """The panel answers status with one plain sentence holding words, and Start
    Training refuses with the same sentence, launching nothing and writing nothing."""
    with _saved_project_client() as (client, project_dir):
        code, data = _get_summary(client, source_dir=src)
        sentence = data.get("error") or ""
        check(code == status and _plain_sentence(sentence) and all(w in sentence for w in words),
              f"{what}: the panel says it in one plain sentence ({code} {data})")
        before_project, before_source = _tree(project_dir), _tree(src)
        stamp = os.stat(os.path.join(project_dir, "project.json")).st_mtime_ns
        code, body, launched = _press_start_training(client, src)
        check(code == status and body.get("error") == sentence,
              f"{what}: Start Training refuses with the same sentence ({code} {body})")
        check(body.get("settings_saved") is False and not launched,
              f"{what}: nothing is saved and no run starts ({body}, {launched})")
        check(_tree(project_dir) == before_project and _tree(src) == before_source
              and os.stat(os.path.join(project_dir, "project.json")).st_mtime_ns == stamp,
              f"{what}: the refused Start writes nothing in the project or the source")
    return sentence


def _two_image_set(roots, name):
    """A set folder with a.jpg and b.jpg, each with one outline."""
    return _make_outline_source(roots.composite, name, {"a.jpg": [0], "b.jpg": [0]})


def _write(path, data):
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def test_a_release_that_cannot_be_read_is_said_and_refused():
    """A release Train cannot read, or one that lists a file that is not there,
    is said on the panel in one sentence, and Start Training refuses with it."""
    with _Roots() as roots:
        src = _two_image_set(roots, "rel_bad_json")
        rel = os.path.join(src, "release.json")
        _write(rel, "{not json")
        _write(os.path.join(src, "composite.json"), '{"negatives": []}')
        _check_said_and_refused(src, "a set's release that is not JSON", rel, "cannot be read",
                                "not valid JSON", "rebuild the set on the coverage matrix")
        src = _two_image_set(roots, "rel_no_table")
        _write(os.path.join(src, "release.json"), '{"schema_version": 1}')
        _check_said_and_refused(src, "a release with no images table", "names no images")
        src = _two_image_set(roots, "rel_gone_image")
        _write(os.path.join(src, "release.json"),
               json.dumps({"schema_version": 1, "images": {"a.jpg": "a.txt", "gone.jpg": "gone.txt"}}))
        _check_said_and_refused(src, "a release naming an image that is not there",
                                "lists 1 file that is missing, the image gone.jpg")
        src = _two_image_set(roots, "rel_gone_label")
        _write(os.path.join(src, "release.json"),
               json.dumps({"schema_version": 1, "images": {"a.jpg": "a.txt", "b.jpg": "gone.txt"}}))
        _check_said_and_refused(src, "a release naming a label file that is not there",
                                "lists 1 file that is missing, the label file gone.txt")
        src = _two_image_set(roots, "rel_gone_two")
        _write(os.path.join(src, "release.json"),
               json.dumps({"schema_version": 1, "images": {"a.jpg": "a.txt", "gone1.jpg": "g1.txt",
                                                           "b.jpg": "gone2.txt"}}))
        _check_said_and_refused(src, "a release naming two missing files",
                                "lists 2 files that are missing (1 image and 1 label file), the first gone1.jpg")
        if os.geteuid() != 0:
            src = _two_image_set(roots, "rel_unreadable")
            rel = os.path.join(src, "release.json")
            _write(rel, json.dumps({"schema_version": 1, "images": {"a.jpg": "a.txt"}}))
            os.chmod(rel, 0)
            try:
                _check_said_and_refused(src, "a release that cannot be opened", rel, "cannot be read",
                                        "Permission denied")
            finally:
                os.chmod(rel, 0o644)


def test_an_old_record_that_cannot_be_read_is_said_and_refused():
    """The same for a source made before releases: its export manifest, its
    composite.json or its composite_manifest.csv cannot be read."""
    with _Roots() as roots:
        src = _two_image_set(roots, "man_not_text")
        man = os.path.join(src, "export_manifest.csv")
        _write(man, b"basename,image_file\n\xff\xfe\xfa,x\n")
        _check_said_and_refused(src, "a manifest that is not text", man, "cannot be read",
                                "not UTF-8 text", "export again from the annotator")
        src = _two_image_set(roots, "comp_not_json")
        comp = os.path.join(src, "composite.json")
        _write(comp, "{not json")
        _check_said_and_refused(src, "a composite.json that is not JSON", comp, "cannot be read",
                                "not valid JSON", "rebuild the set on the coverage matrix")
        src = _two_image_set(roots, "comp_a_list")
        comp = os.path.join(src, "composite.json")
        _write(comp, "[]")
        _check_said_and_refused(src, "a composite.json that is not an object", comp, "cannot be read",
                                "not a JSON object")
        src = _two_image_set(roots, "comp_bad_manifest")
        _write(os.path.join(src, "composite.json"), '{"negatives": []}')
        cman = os.path.join(src, "composite_manifest.csv")
        _write(cman, b"basename\n\xff\xfe\n")
        _check_said_and_refused(src, "a composite_manifest.csv that is not text", cman, "cannot be read",
                                "not UTF-8 text")
        if os.geteuid() != 0:
            for name, fn, body in (("man_unreadable", "export_manifest.csv", "basename,image_file\n"),
                                   ("comp_unreadable", "composite.json", '{"negatives": []}')):
                src = _two_image_set(roots, name)
                path = os.path.join(src, fn)
                _write(path, body)
                os.chmod(path, 0)
                try:
                    _check_said_and_refused(src, f"a {fn} that cannot be opened", path, "cannot be read",
                                            "Permission denied")
                finally:
                    os.chmod(path, 0o644)


def test_an_old_record_naming_a_missing_file_says_which_and_trains_on_the_rest():
    """A source made before releases skips a file its record names but the
    folder lacks, as Train does; the panel line gives the count and the first
    name, and Start Training goes ahead on the rest."""
    head = "basename,n_masks,label_file,image_file,outcome,preview_file,batch_name,image_path\n"
    with _Roots() as roots:
        src = _two_image_set(roots, "man_gone_image")
        _write(os.path.join(src, "export_manifest.csv"),
               head + "a,1,a.txt,a.jpg,exported_with_masks,,b,\nb,1,b.txt,b.jpg,exported_with_masks,,b,\n"
               "gone,1,gone.txt,gone.jpg,exported_with_masks,,b,\n")
        one = (f"The source's export manifest names the image gone.jpg, which is not in "
               f"{os.path.join(src, 'all_images')}, so Train skips it.")
        with _saved_project_client() as (client, _project_dir):
            code, data = _get_summary(client, source_dir=src)
            check(code == 200 and one in (data.get("source_notes") or []),
                  f"a manifest naming a missing image says which: {data}")
            code, body, launched = _press_start_training(client, src)
            check(code == 200 and launched, f"and Start Training trains on the rest: {code} {body}")
        src = _two_image_set(roots, "man_gone_label")
        _write(os.path.join(src, "export_manifest.csv"),
               head + "a,1,a.txt,a.jpg,exported_with_masks,,b,\nb,1,gone.txt,b.jpg,exported_with_masks,,b,\n")
        lbl = (f"The source's export manifest names the label file gone.txt, which is not in "
               f"{os.path.join(src, 'all_labels')}, so Train skips its image.")
        with _saved_project_client() as (client, _project_dir):
            code, data = _get_summary(client, source_dir=src)
            check(code == 200 and lbl in (data.get("source_notes") or []),
                  f"a manifest naming a missing label file says which: {data}")
        src = _two_image_set(roots, "man_gone_two")
        _write(os.path.join(src, "export_manifest.csv"),
               head + "a,1,a.txt,a.jpg,exported_with_masks,,b,\n"
               "g1,1,g1.txt,gone1.jpg,exported_with_masks,,b,\ng2,1,g2.txt,gone2.jpg,exported_with_masks,,b,\n")
        two = (f"The source's export manifest names 2 images that are not in "
               f"{os.path.join(src, 'all_images')}, the first gone1.jpg, so Train skips them.")
        with _saved_project_client() as (client, _project_dir):
            code, data = _get_summary(client, source_dir=src)
            check(code == 200 and two in (data.get("source_notes") or []), f"two read plural: {data}")
        src = _two_image_set(roots, "comp_gone")
        _write(os.path.join(src, "composite.json"), json.dumps({"negatives": ["gone.jpg"]}))
        _write(os.path.join(src, "composite_manifest.csv"), "basename\na\nb\n")
        os.unlink(os.path.join(src, "all_labels", "b.txt"))
        img = (f"The set's composite.json names the image gone, which is not in "
               f"{os.path.join(src, 'all_images')}, so Train skips it.")
        lbl = (f"The set's composite.json names the label file b.txt, which is not in "
               f"{os.path.join(src, 'all_labels')}, so Train skips its image.")
        with _saved_project_client() as (client, _project_dir):
            code, data = _get_summary(client, source_dir=src)
            notes = data.get("source_notes") or []
            check(code == 200 and img in notes and lbl in notes,
                  f"a composite.json naming a missing image and a missing label file says which: {notes}")
            check(all(_plain_sentence(n) for n in notes), f"each a plain sentence: {notes}")
            check(not any("is not named by" in n for n in notes),
                  f"an image the record names is never also called unnamed: {notes}")



def _dangle(path):
    """Replace path with a symbolic link to a file that is not there, the way an
    export's image link reads once the file it points at has gone."""
    os.unlink(path)
    os.symlink(os.path.join(os.path.dirname(os.path.dirname(path)), "moved_away", os.path.basename(path)), path)


def _splitter_refuses_with(src, sentence, what):
    """The splitter's own reader refuses src with the panel's sentence."""
    ps = appmod._load_pinned_split()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ps.build_image_index(src)
        check(False, f"{what}: the splitter's reader must refuse too")
    except ps.ReleaseError as e:
        check(str(e) == sentence, f"{what}: the splitter refuses with the panel's sentence: {e}")


def test_a_link_to_a_file_that_is_gone_is_a_missing_file():
    """Exports store images as links. In a release, a link to a file that is
    gone is a missing file: the panel says it, Start Training refuses with the
    same sentence and writes nothing, and the splitter refuses alike. In an old
    export manifest it is skipped with the panel's line, and the splitter's
    own list holds exactly what the panel counts."""
    release = json.dumps({"schema_version": 1, "images": {"a.jpg": "a.txt", "b.jpg": "b.txt"}})
    with _Roots() as roots:
        src = _two_image_set(roots, "rel_dangling_image")
        _write(os.path.join(src, "release.json"), release)
        _dangle(os.path.join(src, "all_images", "a.jpg"))
        said = _check_said_and_refused(src, "a release whose image link points at nothing",
                                       "lists 1 file that is missing, the image a.jpg")
        _splitter_refuses_with(src, said, "a dangling image link")
        src = _two_image_set(roots, "rel_dangling_label")
        _write(os.path.join(src, "release.json"), release)
        _dangle(os.path.join(src, "all_labels", "b.txt"))
        said = _check_said_and_refused(src, "a release whose label link points at nothing",
                                       "lists 1 file that is missing, the label file b.txt")
        _splitter_refuses_with(src, said, "a dangling label link")
        src = _two_image_set(roots, "man_dangling_image")
        _write(os.path.join(src, "export_manifest.csv"),
               "basename,n_masks,label_file,image_file,outcome,preview_file,batch_name,image_path\n"
               "a,1,a.txt,a.jpg,exported_with_masks,,b,\nb,1,b.txt,b.jpg,exported_with_masks,,b,\n")
        _dangle(os.path.join(src, "all_images", "a.jpg"))
        line = (f"The source's export manifest names the image a.jpg, which is not in "
                f"{os.path.join(src, 'all_images')}, so Train skips it.")
        with _saved_project_client() as (client, _project_dir):
            code, data = _get_summary(client, source_dir=src)
            check(code == 200 and line in (data.get("source_notes") or []),
                  f"an old manifest's dangling link is skipped with the line: {data}")
            check((data.get("pictures_sentence") or "").startswith("1 image,"),
                  f"and the panel counts the one image Train reads: {data.get('pictures_sentence')}")
            code, body, launched = _press_start_training(client, src)
            check(code == 200 and launched, f"Start Training trains on the rest: {code} {body}")
        ps = appmod._load_pinned_split()
        with contextlib.redirect_stdout(io.StringIO()):
            images = ps.build_image_index(src)[0]
        check(images == ["b.jpg"], f"the splitter's own list is the panel's one image: {images}")


def test_a_source_folder_that_cannot_be_listed_answers_500_with_a_sentence():
    """Any other failure to read the source is never taken for an empty source:
    the panel answers 500 with a sentence and Start Training refuses with it."""
    if os.geteuid() == 0:
        return
    with _Roots() as roots:
        src = _two_image_set(roots, "unlistable")
        images = os.path.join(src, "all_images")
        os.chmod(images, 0o300)
        try:
            _check_said_and_refused(src, "a folder that cannot be listed", "VICARIUS could not read the training source",
                                    images, "Permission denied", status=500)
        finally:
            os.chmod(images, 0o755)


def test_the_box_project_note_says_images():
    """The note above the Images row on a box project, its tooltip and the
    project's own order sentence say image, the term of the row below them."""
    with open(os.path.join(_ORCH, "templates", "index.html"), encoding="utf-8") as f:
        tpl = f.read()
    with open(os.path.join(_ORCH, "static", "orchestrator.js"), encoding="utf-8") as f:
        js = f.read()
    at = tpl.find('id="s6-bbox-source-note"')
    note_tip = tpl[at:tpl.find("</div>", at)]
    js_at = js.find("note.innerHTML = 'Learning from <strong>'")
    note_text = js[js_at:js.find(";", js_at)]
    check(at > 0 and "folder named here, which holds images with a box" in note_tip
          and not _OTHER_TERMS.search(note_tip), f"the note's tooltip says image: {note_tip[:300]}")
    check(js_at > 0 and "a folder of images with a box already drawn" in note_text
          and not _OTHER_TERMS.search(note_text), f"the note says image: {note_text}")
    check("read the folder of pictures whose boxes" not in tpl,
          "the box project's order sentence says image too")


def test_the_source_readers_catch_only_named_errors():
    """No catch-all on the path from a source to the panel and to Start
    Training, and the panel draws an error once, on the image count row."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "app.py"), encoding="utf-8") as f:
        app_src = f.read()
    a = app_src.find("def _step6_read_source(")
    b = app_src.find("def _step6_min_samples_dropped(")
    check(0 < a < b, "one reader serves the panel and Start Training")
    block = app_src[a:b]
    check("except (OSError, ValueError)" not in block and "except Exception" not in block
          and "except:" not in block, "the readers catch only named errors")
    check("_step6_source_problem(src_dir)" in app_src[app_src.find("def _run_step6("):],
          "Start Training asks the same reader before it launches")
    with open(os.path.join(here, "..", "static", "orchestrator.js"), encoding="utf-8") as f:
        js = f.read()
    f0 = js.find("async function refreshStep6DataSummary(")
    err = js[js.find("if (data && data.error) {", f0):]
    err = err[:err.find("return;")]
    check("appendPathText(picEl, data.error)" in err and "splitEl.textContent = ''" in err,
          "an error shows once, on the image count row, its paths breaking only after a slash, "
          "and the split row is cleared")
    check("picEl.classList.add('is-refusal')" in err, "the refusal sentence takes the warning amber")
    with open(os.path.join(here, "..", "static", "style.css"), encoding="utf-8") as f:
        css = f.read()
    rule = css[css.find("#s6-data-pictures.is-refusal"):][:80]
    check("#s6-data-pictures.is-refusal" in css and "var(--warning)" in rule,
          "in the same amber as the Train panel's other warnings")


# ---------------------------------------------------------------------------
# BBOX
# ---------------------------------------------------------------------------

def test_bbox_pinned_rule():
    """split_pins.json pins every image: the pinned rule counts it exactly,
    approximate False, no warning."""
    with _Roots() as roots:
        pins = {"set_g_000.jpg": "train", "set_g_001.jpg": "train", "set_g_002.jpg": "train",
                "set_g_003.jpg": "valid", "set_g_004.jpg": "test"}
        src = _make_bbox_source(roots.bbox, "set_g", 5, pins=pins)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["kind"] == "bbox", f"kind: {data}")
            check(data["label_noun"] == "boxes", f"{data}")
            check(data["n_images"] == 5, f"{data}")
            check(data["n_labels"] == 5, f"one box per image: {data}")
            check(data["n_background"] == 0, f"{data}")
            check(data["pictures_sentence"] == "5 images, 5 boxes, 1 class",
                  f"pictures_sentence: {data}")
            split = data["split"]
            check(split["rule"] == "pinned", f"rule: {split}")
            check((split["n_train"], split["n_valid"], split["n_test"]) == (3, 1, 1), f"{split}")
            check(split["approximate"] is False, f"the pinned rule is exact: {split}")
            check(split["sentence"] == "Split pinned by the dataset: 3 train, 1 validation, 1 test.",
                  f"sentence: {split['sentence']!r}")
            check(data["warnings"] == [], f"{data}")


def test_bbox_pinned_rule_keeps_the_trailing_noun_when_no_count_is_one():
    """With every count above 1 the pinned sentence keeps its trailing
    'images' noun, matching the design's own example ('5,300 train, 1,514
    validation, 758 test images.'); the noun drops only when a count is 1
    (test_bbox_pinned_rule)."""
    with _Roots() as roots:
        pins = {f"set_m_{i:03d}.jpg": split for i, split in enumerate(
            ["train"] * 4 + ["valid"] * 4 + ["test"] * 2)}
        src = _make_bbox_source(roots.bbox, "set_m", 10, pins=pins)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            split = data["split"]
            check((split["n_train"], split["n_valid"], split["n_test"]) == (4, 4, 2), f"{split}")
            check(split["sentence"] == "Split pinned by the dataset: 4 train, 4 validation, 2 test images.",
                  f"sentence: {split['sentence']!r}")


def test_bbox_singular_pictures_sentence_one_box_no_background():
    """One image, one box, one class, zero background: 'with no box' is left
    out entirely (0 is below the clause's threshold of 1)."""
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_n", 1)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check((data["n_images"], data["n_labels"], data["n_classes"], data["n_background"])
                  == (1, 1, 1, 0), f"{data}")
            check(data["pictures_sentence"] == "1 image, 1 box, 1 class",
                  f"pictures_sentence: {data}")


def test_bbox_one_background_image_reads_singular():
    """Exactly one background image: the clause reads '1 with no box', not
    '1 with no boxs' or the plural count word."""
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_o", 2, background_indices=(1,))
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_background"] == 1, f"{data}")
            check(data["pictures_sentence"] == "2 images, 1 box, 1 class, 1 with no box",
                  f"pictures_sentence: {data}")


def test_bbox_unreadable_pins_falls_back_to_random():
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_h", 5, pins_text="{not json at all")
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            split = data["split"]
            check(split["rule"] == "random", f"an unreadable pins file must fall back: {split}")
            check(split["approximate"] is True, f"{split}")
            check(data["warnings"] and "could not be read" in data["warnings"][0],
                  f"the fallback must be explained: {data['warnings']}")


def test_bbox_no_pins_file_is_random():
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_i", 8)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src,
                                        valid_ratio="0.25", test_ratio="0.125")
            check(status == 200, f"status {status}: {data}")
            split = data["split"]
            check(split["rule"] == "random", f"no pins file must read as random: {split}")
            check((split["n_train"], split["n_valid"], split["n_test"]) == (5, 2, 1), f"{split}")
            check(data["warnings"] == [], f"no pins file is the ordinary case, not a failure: {data}")


def test_bbox_background_images_counted():
    """Every image counts, whether or not it has a box; n_background is how
    many carry none (an empty label file, or no label file at all)."""
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_j", 4, background_indices=(2,))
        os.remove(os.path.join(src, "labels", "set_j_003.txt"))
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"status {status}: {data}")
            check(data["n_images"] == 4, f"every image counts on a box source: {data}")
            check(data["n_background"] == 2,
                  f"the empty label file and the missing one are both background: {data}")
            check(data["n_labels"] == 2, f"two images still carry one box each: {data}")


def test_bbox_project_blank_source_dir():
    """A bbox_training project's blank source_dir resolves to its own
    recorded box dataset, bypassing the staged-root validation the same way
    _recorded_training_source does for a launch."""
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_k", 3)
        with _bbox_project_client(src) as client:
            status, data = _get_summary(client)
            check(status == 200, f"status {status}: {data}")
            check(data["kind"] == "bbox", f"kind: {data}")
            check(os.path.basename(data["path"]) == "set_k", f"path: {data}")
            check(data["n_images"] == 3, f"{data}")


def test_bbox_source_refuses_a_segmentation_preview():
    with _Roots() as roots:
        src = _make_bbox_source(roots.bbox, "set_l", 3)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, task="segment")
            check(status == 400, f"a box source must refuse a segmentation preview: {status} {data}")
            check("can only preview a detector" in data.get("error", ""), f"{data}")


# ---------------------------------------------------------------------------
# ERRORS
# ---------------------------------------------------------------------------

def test_missing_folder_is_400():
    with _Roots() as roots:
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=os.path.join(roots.composite, "nope"))
            check(status == 400, f"a missing folder must answer 400: {status} {data}")
            check("error" in data, f"{data}")


def test_empty_all_images_does_not_crash():
    with _Roots() as roots:
        src = _make_outline_source(roots.composite, "set_empty", {})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src)
            check(status == 200, f"an empty source must not crash the route: {status} {data}")
            check(data["n_images"] == 0 and data["n_labels"] == 0, f"{data}")
            split = data["split"]
            check((split["n_train"], split["n_valid"], split["n_test"]) == (0, 0, 0), f"{split}")


def test_path_outside_the_allowed_roots_is_400():
    with _Roots() as roots:
        outside = os.path.join(roots.tmp, "elsewhere")
        os.makedirs(outside, exist_ok=True)
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=outside)
            check(status == 400, f"a path outside every root must answer 400: {status} {data}")
            check(outside in data.get("error", ""), f"the error must name the path: {data}")


def test_no_project_loaded_is_400():
    with _no_project_client() as client:
        status, data = _get_summary(client)
        check(status == 400, f"no project must answer 400: {status} {data}")
        check(data.get("error") == "No project loaded", f"{data}")


def test_unknown_task_is_400():
    with _Roots() as roots:
        src = _make_outline_source(roots.composite, "set_task", {"a.jpg": [0]})
        with _project_client() as client:
            status, data = _get_summary(client, source_dir=src, task="pose")
            check(status == 400, f"an unknown task must answer 400: {status} {data}")
            check("Unknown training task" in data.get("error", ""), f"{data}")


if __name__ == "__main__":
    print("Step 6 training-data summary (/api/step/6/source_summary)\n")
    print("OUTLINE:")
    run(test_outline_transect_rule)
    run(test_outline_random_fallback_when_no_transect_5_or_6)
    run(test_outline_pin_split_zero_is_random_with_no_warning)
    run(test_outline_transect_degraded_manifest_warns_before_auto_upgrading)
    run(test_outline_transect_mode_manifest_carries_no_upgrade_warning)
    run(test_outline_include_classes_filtering)
    run(test_outline_image_with_no_label_is_excluded)
    run(test_outline_counts_only_what_the_release_names)
    run(test_left_out_and_read_whole_lines_reach_the_panel)
    run(test_outline_hostile_basenames)
    run(test_outline_1500_image_timing_sanity)
    run(test_outline_default_source_is_the_project_export)
    run(test_outline_singular_pictures_sentence)
    print("BBOX:")
    run(test_bbox_pinned_rule)
    run(test_bbox_pinned_rule_keeps_the_trailing_noun_when_no_count_is_one)
    run(test_bbox_singular_pictures_sentence_one_box_no_background)
    run(test_bbox_one_background_image_reads_singular)
    run(test_bbox_unreadable_pins_falls_back_to_random)
    run(test_bbox_no_pins_file_is_random)
    run(test_bbox_background_images_counted)
    run(test_bbox_project_blank_source_dir)
    run(test_bbox_source_refuses_a_segmentation_preview)
    print("A SOURCE WHOSE RECORD CANNOT BE READ:")
    run(test_a_release_that_cannot_be_read_is_said_and_refused)
    run(test_an_old_record_that_cannot_be_read_is_said_and_refused)
    run(test_an_old_record_naming_a_missing_file_says_which_and_trains_on_the_rest)
    run(test_a_link_to_a_file_that_is_gone_is_a_missing_file)
    run(test_a_source_folder_that_cannot_be_listed_answers_500_with_a_sentence)
    run(test_the_source_readers_catch_only_named_errors)
    run(test_the_box_project_note_says_images)
    print("ERRORS:")
    run(test_missing_folder_is_400)
    run(test_empty_all_images_does_not_crash)
    run(test_path_outside_the_allowed_roots_is_400)
    run(test_no_project_loaded_is_400)
    run(test_unknown_task_is_400)

    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed.")
    if failed:
        print("\nFAILURES:")
        for name, _, detail in failed:
            print(f"--- {name} ---\n{detail}")
        sys.exit(1)
    sys.exit(0)
