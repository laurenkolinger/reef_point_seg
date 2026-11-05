"""Module: scripts/tests/test_export_project.py

Purpose: scripts/export_project.py copies a project to the export location, read only on the
         project, and refuses when that would lose work.
Inputs:  small projects built in a temporary folder.
Outputs: PASS lines and exit 0, or the failure and exit 1.
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOL = os.path.join(os.path.dirname(_HERE), "export_project.py")
_spec = importlib.util.spec_from_file_location("export_project", _TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

STEP4 = tool.STEP4_DIR


def make_project(root, name="run_26-11-02_AT", frames=3, targets=True):
    """Build a small project and return its folder."""
    run = os.path.join(root, name)
    raw = os.path.join(run, STEP4, "routed_input", "raw")
    os.makedirs(raw)
    for index in range(frames):
        with open(os.path.join(raw, "frame%d.jpeg" % index), "wb") as handle:
            handle.write(b"x" * 1000)
    os.makedirs(os.path.join(run, STEP4, "segmentations"))
    with open(os.path.join(run, tool.SEGMENTATIONS_REL), "w", encoding="utf-8") as handle:
        json.dump({"frame0.jpeg": {"masks": []}}, handle)
    os.makedirs(os.path.join(run, STEP4, "all_images"))
    os.symlink(os.path.join("..", "routed_input", "raw", "frame0.jpeg"), os.path.join(run, STEP4, "all_images", "frame0.jpeg"))
    os.makedirs(os.path.join(run, STEP4, "previews"))
    with open(os.path.join(run, STEP4, "previews", "frame0_seg.jpg"), "wb") as handle:
        handle.write(b"p" * 500)
    steps = {"3": {"config": {"target_species": ["PA"]}}} if targets else {}
    with open(os.path.join(run, "project.json"), "w", encoding="utf-8") as handle:
        json.dump({"id": name[4:], "steps": steps}, handle)
    return run


def snapshot(folder):
    """Return every file's checksum under a folder."""
    found = {}
    for current, _dirs, files in os.walk(folder):
        for name in files:
            full = os.path.join(current, name)
            if not os.path.islink(full):
                with open(full, "rb") as handle:
                    found[os.path.relpath(full, folder)] = hashlib.sha256(handle.read()).hexdigest()
    return found


def publish(run, dest, **kwargs):
    """Export with a fake /proc, so no real process can stop the test."""
    return tool.publish(run, dest, "AT", proc_root=os.path.join(dest, "no_proc"), root=os.path.dirname(run), **kwargs)


def expect_refusal(words, *args, **kwargs):
    """Fail unless the export stops and says the given words."""
    try:
        publish(*args, **kwargs)
    except tool.PublishError as exc:
        assert words in str(exc), str(exc)
        return
    raise AssertionError("no refusal, expected: " + words)


def test_size_and_problem():
    with tempfile.TemporaryDirectory() as root:
        run = make_project(root)
        assert tool.export_problem(run) == ""
        assert tool.project_size(run) == sum(os.path.getsize(full) for _rel, full in tool.list_files(run))
        assert all("previews" not in rel and "all_images" not in rel for rel, _full in tool.list_files(run))
        no_targets = make_project(root, "run_b", targets=False)
        assert "Choose Images" in tool.export_problem(no_targets)
        no_frames = make_project(root, "run_c", frames=0)
        assert "Place + Segment" in tool.export_problem(no_frames)


def test_export_is_read_only_and_verified():
    with tempfile.TemporaryDirectory() as root:
        run = make_project(os.path.join(root, "inprocess") if os.makedirs(os.path.join(root, "inprocess")) is None else root)
        dest = os.path.join(root, "projects")
        before = snapshot(run)
        result = publish(run, dest)
        assert snapshot(run) == before
        copy = os.path.join(dest, os.path.basename(run))
        listing = json.load(open(os.path.join(copy, "checksums.json"), encoding="utf-8"))
        for rel, entry in listing.items():
            with open(os.path.join(copy, rel), "rb") as handle:
                assert hashlib.sha256(handle.read()).hexdigest() == entry["sha256"], rel
        assert result["rev"] == 1 and not os.path.exists(os.path.join(copy, STEP4, "previews"))
        assert not [name for name in os.listdir(dest) if name.startswith(".publishing")]


def test_refusals():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"))
        dest = os.path.join(root, "projects")
        publish(run, dest)
        expect_refusal("already at the export location", run, dest)
        record_path = os.path.join(dest, os.path.basename(run), "vega_annotator.json")
        state = json.load(open(record_path, encoding="utf-8"))
        state["out"] = {"computer": "Legion"}
        json.dump(state, open(record_path, "w", encoding="utf-8"))
        expect_refusal("in use on Legion", run, dest, update=True)
        state["out"] = None
        state["history"].append({"action": "put_back"})
        json.dump(state, open(record_path, "w", encoding="utf-8"))
        expect_refusal("not taken back", run, dest, update=True)
        state["history"].append({"action": "vega_took_back"})
        json.dump(state, open(record_path, "w", encoding="utf-8"))
        assert publish(run, dest, update=True)["rev"] == 2


def test_the_history_keeps_the_purpose_and_a_log_failure_keeps_the_copy():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"))
        dest = os.path.join(root, "projects")
        real = tool.append_log

        def log_fails(*_args):
            raise OSError("disk full")

        tool.append_log = log_fails
        try:
            result = publish(run, dest, purpose="label on a laptop")
        finally:
            tool.append_log = real
        state = json.load(open(os.path.join(dest, os.path.basename(run), "vega_annotator.json"), encoding="utf-8"))
        assert state["history"][0]["purpose"] == "label on a laptop" and "could not be written" in result["log_note"]


def test_too_little_space_stops_before_copying():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"))
        dest = os.path.join(root, "projects")
        real = tool.shutil.disk_usage

        class Usage:
            free = 1

        tool.shutil.disk_usage = lambda _path: Usage()
        try:
            expect_refusal("too little free space", run, dest)
        finally:
            tool.shutil.disk_usage = real
        assert not os.listdir(dest)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS " + name)
    print("PASS test_export_project")
