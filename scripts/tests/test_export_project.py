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


def make_project(root, name="run_26-11-02_AT", frames=3, targets=True, frame_bytes=1000):
    """Build a small project and return its folder."""
    run = os.path.join(root, name)
    raw = os.path.join(run, STEP4, "routed_input", "raw")
    os.makedirs(raw)
    for index in range(frames):
        with open(os.path.join(raw, "frame%d.jpeg" % index), "wb") as handle:
            handle.write(b"x" * frame_bytes)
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


# ── T20261103-224609: export progress file ──────────────────────────────
# "save and close step at any phase of vega !!!! plus some progress bar for
# export" (Lauren). The per-file copy loop writes bytes_done/files_done
# against the totals, atomically, at most every PROGRESS_INTERVAL_S seconds,
# and removes the file once the export ends, success or failure.

def _with_progress_dir(state_dir, fn):
    """Run fn() with VICARIUS_VEGA_EXPORT_STATE_DIR pointed at state_dir,
    restoring whatever the variable held before, even if it was unset."""
    env_name = tool.PROGRESS_STATE_DIR_ENV
    had = env_name in os.environ
    previous = os.environ.get(env_name)
    os.environ[env_name] = state_dir
    try:
        return fn()
    finally:
        if had:
            os.environ[env_name] = previous
        else:
            os.environ.pop(env_name, None)


def _spy_on_progress_writes():
    """Wrap tool.write_export_progress to record every call's arguments
    while still writing the real file, and return (calls, restore)."""
    calls = []
    real = tool.write_export_progress

    def spy(run, files_done, files_total, bytes_done, bytes_total):
        calls.append((files_done, files_total, bytes_done, bytes_total))
        real(run, files_done, files_total, bytes_done, bytes_total)

    tool.write_export_progress = spy
    return calls, lambda: setattr(tool, "write_export_progress", real)


def test_progress_dir_reads_the_env_override_and_a_default():
    env_name = tool.PROGRESS_STATE_DIR_ENV
    had = env_name in os.environ
    previous = os.environ.get(env_name)
    try:
        os.environ.pop(env_name, None)
        default = tool.progress_state_dir()
        assert default.endswith(os.path.join(".local", "state", "vicarius", "vega_export"))
        assert "vicarius_drive" not in default
        os.environ[env_name] = "/tmp/some_override_dir"
        assert tool.progress_state_dir() == "/tmp/some_override_dir"
        assert tool.progress_path("run_x") == "/tmp/some_override_dir/run_x.json"
    finally:
        if had:
            os.environ[env_name] = previous
        else:
            os.environ.pop(env_name, None)


def test_progress_is_written_during_export_and_removed_after():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"), frames=5)
        dest = os.path.join(root, "projects")
        state_dir = os.path.join(root, "state")

        def go():
            calls, restore = _spy_on_progress_writes()
            try:
                result = publish(run, dest)
            finally:
                restore()
            return calls, result

        calls, result = _with_progress_dir(state_dir, go)
        assert calls, "at least one progress write happened"
        files_total_seen = {c[1] for c in calls}
        assert files_total_seen == {result["files"]}, "files_total never drifts mid-export"
        bytes_total_seen = {c[3] for c in calls}
        assert bytes_total_seen == {result["bytes"]}, "bytes_total never drifts mid-export"
        assert calls[0][:2] == (0, result["files"]), "the first write starts at 0 of the total"
        assert calls[-1][0] == calls[-1][1], "the last write reaches files_done == files_total"
        progress_file = tool.progress_path(os.path.basename(run))
        assert not os.path.exists(progress_file), "the progress file is gone once the export ends"
        assert not os.listdir(state_dir), "nothing else was left in the state folder either"


def test_progress_file_contents_match_the_fields_the_spec_names():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"), frames=2)
        dest = os.path.join(root, "projects")
        state_dir = os.path.join(root, "state")
        seen_payloads = []
        real_write = tool.write_export_progress

        def capture(run_name, files_done, files_total, bytes_done, bytes_total):
            real_write(run_name, files_done, files_total, bytes_done, bytes_total)
            path = tool.progress_path(run_name)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    seen_payloads.append(json.load(handle))

        tool.write_export_progress = capture
        try:
            _with_progress_dir(state_dir, lambda: publish(run, dest))
        finally:
            tool.write_export_progress = real_write
        assert seen_payloads, "at least one payload was captured on disk"
        for payload in seen_payloads:
            for field in ("run", "files_done", "files_total", "bytes_done", "bytes_total", "updated_at"):
                assert field in payload, f"progress payload carries {field}: {payload}"
            assert payload["run"] == os.path.basename(run)
            assert isinstance(payload["files_done"], int) and isinstance(payload["files_total"], int)
            assert isinstance(payload["bytes_done"], int) and isinstance(payload["bytes_total"], int)


def test_progress_throttles_to_at_most_every_two_seconds():
    """Adversarial: a huge file count. 40 tiny files copy in well under 2
    seconds in a test, so the 2-second throttle, not the file loop, decides
    how many writes happen: exactly the initial 0/N write and the final
    N/N write (index == files_total always writes, so the last file never
    waits out the throttle)."""
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"), frames=40, frame_bytes=10)
        dest = os.path.join(root, "projects")
        state_dir = os.path.join(root, "state")

        def go():
            calls, restore = _spy_on_progress_writes()
            try:
                publish(run, dest)
            finally:
                restore()
            return calls

        calls = _with_progress_dir(state_dir, go)
        assert len(calls) == 2, f"a fast export writes only the first and last progress states: {calls}"


def test_progress_survives_an_unwritable_state_folder():
    """Adversarial: the state folder cannot be created (a file sits where a
    directory is expected). The export itself must still succeed; a
    progress readout is never allowed to fail it."""
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"), frames=3)
        dest = os.path.join(root, "projects")
        blocker = os.path.join(root, "blocker_file")
        with open(blocker, "w", encoding="utf-8") as handle:
            handle.write("not a directory")
        state_dir = os.path.join(blocker, "vega_export")  # parent is a file: makedirs must fail
        expected_files = len(tool.list_files(run))

        result = _with_progress_dir(state_dir, lambda: publish(run, dest))
        assert result["files"] == expected_files, "the export completed normally despite the unwritable state folder"
        assert not os.path.exists(state_dir), "nothing was created where a file already sat"


def test_progress_for_a_zero_byte_project():
    """Adversarial: every frame is a zero-byte file (project.json and the
    segmentations store still carry a few bytes of their own, so the total
    is small but not exactly zero). The progress file must still be
    well-formed and the export must still succeed, with no crash over a
    near-zero total and no file miscounted."""
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"), frames=4, frame_bytes=0)
        dest = os.path.join(root, "projects")
        state_dir = os.path.join(root, "state")

        def go():
            calls, restore = _spy_on_progress_writes()
            try:
                result = publish(run, dest)
            finally:
                restore()
            return calls, result

        calls, result = _with_progress_dir(state_dir, go)
        assert result["bytes"] < 1000, f"the frames themselves contributed nothing but metadata still did: {result['bytes']}"
        assert calls, "progress still wrote despite a near-zero byte total"
        bytes_total_seen = {c[3] for c in calls}
        assert bytes_total_seen == {result["bytes"]}, "bytes_total is stable and matches the real total throughout"
        assert calls[-1][0] == calls[-1][1] == result["files"], "every frame was still counted as a file"


def test_progress_file_is_removed_after_an_interrupted_copy():
    """Adversarial: the copy loop raises partway through (a file vanishes,
    a disk error). publish() must still raise (nothing here hides a real
    failure), and the progress file must not be left behind claiming an
    export that no longer exists."""
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "inprocess"))
        run = make_project(os.path.join(root, "inprocess"), frames=5)
        dest = os.path.join(root, "projects")
        state_dir = os.path.join(root, "state")
        real_copy = tool.copy_with_hash
        calls = [0]

        def flaky_copy(src, dst):
            calls[0] += 1
            if calls[0] == 3:
                raise OSError("simulated disk error mid-copy")
            return real_copy(src, dst)

        tool.copy_with_hash = flaky_copy
        try:
            raised = False
            try:
                _with_progress_dir(state_dir, lambda: publish(run, dest))
            except OSError:
                raised = True
            assert raised, "the interruption must propagate, never be swallowed"
        finally:
            tool.copy_with_hash = real_copy
        progress_file = tool.progress_path(os.path.basename(run))
        assert not os.path.exists(progress_file), "no progress file survives an interrupted export"
        assert not os.path.exists(os.path.join(dest, os.path.basename(run))), \
            "and the half-copied export never replaces the (absent) target either"


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS " + name)
    print("PASS test_export_project")
