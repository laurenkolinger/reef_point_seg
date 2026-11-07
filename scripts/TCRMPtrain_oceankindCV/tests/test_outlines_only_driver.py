#!/usr/bin/env python
"""Tests for the "Train only on images with outlines" box (Task B).

Two things are exercised here, one with a stub and one for real:

  driver     run_step6.sh's run_split, driven with a stub python (the same
             approach as test_run_step6_task.py): TCRMP_STEP6_OUTLINES_ONLY
             must append --outlines-only to whichever splitter
             TCRMP_STEP6_PIN_SPLIT selects, "0" or unset must append nothing,
             and any other value must refuse with exit code 2 and name the
             variable. No split runs, no model loads, no GPU is touched.

  legacy     bal_train_test_split.py's own --outlines-only flag, run for
             real (plain Python, no GPU) against a tempdir fixture of
             all_images/ + all_labels/ + data.yaml: outlined images survive,
             an empty-label image and a class-filter-emptied image do not,
             and a source with only empty labels exits nonzero. Counted with
             os.listdir independently of the splitter's own progress prints.

Run: REPO/env/bin/python scripts/TCRMPtrain_oceankindCV/tests/test_outlines_only_driver.py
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
import shutil
import subprocess
import sys
import tempfile

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOL = os.path.abspath(os.path.join(_HERE, ".."))
_SCRIPT = os.path.join(_TOOL, "run_step6.sh")
_SPLITTER = os.path.join(_TOOL, "oceankind_CV", "tools", "bal_train_test_split.py")

_fail = 0


def check(cond, msg):
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


STUB = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_LOG"
exit 0
"""


root = tempfile.mkdtemp(prefix="outlines_only_driver_test_")
try:
    # =======================================================================
    # Part 1: run_step6.sh's run_split, driven with a stub python. No real
    # splitter runs; only the composed command line is checked.
    # =======================================================================
    stub = os.path.join(root, "stub_python.sh")
    write(stub, STUB)
    os.chmod(stub, 0o755)

    step5 = os.path.join(root, "step5_export")
    os.makedirs(os.path.join(step5, "all_images"), exist_ok=True)
    step6 = os.path.join(root, "step6_trainSegmentation")

    def run_split(env_extra, log_name="stub.log"):
        """Run `run_step6.sh split <step5> <step6>` with the stub python.

        Returns (proc, logged_command_line_or_None).
        """
        log = os.path.join(root, log_name)
        if os.path.exists(log):
            os.remove(log)
        env = dict(os.environ)
        env.pop("TCRMP_STEP6_OUTLINES_ONLY", None)
        env.pop("TCRMP_STEP6_PIN_SPLIT", None)
        env.update({
            "TCRMP_STEP6_PYTHON": stub,
            "STUB_LOG": log,
        })
        env.update(env_extra or {})
        proc = subprocess.run(["bash", _SCRIPT, "split", step5, step6],
                               capture_output=True, text=True, env=env)
        line = None
        if os.path.isfile(log):
            lines = [ln for ln in open(log).read().splitlines() if ln.strip()]
            line = lines[0] if lines else None
        return proc, line

    print("\n-- outlines-only forwarded to the pinned splitter --")
    proc, line = run_split({"TCRMP_STEP6_OUTLINES_ONLY": "1", "TCRMP_STEP6_PIN_SPLIT": "1"})
    check(proc.returncode == 0, f"PIN_SPLIT=1 OUTLINES_ONLY=1 exits 0 (stderr: {proc.stderr.strip()[-200:]})")
    check(bool(line) and "pinned_split.py" in line, f"the pinned splitter is invoked (got {line})")
    check(bool(line) and "--outlines-only" in line.split(),
          f"--outlines-only is appended to the pinned splitter's command (got {line})")

    print("\n-- outlines-only forwarded to the legacy splitter --")
    proc, line = run_split({"TCRMP_STEP6_OUTLINES_ONLY": "1", "TCRMP_STEP6_PIN_SPLIT": "0"})
    check(proc.returncode == 0, f"PIN_SPLIT=0 OUTLINES_ONLY=1 exits 0 (stderr: {proc.stderr.strip()[-200:]})")
    check(bool(line) and "bal_train_test_split.py" in line, f"the legacy splitter is invoked (got {line})")
    check(bool(line) and "--outlines-only" in line.split(),
          f"--outlines-only is appended to the legacy splitter's command (got {line})")

    print("\n-- OUTLINES_ONLY=0 appends nothing, either splitter --")
    proc, line = run_split({"TCRMP_STEP6_OUTLINES_ONLY": "0", "TCRMP_STEP6_PIN_SPLIT": "1"})
    check(proc.returncode == 0, "PIN_SPLIT=1 OUTLINES_ONLY=0 exits 0")
    check(bool(line) and "--outlines-only" not in line.split(),
          f"the pinned splitter's command carries no --outlines-only (got {line})")
    proc, line = run_split({"TCRMP_STEP6_OUTLINES_ONLY": "0", "TCRMP_STEP6_PIN_SPLIT": "0"})
    check(proc.returncode == 0, "PIN_SPLIT=0 OUTLINES_ONLY=0 exits 0")
    check(bool(line) and "--outlines-only" not in line.split(),
          f"the legacy splitter's command carries no --outlines-only (got {line})")

    print("\n-- unset TCRMP_STEP6_OUTLINES_ONLY appends nothing, either splitter --")
    proc, line = run_split({"TCRMP_STEP6_PIN_SPLIT": "1"})
    check(proc.returncode == 0, "PIN_SPLIT=1, OUTLINES_ONLY unset, exits 0")
    check(bool(line) and "--outlines-only" not in line.split(),
          f"the pinned splitter's command carries no --outlines-only when unset (got {line})")
    proc, line = run_split({"TCRMP_STEP6_PIN_SPLIT": "0"})
    check(proc.returncode == 0, "PIN_SPLIT=0, OUTLINES_ONLY unset, exits 0")
    check(bool(line) and "--outlines-only" not in line.split(),
          f"the legacy splitter's command carries no --outlines-only when unset (got {line})")

    print("\n-- an invalid TCRMP_STEP6_OUTLINES_ONLY is refused --")
    for bad in ("yes", "2"):
        proc, line = run_split({"TCRMP_STEP6_OUTLINES_ONLY": bad, "TCRMP_STEP6_PIN_SPLIT": "1"})
        check(proc.returncode == 2, f"OUTLINES_ONLY={bad!r} exits 2 (got rc={proc.returncode})")
        check("TCRMP_STEP6_OUTLINES_ONLY" in proc.stderr,
              f"the error names the variable (stderr: {proc.stderr.strip()})")
        check(line is None, f"nothing is invoked when the value is refused (got {line})")

    # =======================================================================
    # Part 2: bal_train_test_split.py's --outlines-only, run for real.
    # =======================================================================
    IMG_BYTES = b"\xff\xd8\xff\xd9"
    CLASS_NAMES = {0: "SS", 1: "MCAV"}

    def label_lines(class_ids):
        """One YOLO-seg polygon line per class id; empty string for no lines."""
        return "".join(f"{c} 0.5 0.5 0.1 0.1 0.5 0.4 0.4 0.5\n" for c in class_ids)

    def make_export(export_root, frames, names=CLASS_NAMES):
        """frames: list of (basename, class_ids_or_None); None writes an empty
        label file. Writes all_images/<name>.jpeg + all_labels/<name>.txt +
        data.yaml under export_root."""
        img_dir = os.path.join(export_root, "all_images")
        lbl_dir = os.path.join(export_root, "all_labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for name, class_ids in frames:
            with open(os.path.join(img_dir, name + ".jpeg"), "wb") as fh:
                fh.write(IMG_BYTES)
            text = "" if class_ids is None else label_lines(class_ids)
            with open(os.path.join(lbl_dir, name + ".txt"), "w") as fh:
                fh.write(text)
        with open(os.path.join(export_root, "data.yaml"), "w") as fh:
            yaml.dump({"path": export_root, "train": "all_images", "val": "all_images",
                       "names": names}, fh)

    def images_in_splits(out_dir):
        """Basenames present anywhere under <out_dir>/{train,valid,test}/images,
        counted with os.listdir independently of the splitter's own prints."""
        names = set()
        for split in ("train", "valid", "test"):
            img_dir = os.path.join(out_dir, split, "images")
            if os.path.isdir(img_dir):
                names.update(os.listdir(img_dir))
        return names

    def run_legacy_splitter(src, out, extra_args):
        """Run bal_train_test_split.py for real with the test's own interpreter
        (plain Python, no GPU)."""
        argv = [sys.executable, _SPLITTER,
                "--src", src, "--out", out,
                "--valid", "0.2", "--test", "0.2",
                "--min_samples", "1", "--yes"] + extra_args
        return subprocess.run(argv, capture_output=True, text=True)

    # Fixture: 10 outlined (class 0), 5 excluded-only (class 1), 5 empty-label.
    src = os.path.join(root, "legacy_export")
    frames = (
        [(f"outlined_{i}", [0]) for i in range(10)]
        + [(f"excluded_{i}", [1]) for i in range(5)]
        + [(f"empty_{i}", None) for i in range(5)]
    )
    make_export(src, frames)
    outlined_names = {f"outlined_{i}.jpeg" for i in range(10)}
    excluded_names = {f"excluded_{i}.jpeg" for i in range(5)}
    empty_names = {f"empty_{i}.jpeg" for i in range(5)}

    print("\n-- legacy splitter: --outlines-only with --include-classes --")
    out_a = os.path.join(root, "legacy_out_a")
    proc = run_legacy_splitter(src, out_a, ["--include-classes", "0", "--outlines-only"])
    check(proc.returncode == 0, f"exits 0 (stderr: {proc.stderr.strip()[-300:]})")
    present_a = images_in_splits(out_a)
    check(present_a == outlined_names,
          f"only the outlined images are written (got {sorted(present_a)})")
    check(not (present_a & empty_names), "empty-label images are absent")
    check(not (present_a & excluded_names), "class-filter-emptied images are absent")

    print("\n-- legacy splitter: --outlines-only, no --include-classes --")
    out_c = os.path.join(root, "legacy_out_c")
    proc = run_legacy_splitter(src, out_c, ["--outlines-only"])
    check(proc.returncode == 0, f"exits 0 (stderr: {proc.stderr.strip()[-300:]})")
    present_c = images_in_splits(out_c)
    check(outlined_names <= present_c, "outlined images are present")
    check(excluded_names <= present_c,
          "with no class filter, any class counts as an outline, so excluded images stay")
    check(not (present_c & empty_names), "empty-label images are absent")

    print("\n-- legacy splitter: without the flag, empty-label images stay --")
    out_b = os.path.join(root, "legacy_out_b")
    proc = run_legacy_splitter(src, out_b, [])
    check(proc.returncode == 0, f"exits 0 (stderr: {proc.stderr.strip()[-300:]})")
    present_b = images_in_splits(out_b)
    check(empty_names <= present_b,
          f"empty-label images are still written without --outlines-only (got {sorted(present_b)})")
    check(outlined_names <= present_b, "outlined images are present too")
    check(excluded_names <= present_b, "excluded-only images are present too (no class filter given)")

    print("\n-- legacy splitter: only empty labels exits nonzero --")
    only_empty_src = os.path.join(root, "legacy_only_empty")
    make_export(only_empty_src, [(f"empty_{i}", None) for i in range(3)], names={0: "SS"})
    out_d = os.path.join(root, "legacy_out_d")
    proc = run_legacy_splitter(only_empty_src, out_d, ["--outlines-only"])
    check(proc.returncode != 0, f"a source of only empty labels exits nonzero (got rc={proc.returncode})")
    check("Train only on images with outlines" in proc.stdout,
          f"the error names the box (stdout tail: {proc.stdout.strip()[-300:]})")
    check(not os.path.isdir(os.path.join(out_d, "train", "images")) or not os.listdir(
          os.path.join(out_d, "train", "images")),
          "no outlined images are written when nothing remains")
finally:
    shutil.rmtree(root, ignore_errors=True)

print("PASS" if _fail == 0 else f"{_fail} FAILED")
sys.exit(1 if _fail else 0)
