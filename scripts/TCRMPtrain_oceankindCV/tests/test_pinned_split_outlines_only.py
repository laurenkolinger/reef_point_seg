"""Tests for pinned_split.py's --outlines-only flag ("Train only on images
with outlines"): images_with_outlines() in isolation, then the flag's effect
on write_dataset, build_manifest and main() end to end (left_out, counts,
split_fingerprint, the empty-train guard, replay and rebuild stability).

Run: env/bin/python scripts/TCRMPtrain_oceankindCV/tests/test_pinned_split_outlines_only.py"""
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
import os
import shutil
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import pinned_split as PS  # noqa: E402
import detect_dataset as DD  # sibling of pinned_split.py in src/, same sys.path entry  # noqa: E402

_fail = 0


def check(cond, msg):
    """Record a failed check: count it and print FAIL with ``msg``."""
    global _fail
    if not cond:
        _fail += 1
        print("FAIL:", msg)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------
CLASS_NAMES = {0: "SS", 1: "MCAV"}

# Minimal placeholder "image" content: pinned_split.py never opens image
# bytes, it only copies files by name, so content is irrelevant.
IMG_BYTES = b"\xff\xd8\xff\xd9"

DEFAULT_ARGS = ["--min_samples", "1"]


def _label_text(classes):
    """YOLO-seg label lines, one polygon per class id in ``classes``."""
    return "".join(f"{c} 0.5 0.5 0.1 0.1 0.5 0.4 0.4 0.5\n" for c in classes)


def tname(site, transect, seq):
    """A TCRMP frame stem for ``site`` on ``transect`` (1-6), sequence ``seq``
    (0-99): the stem's trailing _T<3 digits> has ``transect`` as its first
    digit, so parse_transect reads it back as that transect."""
    return f"TCRMP20200101_clip_{site}_T{transect}{seq:02d}"


def make_export(root, frames, names=None):
    """Write all_images/<stem>.jpeg + all_labels/<stem>.txt + data.yaml.

    ``frames`` is a list of (stem, content) pairs. ``content`` is a list of
    class ids (an ordinary label file, possibly []  for an empty one), a raw
    string (written verbatim, for a malformed-line fixture), or None (no
    label file at all, for the missing-label-file case)."""
    img_dir = os.path.join(root, "all_images")
    lbl_dir = os.path.join(root, "all_labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    for stem, content in frames:
        with open(os.path.join(img_dir, stem + ".jpeg"), "wb") as f:
            f.write(IMG_BYTES)
        if content is None:
            continue
        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            f.write(content if isinstance(content, str) else _label_text(content))
    with open(os.path.join(root, "data.yaml"), "w") as f:
        yaml.dump({"path": root, "train": "all_images", "val": "all_images",
                   "names": names or CLASS_NAMES}, f)


def _write_label(label_dir, stem, content):
    """Write <label_dir>/<stem>.txt with ``content`` (a list of class ids,
    or raw text when content is a string); nothing is written when content
    is None (the missing-label-file case)."""
    if content is None:
        return
    with open(os.path.join(label_dir, stem + ".txt"), "w") as f:
        f.write(content if isinstance(content, str) else _label_text(content))


def read_manifest(out_dir):
    """The split_manifest.json under ``out_dir`` as a dict."""
    with open(os.path.join(out_dir, "split_manifest.json")) as f:
        return json.load(f)


def write_manifest(out_dir, doc):
    """Write ``doc`` as <out_dir>/split_manifest.json and return its path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "split_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return path


def split_basenames(out_dir, split):
    """Image basenames under <out_dir>/<split>/images; empty set when absent."""
    img_dir = os.path.join(out_dir, split, "images")
    if not os.path.isdir(img_dir):
        return set()
    return set(os.listdir(img_dir))


def run_split(argv):
    """Run pinned_split.main(argv) with stdout captured. Returns
    (exit_code, stdout): 0 for a clean return, else the SystemExit code."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = PS.main(argv)
        except SystemExit as se:
            return se.code, buf.getvalue()
    return (rc or 0), buf.getvalue()


# ---------------------------------------------------------------------------
# Unit checks: images_with_outlines() in isolation, no full export needed.
# ---------------------------------------------------------------------------
_unit_tmp = tempfile.mkdtemp(prefix="outlines_only_unit_")
try:
    _write_label(_unit_tmp, "empty", [])
    _write_label(_unit_tmp, "missing", None)
    _write_label(_unit_tmp, "kept0", [0])
    _write_label(_unit_tmp, "kept1", [1])
    _write_label(_unit_tmp, "mixed", [0, 1])
    _write_label(_unit_tmp, "malformed_then_valid", "abc bad\n0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    _write_label(_unit_tmp, "malformed_only", "abc bad\n")
    _write_label(_unit_tmp, "dropped_only", [1])

    pins_unit = {name: "train" for name in
                ("empty", "missing", "kept0", "kept1", "mixed",
                 "malformed_then_valid", "malformed_only", "dropped_only")}

    # No class filter, nothing dropped: an image keeps an outline only when
    # it carries at least one real (parseable) label line. dropped_only
    # carries class 1, same as kept1; it earns its name in a later check,
    # where dropped_ids actually drops class 1.
    kept_all = PS.images_with_outlines(pins_unit, _unit_tmp, None, set())
    check(kept_all == {"kept0", "kept1", "mixed", "malformed_then_valid", "dropped_only"},
          f"with no filter and nothing dropped, every image with a real label line is kept (got {sorted(kept_all)})")
    check("empty" not in kept_all, "an empty label file leaves the image out")
    check("missing" not in kept_all, "a missing label file leaves the image out")
    check("malformed_only" not in kept_all,
          "a label file with only a malformed line leaves the image out")

    # --include-classes {0}: an image whose only real line is class 1 is left
    # out even though it has a label file; one with a class-0 line among
    # others is kept.
    kept_incl0 = PS.images_with_outlines(pins_unit, _unit_tmp, {0}, set())
    check(kept_incl0 == {"kept0", "mixed", "malformed_then_valid"},
          f"--include-classes 0 keeps only images with a kept-class line (got {sorted(kept_incl0)})")
    check("kept1" not in kept_incl0, "an image whose only class is unticked is left out")

    # class 1 dropped by apply_min_samples_and_coverage: an image whose only
    # line is class 1 is left out even with no --include-classes filter, and
    # a malformed line is skipped, the image judged on what remains.
    kept_dropped1 = PS.images_with_outlines(pins_unit, _unit_tmp, None, {1})
    check("dropped_only" not in kept_dropped1 and "kept1" not in kept_dropped1,
          f"a class dropped by min_samples leaves its image out (got {sorted(kept_dropped1)})")
    check("kept0" in kept_dropped1 and "mixed" in kept_dropped1,
          "an image with a surviving class is kept once its dropped class is ignored")
    check("malformed_then_valid" in kept_dropped1,
          "a malformed line is skipped and the image is judged on its remaining line")
except Exception as e:
    _fail += 1
    print("FAIL: images_with_outlines unit checks raised", repr(e))
finally:
    shutil.rmtree(_unit_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# End-to-end named cases, run through pinned_split.main().
# ---------------------------------------------------------------------------

def test_empty_label_file_left_out(root):
    """An image pinned to train whose label file is empty is left out: named
    in left_out at its pinned split, absent from train/images, but still
    present in pinned."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(3)]
    frames.append((tname("AAA", 1, 9), []))  # train, empty label
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"a fixture with one empty-label train image exits cleanly (rc={rc})")
    m = read_manifest(out)
    empty_name = tname("AAA", 1, 9) + ".jpeg"
    check(m["left_out"] == {empty_name: "train"},
          f"the empty-label image is named in left_out at its pinned split (got {m['left_out']})")
    check(empty_name in m["pinned"] and m["pinned"][empty_name] == "train",
          "pinned still holds the empty-label image at its split")
    check(empty_name not in split_basenames(out, "train"),
          "the empty-label image is not written to train/images")


def test_unticked_classes_left_out(root):
    """--include-classes 0: an image whose only line is the unticked class 1
    is left out, even though it has real outlines."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(3)]
    frames.append((tname("AAA", 1, 9), [1]))  # train, class 1 only
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only",
                       "--include-classes", "0"] + DEFAULT_ARGS)
    check(rc == 0, f"an include-classes fixture exits cleanly (rc={rc})")
    m = read_manifest(out)
    unticked_name = tname("AAA", 1, 9) + ".jpeg"
    check(m["left_out"] == {unticked_name: "train"},
          f"the unticked-class image is left out (got {m['left_out']})")
    check(unticked_name not in split_basenames(out, "train"),
          "the unticked-class image is not written to train/images")


def test_ticked_line_kept_despite_other_excluded_lines(root):
    """An image carrying both a kept and an excluded class keeps its one
    ticked line and is written, not left out."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(3)]
    frames.append((tname("AAA", 1, 9), [0, 1]))  # train, class 0 AND 1
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only",
                       "--include-classes", "0"] + DEFAULT_ARGS)
    check(rc == 0, f"a mixed-class fixture exits cleanly (rc={rc})")
    m = read_manifest(out)
    mixed_name = tname("AAA", 1, 9) + ".jpeg"
    check(mixed_name not in m["left_out"],
          f"an image with one ticked line among others is kept, not left out (got {m['left_out']})")
    check(mixed_name in split_basenames(out, "train"),
          "the image with a kept class line is written to train/images")


def test_min_samples_drop_leaves_image_out(root):
    """A class dropped by --min_samples (too few TRAIN instances) leaves an
    image whose only class is that one out, with no --include-classes
    filter involved."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    # Plenty of class-0 train images (>= min_samples), and 2 class-1-only
    # train images, below the default min_samples=10 threshold.
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4) for i in range(3)]
    frames.append((tname("AAA", 5, 0), [0]))  # valid
    frames.append((tname("AAA", 6, 0), [0]))  # test
    frames.append((tname("AAA", 1, 90), [1]))
    frames.append((tname("AAA", 1, 91), [1]))
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only"])  # default min_samples=10
    check(rc == 0, f"a min_samples-drop fixture exits cleanly (rc={rc})")
    check("class 1" in log and "min_samples" in log, "the drop is logged naming class 1 and min_samples")
    m = read_manifest(out)
    left_out_names = {tname("AAA", 1, 90) + ".jpeg", tname("AAA", 1, 91) + ".jpeg"}
    check(set(m["left_out"]) == left_out_names,
          f"both class-1-only images are left out once class 1 is dropped (got {m['left_out']})")
    check(all(m["left_out"][n] == "train" for n in left_out_names),
          "both are left out at their pinned split, train")
    check(not (left_out_names & split_basenames(out, "train")),
          "neither class-1-only image is written to train/images")


def test_missing_label_file_left_out(root):
    """An image with no label file at all is left out, under the same rule
    as an empty one."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(3)]
    frames.append((tname("AAA", 1, 9), None))  # train, no label file
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"a missing-label-file fixture exits cleanly (rc={rc})")
    m = read_manifest(out)
    missing_name = tname("AAA", 1, 9) + ".jpeg"
    check(m["left_out"] == {missing_name: "train"},
          f"the no-label-file image is left out (got {m['left_out']})")
    check(missing_name in m["pinned"], "pinned still holds the no-label-file image")
    check(missing_name not in split_basenames(out, "train"),
          "the no-label-file image is not written to train/images")


def test_malformed_line_skipped_image_judged_on_remaining(root):
    """A label file whose first line is malformed and whose second line
    names a kept class is judged on the remaining line and kept, with the
    skip still reported."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(3)]
    malformed_stem = tname("AAA", 1, 9)
    frames.append((malformed_stem, "abc 0.1 0.1 0.2 0.2 0.3 0.3\n0 0.1 0.1 0.2 0.2 0.3 0.3\n"))
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"a malformed-line fixture exits cleanly (rc={rc})")
    check("'abc'" in log, f"the malformed line is still reported (log={log.strip()[-200:]!r})")
    m = read_manifest(out)
    malformed_name = malformed_stem + ".jpeg"
    check(malformed_name not in m["left_out"],
          f"the image is judged on its remaining valid line and kept (left_out={m['left_out']})")
    check(malformed_name in split_basenames(out, "train"),
          "the image with one valid remaining line is written to train/images")


def test_left_out_names_each_image_with_its_pinned_split(root):
    """left_out names a no-outline image in every one of train, valid and
    test, each at the split it is pinned to; pinned still holds all three."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4, 5, 6) for i in range(3)]
    train_empty = tname("AAA", 1, 9)
    valid_empty = tname("AAA", 5, 9)
    test_empty = tname("AAA", 6, 9)
    frames.append((train_empty, []))
    frames.append((valid_empty, []))
    frames.append((test_empty, []))
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"a 3-split no-outline fixture exits cleanly (rc={rc})")
    m = read_manifest(out)
    expected = {train_empty + ".jpeg": "train", valid_empty + ".jpeg": "valid",
               test_empty + ".jpeg": "test"}
    check(m["left_out"] == expected,
          f"left_out names each no-outline image at its pinned split (got {m['left_out']})")
    for name, split in expected.items():
        check(name in m["pinned"] and m["pinned"][name] == split,
              f"pinned still holds {name} at {split}")
        check(name not in split_basenames(out, split),
              f"{name} is not written to {split}/images")


def test_pinned_holds_every_image_including_left_out(root):
    """pinned's key set equals every source basename, left-out images
    included, regardless of the flag."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4, 5, 6) for i in range(3)]
    frames.append((tname("AAA", 1, 9), []))  # left out
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"exits cleanly (rc={rc})")
    m = read_manifest(out)
    all_names = {stem + ".jpeg" for stem, _ in frames}
    check(set(m["pinned"]) == all_names,
          f"pinned holds exactly every source image (missing {all_names - set(m['pinned'])}, "
          f"extra {set(m['pinned']) - all_names})")
    check(len(m["left_out"]) == 1, f"exactly one image is left out (got {m['left_out']})")


def test_counts_and_fingerprint_match_detect_dataset_over_written_images(root):
    """counts and split_fingerprint are computed over the images actually
    written (pinned minus left_out), matching detect_dataset.split_fingerprint
    applied to that same written table."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4, 5, 6) for i in range(3)]
    frames.append((tname("AAA", 1, 9), []))
    frames.append((tname("AAA", 6, 9), None))
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"exits cleanly (rc={rc})")
    m = read_manifest(out)
    written = {name: split for name, split in m["pinned"].items() if name not in m["left_out"]}
    check(m["counts"] == {s: sum(1 for v in written.values() if v == s)
                          for s in ("train", "valid", "test")},
          f"counts are over the written images only (got {m['counts']})")
    check(m["split_fingerprint"] == DD.split_fingerprint(written),
          "split_fingerprint equals detect_dataset.split_fingerprint over the written table")
    check(m["split_fingerprint"] != DD.split_fingerprint(m["pinned"]),
          "the fingerprint over written images differs from the fingerprint over every pinned image")


def test_flag_off_gives_empty_left_out_and_fingerprint_over_pinned(root):
    """With the flag off, left_out == {}, outlines_only is false, and counts
    and split_fingerprint are exactly as before the flag existed: computed
    over the full pinned table, including a no-outline image."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4, 5, 6) for i in range(3)]
    frames.append((tname("AAA", 1, 9), []))  # would be left out if the flag were on
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out] + DEFAULT_ARGS)  # flag NOT passed
    check(rc == 0, f"exits cleanly with the flag off (rc={rc})")
    m = read_manifest(out)
    check(m["outlines_only"] is False, f"outlines_only is false when the flag is off (got {m['outlines_only']})")
    check(m["left_out"] == {}, f"left_out is empty when the flag is off (got {m['left_out']})")
    check(m["split_fingerprint"] == DD.split_fingerprint(m["pinned"]),
          "with the flag off, the fingerprint covers the full pinned table")
    no_outline_name = tname("AAA", 1, 9) + ".jpeg"
    check(no_outline_name in split_basenames(out, "train"),
          "with the flag off, the no-outline image is written exactly as before the flag existed")


def test_rebuild_toggle_flag_keeps_every_pin_identical(root):
    """Rebuilding the same export with the flag on, then off, then on again
    never moves a pin: pinned is byte-identical across all three runs."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4, 5, 6) for i in range(3)]
    frames.append((tname("AAA", 1, 9), []))
    make_export(src, frames)
    rc1, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc1 == 0, f"run 1 (flag on) exits cleanly (rc={rc1})")
    pinned1 = read_manifest(out)["pinned"]
    rc2, _ = run_split(["--src", src, "--out", out] + DEFAULT_ARGS)
    check(rc2 == 0, f"run 2 (flag off) exits cleanly (rc={rc2})")
    pinned2 = read_manifest(out)["pinned"]
    rc3, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc3 == 0, f"run 3 (flag on again) exits cleanly (rc={rc3})")
    pinned3 = read_manifest(out)["pinned"]
    check(pinned1 == pinned2 == pinned3,
          "toggling --outlines-only on, off, then on again never moves a pin")


def test_pinned_random_manifest_replay_with_flag_does_not_exit(root):
    """A pinned-random manifest that already holds out a no-outline image is
    replayed cleanly with --outlines-only: `images` is never filtered before
    assignment, so a held-out no-outline image is never read as absent."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(12)]
    no_outline_stem = tname("AAA", 6, 0)
    frames.append((no_outline_stem, []))  # pinned to test, carries no outline
    outlined_test_stem = tname("AAA", 6, 1)
    frames.append((outlined_test_stem, [0]))  # keeps the test split non-empty
    make_export(src, frames)
    pins = {stem + ".jpeg": "train" for stem, _ in frames[:-2]}
    pins[no_outline_stem + ".jpeg"] = "test"
    pins[outlined_test_stem + ".jpeg"] = "test"
    manifest = PS.build_manifest("pinned-random", {5}, {6}, pins,
                                 seed="1", valid_frac=0.2, test_frac=0.1)
    write_manifest(out, manifest)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only", "--min_samples", "1"])
    check(rc == 0, f"a pinned-random manifest replayed with --outlines-only exits cleanly (rc={rc})")
    m = read_manifest(out)
    no_outline_name = no_outline_stem + ".jpeg"
    check(m["pinned"].get(no_outline_name) == "test",
          "the no-outline image's pin is replayed unchanged at its prior split")
    check(m["left_out"].get(no_outline_name) == "test",
          f"the no-outline image is named in left_out at its pinned split (got {m['left_out']})")


def test_empty_train_after_filtering_exits_2_and_writes_nothing(root):
    """When every image has no outline, the raw split still has a non-empty
    train (so the existing guard does not fire), but --outlines-only leaves
    it empty: the new guard names the box and exits 2 before anything is
    written."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    # No parseable transect -> assign_degrade_random -> nonzero raw train.
    frames = [(f"TCRMP20200101_clip_AAA_frame{i}", []) for i in range(8)]
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 2, f"filtering every image to empty train exits 2 (rc={rc})")
    check("Train only on images with outlines" in log,
          f"the error names the box (log={log.strip()[-200:]!r})")
    check(not os.path.exists(out), "nothing is written when the filter empties train")


def test_hostile_basenames_round_trip_into_left_out(root):
    """Basenames with spaces, quote characters and unicode round-trip into
    left_out, pinned, and the files actually written, exactly as given."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [
        ('reef " quote 東 1', [0]),
        ('reef " quote 東 2', [0]),
        ("clip ' unicode ñ_T100", [0]),
        ("clip ' unicode ñ_T500", [0]),
        ("clip ' unicode ñ_T600", []),  # test, empty label
        ("clip ' unicode ñ_T601", [0]),  # test, keeps the test split non-empty
    ]
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"hostile basenames with --outlines-only exit cleanly (rc={rc})")
    m = read_manifest(out)
    left_out_name = "clip ' unicode ñ_T600.jpeg"
    check(m["left_out"] == {left_out_name: "test"},
          f"the hostile basename with no outline round-trips into left_out (got {m['left_out']})")
    check(m["pinned"].get(left_out_name) == "test",
          "pinned still holds the hostile basename at its split")
    check(left_out_name not in split_basenames(out, "test"),
          "the hostile basename with no outline is not written to test/images")


def test_images_on_disk_match_pins_minus_left_out(root):
    """For every split, the basenames actually on disk (counted independently
    with os.listdir) equal pinned minus left_out exactly."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0, 1] if i % 2 == 0 else [0])
             for t in (1, 2, 3, 4, 5, 6) for i in range(3)]
    train_extra = tname("AAA", 1, 90)
    valid_extra = tname("AAA", 5, 90)
    test_extra = tname("AAA", 6, 90)
    frames.append((train_extra, []))
    frames.append((valid_extra, None))
    frames.append((test_extra, "abc bad line\n"))
    make_export(src, frames)
    rc, _ = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"the rich fixture with --outlines-only exits cleanly (rc={rc})")
    m = read_manifest(out)
    pins = m["pinned"]
    left_out = m["left_out"]
    expected_extras = {train_extra + ".jpeg": "train", valid_extra + ".jpeg": "valid",
                       test_extra + ".jpeg": "test"}
    check(left_out == expected_extras,
          f"left_out names exactly the three no-outline extras (got {left_out})")
    for split in ("train", "valid", "test"):
        expected = {name for name, s in pins.items() if s == split and name not in left_out}
        on_disk = set(os.listdir(os.path.join(out, split, "images")))
        check(on_disk == expected,
              f"{split}/images on disk matches pins minus left_out exactly "
              f"(got {sorted(on_disk)}, want {sorted(expected)})")


def test_empty_validation_split_exits_2_naming_the_transect(root):
    """Transect 5 holds only frames with no outline while every other
    transect has outlines: the raw split is a clean transect split, but the
    filter would leave validation empty, which stops Ultralytics with "No
    images found". The splitter refuses before writing and names transect 5."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4) for i in range(3)]
    frames += [(tname("AAA", 5, i), []) for i in range(3)]  # validation, all empty
    frames += [(tname("AAA", 6, i), [0]) for i in range(3)]  # test, outlined
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 2, f"an emptied validation split exits 2 (rc={rc})")
    check("validation split empty" in log and "transect 5" in log,
          f"the error names the validation split and transect 5 (log={log.strip()[-240:]!r})")
    check(not os.path.exists(os.path.join(out, "split_manifest.json")),
          "nothing is written when the filter empties validation")
    rc_off, _ = run_split(["--src", src, "--out", out] + DEFAULT_ARGS)
    check(rc_off == 0, f"the same source builds with the box unticked (rc={rc_off})")


def test_empty_train_from_min_samples_names_that_cause(root):
    """When Min samples per class drops the only class, every image is left
    out, and the error says to lower Min samples per class rather than to
    untick the box (which would train on images whose labels were stripped)."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(6)]
    frames.append((tname("AAA", 5, 0), [0]))
    frames.append((tname("AAA", 6, 0), [0]))
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only"])  # default min_samples=10
    check(rc == 2, f"min_samples dropping every class exits 2 (rc={rc})")
    check("Min samples per class" in log and "SS" in log and "untick" not in log,
          f"the error names Min samples per class and the dropped class SS, not the box (log={log.strip()[-240:]!r})")
    check(not os.path.exists(os.path.join(out, "split_manifest.json")),
          "nothing is written when min_samples empties train")


def test_only_named_classes_count_as_outlines(root):
    """With no --include-classes, a line whose class data.yaml does not
    declare (-1, 9) or declares as "(unnamed)" keeps no image; a line of a
    named class does. outline_class_ids returns the named ids, and the given
    include set unchanged when there is one."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    names = {0: "SS", 1: "(unnamed)"}
    frames = [(tname("AAA", t, i), [0]) for t in (1, 2, 3, 4) for i in range(2)]
    frames.append((tname("AAA", 5, 0), [0]))
    frames.append((tname("AAA", 6, 0), [0]))
    stray = {tname("AAA", 1, 80): [-1], tname("AAA", 1, 81): [9], tname("AAA", 1, 82): [1]}
    frames += list(stray.items())
    make_export(src, frames, names=names)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only"] + DEFAULT_ARGS)
    check(rc == 0, f"a source with stray and unnamed classes builds (rc={rc}, log={log.strip()[-200:]!r})")
    m = read_manifest(out)
    want = {stem + ".jpeg" for stem in stray}
    check(set(m["left_out"]) == want,
          f"images whose only lines are -1, 9 or an unnamed class are left out (got {sorted(m['left_out'])})")
    check(PS.outline_class_ids(None, names) == {0}, "outline_class_ids keeps only the named class 0")
    check(PS.outline_class_ids({1, 2}, names) == {1, 2}, "an include set is returned unchanged")
    check(PS.outline_class_ids(None, None) is None, "no data.yaml names means any class counts")


def test_refusal_blames_no_outline_when_the_drop_is_not_the_cause(root):
    """The ticked class sits only on transects 5 and 6 and train images
    outline only an unticked class: the class is dropped for zero train
    coverage, but train would be empty even with no drop, so the message
    says no train image has an outline of a ticked class and never blames
    Min samples per class."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [1]) for i in range(4)]
    frames += [(tname("AAA", 5, 0), [0]), (tname("AAA", 6, 0), [0])]
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only",
                         "--include-classes", "0", "--min_samples", "1"])
    check(rc == 2, f"an empty train split exits 2 (rc={rc})")
    check("no train image has an outline of a ticked class" in log and "Min samples" not in log,
          f"the message names the missing outlines, not Min samples (log={log.strip()[-240:]!r})")


def test_refusal_blames_the_drop_when_it_empties_test(root):
    """Class 1 has 3 train images under Min samples per class 4, and every
    transect 6 image carries only class 1: the test split is emptied by the
    drop, so the message names the dropped class and Min samples per class
    and never asks to outline images that are already outlined."""
    src = os.path.join(root, "export")
    out = os.path.join(root, "dataset")
    frames = [(tname("AAA", 1, i), [0]) for i in range(5)]
    frames += [(tname("AAA", 2, i), [1]) for i in range(3)]
    frames += [(tname("AAA", 5, 0), [0])]
    frames += [(tname("AAA", 6, i), [1]) for i in range(2)]
    make_export(src, frames)
    rc, log = run_split(["--src", src, "--out", out, "--outlines-only", "--min_samples", "4"])
    check(rc == 2, f"a test split emptied by the drop exits 2 (rc={rc})")
    check("test split on transect 6 empty" in log and "MCAV" in log
          and "Min samples per class is 4" in log and "Outline at least one" not in log,
          f"the message names the drop, the class and the setting (log={log.strip()[-260:]!r})")


NAMED_CASES = (
    test_empty_label_file_left_out,
    test_unticked_classes_left_out,
    test_ticked_line_kept_despite_other_excluded_lines,
    test_min_samples_drop_leaves_image_out,
    test_missing_label_file_left_out,
    test_malformed_line_skipped_image_judged_on_remaining,
    test_left_out_names_each_image_with_its_pinned_split,
    test_pinned_holds_every_image_including_left_out,
    test_counts_and_fingerprint_match_detect_dataset_over_written_images,
    test_flag_off_gives_empty_left_out_and_fingerprint_over_pinned,
    test_rebuild_toggle_flag_keeps_every_pin_identical,
    test_pinned_random_manifest_replay_with_flag_does_not_exit,
    test_empty_train_after_filtering_exits_2_and_writes_nothing,
    test_hostile_basenames_round_trip_into_left_out,
    test_images_on_disk_match_pins_minus_left_out,
    test_empty_validation_split_exits_2_naming_the_transect,
    test_empty_train_from_min_samples_names_that_cause,
    test_only_named_classes_count_as_outlines,
    test_refusal_blames_no_outline_when_the_drop_is_not_the_cause,
    test_refusal_blames_the_drop_when_it_empties_test,
)

print("\n-- outlines-only cases --")
for case in NAMED_CASES:
    root = tempfile.mkdtemp(prefix="pinned_split_outlines_only_")
    failures_before = _fail
    try:
        case(root)
    except Exception as e:
        _fail += 1
        print(f"FAIL: {case.__name__} raised {e!r}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(("PASS " if _fail == failures_before else "FAIL ") + case.__name__)

print("PASS" if _fail == 0 else f"{_fail} FAILED")
sys.exit(1 if _fail else 0)
