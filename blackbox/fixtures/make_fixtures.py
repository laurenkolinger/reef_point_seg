#!/usr/bin/env python3
"""Module: blackbox/fixtures/make_fixtures.py

Purpose: Write the small synthetic inputs VEGA's black-box kit reads (two
    training presets, one Annotate-Images-shaped segmentation source) and
    the hand derived expected.json that pins what the API must answer for
    them. Imports nothing from reef_point_seg: every number here is worked
    out from the route contracts in scripts/pipeline_orchestrator/app.py,
    read by a person, not by running the module's own code.
Inputs:  none (every value is a literal constant below).
Outputs: presets/bb_happy.yaml, presets/bb_malformed.yaml,
    standalone/bb_source/{data.yaml, all_images/*.jpg, all_labels/*.txt},
    expected.json (which also pins the module lock's answer).

Run with the committed VEGA black-box interpreter:
    /home/bizon/anaconda3/envs/vicarius-blackbox/bin/python make_fixtures.py
--check recomputes every file in memory and compares it against what is on
disk without writing; a black-box test (test_kit_rules.py) runs that mode on
every smoke run, so a fixture edited by hand and never regenerated is caught.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# The standalone (Annotate Images shaped) segmentation source.
#
# 10 images, each with exactly one label line of class 0, so every image
# counts (_step6_outline_label_lines skips an image with no included line).
# data.yaml names only class 0 "coral_a", so n_classes = 1. With the random
# split rule (pin_split=0), valid_ratio 0.2 and test_ratio 0.1:
#   n_valid = round(10 * 0.2) = 2
#   n_test  = round(10 * 0.1) = 1
#   n_train = 10 - 2 - 1      = 7
# (no .5 boundary anywhere, so Python's round-half-to-even never matters).
# ---------------------------------------------------------------------------
N_IMAGES = 10
VALID_RATIO = 0.2
TEST_RATIO = 0.1
POLYGON_LINE = "0 0.40 0.40 0.60 0.40 0.60 0.60 0.40 0.60\n"
DATA_YAML = "names:\n  0: coral_a\n"

SOURCE_DIR = HERE / "standalone" / "bb_source"
IMAGES_DIR = SOURCE_DIR / "all_images"
LABELS_DIR = SOURCE_DIR / "all_labels"


def _image_name(i: int) -> str:
    return f"bb_img_{i:02d}.jpg"


def _label_name(i: int) -> str:
    return f"bb_img_{i:02d}.txt"


def source_files() -> dict[Path, str | bytes]:
    """{path: content} for every file the standalone source fixture needs."""
    out: dict[Path, str | bytes] = {SOURCE_DIR / "data.yaml": DATA_YAML}
    for i in range(1, N_IMAGES + 1):
        out[IMAGES_DIR / _image_name(i)] = b""  # listed by name only, never opened
        out[LABELS_DIR / _label_name(i)] = POLYGON_LINE
    return out


# ---------------------------------------------------------------------------
# The two training/evaluation presets: one well formed, one a bare YAML list
# (the exact "not a mapping" shape app.py's preset guards refuse).
# ---------------------------------------------------------------------------
HAPPY_PRESET = (
    "_meta:\n"
    "  name: Black-box smoke preset\n"
    "  description: A tiny preset the black-box kit reads; not used for a real run.\n"
    "  task: segment\n"
    "  subject: coral\n"
    "params:\n"
    "  epochs: 5\n"
    "  imgsz: 320\n"
    "  model: yolo11n-seg.pt\n"
)
MALFORMED_PRESET = "- this file is a list\n- not a mapping\n"

PRESETS_DIR = HERE / "presets"


def preset_files() -> dict[Path, str]:
    return {
        PRESETS_DIR / "bb_happy.yaml": HAPPY_PRESET,
        PRESETS_DIR / "bb_malformed.yaml": MALFORMED_PRESET,
    }


# ---------------------------------------------------------------------------
# The module lock: the platform contract in /mnt/rip/vicarius_drive/CLAUDE.md
# (Modules, Locks) names the exact sentence a locked page shows, the mailto it
# carries, and the 423 status every locked API call answers.
# ---------------------------------------------------------------------------
LOCK_SENTENCE = "Under development. Please come back later. Email Lauren for questions."
LOCK_PAGE_FIRST_PART = "Under development. Please come back later."
LOCK_MAILTO = "mailto:lauren.olinger@uvi.edu"
LOCKED_STATUS = 423


# ---------------------------------------------------------------------------
# expected.json: every value a smoke test asserts against, derived above.
# ---------------------------------------------------------------------------

def expected() -> dict:
    n_valid = round(N_IMAGES * VALID_RATIO)
    n_test = round(N_IMAGES * TEST_RATIO)
    n_train = N_IMAGES - n_valid - n_test
    train_pct = round(100 - VALID_RATIO * 100 - TEST_RATIO * 100)
    return {
        "source_summary": {
            "ok": True,
            "kind": "standalone",
            "n_images": N_IMAGES,
            "n_labels": N_IMAGES,
            "label_noun": "outlines",
            "n_classes": 1,
            "n_background": 0,
            "pictures_sentence": f"{N_IMAGES} images, {N_IMAGES} outlines, 1 class",
            "split": {
                "rule": "random",
                "n_train": n_train,
                "n_valid": n_valid,
                "n_test": n_test,
                "approximate": True,
                "sentence": (
                    f"Random split: {train_pct}% train, {round(VALID_RATIO * 100)}% "
                    f"validation, {round(TEST_RATIO * 100)}% test, about "
                    f"{n_train} / {n_valid} / {n_test} images."
                ),
            },
        },
        "preset": {
            "happy": {
                "id": "__bb_happy.yaml",
                "name": "Black-box smoke preset",
                "description": "A tiny preset the black-box kit reads; not used for a real run.",
                "params": {"epochs": 5, "imgsz": 320, "model": "yolo11n-seg.pt"},
            },
            "malformed_id": "__bb_malformed.yaml",
        },
        "lock": {
            "status": LOCKED_STATUS,
            "error": "locked",
            "message": LOCK_SENTENCE,
            "page_text": LOCK_PAGE_FIRST_PART,
            "mailto": LOCK_MAILTO,
        },
    }


# ---------------------------------------------------------------------------
# Write / check
# ---------------------------------------------------------------------------

def all_files() -> dict[Path, str | bytes]:
    out: dict[Path, str | bytes] = {}
    out.update(source_files())
    out.update(preset_files())
    out[HERE / "expected.json"] = json.dumps(expected(), indent=2, sort_keys=True) + "\n"
    return out


def write() -> None:
    for path, content in all_files().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        mode, data = ("wb", content) if isinstance(content, bytes) else ("w", content)
        with open(path, mode) as fh:
            fh.write(data)
    print(f"wrote {len(all_files())} fixture files under {HERE}")


def check() -> bool:
    mismatched = []
    for path, content in all_files().items():
        if not path.is_file():
            mismatched.append((path, "missing"))
            continue
        mode, want = ("rb", content) if isinstance(content, bytes) else ("r", content)
        with open(path, mode) as fh:
            have = fh.read()
        if have != want:
            mismatched.append((path, "differs"))
    if mismatched:
        for path, reason in mismatched:
            print(f"FAIL: {path} {reason} from what make_fixtures.py would write", file=sys.stderr)
        return False
    print(f"OK: all {len(all_files())} fixture files match make_fixtures.py")
    return True


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        sys.exit(0 if check() else 1)
    write()
