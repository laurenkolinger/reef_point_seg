#!/usr/bin/env python
"""Class 0 from two projects is never combined into one class.

No-pytest harness. Run with:
  env/bin/python scripts/_matrix/tests/test_composite_class_zero.py

Two made-up projects each call their only label class 0 in their own export:
one project's class 0 is PA (Porites astreoides), the other's is MC
(Montastraea cavernosa). A training set built across both must give PA and
MC different class ids, write each outline under the id of its own label
code, and record the class map it used, so no annotation changes meaning.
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

import json
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from _matrix.composite import build_composite  # noqa: E402
from _matrix.tests._fixture_cell import make_image, make_project, mask, seg_entry, write  # noqa: E402

PA_FRAME = "TCRMP20140930_clip_SCP_T101.jpeg"
MC_FRAME = "TCRMP20151001_clip_BIT_T201.jpeg"
_FAILURES = []


def check(cond, msg):
    """Print PASS or FAIL for one claim and remember a failure."""
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        _FAILURES.append(msg)


def _project(root, run_dir, pid, code, frame):
    """A made-up project whose export calls code class 0, with one reviewed outline of code on frame."""
    project_dir = make_project(root, run_dir, pid, pid, target_species=code)
    export = os.path.join(project_dir, "step4test_combinedAnnotate")
    image = make_image(os.path.join(export, "routed_input", "raw"), frame)
    write(os.path.join(export, "class_map.json"), json.dumps({code: 0}))
    seg = {frame: seg_entry(image, [mask(0, code, reviewer="LO")],
                            label_outcomes={code: {"outcome": "found_manual", "reviewed": True,
                                                   "source": "step4test", "reviewer": "LO",
                                                   "at": "2026-12-31T04:00:00-04:00"}})}
    write(os.path.join(export, "segmentations", "segmentations.json"), json.dumps(seg, indent=1))


def _class_ids(out_dir, frame):
    """The class ids on a frame's label lines in a built set, or None without a label file."""
    path = os.path.join(out_dir, "all_labels", os.path.splitext(frame)[0] + ".txt")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return sorted({int(line.split()[0]) for line in fh if line.strip()})


def main():
    """Build one training set over both projects and check every class id."""
    root = tempfile.mkdtemp(prefix="composite_class_zero_")
    try:
        _project(root, "run_pa_20261231_aaaaaa", "projPA", "PA", PA_FRAME)
        _project(root, "run_mc_20261231_bbbbbb", "projMC", "MC", MC_FRAME)
        res = build_composite(root, "both", None, by="lo")
        out = res["out_dir"]
        with open(os.path.join(out, "class_map.json"), encoding="utf-8") as fh:
            cmap = json.load(fh)
        check(cmap == {"MC": 0, "PA": 1}, f"PA and MC get two class ids (got {cmap})")
        check(_class_ids(out, PA_FRAME) == [cmap.get("PA")],
              f"the PA outline is written as PA's id (got {_class_ids(out, PA_FRAME)})")
        check(_class_ids(out, MC_FRAME) == [cmap.get("MC")],
              f"the MC outline is written as MC's id (got {_class_ids(out, MC_FRAME)})")
        with open(os.path.join(out, "data.yaml"), encoding="utf-8") as fh:
            yaml_text = fh.read()
        check("  0: MC" in yaml_text and "  1: PA" in yaml_text and "nc: 2" in yaml_text,
              f"data.yaml names both classes (got:\n{yaml_text})")
        with open(os.path.join(out, "composite.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        check(sorted(meta.get("labels") or []) == ["MC", "PA"], f"composite.json records both labels ({meta.get('labels')})")
        for pid in ("projPA", "projMC"):
            check(res.get("by_label", {}).get("PA" if pid == "projPA" else "MC") == 1,
                  f"{pid}'s one outline is counted under its own code ({res.get('by_label')})")
    except Exception as exc:  # noqa: BLE001 - reported as one failure with its cause
        check(False, f"the build ran: {type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'FAILED' if _FAILURES else 'PASSED'}: {len(_FAILURES)} failure(s)")
    return 1 if _FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
