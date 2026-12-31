"""The composite writes a negative only for a frame a person recorded absent.

Regression for the November composite, which took 129 October frames as
negatives because they were exported, though nobody had reviewed them. An
image becomes a composite negative only when some project recorded every
label of the build absent on it with initials and a time, and no project
holds an undecided mask, an expert flag, an unlabelled mask or a record
that disagrees with its masks. composite.json and README.md count the
images left out by reason.

Run with:
  env/bin/python scripts/_matrix/tests/test_composite_explicit_negatives.py
"""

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
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from _matrix.composite import build_composite  # noqa: E402
from _matrix.tests._fixture_cell import make_image, make_project, mask, seg_entry, write  # noqa: E402

_fail = 0
_pass = 0


def check(c, m):
    global _fail, _pass
    print(("  PASS " if c else "  FAIL ") + m)
    if c:
        _pass += 1
    else:
        _fail += 1


AT = "2026-10-05T20:37:00-04:00"


def absent(reviewer="AT", at=AT):
    return {"outcome": "not_found", "reviewed": True, "source": "step4test",
            "reviewer": reviewer, "at": at}


def project(root, run_dir, pid, frames):
    """A project whose step 4 annotator holds the given {name: seg} frames."""
    pdir = make_project(root, run_dir, pid, pid, target_species="PA")
    raw = os.path.join(pdir, "step4test_combinedAnnotate", "routed_input", "raw")
    segs = {}
    for name, (masks, kw) in frames.items():
        segs[name] = seg_entry(make_image(raw, name), masks, **kw)
    write(os.path.join(pdir, "step4test_combinedAnnotate", "segmentations", "segmentations.json"),
          json.dumps(segs, indent=1))


N = {n: f"TCRMP20161003_clip_BPT_T{n}.jpg" for n in range(101, 112)}


def main():
    root = tempfile.mkdtemp(prefix="a04_composite_")
    try:
        project(root, "run_oct_20261004_aaaaaa", "oct", {
            N[101]: ([mask(0, "PA")], {}),                                         # positive
            N[102]: ([], {"label_outcomes": {"PA": absent()}}),                    # confirmed
            N[103]: ([], {"reviewed": False, "exported": True,
                          "label_outcomes": {"PA": absent()}}),                    # October shape
            N[104]: ([mask(0, "PA", status="pending")], {"label_outcomes": {"PA": absent()}}),
            N[105]: ([], {"label_outcomes": {"PA": absent(reviewer="")}}),        # unsigned
            N[106]: ([], {}),                                                      # old: no answer
            N[107]: ([mask(0, "", status="accepted")], {}),                        # unlabelled
            N[108]: ([], {"label_outcomes": {"PA": dict(absent(), outcome="found_manual")}}),
            N[109]: ([], {"label_outcomes": {"PA": absent()}}),                    # confirmed here...
        })
        project(root, "run_nov_20261110_bbbbbb", "nov", {
            N[109]: ([mask(0, "PA", status="pending")], {}),                       # ...pending there
            N[110]: ([], {"reviewed": False, "exported": True}),                   # unanswered here...
            N[111]: ([mask(0, "OFAV")], {"label_outcomes": {"PA": absent(),
                     "OFAV": dict(absent(), outcome="found_manual")}}),            # PA absent, OFAV present
        })
        project(root, "run_sep_20260918_cccccc", "sep", {
            N[110]: ([], {"label_outcomes": {"PA": absent("MG")}}),               # ...confirmed here
        })
        res = build_composite(root, "a04_pa", ["PA"], by="lo")
        negs = sorted(os.path.splitext(s)[0][-4:] for s in res["negatives"])
        check(negs == ["T102", "T110", "T111"],
              f"negatives only where a person recorded PA absent and nobody holds it open: {negs}")
        out = os.path.join(root, "_composite", "a04_pa")
        labels = sorted(os.listdir(os.path.join(out, "all_labels")))
        check(len(labels) == 4, f"four label files: T101 positive and three negatives: {labels}")
        meta = json.load(open(os.path.join(out, "composite.json")))
        left = meta.get("left_out") or {}
        check(left == {"unanswered": 2, "pending": 2, "unlabelled": 1, "unsigned": 1, "conflicting": 1},
              f"composite.json counts the images left out by reason: {left}")
        check(meta.get("n_negatives") == 3, f"n_negatives 3: {meta.get('n_negatives')}")
        readme = open(os.path.join(out, "README.md")).read()
        check("left out" in readme and "7" in readme, "README.md names the left-out images")
        check(res.get("left_out") == left, "the route result carries the same counts")

        res2 = build_composite(root, "a04_pa_ofav", ["PA", "OFAV"], by="lo")
        negs2 = sorted(os.path.splitext(s)[0][-4:] for s in res2["negatives"])
        check("T111" not in negs2, f"T111 holds OFAV, so it is no negative in a PA and OFAV build: {negs2}")
        check(negs2 == [],
              f"no frame here has OFAV recorded absent, so a PA and OFAV build has no negative: {negs2}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


try:
    main()
except Exception:
    traceback.print_exc()
    _fail += 1
print(f"\n{_pass} passed, {_fail} failed")
sys.exit(1 if _fail else 0)
