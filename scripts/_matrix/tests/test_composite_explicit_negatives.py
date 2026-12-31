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


T = {n: f"TCRMP20161003_clip_BPT_T{n}.jpg" for n in range(201, 205)}


def accepted_polygon_blocks_and_open_frames_stay_out():
    """A04-2: an accepted polygon of a build label in any project blocks the
    negative, whatever the source filter or the outline length kept. A04-3:
    an image written with one label's outline while an undecided mask of a
    build label sits on it is left out as pending."""
    root = tempfile.mkdtemp(prefix="a04_composite2_")
    short = [[0.1, 0.1, 0.2, 0.2]]
    try:
        project(root, "run_a_20261004_aaaaaa", "a", {
            T[201]: ([mask(0, "PA", source_type="model")], {}),
            T[202]: ([mask(0, "PA", rings=short)], {}),
            T[203]: ([mask(0, "OA"), mask(1, "PA", status="pending")], {}),
            T[204]: ([mask(0, "OA"), mask(1, "", status="pending")], {}),
        })
        project(root, "run_b_20261110_bbbbbb", "b", {
            T[201]: ([], {"label_outcomes": {"PA": absent("MG")}}),
            T[202]: ([], {"label_outcomes": {"PA": absent("MG")}}),
        })
        res = build_composite(root, "a04_manual", ["PA"], by="lo", source_types=["manual_click"])
        negs = sorted(os.path.splitext(s)[0][-4:] for s in res["negatives"])
        check("T201" not in negs, f"T201 holds an accepted PA polygon the source filter dropped: no negative ({negs})")
        check("T202" not in negs, f"T202 holds an accepted PA polygon too short to write: no negative ({negs})")
        check((res.get("left_out") or {}).get("conflicting") == 2,
              f"both are left out as conflicting: {res.get('left_out')}")

        res2 = build_composite(root, "a04_pa_oa", ["PA", "OA"], by="lo")
        out2 = os.path.join(root, "_composite", "a04_pa_oa")
        written = sorted(os.path.splitext(n)[0][-4:] for n in os.listdir(os.path.join(out2, "all_labels")))
        check(written == ["T201"], f"T203 and T204 carry an undecided mask beside their OA outline: only T201 is written ({written})")
        check((res2.get("left_out") or {}).get("pending") == 2, f"T203 and T204 are left out as pending: {res2.get('left_out')}")
        check(res2.get("by_label") == {"PA": 1, "OA": 0}, f"no outline of a left-out image is counted: {res2.get('by_label')}")
        check(res2.get("n_negatives") == 0, f"no negative: {res2.get('n_negatives')}")
        readme = open(os.path.join(out2, "README.md")).read()
        check("skipped" not in readme.split("## Counts")[1].split("##")[0],
              "the README counts use one term, left out")
        check("3 images left out" in readme and "frames left out" not in readme,
              "the README names the three images left out in one line, in the training set's own word")
        check(res2.get("left_out_heading", "") == "3 images left out, not exported as negatives:"
              and len(res2.get("left_out_lines") or []) == 2,
              f"the build answer carries the heading and one line per reason for the page: "
              f"{res2.get('left_out_heading')!r} {res2.get('left_out_lines')}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


E = {n: f"TCRMP20161003_clip_BPT_T{n}.jpg" for n in range(401, 405)}


def outline_beside_expert_flag_stays_out():
    """A04-7: an image with an accepted outline beside a mask waiting for an
    expert ID is no negative for the other labels, because the flagged mask
    may be one of them: it is left out, counted and named, in a build of
    either label set."""
    root = tempfile.mkdtemp(prefix="a04_composite3_")
    try:
        project(root, "run_a_20261004_aaaaaa", "a", {
            E[401]: ([mask(0, "OA"), mask(1, "REVIEW", review=True)], {"label_outcomes": {"PA": absent()}}),
            E[402]: ([mask(0, "OA"), mask(1, "REVIEW", review=True, status="rejected")],
                     {"label_outcomes": {"PA": absent()}}),
            E[403]: ([], {"label_outcomes": {"PA": absent(), "OA": absent()}}),
            E[404]: ([mask(0, "PA")], {}),
        })
        res = build_composite(root, "a04_pa_oa_exp", ["PA", "OA"], by="lo")
        out = os.path.join(root, "_composite", "a04_pa_oa_exp")
        written = sorted(os.path.splitext(n)[0][-4:] for n in os.listdir(os.path.join(out, "all_labels")))
        check(written == ["T402", "T403", "T404"], f"T401 waits for the expert; T402's flag was rejected: {written}")
        left = res.get("left_out") or {}
        check(left == {"expert_beside_outline": 1}, f"T401 is counted by its own reason: {left}")
        lines = res.get("left_out_lines") or []
        check(len(lines) == 1 and "expert" in lines[0], f"and named on the page: {lines}")
        res2 = build_composite(root, "a04_pa_exp", ["PA"], by="lo")
        negs2 = sorted(os.path.splitext(s)[0][-4:] for s in res2["negatives"])
        check("T401" not in negs2, f"in a PA build T401 is no PA negative while its flag waits: {negs2}")
        check((res2.get("left_out") or {}).get("expert_beside_outline") == 1,
              f"it is left out by the same reason: {res2.get('left_out')}")
        where = res2.get("left_out_where", "")
        check(where == "They wait in their annotator's queue.",
              f"the build answer says where the left-out images wait: {where!r}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def page_says_left_out():
    """A04-5: the label matrix's build result states the rule and shows the left-out count."""
    js = open(os.path.join(_HERE, "..", "static", "matrix_stats.js"), encoding="utf-8").read()
    check("Negatives are images in the set with no mask for these labels" not in js,
          "the old definition of a negative is gone from the page")
    check("Negatives are images on which a person recorded every label of the set absent, signed and dated." in js
          and "a person reviewed and recorded" not in js,
          "the negatives tooltip says what counts as a confirmed negative, in the shorter words")
    check("j.left_out_where" in js, "the left-out block says where those images wait")
    check("j.left_out_heading" in js and "j.left_out_lines" in js and "skipped (pending review only)" not in js,
          "the result line shows the left-out heading and lines in place of the skipped line")
    check("'class': 'mx-cell-dim left-out'" in js, "the left-out block has its own class, so it takes a row of its own")
    css = open(os.path.join(_HERE, "..", "static", "matrix.css"), encoding="utf-8").read()
    check(".result .left-out" in css and "flex-basis: 100%" in css.split(".result .left-out", 1)[-1].split("}", 1)[0],
          "the left-out block takes the full width of the result box, under the built line")
    check("j.n_negatives === 1 ? ' negative' : ' negatives'" in js, "one negative is written in the singular")


try:
    main()
    accepted_polygon_blocks_and_open_frames_stay_out()
    outline_beside_expert_flag_stays_out()
    page_says_left_out()
except Exception:
    traceback.print_exc()
    _fail += 1
print(f"\n{_pass} passed, {_fail} failed")
sys.exit(1 if _fail else 0)
