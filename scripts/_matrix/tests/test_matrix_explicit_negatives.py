"""The label matrix shows a label absent on a frame only when a person
recorded it absent (A04).

Two projects are built in a temp folder. One keeps a label ledger
(label_provenance.csv) whose not_found rows include the October shape (the
frame never reviewed), a pending PA mask, a frame with no record, an
accepted PA polygon recorded absent (September) and one true answer. The
other has no ledger and derives its cells from the frame records. Only the
frames a person recorded absent show not_found. Run with env/bin/python.
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from _matrix import builder  # noqa: E402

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
POLY = [[0.1, 0.1, 0.4, 0.1, 0.4, 0.4]]


def absent(reviewer="AT"):
    return {"outcome": "not_found", "reviewed": True, "source": "batch", "reviewer": reviewer, "at": AT}


def frame(name, **kw):
    seg = {"image_path": name + ".jpg", "masks": [], "reviewed": True, "exported": True,
           "label_outcomes": {"PA": absent()}}
    seg.update(kw)
    return seg


def project(root, run, step, segs, ledger_rows=None):
    pdir = os.path.join(root, run)
    sdir = os.path.join(pdir, step, "segmentations")
    os.makedirs(sdir)
    with open(os.path.join(pdir, "project.json"), "w") as fh:
        json.dump({"id": run, "name": run, "created_at": AT,
                   "steps": {"3": {"config": {"target_species": "PA"}}}}, fh)
    with open(os.path.join(sdir, "segmentations.json"), "w") as fh:
        json.dump({s["image_path"]: s for s in segs}, fh)
    if ledger_rows is not None:
        with open(os.path.join(pdir, step, "label_provenance.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["basename", "label", "outcome", "source", "reviewer", "at"])
            w.writerows(ledger_rows)


def outcome(matrix, stem, label="PA"):
    return ((matrix.get("cells") or {}).get(stem) or {}).get(label, {}).get("outcome")


def main():
    root = tempfile.mkdtemp(prefix="a04_matrix_")
    try:
        accepted_pa = {"id": 1, "status": "accepted", "species": "PA", "source_type": "manual",
                       "reviewer": "AT", "polygon_norm": POLY}
        project(root, "run_led", "step4_combinedAnnotate", [
            frame("L_CONF"),
            frame("L_OCT", reviewed=False),
            frame("L_PEND", masks=[{"id": 1, "status": "pending", "species": "PA", "polygon_norm": POLY}]),
            frame("L_SEPT", masks=[accepted_pa]),
            frame("L_UNSIGNED", label_outcomes={"PA": absent(reviewer="")}),
        ], ledger_rows=[
            ["L_CONF", "PA", "not_found", "batch", "AT", AT],
            ["L_OCT", "PA", "not_found", "batch", "AT", AT],
            ["L_PEND", "PA", "not_found", "batch", "AT", AT],
            ["L_NOREC", "PA", "not_found", "batch", "AT", AT],
            ["L_SEPT", "PA", "not_found", "batch", "AT", AT],
            ["L_UNSIGNED", "PA", "not_found", "batch", "", AT],
        ])
        project(root, "run_old", "step4_combinedAnnotate", [
            frame("O_CONF"),
            frame("O_NOANSWER", label_outcomes={}),
            frame("O_OCT", reviewed=False),
        ])
        m = builder.build_matrix(root)
        check(outcome(m, "L_CONF") == "not_found", "ledger: a reviewed frame recorded absent by AT shows not_found")
        check(outcome(m, "L_OCT") != "not_found",
              f"ledger: the October shape (never reviewed) is not shown absent: {outcome(m, 'L_OCT')}")
        check(outcome(m, "L_PEND") != "not_found",
              f"ledger: a pending PA mask is not shown absent: {outcome(m, 'L_PEND')}")
        check(outcome(m, "L_NOREC") != "not_found",
              f"ledger: a row with no frame record is not shown absent: {outcome(m, 'L_NOREC')}")
        check(outcome(m, "L_SEPT") != "not_found",
              f"ledger: the September frame (an accepted PA polygon) is not shown absent: {outcome(m, 'L_SEPT')}")
        sept_cell = ((m.get("cells") or {}).get("L_SEPT") or {}).get("PA") or {}
        sept_sources = [s["outcome"] for s in sept_cell.get("sources") or []]
        check("not_found" not in sept_sources, f"ledger: the September cell carries no absent source: {sept_sources}")
        check(outcome(m, "L_UNSIGNED") != "not_found",
              f"ledger: an absent answer with no person is not shown absent: {outcome(m, 'L_UNSIGNED')}")
        check(outcome(m, "O_CONF") == "not_found", "no ledger: a frame recorded absent shows not_found")
        check(outcome(m, "O_NOANSWER") != "not_found",
              f"no ledger: a reviewed frame with no absent answer reads as unanswered: {outcome(m, 'O_NOANSWER')}")
        check(outcome(m, "O_OCT") != "not_found",
              f"no ledger: an unreviewed exported frame reads as unanswered: {outcome(m, 'O_OCT')}")
        check(m["stats"]["by_outcome"]["not_found"] == 2,
              f"two absent cells in all: {m['stats']['by_outcome']}")
    finally:
        shutil.rmtree(root)


try:
    main()
except Exception:
    traceback.print_exc()
    _fail += 1
print(f"\n{_pass} passed, {_fail} failed")
sys.exit(1 if _fail else 0)
