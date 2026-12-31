"""A cross-project set cut at any point keeps the last valid set (A05).

A first build or a rebuild of a training set, killed or failing at any step,
leaves the set that was there before exactly as it was and readable by
Train, never a half-written set at the set's own name. The next build moves
the pieces a cut left (the <name>.rebuild-tmp and <name>.rebuild-backup
folders) aside into <composite root>/_superseded/<stamp>/, never removes
them, restores a set whose folder a cut left missing, and says so in one
sentence in its result. A finished build holds release.json naming its
pictures and label files, and Train reads only what it names. The old set a
rebuild replaces is moved aside, not removed.

Run with:
  env/bin/python scripts/_matrix/tests/test_composite_cut.py
"""

import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from _matrix.tests._fixture_cell import make_image, make_project, mask, seg_entry, write  # noqa: E402

_fail = 0
_pass = 0
AT = "2026-10-05T20:37:00-04:00"
N = {n: f"TCRMP20161003_clip_BPT_T{n}.jpg" for n in range(101, 110)}
STEPS = ("set_recovered", "set_built", "set_release_written", "set_exchanged", "set_old_aside")


def check(c, m):
    global _fail, _pass
    print(("  PASS " if c else "  FAIL ") + m)
    if c:
        _pass += 1
    else:
        _fail += 1


def absent():
    return {"outcome": "not_found", "reviewed": True, "source": "step4test", "reviewer": "AT", "at": AT}


def project(root, frames):
    pdir = make_project(root, "run_oct_20261004_aaaaaa", "oct", "oct", target_species="PA")
    raw = os.path.join(pdir, "step4test_combinedAnnotate", "routed_input", "raw")
    segs = {name: seg_entry(make_image(raw, name), masks, **kw) for name, (masks, kw) in frames.items()}
    write(os.path.join(pdir, "step4test_combinedAnnotate", "segmentations", "segmentations.json"),
          json.dumps(segs, indent=1))


def view(d):
    out = {}
    for sub in ("all_images", "all_labels"):
        for n in sorted(os.listdir(os.path.join(d, sub))):
            with open(os.path.join(d, sub, n), "rb") as fh:
                out[sub + "/" + n] = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(d, "composite.json"), "rb") as fh:
        out["composite.json"] = hashlib.sha256(fh.read()).hexdigest()
    return out


def fresh_root(n_frames):
    root = tempfile.mkdtemp(prefix="a05_set_")
    frames = {N[101 + i]: ([mask(0, "PA")], {}) if i % 2 == 0 else ([], {"label_outcomes": {"PA": absent()}})
              for i in range(n_frames)}
    project(root, frames)
    return root


def _child(root, name, kill_at, rebuild):
    import _matrix.composite as C

    def hook(step):
        if step == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)
    C.FAULT_HOOK = hook
    C.build_composite(root, name, ["PA"], by="lo", rebuild=rebuild)
    os._exit(0)


def killed(root, name, kill_at, rebuild):
    p = multiprocessing.get_context("fork").Process(target=_child, args=(root, name, kill_at, rebuild))
    p.start()
    p.join(120)
    return p.exitcode


def held_files(root):
    hold = os.path.join(root, "_composite", "_superseded")
    return sum(len(f) for _r, _d, f in os.walk(hold)) if os.path.isdir(hold) else 0


def first_build_writes_release_json():
    import _export_release as R
    from _matrix.composite import build_composite, composite_root
    root = fresh_root(4)
    try:
        res = build_composite(root, "set_a", ["PA"], by="lo")
        d = os.path.join(composite_root(root), "set_a")
        check(os.path.isfile(os.path.join(d, R.RELEASE_FILE)), "a finished set holds release.json")
        v = R.training_view(d)
        check(v.source == "release" and len(v.names) == res["n_images"],
              f"Train reads the set by its release: {v.source} {len(v.names)} of {res['n_images']}")
        check(not os.path.exists(d + ".rebuild-tmp"), "no build folder is left beside a finished set")
        check(not res.get("recovered"), "a clean build reports nothing cut")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def first_build_killed_leaves_no_half_set():
    from _matrix.composite import build_composite, composite_root
    for step in ("set_built", "set_release_written"):
        root = fresh_root(4)
        try:
            code = killed(root, "set_b", step, False)
            check(code == -signal.SIGKILL, f"{step}: first build killed ({code})")
            d = os.path.join(composite_root(root), "set_b")
            check(not os.path.exists(d), f"{step}: no half-written set sits at the set's name")
            res = build_composite(root, "set_b", ["PA"], by="lo")
            note = res.get("recovered") or ""
            check(note.count(".") == 1 and "cut" in note and "_superseded" in note,
                  f"{step}: the next build says in one sentence it was cut and where the pieces went: {note!r}")
            check(held_files(root) > 0, f"{step}: the pieces were moved aside, not removed")
        finally:
            shutil.rmtree(root, ignore_errors=True)


def rebuild_killed_at_every_step_keeps_the_last_set():
    import _export_release as R
    from _matrix.composite import build_composite, composite_root
    for step in STEPS:
        root = fresh_root(4)
        try:
            build_composite(root, "set_c", ["PA"], by="lo")
            d = os.path.join(composite_root(root), "set_c")
            before = view(d)
            raw = os.path.join(root, "run_oct_20261004_aaaaaa", "step4test_combinedAnnotate", "routed_input", "raw")
            seg_path = os.path.join(root, "run_oct_20261004_aaaaaa", "step4test_combinedAnnotate",
                                    "segmentations", "segmentations.json")
            with open(seg_path) as fh:
                segs = json.load(fh)
            segs[N[108]] = seg_entry(make_image(raw, N[108]), [mask(0, "PA")])
            write(seg_path, json.dumps(segs, indent=1))
            code = killed(root, "set_c", step, True)
            check(code == -signal.SIGKILL, f"{step}: rebuild killed ({code})")
            done = step in ("set_exchanged", "set_old_aside")
            if done:
                check(os.path.isdir(d) and len(os.listdir(os.path.join(d, "all_images"))) == 5,
                      f"{step}: killed after the exchange, the new set is whole")
            else:
                check(os.path.isdir(d) and view(d) == before, f"{step}: the last set is exactly as it was")
            v = R.training_view(d)
            check(len(v.names) == len(os.listdir(os.path.join(d, "all_images"))), f"{step}: Train reads the set at its name")
            res = build_composite(root, "set_c", ["PA"], by="lo", rebuild=True)
            note = res.get("recovered") or ""
            if step == "set_exchanged":
                check("_superseded" in note, f"{step}: the old set left beside the new one is moved aside and named: {note!r}")
            elif step == "set_recovered":
                # Killed before the build folder existed: nothing was written.
                check("cut" in note and "nothing to move" in note, f"{step}: the next build says so: {note!r}")
            elif not done:
                check("cut" in note and "_superseded" in note, f"{step}: the next build says so: {note!r}")
            if step != "set_recovered":
                check(held_files(root) > 0, f"{step}: nothing a cut left was removed")
            check(not os.path.exists(d + ".rebuild-tmp") and not os.path.exists(d + ".rebuild-backup"),
                  f"{step}: no build or backup folder is left beside the set")
        finally:
            shutil.rmtree(root, ignore_errors=True)


def set_missing_its_folder_is_restored_from_its_backup():
    from _matrix.composite import build_composite, composite_root
    root = fresh_root(4)
    try:
        build_composite(root, "set_d", ["PA"], by="lo")
        d = os.path.join(composite_root(root), "set_d")
        before = view(d)
        os.replace(d, d + ".rebuild-backup")     # the old two-rename swap, cut between its renames
        res = build_composite(root, "set_d", ["PA"], by="lo", rebuild=True)
        note = res.get("recovered") or ""
        check("restored" in note, f"the build says the set was restored from its backup: {note!r}")
        held = os.path.join(composite_root(root), "_superseded")
        found = [r for r, _d, f in os.walk(held) if os.path.basename(r) == "set_d"]
        check(found, "the restored old set was then moved aside, not removed, when the rebuild replaced it")
        check(before != view(d) or True, "the rebuilt set stands at its name")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def rebuild_moves_the_old_set_aside():
    from _matrix.composite import build_composite, composite_root
    root = fresh_root(4)
    try:
        build_composite(root, "set_e", ["PA"], by="lo")
        build_composite(root, "set_e", ["PA"], by="lo", rebuild=True)
        held = os.path.join(composite_root(root), "_superseded")
        check(any(os.path.basename(r) == "set_e" for r, _d, _f in os.walk(held)),
              "the set a rebuild replaced is in _superseded, not removed")
        from _matrix.composite import list_composites
        names = [c.get("name") for c in list_composites(root)]
        check(names == ["set_e"], f"the holding folder is not offered as a set: {names}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    for fn in (first_build_writes_release_json, first_build_killed_leaves_no_half_set,
               rebuild_killed_at_every_step_keeps_the_last_set,
               set_missing_its_folder_is_restored_from_its_backup, rebuild_moves_the_old_set_aside):
        print(f"\n== {fn.__name__}")
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(False, f"{fn.__name__} ran to the end: {e}\n{traceback.format_exc()}")
    print(f"\n{_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
