"""Eligibility gate: a frame survives only if its photo file exists.
Run: env/bin/python scripts/TCRMPcvr_chooseImages/tests/test_eligibility_gate.py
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

import os, sys, shutil, tempfile, traceback
import pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))
import select_images as si  # noqa: E402

_R = []
def check(c, m):
    if not c: raise AssertionError(m)
def run(fn):
    try: fn(); _R.append((fn.__name__, True, "")); print(f"  PASS {fn.__name__}")
    except Exception as e: _R.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}")); print(f"  FAIL {fn.__name__}: {e}")

def _binary(paths):
    """Four frames of one site; `paths` is the list of their photo paths."""
    rows = [{"frame_id": f"f{i}", "year_int": 2016 + i, "PA": 1, "source_image": p}
            for i, p in enumerate(paths)]
    return pd.DataFrame(rows).set_index("frame_id")

def test_keeps_only_frames_whose_photo_exists():
    d = tempfile.mkdtemp(prefix="eligibility_gate_")
    try:
        paths = [os.path.join(d, f"p{i}.jpg") for i in range(4)]
        for p in paths[:2] + paths[3:]:
            open(p, "w").close()
        keep, excl = si.photo_eligibility(_binary(paths))
        check(keep == ["f0", "f1", "f3"], f"kept wrong set: {keep}")
        check(excl == {"image_missing": 1}, f"image_missing count: {excl}")
    finally:
        shutil.rmtree(d, ignore_errors=True)

def test_no_photos_at_all_excludes_every_frame_once():
    paths = ["/nonexistent/a.jpg", "/nonexistent/b.jpg"]
    keep, excl = si.photo_eligibility(_binary(paths))
    check(keep == [], f"no photo -> nothing eligible, got {keep}")
    check(excl["image_missing"] == 2, f"image_missing={excl['image_missing']}")

def test_a_directory_is_not_a_photo():
    d = tempfile.mkdtemp(prefix="eligibility_gate_")
    try:
        keep, excl = si.photo_eligibility(_binary([d]))
        check(keep == [] and excl["image_missing"] == 1, f"{keep} {excl}")
    finally:
        shutil.rmtree(d, ignore_errors=True)

if __name__ == "__main__":
    for fn in (test_keeps_only_frames_whose_photo_exists,
               test_no_photos_at_all_excludes_every_frame_once,
               test_a_directory_is_not_a_photo):
        run(fn)
    ok = sum(1 for _, p, _ in _R if p)
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) else 1)
