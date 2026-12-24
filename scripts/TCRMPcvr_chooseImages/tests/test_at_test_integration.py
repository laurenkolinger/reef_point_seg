"""End-to-end Step 3 on the real positions table: every selected row has a photo on
disk and routes from the table; reserve is disjoint from selected. Skips if the table is absent.
Run: env/bin/python scripts/TCRMPcvr_chooseImages/tests/test_at_test_integration.py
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

import os, sys, subprocess, tempfile, csv, shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
_MOD = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))  # github_repo
POSITIONS = os.path.join(_MOD, "supporting_data", "point_positions_v1", "positions_v1.csv")


def main():
    if not os.path.isfile(POSITIONS):
        print("  SKIP: positions table not found"); return 0
    out = tempfile.mkdtemp(prefix="at_step3_")
    try:
        env = dict(os.environ, TCRMP_OUTPUT_DIR=out)
        cmd = [sys.executable, os.path.join(_SRC, "select_images.py"),
               "--species", "OFRA", "PA", "SS", "--target", "20",
               "--positions", POSITIONS, "--min-year", "2014", "--max-year", "2025"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=_SRC, env=env)
        if r.returncode != 0:
            print("  FAIL: select_images errored:\n", r.stderr[-1500:]); return 1
        with open(os.path.join(out, "selected_frames.csv")) as f:
            rows = list(csv.DictReader(f))
        bad = [x for x in rows if not os.path.isfile(x.get("source_image", ""))]
        if bad:
            print(f"  FAIL: {len(bad)} selected rows lack a photo on disk"); return 1
        for x in rows:
            if x["route"] != "table" or x["point_source"] != "table" or not x["point_source_path"]:
                print(f"  FAIL: row not routed from the table: {x['basename']}"); return 1
        sel = {x["frame_id"] for x in rows}
        res_path = os.path.join(out, "reserve_frames.csv")
        if os.path.exists(res_path):
            with open(res_path) as f:
                res = {x["frame_id"] for x in csv.DictReader(f)}
            if sel & res:
                print(f"  FAIL: reserve overlaps selected: {sel & res}"); return 1
        print(f"  PASS: {len(rows)} selected rows all resolve a photo and table points; reserve disjoint")
        return 0
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
