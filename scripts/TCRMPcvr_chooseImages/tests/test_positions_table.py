"""Step 3 reads every point from the tested positions table.

Covers positions_table.py (validation, name collisions, codes, exclusions) and
the way select_images.main() uses it (year bounds, selected_points.csv, route,
missing table, the real table end to end with an independent recount).

Run: cd /tmp && VICARIUS_ROOT=$(mktemp -d) TCRMP_CLIP_INDEX_DIR=$(mktemp -d) \
     env/bin/python scripts/TCRMPcvr_chooseImages/tests/test_positions_table.py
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

import contextlib
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
sys.path.insert(0, _SRC)
import positions_table as pt  # noqa: E402
import select_images as si  # noqa: E402

_CLONE = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
REAL_TABLE = os.path.join(_CLONE, "supporting_data", "point_positions_v1", "positions_v1.csv")
REAL_CLIP = os.path.join(_CLONE, "supporting_data", "TCRMP_clip")
REAL_CODES = os.path.join(_CLONE, "supporting_data", "master_codes.csv")

COLUMNS = ["survey", "campaign", "year", "survey_date", "site", "transect", "frame",
           "clip_frame", "letter", "x_px", "y_px", "photo_w", "photo_h", "u", "v",
           "code", "category", "source", "letter_from", "numbering", "photo", "workbook"]
GOOD_NAME = "TCRMP20160815_clip_BWR_T101"
GOOD_PHOTO = "TCRMP2016_clip/TCRMP20160815_clip_BWR/TCRMP20160815_clip_BWR_T101.jpg"

_R = []
_TMP = []


def check(c, m):
    if not c:
        raise AssertionError(m)


def run(fn):
    try:
        fn()
        _R.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Exception as e:  # noqa: BLE001
        _R.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")


def _tmp():
    d = tempfile.mkdtemp(prefix="choose_positions_")
    _TMP.append(d)
    return d


def _row(**kw):
    """One table row; every field has a good default, kw overrides."""
    row = dict(survey="TCRMP20160815_clip_BWR", campaign=2016, year=2016,
               survey_date="20160815", site="BWR", transect=1, frame=1,
               clip_frame=1, letter="A", x_px=100.5, y_px=200.25, photo_w=655,
               photo_h=366, u=0.1, v=0.5, code="PA", category="Coral", source="cpc",
               letter_from="file", numbering="transect", photo=GOOD_PHOTO,
               workbook="w.xls")
    row.update(kw)
    return row


def _write(rows, d=None, name="positions.csv"):
    d = d or _tmp()
    path = os.path.join(d, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def _codes(extra=()):
    rows = [("PA", "Coral", "Porites astreoides"), ("OFAV", "Coral", "Orbicella faveolata"),
            ("S", "Non-living", "Sand")] + list(extra)
    return pd.DataFrame(rows, columns=["code", "category", "name"])


def _load(rows, remap=None, codes=None, **kw):
    path = _write(rows)
    clip = _tmp()
    return pt.load_positions(path, clip, remap or {}, codes if codes is not None else _codes(), **kw)


def _raises(exc, fn, *needles):
    try:
        fn()
    except exc as e:
        for n in needles:
            check(n in str(e), f"message should mention {n!r}: {e}")
        return
    raise AssertionError(f"expected {exc.__name__}")


# ── positions_table: unit ────────────────────────────────────────────────────

def test_build_basename_matches_step3_name_builder():
    check(pt.build_basename("20090406", "SRD", 1, 1) == "TCRMP20090406_clip_SRD_T101", "basic")
    check(pt.build_basename("20160815", "BWR", 6, 15) == "TCRMP20160815_clip_BWR_T615", "two digits")
    check(pt.build_basename("20160815", "BWR", 1, 0) == "TCRMP20160815_clip_BWR_T100", "photo 0")
    check(pt.build_basename("20160815", "BWR", 3, 7) == si.build_image_filename("2016-08-15", "BWR", 3, 7),
          "agrees with select_images.build_image_filename")


def test_happy_path_columns_and_values():
    pts, excl = _load([_row(), _row(letter="B", code="OFAV", x_px=10, y_px=20)])
    check(list(pts.columns) == list(pt.POINT_COLUMNS), f"columns: {list(pts.columns)}")
    check(excl == {"bad_row": 0, "bad_photo_path": 0, "name_collision": 0}, f"exclusions: {excl}")
    check(len(pts) == 2 and list(pts["letter"]) == ["A", "B"], "sorted by letter")
    r = pts.iloc[0]
    check(r["basename"] == GOOD_NAME and r["date"] == "2016-08-15", f"{r['basename']} {r['date']}")
    check(r["frame"] == 1 and r["workbook_frame"] == 1 and r["img_w"] == 655 and r["img_h"] == 366, "ints")
    check(r["species_name"] == "Porites astreoides" and r["category"] == "Coral", "name and category")
    check(os.path.isabs(r["source_image"]) and r["source_image"].endswith(GOOD_PHOTO), r["source_image"])
    check(r["photo"] == GOOD_PHOTO and r["table_source"] == "cpc" and r["numbering"] == "transect", "carry-through")


def test_clip_frame_not_workbook_frame_names_the_photo():
    pts, _ = _load([_row(frame=2, clip_frame=10, photo=GOOD_PHOTO.replace("T101", "T110"))])
    check(pts.iloc[0]["basename"] == "TCRMP20160815_clip_BWR_T110", pts.iloc[0]["basename"])
    check(pts.iloc[0]["frame"] == 10 and pts.iloc[0]["workbook_frame"] == 2, "frame is the photo number")


def test_photo_number_zero_is_a_real_photo():
    pts, excl = _load([_row(clip_frame=0, photo=GOOD_PHOTO.replace("T101", "T100"))])
    check(len(pts) == 1 and excl["bad_row"] == 0, f"{len(pts)} {excl}")
    check(pts.iloc[0]["basename"].endswith("_T100"), pts.iloc[0]["basename"])


def test_missing_file_names_the_path():
    p = os.path.join(_tmp(), "gone.csv")
    _raises(FileNotFoundError, lambda: pt.load_positions(p, _tmp(), {}, _codes()), p)
    _raises(FileNotFoundError, lambda: pt.load_positions("", _tmp(), {}, _codes()))


def test_empty_file_header_only_and_missing_column():
    d = _tmp()
    empty = os.path.join(d, "empty.csv")
    open(empty, "w").close()
    _raises(ValueError, lambda: pt.load_positions(empty, d, {}, _codes()), empty, "empty")
    header = _write([], d, "header.csv")
    _raises(ValueError, lambda: pt.load_positions(header, d, {}, _codes()), header, "no points")
    nocol = os.path.join(d, "nocol.csv")
    with open(nocol, "w") as fh:
        fh.write(",".join(c for c in COLUMNS if c != "photo_w") + "\n")
    _raises(ValueError, lambda: pt.load_positions(nocol, d, {}, _codes()), nocol, "photo_w")


def test_bad_rows_are_left_out_and_counted():
    bad = [
        _row(letter="B", x_px="nan"),              # NaN x
        _row(letter="C", y_px="abc"),              # wrong type
        _row(letter="D", x_px=656),                # x beyond the photo width
        _row(letter="E", y_px=-0.5),               # negative y
        _row(letter="F", y_px=367),                # y beyond the photo height
        _row(letter="G", transect=0),              # transect not positive
        _row(letter="H", clip_frame=-1),           # photo number negative
        _row(letter="I", clip_frame="1.5"),        # photo number not whole
        _row(letter="J", survey_date="2016-08-15"),  # date not YYYYMMDD
        _row(letter=""),                           # no letter
        _row(letter="K", photo_w=0),               # zero width
        _row(letter="L", x_px="inf"),              # infinite x
        _row(letter="M", year=""),                 # no year
    ]
    pts, excl = _load([_row()] + bad)
    check(list(pts["letter"]) == ["A"], f"only the good point stays: {list(pts['letter'])}")
    check(excl["bad_row"] == len(bad), f"bad_row={excl['bad_row']} expected {len(bad)}")


def test_hostile_site_or_letter_is_a_bad_row():
    bad = [
        _row(letter="B", site="BWR/x"),            # a site that would make a path
        _row(letter="C", site="bwr"),              # not upper case
        _row(letter=" D"),                         # letter with a space
        _row(letter="AB"),                         # two letters
        _row(letter="1"),                          # not a letter
        _row(letter="E\n"),                       # trailing line break
        _row(letter="G", site="BWR\n"),           # trailing line break in the site
        _row(letter="H", survey_date="20160815\n"),  # trailing line break in the date
    ]
    pts, excl = _load([_row()] + bad)
    check(list(pts["letter"]) == ["A"], f"only the good point stays: {list(pts['letter'])}")
    check(excl["bad_row"] == len(bad), f"bad_row={excl['bad_row']} expected {len(bad)}")


def test_years_with_no_usable_points_stop_with_a_message():
    _raises(ValueError, lambda: _load([_row()], min_year=2005, max_year=2008),
            "no usable points", "2005", "2008")
    _raises(ValueError, lambda: _load([_row(x_px="abc"), _row(letter="B", y_px="nan")]),
            "no usable points")
    _raises(ValueError, lambda: _load([_row(photo="/etc/passwd")]), "no usable points")


def test_years_with_no_points_exit_with_one_line():
    root, table, clip, codes, out = _world(years=(2016,), per_year=1)
    env = dict(os.environ, TCRMP_OUTPUT_DIR=out)
    r = subprocess.run([sys.executable, os.path.join(_SRC, "select_images.py"), "--positions", table,
                        "--clip-dir", clip, "--master-codes", codes, "--species", "PA",
                        "--min-year", "2005", "--max-year", "2008"],
                       capture_output=True, text=True, env=env, cwd=_SRC)
    check(r.returncode == 1, f"exit 1 expected, got {r.returncode}: {r.stderr[-400:]}")
    check("Traceback" not in r.stderr and "no usable points" in r.stderr, r.stderr[-400:])


def test_unreadable_table_exits_with_one_line():
    root, table, clip, codes, out = _world(years=(2016,), per_year=1)
    os.chmod(table, 0)
    try:
        if os.access(table, os.R_OK):
            return  # running as root: the file stays readable, nothing to prove
        env = dict(os.environ, TCRMP_OUTPUT_DIR=out)
        r = subprocess.run([sys.executable, os.path.join(_SRC, "select_images.py"), "--positions", table,
                            "--clip-dir", clip, "--master-codes", codes, "--species", "PA"],
                           capture_output=True, text=True, env=env, cwd=_SRC)
    finally:
        os.chmod(table, 0o644)
    check(r.returncode == 1, f"exit 1 expected, got {r.returncode}")
    check("Traceback" not in r.stderr and table in r.stderr, r.stderr[-400:])


def test_x_on_the_photo_edge_is_good():
    pts, excl = _load([_row(x_px=655, y_px=366), _row(letter="B", x_px=0, y_px=0)])
    check(len(pts) == 2 and excl["bad_row"] == 0, f"{len(pts)} {excl}")


def test_photo_path_rule():
    rows = [_row(letter="A"),
            _row(letter="B", photo="/etc/passwd"),
            _row(letter="C", photo="../outside/x.jpg"),
            _row(letter="D", photo="a/../../x.jpg"),
            _row(letter="E", photo="\\\\server\\share\\x.jpg"),
            _row(letter="F", photo="C:/x.jpg"),
            _row(letter="G", photo=""),
            _row(letter="H", photo="."),
            _row(letter="I", photo="TCRMP2016_clip/TCRMP20160815_clip_BWR/sub/../" + os.path.basename(GOOD_PHOTO))]
    pts, excl = _load(rows)
    check(list(pts["letter"]) == ["A", "I"], f"kept {list(pts['letter'])}")
    check(excl["bad_photo_path"] == 7, f"bad_photo_path={excl['bad_photo_path']}")
    inside = pts[pts["letter"] == "I"].iloc[0]
    check(".." not in inside["source_image"] and inside["photo"] == GOOD_PHOTO,
          f"a path that stays inside is normalized: {inside['photo']}")
    check(excl["name_collision"] == 0, "the same photo spelled two ways is not a collision")


def test_duplicate_letter_on_one_photo_stops_the_run():
    p = _write([_row(), _row(x_px=5)])
    _raises(ValueError, lambda: pt.load_positions(p, _tmp(), {}, _codes()), GOOD_NAME, "letter A", p)


def _collision_rows(photo_a, photo_b, name_site="SHR", date="20241029"):
    base = dict(survey_date=date, site=name_site, year=2024)
    return [_row(letter="A", photo=photo_a, survey=f"TCRMP{date}_clip_{name_site}", **base),
            _row(letter="A", photo=photo_b, survey=f"TCRMP{date}_clip3D_{name_site}", **base)]


def test_collision_keeps_the_photo_whose_stem_is_the_name():
    name = "TCRMP20241029_clip_SHR_T101"
    plain = f"TCRMP2024_clip/TCRMP20241029_clip_SHR/{name}.jpg"
    threed = f"TCRMP2024_clip/TCRMP20241029_clip3D_SHR/TCRMP20241029_clip3D_SHR_T101.jpg"
    pts, excl = _load(_collision_rows(threed, plain))
    check(len(pts) == 1 and pts.iloc[0]["photo"] == plain, f"kept {list(pts['photo'])}")
    check(excl["name_collision"] == 1, f"name_collision={excl['name_collision']}")


def test_collision_with_no_canonical_photo_drops_all():
    a = "TCRMP2024_clip/x/TCRMP20241029_clip_SHR_T101_a.jpg"
    b = "TCRMP2024_clip/y/TCRMP20241029_clip3D_SHR_T101.jpg"
    pts, excl = _load(_collision_rows(a, b))
    check(len(pts) == 0 and excl["name_collision"] == 2, f"{len(pts)} {excl}")


def test_collision_with_two_canonical_photos_drops_all():
    name = "TCRMP20241029_clip_SHR_T101"
    a = f"TCRMP2024_clip/x/{name}.jpg"
    b = f"TCRMP2024_clip/y/{name}.jpg"
    pts, excl = _load(_collision_rows(a, b))
    check(len(pts) == 0 and excl["name_collision"] == 2, f"{len(pts)} {excl}")


def test_same_photo_on_many_rows_is_not_a_collision():
    pts, excl = _load([_row(letter=c) for c in "ABCDE"])
    check(len(pts) == 5 and excl["name_collision"] == 0, f"{len(pts)} {excl}")


def test_hostile_codes_survive_as_text():
    hostile = ['PA"; DROP', "A,B", "<script>alert(1)</script>", "line1\nline2", "NA", " PA", "=1+1"]
    rows = [_row(letter=chr(65 + i), code=c, category="Cat,\"x\"") for i, c in enumerate(hostile)]
    pts, excl = _load(rows)
    check(len(pts) == len(hostile) and excl["bad_row"] == 0, f"{len(pts)} {excl}")
    check(sorted(pts["code_as_typed"]) == sorted(hostile), "typed codes kept byte for byte")
    check(sorted(pts["species_code"]) == sorted(hostile), "no remap, no change")
    check((pts["species_name"] == "").all(), "no name for a code master codes lack")
    check((pts["category"] == 'Cat,"x"').all(), "table category kept for unknown codes")


def test_remap_is_applied_once_not_chained():
    rows = [_row(letter="A", code="A1"), _row(letter="B", code="B1"), _row(letter="C", code="PA")]
    pts, _ = _load(rows, remap={"A1": "B1", "B1": "C1"},
                   codes=_codes([("B1", "Coral", "Bee one"), ("C1", "Coral", "See one")]))
    by = dict(zip(pts["letter"], zip(pts["species_code"], pts["code_as_typed"], pts["species_name"])))
    check(by["A"] == ("B1", "A1", "Bee one"), f"A1 -> B1 only: {by['A']}")
    check(by["B"] == ("C1", "B1", "See one"), f"B1 -> C1: {by['B']}")
    check(by["C"] == ("PA", "PA", "Porites astreoides"), f"unmapped: {by['C']}")


def test_master_codes_win_for_known_codes_and_table_category_for_unknown():
    rows = [_row(letter="A", code="PA", category="Wrong"), _row(letter="B", code="ZZZ", category="Odd")]
    pts, _ = _load(rows)
    a, b = pts.iloc[0], pts.iloc[1]
    check(a["category"] == "Coral" and a["species_name"] == "Porites astreoides", "master category")
    check(b["category"] == "Odd" and b["species_name"] == "", "unknown code keeps the table category")


def test_year_bounds_filter_the_campaign_year():
    rows = [_row(letter="A", year=2009), _row(letter="B", year=2014), _row(letter="C", year=2025)]
    pts, _ = _load(rows, min_year=2010, max_year=2020)
    check(list(pts["year"]) == [2014], f"{list(pts['year'])}")
    pts, _ = _load(rows, min_year=2009)
    check(len(pts) == 3, "no max keeps the later years")
    # a bad row outside the bounds is not counted against the run
    pts, excl = _load([_row(year=2009, x_px=9999), _row(letter="B", year=2014)], min_year=2010)
    check(excl["bad_row"] == 0 and len(pts) == 1, f"{excl}")


def test_invalid_arguments_are_refused():
    p = _write([_row()])
    clip = _tmp()
    _raises(ValueError, lambda: pt.load_positions(p, clip, {}, pd.DataFrame({"code": ["PA"]})), "master codes")
    _raises(ValueError, lambda: pt.load_positions(p, clip, ["x"], _codes()), "remap")
    _raises(ValueError, lambda: pt.load_positions(p, clip, {}, _codes(), min_year=2020, max_year=2010), "min_year")
    _raises(ValueError, lambda: pt.load_positions(p, clip, {}, _codes(), min_year="2010"), "min_year")
    _raises(ValueError, lambda: pt.load_positions(p, "", {}, _codes()), "clip_dir")


# ── select_images: unit ──────────────────────────────────────────────────────

def test_central_flag_uses_the_photos_own_size():
    rows = []
    for fid, (w, h) in (("small", (655, 366)), ("big", (3840, 2160))):
        rows.append({"frame_id": fid, "species_code": "PA", "x": 330.0, "y": 180.0, "img_w": w, "img_h": h})
    binary = si.build_presence_matrix(pd.DataFrame(rows), ["PA", "OFAV"])
    check(binary.loc["small", "PA_central"] == 1, "(330,180) is central on a 655 x 366 photo")
    check(binary.loc["big", "PA_central"] == 0, "the same pixels are not central on a 3840 x 2160 photo")
    check(binary["OFAV"].sum() == 0 and binary["OFAV_central"].sum() == 0, "absent species is all zero")


def test_selected_points_columns_filter_and_order():
    pts, _ = _load([_row(letter="B"), _row(letter="A"),
                    _row(letter="A", clip_frame=2, photo=GOOD_PHOTO.replace("T101", "T102"))])
    out = si.build_selected_points(pts, {GOOD_NAME})
    check(list(out.columns) == list(si.SELECTED_POINT_COLUMNS), f"{list(out.columns)}")
    check(list(out["letter"]) == ["A", "B"] and set(out["basename"]) == {GOOD_NAME}, "one frame, sorted")
    check(out.iloc[0]["photo_w"] == 655, "photo size renamed")


# ── select_images.main(): small fixture world ────────────────────────────────

def _world(years=(2009, 2014), per_year=6):
    """A clip tree, a positions table and master codes; returns (dir, table, clip, codes, out)."""
    root = _tmp()
    clip, out = os.path.join(root, "clip"), os.path.join(root, "out")
    os.makedirs(clip)
    rows = []
    for y in years:
        for site in ("AAA", "BBB", "CCC", "DDD"):
            for i in range(per_year):
                survey_date = f"{y}0601"
                rel = f"TCRMP{y}_clip/TCRMP{survey_date}_clip_{site}/TCRMP{survey_date}_clip_{site}_T1{i + 1:02d}.jpg"
                os.makedirs(os.path.dirname(os.path.join(clip, rel)), exist_ok=True)
                open(os.path.join(clip, rel), "w").close()
                for letter, code in (("A", "PA"), ("B", "OFAV"), ("C", "S")):
                    rows.append(_row(survey=f"TCRMP{survey_date}_clip_{site}", year=y,
                                     survey_date=survey_date, site=site, frame=i + 1,
                                     clip_frame=i + 1, letter=letter, code=code, photo=rel,
                                     x_px=330 if letter == "A" else 50, y_px=180 if letter == "A" else 50))
    table = _write(rows, root, "positions.csv")
    codes = os.path.join(root, "codes.csv")
    _codes().to_csv(codes, index=False)
    return root, table, clip, codes, out


def _run_main(table, clip, codes, out, *extra):
    cfg = si.config
    saved_out, saved_argv = cfg.OUTPUT_DIR, sys.argv[:]
    cfg.OUTPUT_DIR = out
    sys.argv = ["select_images.py", "--positions", table, "--clip-dir", clip,
                "--master-codes", codes, *extra]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            si.main()
    finally:
        cfg.OUTPUT_DIR, sys.argv = saved_out, saved_argv


def test_main_outputs_columns_route_and_points():
    root, table, clip, codes, out = _world(years=(2016,))
    _run_main(table, clip, codes, out, "--species", "PA", "OFAV", "--target", "8",
              "--min-year", "2016", "--max-year", "2016")
    frames = pd.read_csv(os.path.join(out, "selected_frames.csv"), keep_default_na=False)
    check(list(frames.columns) == list(si.SELECTED_FRAME_COLUMNS), f"{list(frames.columns)}")
    check((frames["route"] == "table").all() and (frames["point_source"] == "table").all(), "route table")
    check((frames["pts_image"] == "").all() and (frames["missing_reason"] == "").all(), "no pts, no reason")
    check(frames["image_found"].all(), "image_found")
    check(all(os.path.isfile(p) for p in frames["source_image"]), "photos exist")
    check((frames["coords_source"] == os.path.abspath(table)).all(), "coords_source is the table")
    pts_path = os.path.join(out, "selected_points.csv")
    check((frames["point_source_path"] == pts_path).all(), f"point_source_path {set(frames['point_source_path'])}")
    pts = pd.read_csv(pts_path, keep_default_na=False)
    check(list(pts.columns) == list(si.SELECTED_POINT_COLUMNS), f"{list(pts.columns)}")
    check(set(pts["basename"]) == set(frames["basename"]) and len(pts) == 3 * len(frames),
          "every point of every selected frame, three per frame")
    check(pts.equals(pts.sort_values(["basename", "letter"], kind="stable").reset_index(drop=True)), "sorted")
    for gone in ("route_cpc.csv", "route_ocr_needed.csv", "route_missing.csv"):
        check(not os.path.exists(os.path.join(out, gone)), f"{gone} is no longer written")
    reserve = pd.read_csv(os.path.join(out, "reserve_frames.csv"), keep_default_na=False)
    check((reserve["route"] == "table").all() and (reserve["pts_image"] == "").all(), "reserve route table")
    check(all(os.path.isfile(p) for p in reserve["source_image"]), "reserve photos exist")
    check(not set(reserve["frame_id"]) & set(frames["frame_id"]), "reserve disjoint")
    doc = json.load(open(os.path.join(out, "selection_summary.json")))
    check(doc["exclusions"] == {"image_missing": 0, "name_collision": 0, "bad_row": 0, "bad_photo_path": 0},
          f"{doc['exclusions']}")
    txt = open(os.path.join(out, "selection_summary.txt")).read()
    check(os.path.abspath(table) in txt and "frames with no photo on disk" in txt, "summary names the table")


def test_year_bounds_follow_the_run_not_the_config_defaults():
    root, table, clip, codes, out = _world(years=(2009, 2014))
    check(si.config.MIN_YEAR == 2014, "this regression needs the config default above 2009")
    _run_main(table, clip, codes, out, "--species", "PA", "--target", "20",
              "--min-year", "2009", "--max-year", "2014", "--no-site-balance")
    frames = pd.read_csv(os.path.join(out, "selected_frames.csv"))
    got = sorted(frames["year"].unique())
    check(got == [2009, 2014], f"2009 frames stay in the allocation: {got}")
    check(frames[frames["year"] == 2009].shape[0] >= 8, f"2009 gets its share: {frames['year'].value_counts().to_dict()}")
    snap = open(os.path.join(out, "config_snapshot.txt")).read()
    check("min_year: 2009" in snap and "max_year: 2014" in snap, f"snapshot records the run's bounds:\n{snap}")
    check("positions: " in snap and "all_points" not in snap, "snapshot names the positions path")
    # and an upper bound below the config default is honoured the same way
    out2 = os.path.join(root, "out2")
    _run_main(table, clip, codes, out2, "--species", "PA", "--target", "20",
              "--min-year", "2009", "--max-year", "2010")
    check(sorted(pd.read_csv(os.path.join(out2, "selected_frames.csv"))["year"].unique()) == [2009], "max-year")


def test_a_photo_missing_from_disk_is_counted_once_and_never_selected():
    root, table, clip, codes, out = _world(years=(2016,), per_year=3)
    victim = os.path.join(clip, "TCRMP2016_clip/TCRMP20160601_clip_AAA/TCRMP20160601_clip_AAA_T101.jpg")
    os.remove(victim)
    _run_main(table, clip, codes, out, "--species", "PA", "--target", "50",
              "--min-year", "2016", "--max-year", "2016", "--no-site-balance")
    doc = json.load(open(os.path.join(out, "selection_summary.json")))
    check(doc["exclusions"]["image_missing"] == 1, f"{doc['exclusions']}")
    frames = pd.read_csv(os.path.join(out, "selected_frames.csv"))
    check("TCRMP20160601_clip_AAA_T101" not in set(frames["basename"]), "missing photo not selected")
    check(len(frames) == 11, f"the other 11 frames are selectable: {len(frames)}")


def test_missing_positions_file_exits_nonzero_naming_the_path():
    root, table, clip, codes, out = _world(years=(2016,), per_year=1)
    gone = os.path.join(root, "gone", "positions_v1.csv")
    env = dict(os.environ, TCRMP_OUTPUT_DIR=out)
    r = subprocess.run([sys.executable, os.path.join(_SRC, "select_images.py"), "--positions", gone,
                        "--clip-dir", clip, "--master-codes", codes, "--species", "PA"],
                       capture_output=True, text=True, env=env, cwd=_SRC)
    check(r.returncode != 0, "a missing table must stop the run")
    check(gone in r.stderr, f"stderr names the path: {r.stderr[-400:]}")
    check(not os.path.exists(os.path.join(out, "selected_frames.csv")), "no outputs written")


def test_malformed_table_exits_nonzero_naming_the_fault():
    root, table, clip, codes, out = _world(years=(2016,), per_year=1)
    bad = os.path.join(root, "bad.csv")
    with open(bad, "w") as fh:
        fh.write("survey,year\nx,2016\n")
    env = dict(os.environ, TCRMP_OUTPUT_DIR=out)
    r = subprocess.run([sys.executable, os.path.join(_SRC, "select_images.py"), "--positions", bad,
                        "--clip-dir", clip, "--master-codes", codes, "--species", "PA"],
                       capture_output=True, text=True, env=env, cwd=_SRC)
    check(r.returncode != 0 and bad in r.stderr and "lacks column" in r.stderr, r.stderr[-400:])


def test_retired_flags_and_functions_are_gone():
    src = open(os.path.join(_SRC, "select_images.py"), encoding="utf-8").read()
    check("--all-points" not in src and "--skip-image-check" not in src, "old flags removed")
    for name in ("find_latest_recoded", "frame_eligibility", "load_cpc_species", "load_cpc_basenames",
                 "find_pts_image", "find_source_image", "describe_cpc_load", "missing_reason"):
        check(not hasattr(si, name), f"{name} should be removed")
    for name in ("CPC_ALL_DIR", "OCR_ALL_DIR", "DEFAULT_ALL_POINTS", "_RECODE_DIR"):
        check(not hasattr(si.config, name), f"config.{name} should be removed")


# ── Integration: the real table, the real clip tree ──────────────────────────

def test_real_table_end_to_end_with_independent_recount():
    if not (os.path.isfile(REAL_TABLE) and os.path.isdir(REAL_CLIP)):
        print("  SKIP: real table or clip tree not present")
        return
    out = _tmp()
    env = dict(os.environ, TCRMP_OUTPUT_DIR=out)
    r = subprocess.run([sys.executable, os.path.join(_SRC, "select_images.py"),
                        "--species", "PA", "OFAV", "--target", "40", "--min-year", "2009",
                        "--max-year", "2025"], capture_output=True, text=True, env=env, cwd=_SRC)
    check(r.returncode == 0, f"select_images failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    frames = pd.read_csv(os.path.join(out, "selected_frames.csv"), keep_default_na=False)
    pts = pd.read_csv(os.path.join(out, "selected_points.csv"), keep_default_na=False,
                      dtype={"letter": str, "species_code": str, "code_as_typed": str})
    summary = json.load(open(os.path.join(out, "selection_summary.json")))
    check(len(frames) > 0, "frames were selected")
    check((frames["route"] == "table").all(), "route is table everywhere")
    check(all(os.path.isfile(p) for p in frames["source_image"]), "every source_image exists")
    check(not any("TCRMP2018_clip/WS" in p for p in frames["source_image"]), "nothing from the missing WS folder")
    pattern = re.compile(r"^TCRMP\d{8}_clip_[A-Z0-9]+_T\d\d{2,}$")
    bad = [b for b in frames["basename"] if not pattern.match(b)]
    check(not bad, f"names off pattern: {bad[:3]}")

    # independent recount straight from the table
    tab = pd.read_csv(REAL_TABLE, dtype=str, keep_default_na=False,
                      usecols=["survey_date", "site", "transect", "clip_frame", "letter", "x_px",
                               "y_px", "code", "photo"])
    tab["name"] = ("TCRMP" + tab["survey_date"] + "_clip_" + tab["site"] + "_T" + tab["transect"]
                   + tab["clip_frame"].astype(int).map("{:02d}".format))
    stem = tab["photo"].str.rsplit("/", n=1).str[-1].str.replace(r"\.[A-Za-z]+$", "", regex=True)
    tab["canonical"] = stem == tab["name"]
    nphoto = tab.groupby("name")["photo"].transform("nunique")
    keep = (nphoto == 1) | tab["canonical"]
    sub = tab[keep]
    want = {n: set(zip(g["letter"], g["x_px"].astype(float), g["y_px"].astype(float), g["code"]))
            for n, g in sub[sub["name"].isin(set(frames["basename"]))].groupby("name")}
    check(set(want) == set(frames["basename"]), "every selected frame is in the table")
    got = {n: set(zip(g["letter"], g["x"].astype(float), g["y"].astype(float), g["code_as_typed"]))
           for n, g in pts.groupby("basename")}
    check(set(got) == set(want), "selected_points covers exactly the selected frames")
    wrong = [n for n in want if got[n] != want[n]]
    check(not wrong, f"{len(wrong)} frames differ from the table, e.g. {wrong[:2]}")
    photo_of = dict(zip(sub["name"], sub["photo"]))
    check(all(os.path.normpath(os.path.join(REAL_CLIP, photo_of[b])) == p
              for b, p in zip(frames["basename"], frames["source_image"])),
          "source_image is the table's photo")
    check(summary["exclusions"]["name_collision"] == 64,
          f"{summary['exclusions']}")
    print("    selected by year:", frames["year"].value_counts().sort_index().to_dict())
    print("    points written:", len(pts), "| exclusions:", summary["exclusions"])


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    try:
        for fn in tests:
            run(fn)
    finally:
        for d in _TMP:
            shutil.rmtree(d, ignore_errors=True)
    left = [d for d in _TMP if os.path.exists(d)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)


if __name__ == "__main__":
    main()
