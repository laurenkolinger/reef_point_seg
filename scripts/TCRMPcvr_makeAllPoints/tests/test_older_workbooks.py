#!/usr/bin/env python3
"""Step 1 reads every point of the older scoring workbooks (2001 to 2016).

Module:  scripts/TCRMPcvr_makeAllPoints/tests/test_older_workbooks.py
Purpose: pin how run.py reads the one-sheet-per-transect template: from its
         first point row although the species summary stands beside the data,
         the typed code (column A) only, and a frame for every row labeled A.
         Newer workbooks must come out as before.
Inputs:  small workbooks made here; three real workbooks, skipped when absent.
Outputs: PASS or FAIL per test; exit code 1 when any fails.

Run: env/bin/python scripts/TCRMPcvr_makeAllPoints/tests/test_older_workbooks.py
"""
import contextlib
import importlib.util
import io
import os
import shutil
import sys
import tempfile
import traceback
from datetime import datetime
from types import SimpleNamespace

import openpyxl
import pandas as pd
import xlrd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REAL_CVR = os.path.join(REPO, "supporting_data", "TCRMP_CVR")
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("make_all_points", os.path.join(HERE, "..", "run.py"))
step1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step1)

TEN = "ABCDEFGHIJ"
TWENTY = "ABCDEFGHIJKLMNOPQRST"
NA, REF = 42, 23          # how xlrd reports the Excel errors #N/A and #REF!
SUMMARY = "Agaricia agaricites (AA) - coral"
SERIAL = 40483            # 2010-11-01, the date of filming
ANALYZED = 40544          # 2011-01-01, the date of analysis
COLUMNS = ["date", "year", "site", "transect", "frame", "point_label",
           "species_code", "species_name", "category"]

_R = []
_TMP = []


class Skip(Exception):
    """A test whose real input is not on this machine."""


def check(condition, message):
    """Raise AssertionError with message when condition is false."""
    if not condition:
        raise AssertionError(message)


def run(fn):
    """Run one test, print its line and keep its result."""
    try:
        fn()
        _R.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Skip as e:
        print(f"  SKIP {fn.__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        _R.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")


def _tmp():
    """A fixture folder, removed at the end of the run."""
    d = tempfile.mkdtemp(prefix="older_workbooks_")
    _TMP.append(d)
    return d


# ── fixtures ────────────────────────────────────────────────────────────

def header(stated, transect=1):
    """The ten rows above the data: survey, count stated by the sheet, column names."""
    return [["Location:", "Flat Cay"], ["Transect Number:", transect], ["Tape Number:", 4],
            ["Date of Filming:", SERIAL], ["Transect Type:", "permanent"], ["Depth (m)", 12],
            ["# of data points:", stated], ["Analysis by:", "LO"], ["Date of Analysis:", ANALYZED],
            ["Raw Data", "", "Notes", "", "#NA=NO", "Categories"]]


def point(code, letter, check_code="same", summary=None):
    """One data row: typed code, letter, notes, frame, check column, species summary."""
    return [code, letter, None, None, code if check_code == "same" else check_code, summary]


def frames(n, letters=TEN, code="ofra", summary_rows=0):
    """n complete frames; the species summary stands beside the first summary_rows rows."""
    rows = [point(code, letter) for _ in range(n) for letter in letters]
    for r in rows[:summary_rows]:
        r[5] = SUMMARY
    return rows


def blank(n, letters=TEN, error="#N/A"):
    """n template frames nobody scored: letters, and a lookup error in the check column."""
    return [point(None, letter, error) for _ in range(n) for letter in letters]


def xlsx(sheets, name="TCRMP20101101_CVR_FLC_LO.xlsx", folder=None):
    """Write {sheet name: rows} as a workbook and return its path."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title)
        for r in rows:
            ws.append(r)
    path = os.path.join(folder or _tmp(), name)
    wb.save(path)
    return path


class FakeXls:
    """The part of an xlrd workbook that run.py reads. An int in ERRORS becomes an error cell."""

    def __init__(self, sheets):
        self._sheets = sheets

    def sheet_names(self):
        return list(self._sheets)

    def sheet_by_name(self, name):
        rows = self._sheets[name]
        ncols = max((len(r) for r in rows), default=0)

        def cell(r, c):
            if r >= len(rows) or c >= ncols:
                raise IndexError("cell outside the sheet")
            value = rows[r][c] if c < len(rows[r]) else None
            if isinstance(value, Error):
                return SimpleNamespace(value=value.code, ctype=xlrd.XL_CELL_ERROR)
            if value is None:
                return SimpleNamespace(value="", ctype=xlrd.XL_CELL_EMPTY)
            if isinstance(value, (int, float)):
                return SimpleNamespace(value=float(value), ctype=xlrd.XL_CELL_NUMBER)
            return SimpleNamespace(value=value, ctype=xlrd.XL_CELL_TEXT)

        return SimpleNamespace(nrows=len(rows), ncols=ncols, cell=cell)


class Error:
    """An Excel error cell of an .xls file."""

    def __init__(self, code):
        self.code = code


def read_xls(sheets, *args):
    """parse_legacy_xls on sheets held in memory."""
    real = step1.xlrd.open_workbook
    step1.xlrd.open_workbook = lambda *a, **k: FakeXls(sheets)
    try:
        return step1.parse_legacy_xls("memory.xls", *args)
    finally:
        step1.xlrd.open_workbook = real


def both(sheets):
    """The points of the same sheets read as .xlsx and as .xls; they must agree."""
    from_xlsx = step1.parse_legacy_xlsx(xlsx(sheets))[0]
    as_xls = {n: [[Error(NA) if v == "#N/A" else Error(REF) if v == "#REF!" else v for v in r] for r in rows]
              for n, rows in sheets.items()}
    from_xls = read_xls(as_xls)[0]
    check(from_xlsx == from_xls, f"the two formats differ: {len(from_xlsx)} and {len(from_xls)} points")
    return from_xlsx


def shape(points):
    """(frame, letter, code) of each point."""
    return [(p["frame"], p["point_label"], p["species_code"]) for p in points]


def real(relative):
    """Path of a real workbook, or Skip."""
    path = os.path.join(REAL_CVR, relative)
    if not os.path.isfile(path):
        raise Skip(f"no {relative}")
    return path


def build(files):
    """Run main() on {relative path: sheets or bytes}; return (table, log, output folder)."""
    root, out = _tmp(), _tmp()
    for rel, content in files.items():
        folder = os.path.join(root, os.path.dirname(rel))
        os.makedirs(folder, exist_ok=True)
        if isinstance(content, bytes):
            with open(os.path.join(root, rel), "wb") as fh:
                fh.write(content)
        else:
            xlsx(content, os.path.basename(rel), folder)
    with contextlib.redirect_stdout(io.StringIO()):
        step1.main(root, out)
    table = next(f for f in os.listdir(out) if f.startswith("all_points_"))
    with open(os.path.join(out, "parse_log.txt")) as fh:
        log = fh.read()
    return pd.read_csv(os.path.join(out, table), dtype=str, keep_default_na=False), log, out


# ── where reading starts, and the frame number ──────────────────────────

def test_summary_beside_the_first_frames_drops_nothing():
    """A 165-row species summary beside 25 frames of 20 points."""
    p = both({"01TRAN": header(500) + frames(25, TWENTY, summary_rows=165)})
    check(len(p) == 500, f"500 points, got {len(p)}")
    check((p[0]["frame"], p[-1]["frame"]) == (1, 25), f"frames 1 to 25, got {p[0]['frame']} to {p[-1]['frame']}")
    check(shape(p)[:2] == [(1, "A", "OFRA"), (1, "B", "OFRA")], f"first points {shape(p)[:2]}")


def test_summary_longer_than_the_data():
    """Before the fix nothing at all was read from such a sheet."""
    rows = frames(3) + [[None, None, None, None, None, SUMMARY] for _ in range(60)]
    for r in rows[:30]:
        r[5] = SUMMARY
    p = both({"01TRAN": header(30) + rows})
    check(len(p) == 30 and p[-1]["frame"] == 3, f"30 points in 3 frames, got {len(p)}")


def test_blank_frames_keep_their_number():
    """Frame 2 was not scored: the next one is still frame 3."""
    p = both({"01TRAN": header(20) + frames(1) + blank(1) + frames(1) + blank(40)})
    check(sorted({q["frame"] for q in p}) == [1, 3], f"frames {sorted({q['frame'] for q in p})}")
    check(len(p) == 20, f"20 points, got {len(p)}")


def test_blank_first_letter_still_starts_a_frame():
    """Point A of frame 2 is blank; B to J belong to frame 2, not to frame 1."""
    rows = frames(2)
    rows[10] = point(None, "A", "#N/A")
    p = both({"01TRAN": header(19) + rows})
    check([q["frame"] for q in p if q["point_label"] == "B"] == [1, 2], "B is in frames 1 and 2")
    check(len({(q["frame"], q["point_label"]) for q in p}) == 19, "no point repeats")


def test_rows_before_the_first_letter_a_are_not_points():
    """A stray letter above the data starts no frame."""
    p = both({"01TRAN": header(10) + [point("x", "C"), point("y", "Notes")] + frames(1)})
    check(len(p) == 10 and {q["frame"] for q in p} == {1}, f"10 points in frame 1, got {len(p)}")


# ── which column is the code ────────────────────────────────────────────

def test_error_cells_are_not_codes():
    """#N/A (42) and #REF! (23) in the check column of blank rows give no points."""
    p = both({"01TRAN": header(10) + frames(1) + blank(3) + blank(2, error="#REF!")})
    check({q["species_code"] for q in p} == {"OFRA"}, f"codes {sorted({q['species_code'] for q in p})}")
    check(len(p) == 10, f"10 points, got {len(p)}")


def test_typed_code_is_read_where_the_check_cell_failed():
    """The lookup failed on two typed codes; both are points with the typed code."""
    rows = frames(1)
    rows[0], rows[1] = point("ds", "A", "#N/A"), point(" dca ", "B", "#REF!")
    p = both({"01TRAN": header(10) + rows})
    check(shape(p)[:2] == [(1, "A", "DS"), (1, "B", "DCA")], f"got {shape(p)[:2]}")


def test_typed_code_wins_over_a_stale_check_code():
    """The check column repeats column A by formula; its stored value can be old."""
    rows = frames(1)
    rows[3] = point("dca", "D", "LOBO")
    check(both({"01TRAN": header(10) + rows})[3]["species_code"] == "DCA", "the typed code is kept")


def test_check_code_without_a_typed_code_is_not_a_point():
    """Formula remains below the scored frames repeat another transect's codes."""
    rows = frames(2) + [point(None, letter, "SCHIZ") for letter in TEN]
    p = both({"01TRAN": header(20) + rows})
    check(len(p) == 20 and "SCHIZ" not in {q["species_code"] for q in p}, f"20 points, got {len(p)}")


def test_an_error_or_zero_typed_as_code_is_not_a_point():
    """Column A itself can hold an error cell or a 0."""
    rows = frames(1)
    rows[0], rows[1], rows[2] = point("#N/A", "A"), point(0, "B"), point("   ", "C")
    p = both({"01TRAN": header(7) + rows})
    check([q["point_label"] for q in p] == list(TEN[3:]), f"D to J, got {[q['point_label'] for q in p]}")


def test_letters_with_a_star_or_in_lower_case():
    """'J*' is J; two real sheets of 2010 hold one."""
    rows = frames(2)
    rows[9][1], rows[10][1] = "J*", " a "
    p = both({"01TRAN": header(20) + rows})
    check(len(p) == 20 and p[9]["point_label"] == "J" and p[10]["point_label"] == "A", "20 points with clean letters")


def test_a_typed_note_is_not_a_code_and_is_reported():
    """'T1 video not analyzed' stands in the first code cell of a real sheet."""
    sheets = {"01TRAN": header(0) + [point("T1 video not analyzed", "A", "#N/A")] + blank(1)[1:]}
    check(both(sheets) == [], "no points")
    checks = []
    step1.parse_legacy_xlsx(xlsx(sheets), checks)
    check(checks[0]["left_out"] == ["row 11: T1 video not analyzed"], f"named in the check: {checks[0]}")


def test_a_typed_code_without_a_letter_is_reported():
    """No letter, no point; the code is named so nobody has to find it by counting."""
    rows = frames(2)
    rows[4][1], rows[5][1] = None, "Z"
    checks = []
    p = step1.parse_legacy_xlsx(xlsx({"01TRAN": header(20) + rows}), checks)[0]
    check(len(p) == 18 and checks[0]["left_out"] == ["row 15: ofra", "row 16: ofra"], f"got {len(p)}, {checks[0]}")


# ── odd sheets ──────────────────────────────────────────────────────────

def test_blank_and_short_sheets():
    """An unscored sheet, an empty one, and one that ends inside its header."""
    p = both({"01TRAN": header(0) + blank(59), "02TRAN": [], "03TRAN": header(0)[:2], "04TRAN": header(10, 4) + frames(1)})
    check(len(p) == 10 and {q["transect"] for q in p} == {4}, f"only transect 4, got {len(p)} points")


def test_sheets_beyond_06_are_reported_not_read():
    """Three workbooks of 2004 hold points in 07TRAN to 10TRAN."""
    sheets = {"01TRAN": header(10) + frames(1), "07TRAN": header(20, 7) + frames(2), "08TRAN": header(0, 8) + blank(3)}
    checks = []
    p = step1.parse_legacy_xlsx(xlsx(sheets), checks)[0]
    check({q["transect"] for q in p} == {1}, "transect 7 is not in the table")
    check([(c["sheet"], c["used"], c["read"]) for c in checks] ==
          [("01TRAN", True, 10), ("07TRAN", False, 20), ("08TRAN", False, 0)], f"checks {checks}")


def test_stated_count_is_found_by_its_label():
    """The row of '# of data points' moves between years, and one label is misspelled."""
    moved = header(10)
    moved[5], moved[6] = ["# of data pointdca:", 10], ["Analysis by:", "SK"]
    for top, stated in ((header(10), 10), (moved, 10), (header("many"), None), (header(None), None)):
        checks = []
        step1.parse_legacy_xlsx(xlsx({"01TRAN": top + frames(1)}), checks)
        check(checks[0]["stated"] == stated and checks[0]["read"] == 10, f"{top[5:7]}: {checks[0]}")


def test_transects_come_in_order_up_to_the_sixth():
    """Sheets stored in another order still give transects 1 to 6 in order."""
    p = both({f"{t:02d}TRAN": header(10, t) + frames(1) for t in (6, 2, 1, 4, 3, 5)})
    check([q["transect"] for q in p[::10]] == [1, 2, 3, 4, 5, 6], f"order {[q['transect'] for q in p[::10]]}")


def test_species_names_of_an_xls_workbook():
    """The species summary still gives the names, though it no longer moves the first row."""
    codes = read_xls({"01TRAN": header(20) + frames(2, summary_rows=5)})[1]
    check(codes == {"AA": {"category": "Coral", "name": "Agaricia agaricites"}}, f"codes {codes}")


def test_two_thousand_frames():
    """A sheet far longer than any real one."""
    p = both({"01TRAN": header(20000) + frames(2000, summary_rows=165)})
    check(len(p) == 20000 and p[-1]["frame"] == 2000, f"20,000 points, got {len(p)}")


def test_survey_date_and_place_come_from_the_header():
    """Place, date and transect of a point."""
    q = both({"02TRAN": header(10, 2) + frames(1)})[0]
    check((q["location"], q["date"], q["transect"]) == ("Flat Cay", datetime(2010, 11, 1), 2), f"got {q}")


# ── newer workbooks stay as they were ───────────────────────────────────

def modern_sheet():
    """RawData of the newer template: frame number in column A, three columns per transect."""
    top = [["Location", None, "Flat Cay"], [None], ["Date", None, 43466], [None], [None], [None], [None],
           ["Frame", "Point", "Points", "Check", "Notes", "Points"]]
    return top + [[1, "A", "ofra", "OFRA", None, "DICT"], [None, "B", "#N/A", None, None, "0"],
                  [None, "C", "ss", "SS"], [3, "A", "T1 note kept", None, None, "pa"], [None, "J*", "ss"]]


def test_a_newer_workbook_is_read_as_before():
    """Frame numbers from column A, sheet order of points, and no new filters."""
    path = xlsx({"RawData": modern_sheet(), "Codes": [["Code"], ["OFRA", "Coral", "Orbicella franksi"]]},
                "TCRMP20190101_CVR_FLC_LO.xlsx")
    check(step1.detect_format(path) == "modern", "read as the newer template")
    p, codes = step1.parse_modern_rawdata(path)
    check([(q["transect"], *s) for q, s in zip(p, shape(p))] ==
          [(1, 1, "A", "OFRA"), (2, 1, "A", "DICT"), (1, 1, "C", "SS"), (1, 3, "A", "T1 NOTE KEPT"), (2, 3, "A", "PA")],
          f"got {[(q['transect'], *s) for q, s in zip(p, shape(p))]}")
    check(codes == {"OFRA": {"category": "Coral", "name": "Orbicella franksi"}}, f"codes {codes}")


# ── the whole step ──────────────────────────────────────────────────────

def test_the_whole_step_on_a_small_tree():
    """Old, new and damaged workbooks together: columns, years, and what the log says."""
    table, log, out = build({
        "TCRMP2010_CVR/TCRMP20101101_CVR_FLC_LO.xlsx": {
            "01TRAN": header(50) + frames(5, summary_rows=45) + [point("see T2", "A", "#N/A")] + blank(50),
            "02TRAN": header(40, 2) + frames(3), "06TRAN": header(10, 6) + frames(1),
            "07TRAN": header(10, 7) + frames(1), "appendix": [[None] * 5 + ["Orbicella franksi (OFRA) - coral"]]},
        "TCRMP2019_CVR/TCRMP20190101_CVR_BWR_LO.xlsx": {"RawData": modern_sheet(), "Codes": [["Code"]]},
        "TCRMP2001_CVR/TCRMP20010801_CVR_LBH_SH.xls": b"not a workbook",
    })
    check(list(table.columns) == COLUMNS, f"columns {list(table.columns)}")
    old = table[table.site == "FLC"]
    check(old.groupby("transect").size().to_dict() == {"1": 50, "2": 30, "6": 10}, f"points {old.groupby('transect').size()}")
    check(set(old.species_name) == {"Orbicella franksi"} and set(old.category) == {"Coral"}, "names joined in")
    check((table.site == "BWR").sum() == 5, "the newer workbook gives 5 points")
    failed = log.split("1 files had errors:")
    check(len(failed) == 2 and "TCRMP20010801_CVR_LBH_SH.xls:" in failed[1], "the damaged workbook is listed as failed")
    check("TCRMP20101101_CVR_FLC_LO.xlsx 02TRAN: states 40, read 30" in log, "the differing count is named")
    check("01TRAN: states" not in log, "a sheet that agrees is not listed")
    check("TCRMP20101101_CVR_FLC_LO.xlsx 01TRAN row 61: see T2 (left out" in log, "the typed note is named")
    check("TCRMP20101101_CVR_FLC_LO.xlsx 07TRAN: 10 points" in log, "the sheet that is not read is named")


def test_the_table_is_never_written_over_a_linked_file():
    """Output names carry the date, so a plain all_points.csv in the folder stays as it is."""
    root, out = _tmp(), _tmp()
    xlsx({"01TRAN": header(10) + frames(1)}, folder=root)
    live = os.path.join(out, "all_points.csv")
    with open(live, "w") as fh:
        fh.write("live")
    with contextlib.redirect_stdout(io.StringIO()):
        step1.main(root, out)
    with open(live) as fh:
        check(fh.read() == "live", "all_points.csv is untouched")


# ── real workbooks (read only) ──────────────────────────────────────────

def per_transect(points):
    """Points per transect number."""
    n = {}
    for p in points:
        n[p["transect"]] = n.get(p["transect"], 0) + 1
    return n


def test_real_xls_with_reference_errors():
    """Eagle Ray 2002: 210 of the 410 typed codes of transect 3 stand beside #REF!."""
    checks = []
    p, _ = step1.parse_legacy_xls(real("TCRMP2002_CVR/TCRMP20020530_CVR_EGR_MT.xls"), checks)
    check({c["sheet"]: c["stated"] for c in checks if c["used"]} == {c["sheet"]: c["read"] for c in checks if c["used"]},
          f"every sheet holds the points it states: {checks}")
    check(per_transect(p).get(3) == 410, f"transect 3: {per_transect(p)}")
    check(not {"42", "23"} & {q["species_code"] for q in p}, "no error numbers")


def test_real_xls_with_formula_remains():
    """Buck Island STX 2008: the check column of transect 4 runs on with the codes of transect 6."""
    p, _ = step1.parse_legacy_xls(real("TCRMP2008_CVR/TCRMP20080904_CVR_BIX_LMH.xls"))
    check(per_transect(p).get(4) == 300, f"the sheet states 300 points: {per_transect(p)}")
    check(max(q["frame"] for q in p if q["transect"] == 4) == 30, "30 frames")


def test_real_xlsx_with_a_starred_letter():
    """South Water 2010: the sheet of transect 3 states 320 points, one of them labeled J*."""
    checks = []
    step1.parse_legacy_xlsx(real("TCRMP2010_CVR/TCRMP20101029_CVR_SWT_RSB.xlsx"), checks)
    c = next(c for c in checks if c["sheet"] == "03TRAN")
    check((c["stated"], c["read"]) == (320, 320), f"got {c}")


def test_the_table_new_projects_fetch():
    """The point table in config/pipeline.yaml: named all_points.csv, the nine columns, no Excel errors as codes."""
    sys.path.insert(0, os.path.join(REPO, "scripts", "pipeline_orchestrator"))
    import orchestrator_config
    path = orchestrator_config.PATHS["all_points_csv"]
    if not os.path.isfile(path):
        raise Skip(f"no {path}")
    check(os.path.basename(path) == "all_points.csv",
          "Fetch Points links the table under its own name, and the project check expects all_points.csv")
    table = pd.read_csv(path, usecols=["species_code"], dtype=str, keep_default_na=False)
    with open(path) as fh:
        check(fh.readline().strip().split(",") == COLUMNS, "the nine columns in order")
    check(not table.species_code.isin(["42", "23"]).any(), "no Excel errors as species codes")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            run(fn)
    for t in _TMP:
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in _TMP if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)
