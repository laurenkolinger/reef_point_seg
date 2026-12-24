#!/usr/bin/env python3
"""
TCRMPcvr_makeAllPoints/run.py

Parse all TCRMP CVR spreadsheets (2001-2025) into a unified CSV.
Handles three format generations: legacy (.xls), intermediate, and modern (.xlsx).

Usage:
    python run.py                              # uses default paths
    python run.py /path/to/TCRMP_CVR           # custom input dir
    python run.py /path/to/TCRMP_CVR ./out     # custom input + output dirs

Outputs:
    output/all_points_YYYYMMDD.csv   - Every benthic point observation
    output/master_codes.csv          - Species code lookup table
    output/parse_log.txt             - Parse log with errors, stats, and the older
                                       sheets whose stated number of points differs
"""
import os
import re
import sys
import warnings
from datetime import datetime, timedelta
from collections import defaultdict

import openpyxl
import xlrd
import pandas as pd

warnings.filterwarnings('ignore')

# Excel error values to filter (cached formula errors read by openpyxl)
EXCEL_ERRORS = {'#N/A', '#REF!', '#VALUE!', '#DIV/0!', '#NUM!', '#NAME?', '#NULL!'}

def _clean_species(val):
    """Return cleaned species code string, or None if invalid."""
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s or s in EXCEL_ERRORS or s == '0':
        return None
    return s

# ---------------------------------------------------------------------------
# Default paths. In the seg_AI_img_full_april2026 layout, the 839 TCRMP_CVR
# Excel files live under supporting_data/TCRMP_CVR/ (two levels up from this
# script: scripts/TCRMPcvr_makeAllPoints/ -> scripts/ -> repo_root).
# The orchestrator overrides both via positional argv[1] / argv[2].
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(SCRIPT_DIR)
_REPO_DIR = os.path.dirname(_SCRIPTS_DIR)
DEFAULT_CVR_ROOT = os.path.join(_REPO_DIR, 'supporting_data', 'TCRMP_CVR')
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output')

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TRANSECT_COLS_MODERN = {
    1: ('C', 'D', 'E'),
    2: ('F', 'G', 'H'),
    3: ('I', 'J', 'K'),
    4: ('L', 'M', 'N'),
    5: ('O', 'P', 'Q'),
    6: ('R', 'S', 'T'),
}

POINT_LABELS_20 = list('ABCDEFGHIJKLMNOPQRST')
POINT_LABELS_15 = list('ABCDEFGHIJKLMNO')
POINT_LABELS_10 = list('ABCDEFGHIJ')
ALL_POINT_LABELS = set(POINT_LABELS_20)

# Legacy template (2001 to 2016): one sheet per transect. The rows above
# LEGACY_FIRST_ROW (counted from 0) hold the survey's place, date, depth and
# number of data points; the points start at the first row labeled A below.
LEGACY_FIRST_ROW = 8
LEGACY_TRANSECTS = range(1, 7)
LEGACY_SHEET = re.compile(r'\d\dTRAN')

LOC_TO_SITE = {
    'flat cay': 'FLC', 'brewers bay': 'BWR', 'salt river west': 'SRW',
    'salt river east': 'SRE', 'cane bay': 'CBS', 'buck island stt': 'BIST',
    'buck island stx': 'BISX', 'long bay': 'LBH', 'south capella': 'SCP',
    'black point': 'BPT', 'botany bay': 'BTY', 'magens bay': 'MGN',
    'coculus rock': 'CRB',
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def excel_serial_to_date(serial):
    if isinstance(serial, datetime):
        return serial
    if isinstance(serial, (int, float)) and serial > 0:
        return datetime(1899, 12, 30) + timedelta(days=int(serial))
    return None


def parse_filename(filename):
    """Extract (date, site_code) from a CVR filename."""
    patterns = [
        (r'TCRMP(\d{8})_(?:CVR|CRV|CVR3D)_([A-Za-z]+)', 1, 2),
        (r'(\d{8})_TCRMP_CVR_([A-Za-z]+)', 1, 2),
        (r'TCRMP_(\d{8})_CVR_([A-Za-z]+)', 1, 2),
        (r'TCRMP_CVR_(\d{8})_([A-Za-z]+)', 1, 2),
    ]
    for pat, dg, sg in patterns:
        m = re.match(pat, filename)
        if m:
            try:
                return datetime.strptime(m.group(dg)[:8], '%Y%m%d'), m.group(sg).upper()
            except ValueError:
                pass
    # Fallback
    m = re.search(r'(\d{8,})', filename)
    if m:
        try:
            date = datetime.strptime(m.group(1)[:8], '%Y%m%d')
        except ValueError:
            date = None
        m2 = re.search(r'(?:CVR|CRV|CVR3D)_([A-Za-z]{2,5})', filename)
        site = m2.group(1).upper() if m2 else None
        return date, site
    return None, None


def detect_format(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.xls':
        return 'legacy'
    try:
        wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
        names_lower = [s.lower() for s in wb.sheetnames]
        wb.close()
        if 'rawdata' in names_lower:
            return 'modern'
        if 'raw_data' in names_lower:
            return 'intermediate'
        if any('tran' in n for n in names_lower):
            return 'legacy_xlsx'
        return 'unknown'
    except Exception:
        return 'unknown'


def find_sheet(wb, name_lower):
    for sn in wb.sheetnames:
        if sn.lower() == name_lower:
            return wb[sn]
    return None


# ---------------------------------------------------------------------------
# Codes parsers
# ---------------------------------------------------------------------------

def parse_codes_xlsx(wb):
    ws = find_sheet(wb, 'codes')
    if ws is None:
        return {}
    codes = {}
    first_data = None
    for row in ws.iter_rows(min_row=1, values_only=True):
        if row[0] and isinstance(row[0], str):
            if first_data is None:
                if row[0].upper() in ('CODE', 'CODES'):
                    continue
                first_data = True
            code = row[0].strip().upper()
            if len(row) >= 4 and row[3] is not None:
                category = str(row[2]).strip() if row[2] else ''
                meaning = str(row[3]).strip() if row[3] else ''
            else:
                category = str(row[1]).strip() if row[1] else ''
                meaning = str(row[2]).strip() if len(row) > 2 and row[2] else ''
            codes[code] = {'category': category, 'name': meaning}
    return codes


def parse_codes_legacy(wb):
    codes = {}
    for sname in wb.sheet_names():
        if 'appendix' in sname.lower() or 'TRAN' in sname:
            ws = wb.sheet_by_name(sname)
            for r in range(ws.nrows):
                try:
                    val = ws.cell(r, 5).value
                    if isinstance(val, str) and '(' in val and ')' in val:
                        m = re.match(r'(.+?)\s*\((\w+)\)\s*-\s*(.+)', val.strip())
                        if m:
                            name = m.group(1).strip()
                            code = m.group(2).strip().upper()
                            category = m.group(3).strip().capitalize()
                            if code not in codes:
                                codes[code] = {'category': category, 'name': name}
                except (IndexError, TypeError):
                    continue
    return codes


# ---------------------------------------------------------------------------
# Sheet parsers
# ---------------------------------------------------------------------------

def parse_modern_rawdata(filepath, file_codes=None):
    wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    names_lower = {s.lower(): s for s in wb.sheetnames}

    if 'rawdata' in names_lower:
        raw_sheet = names_lower['rawdata']
    elif 'raw_data' in names_lower:
        raw_sheet = names_lower['raw_data']
    else:
        wb.close()
        return [], {}

    ws = wb[raw_sheet]
    rows_list = list(ws.rows)

    if len(rows_list) < 9:
        wb.close()
        return [], {}

    # Metadata
    location = None
    date = None

    try:
        c1 = rows_list[0][2].value
        if c1 and isinstance(c1, str):
            location = c1.strip()
    except (IndexError, TypeError):
        pass

    try:
        date = excel_serial_to_date(rows_list[2][2].value)
    except (IndexError, TypeError):
        pass

    # Codes
    codes = parse_codes_xlsx(wb)
    if not codes:
        codes = file_codes or {}

    # Point data (row 9+ = index 8+)
    points = []
    frame = 0

    for row_idx in range(8, len(rows_list)):
        row = rows_list[row_idx]

        try:
            a_val = row[0].value
            if a_val is not None and isinstance(a_val, (int, float)):
                frame = int(a_val)
        except (IndexError, TypeError):
            pass

        try:
            point_label = row[1].value
            if point_label is None:
                continue
            point_label = str(point_label).strip()
            if not point_label or point_label not in POINT_LABELS_20:
                continue
        except (IndexError, TypeError):
            continue

        for t_num, (pts_col, _, _) in TRANSECT_COLS_MODERN.items():
            col_idx = ord(pts_col) - ord('A')
            try:
                species = _clean_species(row[col_idx].value)
                if not species:
                    continue
                points.append({
                    'location': location,
                    'date': date,
                    'transect': t_num,
                    'frame': frame,
                    'point_label': point_label,
                    'species_code': species,
                })
            except (IndexError, TypeError):
                continue

    wb.close()
    return points, codes


def _point_letter(value):
    """Point letter A to T of a label cell, or None. Two real sheets write J as 'J*'."""
    letter = str(value).strip().rstrip('*').strip().upper() if value is not None else ''
    return letter if letter in ALL_POINT_LABELS else None


def _stated_count(rows):
    """Number of data points the header of a legacy sheet states, or None when it states none."""
    for label, value in rows[:LEGACY_FIRST_ROW]:
        if label is not None and 'data point' in str(label).lower():
            return int(value) if isinstance(value, (int, float)) else None
    return None


def _read_legacy_rows(rows):
    """Read the points of one legacy transect sheet.

    Reading starts at the first row labeled A. The species summary in column F
    stands beside the points, so it does not mark where they begin. Only the
    typed code (column A) makes a point: the check column repeats it by formula,
    and holds an error or another transect's code where nothing was typed. Every
    row labeled A starts a frame, scored or not, so a blank frame keeps its
    number.

    rows: (column A, column B) of every sheet row, top to bottom, with None for
    an Excel error.
    Returns (points with frame, point_label and species_code; list of typed
    texts that are notes or have no letter, each with its sheet row).
    Example: rows 11 to 20 typed and labeled A to J give ten points of frame 1.
    """
    points, left_out, frame = [], [], 0
    for row_number, (typed, label) in enumerate(rows[LEGACY_FIRST_ROW:], LEGACY_FIRST_ROW + 1):
        letter = _point_letter(label)
        if letter == 'A':
            frame += 1
        if frame == 0:
            continue
        species = _clean_species(typed)
        if not species:
            continue
        if letter is None or len(species.split()) > 1:
            left_out.append(f'row {row_number}: {str(typed).strip()}')
            continue
        points.append({'frame': frame, 'point_label': letter, 'species_code': species})
    return points, left_out


def _legacy_points(sheets, sheet_checks=None):
    """Read every transect sheet of a legacy workbook.

    sheets: {sheet name: rows as _read_legacy_rows takes them}.
    sheet_checks: optional list that receives one dict per transect sheet with
    sheet, used (False beyond 06TRAN), stated and read (numbers of points) and
    left_out, so the caller can report what a sheet holds and the table lacks.
    Returns the points of sheets 01TRAN to 06TRAN.
    """
    points = []
    for name, rows in sheets.items():
        transect = int(name[:2])
        used = transect in LEGACY_TRANSECTS
        sheet_points, left_out = _read_legacy_rows(rows)
        if sheet_checks is not None:
            sheet_checks.append({'sheet': name, 'used': used, 'stated': _stated_count(rows),
                                 'read': len(sheet_points), 'left_out': left_out})
        if not used:
            continue
        location = rows[0][1] if rows else None
        if isinstance(location, str):
            location = location.strip()
        date = excel_serial_to_date(rows[3][1]) if len(rows) > 3 else None
        points.extend({'location': location, 'date': date, 'transect': transect, **p} for p in sheet_points)
    return points


def _xls_value(ws, row, col):
    """Value of an .xls cell: None for an error or a cell outside the sheet, whole numbers as int."""
    if col >= ws.ncols:
        return None
    cell = ws.cell(row, col)
    if cell.ctype == xlrd.XL_CELL_ERROR:      # stored as a number: 42 is #N/A, 23 is #REF!
        return None
    if isinstance(cell.value, float) and cell.value.is_integer():
        return int(cell.value)
    return cell.value


def parse_legacy_xls(filepath, sheet_checks=None):
    """Read a legacy .xls workbook. Returns (points, codes); sheet_checks as in _legacy_points."""
    wb = xlrd.open_workbook(filepath)
    sheets = {}
    for name in sorted(filter(LEGACY_SHEET.fullmatch, wb.sheet_names())):
        ws = wb.sheet_by_name(name)
        sheets[name] = [(_xls_value(ws, r, 0), _xls_value(ws, r, 1)) for r in range(ws.nrows)]
    return _legacy_points(sheets, sheet_checks), parse_codes_legacy(wb)


def parse_legacy_xlsx(filepath, sheet_checks=None):
    """Read a legacy workbook saved as .xlsx. Returns (points, codes); sheet_checks as in _legacy_points."""
    wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    try:
        codes = _codes_from_appendix(wb)
        sheets = {name: list(wb[name].iter_rows(max_col=2, values_only=True))
                  for name in sorted(filter(LEGACY_SHEET.fullmatch, wb.sheetnames))}
    finally:
        wb.close()
    return _legacy_points(sheets, sheet_checks), codes


def _codes_from_appendix(wb):
    """Species codes of the appendix sheets of a legacy .xlsx workbook: {code: {category, name}}."""
    codes = {}
    for sname in wb.sheetnames:
        if 'appendix' in sname.lower():
            for row in wb[sname].iter_rows(values_only=True):
                if row and len(row) > 5 and isinstance(row[5], str) and '(' in row[5]:
                    m = re.match(r'(.+?)\s*\((\w+)\)\s*-\s*(.+)', row[5].strip())
                    if m:
                        code = m.group(2).strip().upper()
                        codes[code] = {'category': m.group(3).strip().capitalize(), 'name': m.group(1).strip()}
    return codes


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def find_all_cvr_files(root):
    files = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.startswith('~') or fn.startswith('.'):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext in ('.xlsx', '.xls'):
                files.append(os.path.join(dirpath, fn))
    return sorted(files)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def log_sheet_checks(sheet_checks, log):
    """Log where the legacy sheets and the table differ.

    Each legacy sheet states its number of data points, an independent count of
    what was read. Also named: typed texts that are no point, and sheets beyond
    06TRAN that hold points.
    sheet_checks: dicts of _legacy_points with the workbook name added.
    """
    used = [c for c in sheet_checks if c['used']]
    if not used:
        return
    differ = [c for c in used if c['read'] != (c['stated'] or 0)]
    log(f"\nOlder workbooks: {sum(c['read'] for c in used)} points in {len(used)} transect sheets; "
        f"{len(used) - len(differ)} sheets hold the number of points they state")
    for c in differ:
        stated = 'no number' if c['stated'] is None else c['stated']
        log(f"  {c['workbook']} {c['sheet']}: states {stated}, read {c['read']}")
    for c in used:
        for text in c['left_out']:
            log(f"  {c['workbook']} {c['sheet']} {text} (left out, not a code at a point)")
    unread = [c for c in sheet_checks if not c['used'] and c['read']]
    if unread:
        log("  Transect sheets beyond 06TRAN, not in the table:")
    for c in unread:
        log(f"  {c['workbook']} {c['sheet']}: {c['read']} points")


def main(cvr_root=None, output_dir=None):
    if cvr_root is None:
        cvr_root = os.path.abspath(DEFAULT_CVR_ROOT)
    if output_dir is None:
        output_dir = os.path.abspath(DEFAULT_OUTPUT_DIR)

    os.makedirs(output_dir, exist_ok=True)

    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    files = find_all_cvr_files(cvr_root)
    log(f"Found {len(files)} Excel files to parse in {cvr_root}")

    all_points = []
    master_codes = {}
    errors = []
    sheet_checks = []
    stats = defaultdict(int)

    for i, filepath in enumerate(files):
        filename = os.path.basename(filepath)
        if (i + 1) % 50 == 0 or i == 0:
            log(f"  Processing file {i+1}/{len(files)}: {filename}")

        file_date, file_site = parse_filename(filename)
        file_checks = []

        try:
            fmt = detect_format(filepath)
            stats[fmt] += 1

            if fmt in ('modern', 'intermediate'):
                points, codes = parse_modern_rawdata(filepath)
            elif fmt == 'legacy':
                points, codes = parse_legacy_xls(filepath, file_checks)
            elif fmt == 'legacy_xlsx':
                points, codes = parse_legacy_xlsx(filepath, file_checks)
            else:
                errors.append((filepath, f"Unknown format: {fmt}"))
                continue

            master_codes.update(codes)

            for pt in points:
                if pt['date'] is None:
                    pt['date'] = file_date
                if file_site:
                    pt['site'] = file_site
                else:
                    pt['site'] = LOC_TO_SITE.get(
                        pt.get('location', '').lower().strip() if pt.get('location') else '')

            all_points.extend(points)
            sheet_checks.extend({'workbook': filename, **c} for c in file_checks)

        except Exception as e:
            errors.append((filepath, str(e)))
            continue

    log(f"\nParsed {len(all_points)} total points from {len(files) - len(errors)} files")
    log(f"Format distribution: {dict(stats)}")
    if errors:
        log(f"\n{len(errors)} files had errors:")
        for fp, err in errors[:20]:
            log(f"  {os.path.basename(fp)}: {err}")
        if len(errors) > 20:
            log(f"  ... and {len(errors) - 20} more")
    log_sheet_checks(sheet_checks, log)

    # Build dataframe
    df = pd.DataFrame(all_points)
    if len(df) == 0:
        log("ERROR: No data parsed!")
        return

    df['species_name'] = df['species_code'].map(
        lambda c: master_codes.get(c, {}).get('name', ''))
    df['category'] = df['species_code'].map(
        lambda c: master_codes.get(c, {}).get('category', ''))
    df['year'] = df['date'].apply(lambda d: d.year if d else None)

    df = df[['date', 'year', 'site', 'transect', 'frame', 'point_label',
             'species_code', 'species_name', 'category']]

    # Save with date stamp
    datestamp = datetime.now().strftime('%Y%m%d')
    out_path = os.path.join(output_dir, f'all_points_{datestamp}.csv')
    df.to_csv(out_path, index=False)
    log(f"\nSaved {len(df)} points to {out_path}")

    # Master codes
    codes_df = pd.DataFrame([
        {'code': k, 'category': v['category'], 'name': v['name']}
        for k, v in sorted(master_codes.items())
    ])
    codes_path = os.path.join(output_dir, 'master_codes.csv')
    codes_df.to_csv(codes_path, index=False)
    log(f"Saved {len(codes_df)} species codes to {codes_path}")

    # Summary
    log(f"\nSummary:")
    log(f"  Years: {sorted(df['year'].dropna().unique().astype(int))}")
    log(f"  Sites: {sorted(df['site'].dropna().unique())}")
    log(f"  Unique species codes: {df['species_code'].nunique()}")
    log(f"  Points with known category: {(df['category'] != '').sum()}/{len(df)}")

    # Save log
    log_path = os.path.join(output_dir, 'parse_log.txt')
    with open(log_path, 'w') as f:
        f.write('\n'.join(log_lines))
    print(f"Saved log to {log_path}")


if __name__ == '__main__':
    cvr = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else None
    main(cvr, out)
