"""
Module:  TCRMPcvr_chooseImages/src/positions_table.py

Purpose: Read the tested point-position table (positions_v1.csv) for step 3,
         Choose Images. Each row of the table is one scored point: the photo it
         was scored on, its place on that photo in pixels, and the analyst's
         code. This module checks every row, builds the frame name VEGA uses,
         settles the one case where two photos build the same name, applies the
         project's species recode once, and returns one clean row per point
         together with a count of what was left out and why.

Inputs:  the table CSV (one row per point), the clip tree it points into, the
         project's recode mapping, and the master codes table.
Outputs: a points DataFrame and an exclusions dict (see load_positions).

Disk contract: this module reads the table and compares file names. It never
opens a photo and never checks that a photo exists; step 3 does that per
frame in its own eligibility pass, so a photo missing from disk is counted
exactly once.
"""

import os
import re

import pandas as pd

# Columns the table must carry. A missing one is a malformed table.
REQUIRED_COLUMNS = (
    "survey", "year", "survey_date", "site", "transect", "frame", "clip_frame",
    "letter", "x_px", "y_px", "photo_w", "photo_h", "code", "category",
    "source", "numbering", "photo",
)

# Reasons a point or photo is left out, and the keys of the exclusions dict.
EXCL_BAD_ROW = "bad_row"                  # points with an unusable value
EXCL_BAD_PHOTO_PATH = "bad_photo_path"    # points whose photo path is refused
EXCL_NAME_COLLISION = "name_collision"    # photos that lose a name collision
EXCLUSION_KEYS = (EXCL_BAD_ROW, EXCL_BAD_PHOTO_PATH, EXCL_NAME_COLLISION)

# survey_date is written YYYYMMDD in the table.
SURVEY_DATE_PATTERN = re.compile(r"\d{8}")
# A site code and a point letter become part of a file name, so only these
# shapes are accepted (the table holds 35 sites and the letters A to T).
SITE_PATTERN = re.compile(r"[A-Z0-9]+")
LETTER_PATTERN = re.compile(r"[A-Z]")

# Columns of the points DataFrame, in the order they are returned.
POINT_COLUMNS = (
    "basename", "date", "year", "site", "transect", "frame", "workbook_frame",
    "letter", "x", "y", "img_w", "img_h", "species_code", "code_as_typed",
    "species_name", "category", "survey", "numbering", "table_source", "photo",
    "source_image",
)

# Columns read as text first so a bad value is counted, never a crash.
_TEXT_NUMBERS = ("year", "transect", "frame", "clip_frame", "x_px", "y_px",
                 "photo_w", "photo_h")


def build_basename(survey_date, site, transect, clip_frame):
    """Build the frame name VEGA uses for one photo.

    Parameters:
        survey_date: survey date as YYYYMMDD (str).
        site: site code (str), kept as written in the table.
        transect: transect number (int).
        clip_frame: photo number in the clip folder (int, 0 or more).
    Returns:
        str: e.g. 'TCRMP20090406_clip_SRD_T101' for transect 1, photo 1.
    """
    return f"TCRMP{survey_date}_clip_{site}_T{int(transect)}{int(clip_frame):02d}"


def _read_table(path):
    """Read the needed columns of the table as text.

    Parameters:
        path: path to positions_v1.csv.
    Returns:
        pandas.DataFrame of strings, columns as REQUIRED_COLUMNS.
    Raises:
        FileNotFoundError: the file is not there (message names the path).
        ValueError: the file is empty, unreadable as CSV, or lacks a column.
    """
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            f"positions table not found: {path!r}. Step 3 reads every point "
            f"from this file and has no fallback.")
    try:
        header = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"positions table {path} is empty (no header row).") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"positions table {path} could not be read as CSV: {exc}") from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in header.columns]
    if missing:
        raise ValueError(
            f"positions table {path} lacks column(s): {', '.join(missing)}.")
    try:
        # keep_default_na=False: a code such as 'NA' must stay text, not NaN.
        table = pd.read_csv(path, usecols=list(REQUIRED_COLUMNS), dtype=str,
                            keep_default_na=False, na_values=[])
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"positions table {path} could not be read as CSV: {exc}") from exc
    if table.empty:
        raise ValueError(f"positions table {path} has a header but no points.")
    return table


def _to_int(series):
    """Whole numbers from text; NaN where the text is not a whole number.

    Parameters:
        series: pandas Series of strings.
    Returns:
        pandas Series of float with NaN for anything not a finite whole number.
    """
    num = pd.to_numeric(series, errors="coerce")
    whole = num.notna() & (num == num.round()) & num.abs().lt(1e12)
    return num.where(whole)


def _numeric_columns(table):
    """Convert the numeric text columns in place and return the bad-row mask.

    A row is bad when transect, photo_w or photo_h is not a positive whole
    number, clip_frame (the photo number, which may be 0) is not a whole
    number of at least 0, the year or workbook frame is not a whole number,
    x or y is missing or not finite, x or y lies outside the photo, the
    survey date is not YYYYMMDD, the site is not capital letters and digits,
    or the letter is not one capital letter.

    Parameters:
        table: DataFrame of text from _read_table; converted in place.
    Returns:
        pandas Series of bool, True where the row is unusable.
    """
    for col in ("year", "transect", "frame", "clip_frame", "photo_w", "photo_h"):
        table[col] = _to_int(table[col])
    for col in ("x_px", "y_px"):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    finite_xy = table["x_px"].between(-1e12, 1e12) & table["y_px"].between(-1e12, 1e12)
    bad = ~finite_xy
    for col in ("year", "frame", "clip_frame", "transect", "photo_w", "photo_h"):
        bad |= table[col].isna()
    for col in ("transect", "photo_w", "photo_h"):
        bad |= table[col].fillna(0) <= 0
    # Photo number 0 is real: 121 photos are named ..._T100.jpg, ..._T200.jpg.
    bad |= table["clip_frame"].fillna(0) < 0
    bad |= ~(table["x_px"].between(0, table["photo_w"]) &
             table["y_px"].between(0, table["photo_h"]))
    bad |= ~table["survey_date"].fillna("").str.fullmatch(SURVEY_DATE_PATTERN)
    # fullmatch, not match: '$' would let a trailing line break through.
    bad |= ~table["site"].fillna("").str.fullmatch(SITE_PATTERN)
    bad |= ~table["letter"].fillna("").str.fullmatch(LETTER_PATTERN)
    return bad


def _photo_path_problem(photo, clip_root):
    """Say why a photo path is refused, or return '' when it is acceptable.

    A path is refused when it is empty, contains a NUL, is absolute (also a
    Windows drive or backslash root), or climbs out of the clip root.

    Parameters:
        photo: the table's photo path, relative to the clip tree.
        clip_root: normalized absolute path of the clip tree.
    Returns:
        str: '' if acceptable, else a short reason.
    """
    if not photo or not photo.strip():
        return "empty"
    if "\x00" in photo:
        return "contains a NUL"
    if photo.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", photo):
        return "absolute"
    joined = os.path.normpath(os.path.join(clip_root, photo))
    if os.path.commonpath([clip_root, joined]) != clip_root or joined == clip_root:
        return "outside the clip tree"
    return ""


def _bad_photo_mask(table, clip_root):
    """Mark the rows whose photo path is refused.

    Parameters:
        table: DataFrame with a `photo` column.
        clip_root: normalized absolute path of the clip tree.
    Returns:
        pandas Series of bool, True where the path is refused.
    """
    verdict = {p: bool(_photo_path_problem(p, clip_root))
               for p in table["photo"].unique()}
    # astype(bool): on an empty table map() returns an object Series, and
    # indexing with it would select columns instead of rows.
    return table["photo"].map(verdict).astype(bool)


def _resolve_name_collisions(points):
    """Keep one photo per frame name; count the photos dropped.

    Two photos collide when they build the same name (SHR, 29 October 2024: a
    plain survey and a 3D survey). The photo whose file name, without its
    extension, equals the built name is kept. When none or more than one photo
    qualifies, every photo of that name is dropped.

    Parameters:
        points: DataFrame with `basename` and `photo` columns.
    Returns:
        (DataFrame without the dropped photos, int count of photos dropped).
    """
    pairs = points[["basename", "photo"]].drop_duplicates()
    per_name = pairs.groupby("basename")["photo"].nunique()
    colliding = per_name[per_name > 1].index
    if len(colliding) == 0:
        return points, 0
    drop_pairs = set()
    for name in colliding:
        photos = pairs.loc[pairs["basename"] == name, "photo"].tolist()
        canonical = [p for p in photos
                     if os.path.splitext(os.path.basename(p))[0] == name]
        keep = canonical[0] if len(canonical) == 1 else None
        drop_pairs.update((name, p) for p in photos if p != keep)
    key = pd.MultiIndex.from_frame(points[["basename", "photo"]])
    dropped = key.isin(list(drop_pairs))
    return points[~dropped], len(drop_pairs)


def _check_no_duplicate_letters(points, path):
    """Stop when two rows give the same letter on the same photo.

    Parameters:
        points: DataFrame with `basename` and `letter` columns.
        path: the table path, for the message.
    Raises:
        ValueError: names the first duplicated basename and letter.
    """
    dup = points.duplicated(["basename", "letter"], keep="first")
    if dup.any():
        first = points[dup].iloc[0]
        raise ValueError(
            f"positions table {path} is malformed: photo {first['basename']} "
            f"has two rows for letter {first['letter']}.")


def _attach_codes(points, remap, master_codes):
    """Add species_code, code_as_typed, species_name and category.

    The remap is applied once (A to B and B to C does not chain). Name and
    category come from the master codes by the remapped code; a code absent
    from master codes keeps the table's category and an empty name.

    Parameters:
        points: DataFrame with the table's `code` and `category` columns.
        remap: dict {old_code: new_code}, or empty.
        master_codes: DataFrame with columns code, category, name.
    Returns:
        DataFrame with the four code columns set and `code` removed.
    """
    mc = master_codes.drop_duplicates("code").set_index("code")
    typed = points["code"]
    species = typed.map(lambda c: remap.get(c, c))
    name_of = mc["name"].fillna("").astype(str).to_dict()
    cat_of = mc["category"].fillna("").astype(str).to_dict()
    points["code_as_typed"] = typed
    points["species_code"] = species
    points["species_name"] = species.map(name_of).fillna("")
    master_cat = species.map(cat_of)
    points["category"] = master_cat.where(master_cat.notna(), points["category"])
    return points.drop(columns=["code"])


def _check_inputs(master_codes, remap, min_year, max_year):
    """Validate the non-file arguments of load_positions.

    Raises:
        ValueError: master codes lack a column, remap is not a dict, or the
            year bounds are not whole numbers with min not above max.
    """
    need = {"code", "category", "name"}
    if not isinstance(master_codes, pd.DataFrame) or not need <= set(master_codes.columns):
        raise ValueError("master codes must be a table with columns code, category, name.")
    if not isinstance(remap, dict):
        raise ValueError("remap must be a dict of {old_code: new_code}.")
    for label, val in (("min_year", min_year), ("max_year", max_year)):
        if val is not None and not isinstance(val, int):
            raise ValueError(f"{label} must be a whole number or None, got {val!r}.")
    if min_year is not None and max_year is not None and min_year > max_year:
        raise ValueError(f"min_year {min_year} is above max_year {max_year}.")


def _year_range_words(min_year, max_year):
    """Name a year range in words for a message.

    Parameters:
        min_year, max_year: inclusive bounds, either may be None.
    Returns:
        str such as '2005 to 2008', 'years from 2005' or 'every year'.
    """
    if min_year is not None and max_year is not None:
        return f"{min_year} to {max_year}"
    if min_year is not None:
        return f"years from {min_year}"
    if max_year is not None:
        return f"years up to {max_year}"
    return "every year"


def load_positions(path, clip_dir, remap, master_codes, min_year=None, max_year=None):
    """Read the tested table and return one clean row per point.

    Rows are left out, and counted, for these reasons: an unusable value
    (bad_row), a refused photo path (bad_photo_path), and the losing photos of
    a name collision (name_collision). Photo files are not checked on disk here.
    Year bounds apply to the campaign year, before anything is counted, so the
    counts describe the run's own years.

    Parameters:
        path: path to positions_v1.csv.
        clip_dir: the clip tree the table's `photo` paths are relative to.
        remap: dict {old_code: new_code} from the project's step 2 remap log.
        master_codes: DataFrame with columns code, category, name.
        min_year, max_year: optional campaign-year bounds, inclusive.
    Returns:
        (points, exclusions): points is a DataFrame with POINT_COLUMNS, sorted
        by basename then letter; exclusions maps each of EXCLUSION_KEYS to a
        count (points for bad_row and bad_photo_path, photos for name_collision).
    Raises:
        FileNotFoundError: the table is missing.
        ValueError: the table is empty, lacks a column, has no usable point
            in the chosen years, has two rows for one letter on one photo,
            or an argument is invalid.
    Example:
        points, excl = load_positions(csv, clip, {}, codes, 2014, 2025)
    """
    _check_inputs(master_codes, remap, min_year, max_year)
    if not clip_dir:
        raise ValueError("clip_dir is required.")
    clip_root = os.path.normpath(os.path.abspath(clip_dir))
    table = _read_table(path)
    excl = {k: 0 for k in EXCLUSION_KEYS}

    bad = _numeric_columns(table)
    in_years = pd.Series(True, index=table.index)
    if min_year is not None:
        in_years &= table["year"] >= min_year
    if max_year is not None:
        in_years &= table["year"] <= max_year
    # An unreadable year cannot be placed in a range, so it is a bad row too.
    in_years |= table["year"].isna()
    table, bad = table[in_years], bad[in_years]
    excl[EXCL_BAD_ROW] = int(bad.sum())
    table = table[~bad].copy()

    bad_path = _bad_photo_mask(table, clip_root)
    excl[EXCL_BAD_PHOTO_PATH] = int(bad_path.sum())
    table = table[~bad_path].copy()
    if table.empty:
        raise ValueError(
            f"positions table {path} has no usable points for "
            f"{_year_range_words(min_year, max_year)} "
            f"({excl[EXCL_BAD_ROW]} unusable rows, "
            f"{excl[EXCL_BAD_PHOTO_PATH]} refused photo paths).")
    # One spelling per photo, so 'a/../b.jpg' and 'b.jpg' are the same photo.
    normal = {p: os.path.normpath(p) for p in table["photo"].unique()}
    table["photo"] = table["photo"].map(normal)

    for col in ("year", "transect", "frame", "clip_frame", "photo_w", "photo_h"):
        table[col] = table[col].astype("int64")
    table["basename"] = [
        build_basename(d, s, t, f) for d, s, t, f in
        zip(table["survey_date"], table["site"], table["transect"], table["clip_frame"])]
    table, excl[EXCL_NAME_COLLISION] = _resolve_name_collisions(table)
    _check_no_duplicate_letters(table, path)

    table = _attach_codes(table, remap, master_codes)
    points = pd.DataFrame({
        "basename": table["basename"],
        "date": table["survey_date"].str[:4] + "-" + table["survey_date"].str[4:6]
                + "-" + table["survey_date"].str[6:8],
        "year": table["year"], "site": table["site"],
        "transect": table["transect"], "frame": table["clip_frame"],
        "workbook_frame": table["frame"], "letter": table["letter"],
        "x": table["x_px"], "y": table["y_px"],
        "img_w": table["photo_w"], "img_h": table["photo_h"],
        "species_code": table["species_code"],
        "code_as_typed": table["code_as_typed"],
        "species_name": table["species_name"], "category": table["category"],
        "survey": table["survey"], "numbering": table["numbering"],
        "table_source": table["source"], "photo": table["photo"],
        "source_image": [os.path.join(clip_root, p) for p in table["photo"]],
    })[list(POINT_COLUMNS)]
    points = points.sort_values(["basename", "letter"], kind="stable").reset_index(drop=True)
    return points, excl
