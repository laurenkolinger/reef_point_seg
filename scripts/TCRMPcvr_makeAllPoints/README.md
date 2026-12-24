# TCRMPcvr_makeAllPoints

Parse all TCRMP CVR (Coral Visual Record) spreadsheets into a single unified CSV of benthic point-count observations.

## What this does

Reads 843 Excel files spanning 2001-2025 from the TCRMP monitoring program and extracts every point-count observation into a flat CSV. Each row = one point on one transect frame, identified to species.

## Input

**Directory:** `../input/TCRMP_CVR/` (or pass a custom path as arg 1)

```
TCRMP_CVR/
  TCRMP2001_CVR/
    TCRMP20010425_CVR_CBS_PR.xls
    ...
  TCRMP2002_CVR/
    ...
  ...
  TCRMP2025_CVR/
    Annual/
      TCRMP20251014_CVR_CRB_ACS.xlsx
    PBL/
      ...
```

**File naming:** `TCRMP[YYYYMMDD]_CVR_[SITE]_[OBSERVERS].xlsx`
- YYYYMMDD = survey date
- SITE = 2-5 letter site code (FLC, BWR, CBS, SRW, etc.)
- OBSERVERS = analyst initials

**Three Excel format generations:**

| Format | Years | Extension | Sheet structure |
|--------|-------|-----------|-----------------|
| Legacy | 2001-2016 | .xls/.xlsx | `01TRAN`-`06TRAN` + appendix sheets |
| Intermediate | 2017-2019 | .xlsx | `CODES`, `RAW_DATA`, `TO_MASTER`, `SUMMARY` |
| Modern | 2020-2025 | .xlsx | `ReadMe`, `Codes`, `DataValidation`, `RawData`, `ToMaster`, `Summary` |

**Data structure (modern/intermediate):**
- Row 1: Location name
- Row 3: Date of filming (Excel serial or datetime)
- Row 5: Number of data points per transect
- Row 8: Column headers (Points, Check, Notes x6 transects)
- Row 9+: Point data. Column A = frame number (sparse), Column B = point label (A-T), Columns C/F/I/L/O/R = species code per transect

**Data structure (legacy):**
- One sheet per transect (01TRAN to 06TRAN). Rows 1 to 9 hold the place, date, depth and the number of data points; row 10 holds the column names; the points start in row 11
- Column A = code typed by the analyst, column B = point letter (A to J, A to O or A to T, repeating per frame), column E = check column, which repeats column A by formula
- Column F = species summary (`"Agaricia agaricites (AA) - coral"`), beside the points, not above them

How these sheets are read:
- Reading starts at the first row labeled A, whatever stands in column F.
- Only a typed code (column A) makes a point. The check column is not read: it holds an Excel error where nothing was typed, a different code on 124 points in 5 workbooks, and the codes of another transect below the points of 4 sheets.
- Every row labeled A starts a frame, scored or not, so the frame number is the place of the frame in the sheet.
- The letter `J*` is J. Typed text of more than one word is a note and is left out.
- Sheets 07TRAN to 10TRAN hold points in three workbooks of 2004 and are not read.

## Output

All files written to `output/` (or pass custom path as arg 2):

### `all_points_YYYYMMDD.csv`

One row per point observation. 1,584,417 rows from the 838 workbooks that open (2026-12-16).

| Column | Type | Description |
|--------|------|-------------|
| `date` | date | Survey date (YYYY-MM-DD) |
| `year` | float | Year extracted from date |
| `site` | str | 2-5 letter site code (FLC, BWR, CBS, etc.) |
| `transect` | int | Transect number (1-6) |
| `frame` | int | Frame number within transect, 1 to 53. Older workbooks: place of the frame in the sheet. Newer workbooks: the number in column A |
| `point_label` | str | Point letter: A to T (20 per frame), in older workbooks also A to J or A to O |
| `species_code` | str | Species/substrate code (OFRA, DICT, SS, etc.) |
| `species_name` | str | Full species name from codes lookup |
| `category` | str | Category (Coral, Macroalgae, Gorgonian, Sponge, Non-living, etc.) |

### `master_codes.csv`

Species code lookup table aggregated from all files (~130 codes).

| Column | Type | Description |
|--------|------|-------------|
| `code` | str | Species abbreviation |
| `category` | str | Benthic category |
| `name` | str | Full scientific name |

### `parse_log.txt`

Complete log of the parse run including file counts, errors, and summary stats. Each older sheet states its number of data points. The log names every sheet whose stated number differs from the number read, every typed text below the first point row that gave no point, and every sheet beyond 06TRAN that holds points.

## Usage

```bash
# Default: reads from ../input/TCRMP_CVR/, writes to ./output/
python run.py

# Custom input directory
python run.py /path/to/TCRMP_CVR

# Custom input + output
python run.py /path/to/TCRMP_CVR /path/to/output
```

## Dependencies

```
pip install openpyxl xlrd pandas
```

## Tests

`env/bin/python scripts/TCRMPcvr_makeAllPoints/tests/test_older_workbooks.py` from the clone root. The suite is on the board (`scripts/run_all_tests.sh`).

## Notes

- Tables written before 2026-12-16 lack the first 9 to 17 frames of every transect scored in an older workbook (all frames of 73 transects), number the remaining frames from 1, and hold Excel errors as species codes 42 (#N/A) and 23 (#REF!).

- 5 of 843 oldest .xls files (2001-2011) are corrupted and skipped
- Some legacy files have date conversion artifacts (years 1900/1905) from bad Excel serial numbers
- The `site` column comes from the filename; if the filename is non-standard, it falls back to parsing the location name from inside the spreadsheet
- Species codes may have changed over time due to taxonomy revisions (e.g., Montastraea -> Orbicella in 2012). Both old and new codes are preserved as-is from the source files.
- Each frame (20 points, in older workbooks also 10 or 15) corresponds to one still image extracted from the video transect. Frame 1 of transect 1 = image T101, frame 2 = T102, etc.
