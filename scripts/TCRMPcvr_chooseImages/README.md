# TCRMPcvr_chooseImages

Balanced image selection for coral segmentation training data.

Given a set of target coral species, selects frames from the TCRMP point-count dataset that provide at least 1,000 frame-instances of each species, distributed **evenly across years** (the form defaults to 2014 to 2025; the table reaches back to 2009) and balanced across sites and transects to avoid training bias (e.g., repeatedly photographing the same coral colony from the same transect).

## What It Does

1. Reads every point (photo, position on the photo, analyst's code) from the tested positions table, `supporting_data/point_positions_v1/positions_v1.csv`, for every year from 2009 to 2025, and `master_codes.csv`
2. Applies the project's species recode once, keeping the code as typed beside it
3. Keeps a frame (one photo) only when its photo file exists in the clip tree
4. For each target species, allocates about equal frame-instances per year (capped by availability), then per site
5. Greedily selects frames year by year, preferring frames with several target species and points in the central region of the photo
6. Writes the selected frames, the points of those frames, a reserve list, a summary, and a parameter snapshot

The frame name is `TCRMP{YYYYMMDD}_clip_{site}_T{transect}{photo number:02d}`, built from the table's photo number (`clip_frame`), never from the workbook frame number. The photo is the table's own `photo` path under the clip tree; nothing is looked up by name.

## Input

| File | Description |
|------|-------------|
| `supporting_data/point_positions_v1/positions_v1.csv` (`--positions`) | One row per point. Columns are described in that folder's `README.md`. A missing, empty or malformed table stops the run with a message naming the file; there is no fallback. |
| `supporting_data/TCRMP_clip/` (`--clip-dir`) | Clip tree the table's `photo` paths are relative to |
| `supporting_data/master_codes.csv` (`--master-codes`) | Code, category and species name |
| the project's `remap_log.json` (`--remap-log`) | Step 2 recode, applied once to the table's codes |

### What is left out, and how it is counted

| Reason | Counted as | Meaning |
|--------|-----------|---------|
| `bad_row` | points | A value is unusable: x or y missing, not a number or outside the photo, a count that is not a whole number, a date that is not YYYYMMDD, an empty letter |
| `bad_photo_path` | points | The `photo` path is empty, absolute, or leaves the clip tree |
| `name_collision` | photos | Two photos build one name (SHR, 29 October 2024: a plain and a 3D survey). The photo whose file name equals the built name is kept; with none or several of those, all are left out |
| `image_missing` | frames | The photo is not on disk (VEGA's copy lacks `TCRMP2018_clip/WS`, 649 photos) |

Two rows with the same letter on one photo make the table malformed; the run stops and names the first.

## Output

All outputs in `output/`:

| File | Description |
|------|-------------|
| `selected_frames.csv` | Master list: frame ids, photo paths, species present, route (`table`) |
| `selected_points.csv` | Every point of every selected frame; Step 4 reads only this file |
| `reserve_frames.csv` | Eligible frames not selected, ranked; Step 4 refills only older selections from it, never `table` rows |
| `selection_summary.txt` | Human-readable summary, including what was left out |
| `selection_summary.json` | Machine-readable twin (per site, per species, shortfalls, `exclusions`) |
| `selection_diagnostics.png` | Distribution plots (`plot_diagnostics.py`) |
| `config_snapshot.txt` | Parameters used for this run, including the years and the table path |

### selected_frames.csv columns

| Column | Description |
|--------|-------------|
| `frame_id` | Unique frame identifier (date\|site\|transect\|photo number) |
| `basename` | Frame name without extension (e.g., `TCRMP20180501_clip_BWR_T314`) |
| `date`, `year`, `site`, `transect`, `frame` | Metadata; `year` is the campaign year, `frame` the photo number |
| `species_present` | Semicolon-separated target species in this frame |
| `n_target_species` | Count of target species present |
| `route` | `table` |
| `coords_source` | Path of the positions table |
| `source_image` | Full path to the photo on disk |
| `pts_image` | Empty (no marked copy is used) |
| `image_found` | True |
| `clip_dir_searched` | The clip tree |
| `missing_reason` | Empty |
| `point_source` | `table` |
| `point_source_path` | Full path of `selected_points.csv` |

### selected_points.csv columns

`basename`, `year`, `letter`, `x`, `y` (pixels from the photo's top left), `photo_w`, `photo_h`, `species_code` (after the recode), `code_as_typed`, `species_name`, `category`, `survey`, `workbook_frame`, `numbering`, `table_source`. Sorted by `basename`, then `letter`.

## Setup

```bash
bash setup_env.sh
```

## Quick Start

```bash
# 1. Select images (uses species from config.py)
./env/bin/python src/select_images.py

# 2. Generate diagnostic plots
./env/bin/python src/plot_diagnostics.py
```

## Changing Target Species

Edit `src/config.py`:

```python
TARGET_SPECIES = ["OFRA", "PA", "OA", "OFAV", "AL", "MC", "AA"]
```

Or override via CLI:

```bash
# Different species
./env/bin/python src/select_images.py --species OFRA PA OA

# Different target count
./env/bin/python src/select_images.py --target 500

# Another positions table or clip tree
./env/bin/python src/select_images.py --positions /path/to/positions_v1.csv --clip-dir /path/to/TCRMP_clip

# Include the 2009 to 2013 surveys
./env/bin/python src/select_images.py --min-year 2009 --max-year 2025
```

Then regenerate plots:
```bash
./env/bin/python src/plot_diagnostics.py
```

## Selection Algorithm

1. **Even year allocation:** For each species, divide the target (1,000) equally across all years (the chosen years). If a year has fewer frames than its share, cap at available and redistribute the shortfall to other years.

2. **Year-stratified greedy selection:** Within each year, greedily pick frames that contribute the most needed species. Frames containing multiple target species are preferred (reducing total frame count).

3. **No year bias:** Unlike temporal weighting (which over-represents recent years), this approach ensures the model sees equal representation from all survey years, which is critical for a model that must work on both historical and current imagery.

## Downstream Workflow

Step 4 (Place Points) reads `selected_frames.csv` and, through each row's `point_source_path`, `selected_points.csv`. A frame routed from the table carries its photo and its points from this step, so a project keeps the points it was chosen with if the table is revised later.

## Project Structure

```
TCRMPcvr_chooseImages/
├── README.md
├── setup_env.sh
├── .gitignore
├── src/
│   ├── config.py              ← edit species/params here
│   ├── positions_table.py     ← reads and checks the positions table
│   ├── select_images.py       ← main selection script
│   └── plot_diagnostics.py    ← generate distribution plots
└── output/                    ← created at runtime
```
