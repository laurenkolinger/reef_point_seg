"""
Configuration for TCRMPcvr_chooseImages.

Edit this file to change target species, thresholds, and paths.
Then rerun:  python src/select_images.py
             python src/plot_diagnostics.py
"""

# ── Target species (edit this list and rerun) ────────────────────────────────
TARGET_SPECIES = ["PA", "OFAV"]
# TARGET_SPECIES = ["OFRA", "PA", "OA", "OFAV", "AL", "MC", "AA"]

# ── Selection parameters ─────────────────────────────────────────────────────
TARGET_INSTANCES_PER_SPECIES = 100    # frame-instances (1 frame = 1 instance) default 1000
# MIN_YEAR / MAX_YEAR are fallback defaults only; the orchestrator passes the
# actual bounds via --min-year / --max-year, and the run uses those bounds
# everywhere (the table holds 2009 to 2025).
MIN_YEAR = 2014
MAX_YEAR = 2025
# No category filter. Callers pass a `target_labels` list (via --species) and
# the script filters by label membership alone — any category is selectable.

# ── Paths ────────────────────────────────────────────────────────────────────
# Resolved against the seg_AI_img_full_april2026 repo layout (scripts/, config/,
# supporting_data/, projects/). When the orchestrator launches this step it
# overrides OUTPUT_DIR via the TCRMP_OUTPUT_DIR env var.
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)                # scripts/TCRMPcvr_chooseImages
_SCRIPTS_DIR = os.path.dirname(_PROJECT_DIR)               # scripts/
_REPO_DIR = os.path.dirname(_SCRIPTS_DIR)                  # seg_AI_img_full_april2026
_SUPPORTING = os.path.join(_REPO_DIR, "supporting_data")

# Input: the tested point-position table (one row per scored point: photo,
# place on the photo, code) and the master codes. Step 3 reads every point of
# every year from the table and has no fallback.
DEFAULT_POSITIONS = os.path.join(_SUPPORTING, "point_positions_v1", "positions_v1.csv")
DEFAULT_MASTER_CODES = os.path.join(_SUPPORTING, "master_codes.csv")

# The clip tree the table's photo paths are relative to (VEGA's photo copy).
CLIP_DIR = os.path.join(_SUPPORTING, "TCRMP_clip")

# Output lives per-run inside this sub-tool's dir when run standalone; the
# orchestrator overrides it via TCRMP_OUTPUT_DIR.
OUTPUT_DIR = os.path.join(_PROJECT_DIR, "output")
OUTPUT_DIR = os.environ.get('TCRMP_OUTPUT_DIR', '') or OUTPUT_DIR
