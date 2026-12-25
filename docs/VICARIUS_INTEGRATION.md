# VEGA (`reef_point_seg`): VICARIUS integration notes

Last updated: 2026-10-29 (LO)

This document captures how VEGA (module `reef_point_seg`, the coral-segmentation
and detection pipeline) plugs into the VICARIUS platform
(`/mnt/rip/vicarius_drive/vicarius`). It covers the event stream, the page design,
and the module contract. The module lives at `vicarius/modules/reef_point_seg/`;
the full contract is `README.md` at the repo root.

Read `/mnt/rip/vicarius_drive/vicarius/_DOCS/reference/TEN_COMMANDMENTS.md` alongside
this document, the commandments are the governing discipline.

---

## 1. Event stream instrumentation

The orchestrator emits events to the central VICARIUS event DB
(`/mnt/rip/vicarius_drive/vicarius/_logging/db/vicarius_events.db`) via a
thin bridge (`scripts/pipeline_orchestrator/vicarius_bridge.py`) that calls
into the platform's Python API (`vicarius_log.VICARIUSLog`).

### 1.1 Toggle

```yaml
# config/pipeline.yaml
vicarius:
  enabled: true
  study_default: S1_historical          # default study tag on every event
  module_name: reef_point_seg    # drives the event module prefix
  event_prefix: orch                    # recorded in metadata_json
```

When `enabled: false`, the bridge degrades to no-ops and the orchestrator
still runs. The bridge also silently no-ops if the VICARIUS logging lib is
absent (useful for collaborators without the platform installed).

### 1.2 Events emitted

| Orchestrator action | VICARIUS event | Module tag | Notes |
|--|--|--|--|
| `POST /api/project/open` | `user_note` | `reef_point_seg` | `"[orch] project '<name>' reopened"` |
| `POST /api/step/<n>/run` | `process_start` | `reef_point_seg.step<n>_<name>` | `purpose` drawn from step config + project purpose; returns `event_id` for later linkage |
| step completion | `process_end` (status=success) | same | `duration_sec` + `outputs=[step_dir]`; `parent_event_id` links to the `process_start` |
| step error | `process_end` (status=failed) | same | `notes` names the exit code or the error |
| annotator saves, flushes and housekeeping | `user_note` | `reef_point_seg` | `"[orch] ..."` lines, for example a flush that merged or wrote a conflict file, or routed images moved to `_superseded/` |

The desktop's launcher on port 5090 creates a project (it mints the `run_*`
folder), so the orchestrator writes no event of its own for a new project.

The expert-review round-trip writes outside the event stream: REVIEW-flagged
masks go to the GitHub-Pages review repo (`/mnt/rip/vicarius_data/reef_point_seg/review_site`) and
the cross-project `inprocess/_expert_id_library/` via `scripts/_reefreview/`.
The Add Expert IDs tool (`scripts/TCRMPclip_addExpertIDs/`, port 5075, run by
hand since its tile left the rail) folds returned expert CSVs back in. Every
annotator has refused new expert-review flags since 2026-09-06, and publishing
to the review repo is suspended with them.

### 1.3 Query recipes

```bash
# Narrative view of today
vicarius story --days 1

# All orchestrator events in the past week
vicarius log show -t process_start -d 7 | grep reef_point_seg

# All events for a specific study
sqlite3 /mnt/rip/vicarius_drive/vicarius/_logging/db/vicarius_events.db \
  "SELECT timestamp, event_type, process_module, context_purpose
     FROM events
    WHERE context_study = 'S1_historical'
      AND process_module LIKE 'reef_point_seg%'
    ORDER BY timestamp DESC LIMIT 50;"

# Duration rollup per step across all projects
sqlite3 ... \
  "SELECT process_module, COUNT(*) AS runs,
          SUM(process_duration_sec) AS total_sec
     FROM events
    WHERE event_type = 'process_end'
      AND process_module LIKE 'reef_point_seg.%'
    GROUP BY process_module ORDER BY total_sec DESC;"
```

---

## 2. Page design

The VEGA main window and the Coverage Matrix follow the VICARIUS workflow page design,
`/mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-02-workflow-page-design.md`
(tokens, chrome, copy rules, tooltips). The palette, the shape tokens, the
tooltip glyph and bubble, the focus ring and the button geometry come from the
shared block `scripts/pipeline_orchestrator/static/vicarius_workflow.css`, which
`templates/index.html` links first. `static/style.css` adds only what the
orchestrator page needs on top: the sidebar rail, the step cards, the form
primitives, a faint 20 px pixel grid and a scanline overlay (`body::before` and
`body::after`), a crosshair cursor, and the modals.

- **Fonts.** Three roles: Inter for prose and labels, Syne for page titles and
  section heads, Space Mono for buttons, inputs, ids and counts.
- **Copy.** Every field carries a `?` glyph and every section heading an `i`
  glyph with a one- or two-sentence tooltip; no emoji anywhere.

Class names and HTML structure are kept stable so `static/orchestrator.js`
keeps working unchanged.

---

## 3. Module contract, `module.yaml`

See `module.yaml` at this repo's root for the full spec. Highlights:

- `type: pipeline`, multi-step; launches its own orchestrator UI.
- `ui.style: launcher`, the VICARIUS UI renders the launcher view (a label
  coverage strip, the four dashboards, and the projects under
  `inprocess/run_*` with create and open), not the generic input/output form.
  There is no Launch button: creating or opening a project boots the
  orchestrator.
- Three external inputs declared: `tcrmp_cvr`, `tcrmp_clip`, `cpc_all`.
- 29 `outputs` entries, each bound to one of 27 data-dictionary descriptors
  under `_METADATA/dictionary/datasets/` (the evaluation report and metrics
  are each bound twice, in a project and in `_models/_eval/`). Most carry
  `eml: true`; the README's Outputs section lists every entry and says where
  the EML comes from.
- `gpu.stages` names the GPU right-of-way tier of every stage that takes a
  card (human for the routing pass and the annotators, vega for Train,
  Evaluate and Infer); the README's troubleshooting section says how VICARIUS
  grants cards per stage.
- Five user-facing parameters (target species, target instances, epochs,
  imgsz, base model), the full hyperparameter surface still exists behind
  the UI but these five are the common customization points.

---

## 4. Module layout under `vicarius/modules/reef_point_seg/`

The module is migrated. Its layout:

- `github_repo/`, the code, config, and docs (git-tracked).
- `inprocess/`, live runs (`run_*`) plus the cross-project stores
  `_expert_id_library/`, `_mask_registry/`, `_composite/`, `_models/`,
  `_bbox/` and `_standalone/`. This is where projects live; it is the
  `projects_dir` in `config/pipeline.yaml`.
- `archive/`, archived `run_*` projects.
- `misc/`, module-root scratch per platform convention.

`config/pipeline.yaml` points `projects_dir` at
`/mnt/rip/vicarius_drive/vicarius/modules/reef_point_seg/inprocess` and the
master-codes table at
`_METADATA/library/definitions/tcrmp_species_codes.csv`.

`vicarius list` shows `reef_point_seg` via `module.yaml`. The migration
playbook is preserved (superseded) in
`docs/VICARIUS_MIGRATION_INSTRUCTIONS.md`.

---

## 5. Naming convention checklist

VICARIUS Commandment II requires strict naming. Our outputs already
inherit the TCRMP pattern since inputs are TCRMP-named
(`TCRMP{YYYYMMDD}_clip_{SITE}_T{N}`). When the pipeline writes derived
products:

- Step 4 raw-image copies: keep source basename (`TCRMP20180502_clip_BIX_T103.jpeg`).
- Step 5 YOLO labels: `{source_id}.txt` sharing the source basename.
- Step 6 runs: `{project name}_{YYYYMMDD_HHMMSS}` when the Run name field is left blank.
- Step 8 inference outputs: `overlays/{source_id}.jpg`. No crops are written:
  `--save_crops` is accepted for compatibility and recorded under
  `ignored_flags` in `manifest.json`.

Promote (on the Evaluate panel) names the module's champion in
`inprocess/_models/champion.json`; VICARIUS has no platform-wide model folder.
A model copied out of VEGA for publication takes a semantic version per the
naming convention:

```
coral_seg_v1.0.0_20260421.pt      # initial release
coral_seg_v1.1.0_20260505.pt      # minor update (more training data)
coral_seg_v2.0.0_20261001.pt      # major update (class set changed)
```

Each trained model's card is the file named for its weights, `best.pt.card.md`
beside `best.pt`, written by the Train step and refreshed by Evaluate
(platform decision record
`/mnt/rip/vicarius_drive/docs/adr/0011-every-trained-model-carries-a-card-beside-its-weights.md`).

---

## 6. Ten Commandments compliance checklist

- [x] **I. Raw data sacred**, `supporting_data/TCRMP_CVR/` and the
      Dropbox clip dir are read-only. No step writes into them.
- [x] **II. Naming conventions**, TCRMP pattern honored through every
      stage; all intermediate outputs derive from source basenames.
- [x] **III. Every file has metadata**, the annotator sub-apps write a
      `config_log.json`, every YOLO export writes its own `eml.xml`, every
      trained model carries its card, and `project.json` captures the full
      run state.
- [x] **IV. Modules atomic**, each sub-tool does one thing and has a
      standalone `run.sh` / `setup_env.sh`.
- [x] **V. Document as you build**, `changelog.md` records every batch,
      newest first; this file updates alongside code changes.
- [x] **VI. Prompt for purpose**, project creation asks for initials and a
      purpose (the project name fills itself in); `process_start` events
      carry the purpose string.
- [x] **VII. Test before production**, `scripts/run_all_tests.sh` runs
      every suite against throwaway copies of the shared stores, so no test
      writes live data.
- [x] **VIII. Log everything**, VICARIUS event stream captures start,
      end, user notes; each step also writes a per-step log file.
- [x] **IX. Version code, track data**, `.gitignore` excludes
      `supporting_data/` + `env/`; live runs live outside `github_repo/`
      under `inprocess/`; `scripts/snapshot_runs.py` copies `inprocess/`
      nightly to `<paths.run_snapshots_dir>/daily/` (blank: VEGA's folder
      of the VICARIUS data home, `scripts/run_snapshots_home.py`).
- [x] **X. Keep it simple, then grow**, plain Flask, plain JS, single
      YAML config, one env. No React, no build step, no SPA framework.
