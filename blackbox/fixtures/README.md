# VEGA (reef_point_seg) black-box fixtures

Last updated: 2026-12-26 (LO)

The synthetic inputs and hand derived expected values for VEGA's black-box tests
(`/mnt/rip/vicarius_drive/vicarius/modules/reef_point_seg/github_repo/blackbox/tests/`).
Every expected value is worked out here by hand, against the route contracts read
from `scripts/pipeline_orchestrator/app.py`, and recomputed with plain arithmetic by
[make_fixtures.py](make_fixtures.py), which imports nothing from reef_point_seg.
[expected.json](expected.json) is that script's output. Regenerate with
`/home/bizon/anaconda3/envs/vicarius-blackbox/bin/python make_fixtures.py`; `--check`
compares every file against what the script would write, with no write of its own,
and `test_kit_rules.py` runs that mode on every smoke run.

## Files

| Path under `blackbox/fixtures/` | What it is |
|---|---|
| `standalone/bb_source/data.yaml` | names one class, `0: coral_a` |
| `standalone/bb_source/all_images/bb_img_01.jpg` .. `_10.jpg` | 10 empty stand-in images; the app only lists their names, never opens the bytes, for every route this kit covers |
| `standalone/bb_source/all_labels/bb_img_01.txt` .. `_10.txt` | one polygon line of class 0 each, so every one of the 10 images counts |
| `presets/bb_happy.yaml` | a well formed training/evaluation preset (`_meta` + `params`); `blackbox/profile.yaml`'s `root_skeleton` copies it into both `config/presets/` and `config/eval_presets/` as `__bb_happy.yaml` |
| `presets/bb_malformed.yaml` | a bare YAML list, the "not a mapping" shape the Step 6 and Step 7 preset guards refuse; copied the same way as `__bb_malformed.yaml` |
| `platform/module_locks.json` | the run's own lock registry, with `reef_point_seg` explicitly unlocked; `tests/test_lock_gate.py` marks it locked for one test and puts it back |
| `expected.json` | every expected value `tests/` asserts against |

## Why these numbers

The standalone source holds 10 images, each with exactly one included label line, so
`_step6_outline_counts` counts all 10 (an image with no included line is dropped, the
rule `scripts/pipeline_orchestrator/app.py`'s `_step6_outline_label_lines` enforces).
`data.yaml` names one class, so `n_classes = 1`. The source summary route is called
with `pin_split=0` (the legacy random rule, never the transect rule, so the fixture
needs no site/transect-coded file names) and the module's own default held-out
fractions, `valid_ratio=0.2`, `test_ratio=0.1`:

```
n_valid = round(10 * 0.2) = 2
n_test  = round(10 * 0.1) = 1
n_train = 10 - 2 - 1      = 7
```

Neither fraction sits on a `.5` boundary, so Python's round-half-to-even banker's
rounding never has to be reasoned about by hand. The pictures and split sentences in
`expected.json` are built from `_step6_pictures_sentence` and `_step6_split_sentence`'s
own documented format strings (read, not imported), substituting the three counts
above.

The malformed preset is a plain YAML list (`- this file is a list`) so
`yaml.safe_load` returns a `list`, matching the exact "a preset must be a mapping"
refusal both the Step 6 and Step 7 listing and single-preset routes carry for that
shape. Two copies of the pair (`presets/`, `eval_presets/`) are used rather than two
different fixture files, since the two route pairs share one contract.

The `lock` part of `expected.json` is the platform contract for a locked module
(`/mnt/rip/vicarius_drive/CLAUDE.md`, Modules, Locks): status 423, `error` equal to
`locked`, the sentence "Under development. Please come back later. Email Lauren for
questions." as the message, and a lock page carrying the first two sentences and a
mailto to lauren.olinger@uvi.edu.

## Not fixtured here, on purpose

This kit tests GET routes, the module lock and one project-open write; it does not stage a trained
run, a champion, a composite export, or a bounding-box dataset. `/api/step/6/all_runs`
and `/api/composites` are tested against the empty state their own code already
documents (`[]` / `None` for a root with nothing under it), which needs no fixture at
all, rather than building a synthetic training run.
