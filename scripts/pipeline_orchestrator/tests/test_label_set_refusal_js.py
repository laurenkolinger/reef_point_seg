"""An Open refused because the running annotator has another label set shows
the server's sentence as it is and keeps the Stop Service button on screen,
the one safe action the sentence names (A03b).

House harness, no pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_label_set_refusal_js.py

Node runs orchestrator.js inside the fake DOM of test_run_step_refusal_js.py
(its driver, imported). Each opener (Open Annotator, Seed + Open Review,
Open Edit Masks) is pressed with its service row hidden, and fetch answers
409 with label_set_changed, as app.py does.

Covers, for each opener: the sentence is shown without a prefix; the
service row and its Stop Service button stay shown; the row says the
annotator is running on the labels it was started with, never Starting.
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

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_run_step_refusal_js as driver  # noqa: E402

SENTENCE = ("The open annotator was started with the labels PA, OA, and this project's labels are now "
            "PA, OA, OFAV. Press Stop Service, which saves its work and stops it, then Open Annotator "
            "to start it on the new labels.")

# What the service row says once the refusal shows: the annotator is running.
RUNNING_TEXT = 'Running on the labels it was started with'

# Each opener: its function, the placeholder it opens, its service row, its
# Stop button (None: the row holds it), and anything it needs set first.
OPENERS = (
    ('Open Annotator', 'openStep4test', 'openStep4testPlaceholder', 's4test-service', None,
     "collectStep4testConfig = () => ({}); state = {config_revision: 'rev-1'};"),
    ('Seed + Open Review', 'openStep4loop', 'openStep4loopPlaceholder', 's4loop-service', 's4loop-stop-btn',
     "document.getElementById('s4loop-run-dir').value = 'run_1'; collectStep4loopConfig = () => ({});"),
    ('Open Edit Masks', 'openEditMasks', 'openEditMasksPlaceholder', 's4em-service', 's4em-stop-btn', ""),
)

_SCENARIO = r"""
const shown = [];
annotatorLaunchFailed = (key, win, msg) => shown.push(String(msg));
__PLACEHOLDER__ = () => ({closed: false, close() {}});
__SETUP__
const row = document.getElementById('__ROW__');
row.style.display = 'none';
document.getElementById('__ROW__'.replace('-service', '-health-text')).textContent = 'Starting...';
const stop = __STOP__ ? document.getElementById(__STOP__) : null;
if (stop) stop.style.display = 'none';
fetch = async () => ({status: 409, json: async () => ({success: false, label_set_changed: true,
                                                        error: __SENTENCE__})});
await __OPENER__();
const health = document.getElementById('__ROW__'.replace('-service', '-health-text'));
return {shown, row: row.style.display, stop: stop ? stop.style.display : 'none-needed',
        health: health.textContent};
"""

_RESULTS = driver._RESULTS


def _press(opener, placeholder, row, stop, setup):
    """Press one opener against the label set refusal."""
    scenario = (_SCENARIO.replace('__PLACEHOLDER__', placeholder).replace('__SETUP__', setup)
                .replace('__ROW__', row).replace('__STOP__', json.dumps(stop))
                .replace('__SENTENCE__', json.dumps(SENTENCE)).replace('__OPENER__', opener))
    return driver._drive(scenario)


def _case(label, opener, placeholder, row, stop, setup):
    """One opener: the sentence as it is, the row and Stop Service kept."""
    def test():
        out = _press(opener, placeholder, row, stop, setup)
        driver.check(out['shown'] == [SENTENCE], f'{label}: the sentence is shown as it is ({out["shown"]})')
        driver.check(out['row'] == 'block', f'{label}: the service row stays shown ({out["row"]})')
        driver.check(out['stop'] in ('inline-block', 'none-needed'),
                     f'{label}: its Stop Service button stays shown ({out["stop"]})')
        driver.check(out.get('health') == RUNNING_TEXT,
                     f'{label}: the row says the annotator is running on its first labels, not starting ({out.get("health")!r})')
    test.__name__ = 'test_' + opener
    return test


def main():
    """Run every opener's case, print a summary and return the exit code."""
    for spec in OPENERS:
        driver.run(_case(*spec))
    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
