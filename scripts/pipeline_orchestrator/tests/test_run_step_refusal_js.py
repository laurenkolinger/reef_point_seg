"""The page never shows a refused Start as saved settings.

House harness, no pytest. Run with the unified env python:
    env/bin/python scripts/pipeline_orchestrator/tests/test_run_step_refusal_js.py

Node drives orchestrator.js inside a fake DOM (the scenario driver of
test_step6_continue_from_js.py). runStep is pressed for Choose Images with
the saved label set MC and the picker on PA, and fetch answers as the server
does.

Covers:
  ONE REQUEST - runStep sends the panel settings inside its one
                POST /api/step/3/run with the page's revision, and sends no
                separate settings PUT first.
  REFUSED     - a refusal (409 with settings_saved false) leaves the page's
                saved settings and revision as they were, puts the picker and
                the "Saved labels" line back on MC, and says the settings were
                not saved.
  KEPT        - an error after the step's process started (settings_saved
                true) leaves the page's copy alone and asks for a reopen.
  NETWORK     - a failed request changes nothing on the page.
  ACCEPTED    - a success takes the new revision and shows PA as saved.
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
import shutil
import subprocess
import sys
import tempfile
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
_JS = os.path.join(_ORCH, "static", "orchestrator.js")
_RESULTS = []


def check(cond, msg):
    """Raise AssertionError with msg when cond is false."""
    if not cond:
        raise AssertionError(msg)


def run(fn):
    """Run one test function and record PASS or FAIL with its traceback."""
    try:
        fn()
        _RESULTS.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Exception as e:  # noqa: BLE001 - every failure is reported below
        _RESULTS.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")


def _node():
    """The node binary, or None when node is not installed."""
    for cand in ("/usr/bin/node", "node"):
        try:
            subprocess.run([cand, "--version"], capture_output=True, check=True)
            return cand
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    return None


_NODE_DRIVER = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const scenario = fs.readFileSync(process.argv[3], 'utf8');
class El {
  constructor(id) {
    this.id = id || ''; this.style = {}; this.dataset = {}; this.value = '';
    this.checked = false; this.disabled = false; this.hidden = false;
    this.innerHTML = ''; this.textContent = ''; this.title = ''; this.options = [];
    this.children = []; this.attrs = {}; this.className = ''; this.tagName = 'DIV';
    this.selectedIndex = -1; this.childElementCount = 0; this.open = false;
    const classes = new Set();
    this.classList = {
      add: (c) => classes.add(c), remove: (c) => classes.delete(c),
      toggle: (c, f) => { if (f === undefined) f = !classes.has(c); f ? classes.add(c) : classes.delete(c); return f; },
      contains: (c) => classes.has(c),
    };
    this._listeners = {};
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] === undefined ? null : this.attrs[k]; }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(c) { this.children.push(c); this.childElementCount = this.children.length; return c; }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); this.childElementCount = this.children.length; return c; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); }
  removeEventListener() {}
  dispatchEvent(evt) { (this._listeners[evt.type] || []).forEach((fn) => fn(evt)); return true; }
  closest() { return null; }
  scrollIntoView() {}
}
const els = new Map();
const document = {
  body: new El('body'), documentElement: new El('html'),
  getElementById(id) { if (!els.has(id)) els.set(id, new El(id)); return els.get(id); },
  querySelector() { return null; },
  querySelectorAll(sel) {
    if (sel === '.s6-class-cb') return Array.from(els.values()).filter((e) => e.classList.contains('s6-class-cb'));
    return [];
  },
  createElement(tag) { const e = new El(''); e.tagName = String(tag || 'DIV').toUpperCase(); return e; },
  addEventListener() {},
};
document.body.dataset.projectLoaded = 'false';
const sandbox = {
  document, console, setTimeout, clearTimeout, setInterval, clearInterval,
  fetch: () => new Promise(() => {}), alert() {}, prompt() { return null; },
  CustomEvent: class { constructor(t, o) { this.type = t; this.detail = o && o.detail; } },
  localStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
  location: { href: 'http://127.0.0.1:5050/', search: '', hostname: '127.0.0.1', protocol: 'http:' },
  URLSearchParams, encodeURIComponent, decodeURIComponent, JSON, Promise,
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(src, sandbox, { filename: 'orchestrator.js' });
const wrapped = `(async () => {\n${scenario}\n})()`;
Promise.resolve(vm.runInContext(wrapped, sandbox, { filename: 'scenario.js' }))
  .then((out) => { process.stdout.write(JSON.stringify(out === undefined ? null : out)); })
  .catch((err) => { process.stderr.write(String((err && err.stack) || err)); process.exitCode = 1; });
"""


def _drive(scenario):
    """Run a scenario (an async-IIFE body ending with `return <value>;`)
    against orchestrator.js in Node and return its JSON result."""
    node = _node()
    check(node is not None, "node not available")
    tmp = tempfile.mkdtemp(prefix="run_step_refusal_js_")
    try:
        driver = os.path.join(tmp, "driver.js")
        scen = os.path.join(tmp, "scenario.js")
        with open(driver, "w", encoding="utf-8") as fh:
            fh.write(_NODE_DRIVER)
        with open(scen, "w", encoding="utf-8") as fh:
            fh.write(scenario)
        r = subprocess.run([node, driver, _JS, scen], capture_output=True, text=True, timeout=60)
        check(r.returncode == 0, f"node scenario failed:\n{r.stderr}")
        return json.loads(r.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# The common set-up: a project whose saved label set is MC at revision rev-1,
# the picker on PA, fetch answering `answer` (or throwing when it is null),
# every request and alert recorded. The scenario then presses Start.
_SETUP = r"""
const calls = [], alerts = [];
alert = (m) => alerts.push(String(m));
renderStep3Labels = () => {};
startPolling = () => {};
startElapsedTimer = () => {};
state = {project_dir: '/p', name: 't', config_revision: 'rev-1',
         steps: {'3': {status: 'completed', config: {target_species: 'MC'}}}};
document.getElementById('s3-species').value = 'PA';
document.getElementById('saved-labels').textContent = 'Saved labels · MC';
const ANSWER = __ANSWER__;
fetch = async (url, opts) => {
  calls.push({url, method: opts.method, body: JSON.parse(opts.body || 'null')});
  if (ANSWER === null) throw new Error('offline');
  return {status: ANSWER.status, json: async () => ANSWER.body};
};
await runStep(3);
return {calls, alerts, saved: state.steps['3'].config.target_species,
        revision: state.config_revision,
        picker: document.getElementById('s3-species').value,
        line: document.getElementById('saved-labels').textContent};
"""


def _press(answer):
    """Press Start on Choose Images with fetch answering `answer`."""
    return _drive(_SETUP.replace("__ANSWER__", json.dumps(answer)))


def test_one_request_carries_the_settings():
    """ONE REQUEST: one POST to the run route with config and revision, no PUT."""
    out = _press({"status": 409, "body": {"error": "x", "settings_saved": False}})
    check(len(out["calls"]) == 1, f"exactly one request (got {out['calls']})")
    call = out["calls"][0]
    check(call["url"] == "/api/step/3/run" and call["method"] == "POST", f"the run route ({call})")
    check(call["body"]["_revision"] == "rev-1", "the page's revision is sent")
    check(call["body"]["config"]["target_species"] == "PA", "the picked labels travel with the press")


def test_refused_press_shows_the_saved_labels():
    """REFUSED: MC stays saved and shown; the alert says the settings were not saved."""
    out = _press({"status": 409, "body": {"error": "Target labels are fixed.", "settings_saved": False}})
    check(out["saved"] == "MC" and out["revision"] == "rev-1", f"the page's copy is unchanged ({out})")
    check(out["picker"] == "MC", f"the picker is back on the saved labels ({out['picker']!r})")
    check(out["line"] == "Saved labels · MC", f"the line shows MC ({out['line']!r})")
    check(out["alerts"] and out["alerts"][0].startswith("Settings not saved."), f"alert: {out['alerts']}")
    check("Target labels are fixed." in out["alerts"][0], "the server's reason is shown")


def test_error_after_start_leaves_the_page_and_asks_for_a_reopen():
    """KEPT: settings_saved true leaves the page's copy alone and asks for a reopen."""
    out = _press({"status": 500, "body": {"error": "log file", "settings_saved": True}})
    check(out["saved"] == "MC" and out["revision"] == "rev-1", f"the page's copy is unchanged ({out})")
    check("Reopen this project" in out["alerts"][0], f"alert: {out['alerts']}")


def test_network_failure_changes_nothing():
    """NETWORK: a request that never answers changes nothing on the page."""
    out = _press(None)
    check(out["saved"] == "MC" and out["revision"] == "rev-1", f"the page's copy is unchanged ({out})")
    check(out["line"] == "Saved labels · MC", f"the line still shows MC ({out['line']!r})")
    check(out["alerts"], "the reader is told")


def test_accepted_press_shows_the_new_labels():
    """ACCEPTED: the new revision is taken and PA is shown as saved."""
    out = _press({"status": 200, "body": {"success": True, "pid": 1, "config_revision": "rev-2", "name": "t"}})
    check(out["saved"] == "PA" and out["revision"] == "rev-2", f"the page took the save ({out})")
    check(out["line"] == "Saved labels · PA", f"the line shows PA ({out['line']!r})")
    check(not out["alerts"], f"no alert on success ({out['alerts']})")


def main():
    """Run every test, print a summary and return the process exit code."""
    for fn in (test_one_request_carries_the_settings, test_refused_press_shows_the_saved_labels,
               test_error_after_start_leaves_the_page_and_asks_for_a_reopen,
               test_network_failure_changes_nothing, test_accepted_press_shows_the_new_labels):
        run(fn)
    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed.")
    if failed:
        print("\nFAILURES:")
        for name, _ok, detail in failed:
            print(f"--- {name} ---\n{detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
