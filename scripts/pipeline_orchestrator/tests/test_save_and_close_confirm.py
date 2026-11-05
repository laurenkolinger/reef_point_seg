"""Task T20261103-224609: Save and Close asks before it stops a running step.

No-pytest harness: run with env/bin/python <this file>.

Before this change, POST /api/project/quit called runner.kill_all()
unconditionally: a live Train run, Evaluate, Inference or annotator was
SIGTERM'd (then SIGKILL'd after 5s) with no warning and no way to say no.
Lauren's note: "save and close step at any phase of vega !!!!".

Covers:
  nothing running       - the route quits immediately, exactly as before
  one step running      - the route refuses (409) and names it by its
                           STEP_TITLES label, never its internal key
  two steps running     - both are named, in SAVE_CLOSE_STEP_KEYS order
  an annotator running  - step4loop and editmasks are named by title too,
                           even though they carry no STEP_DISPLAY number
  confirm: true          - the same request, confirmed, proceeds: flush,
                           kill_all, save, exactly as an unconfirmed quit
                           did before this change
  is_running() raising   - an unreadable liveness check is treated as "may
                           be running", so the route still asks rather than
                           quitting past an error it could not confirm
  no project loaded       - the route behaves as it always did: nothing to
                           confirm, kill_all runs, success

subprocess.run/Popen are stubbed at module level (mirrors every other file
in this directory): this suite calls the real Flask route, and a live
annotator on this box must never be touched by running it.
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

import os
import subprocess
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
sys.path.insert(0, _ORCH)


class _FakeCompleted:
    returncode = 0
    stdout = ""
    stderr = ""


def _blocked_popen(*a, **k):
    raise AssertionError(f"subprocess.Popen reached: {a[0] if a else k.get('args')!r}")


subprocess.run = lambda *a, **k: _FakeCompleted()
subprocess.Popen = _blocked_popen

import app as appmod  # noqa: E402  (after the subprocess stub, by design)

# test_flush_before_kill.py already builds the fixture this suite needs (a
# fake project plus a real Flask test client): reused rather than
# duplicated. Importing it a second time is harmless; its own subprocess
# stubbing and isolation setup are idempotent.
sys.path.insert(0, _HERE)
import test_flush_before_kill as fbk  # noqa: E402

_ORIG_IS_RUNNING = appmod.runner.is_running

_pass = 0
_fail = 0
_RESULTS = []


def check(cond, msg):
    """Record one assertion; a failure is printed and counted, never raised."""
    global _pass, _fail
    if cond:
        _pass += 1
    else:
        _fail += 1
        print("  FAIL:", msg)


def run(name, fn):
    """Run one named test and print its PASS or FAIL line."""
    before = _fail
    try:
        fn()
    except Exception:  # noqa: BLE001 - a crash is a failure, reported in place
        check(False, f"{name} raised:\n{traceback.format_exc()}")
    _RESULTS.append((name, _fail == before))
    print(f"  {'PASS' if _fail == before else 'FAIL'} {name}")


def _teardown(tmp):
    appmod.runner.is_running = _ORIG_IS_RUNNING
    fbk._teardown(tmp)


def _running_only(keys):
    """Patch runner.is_running so only the given keys report alive."""
    wanted = set(keys)
    appmod.runner.is_running = lambda step: step in wanted


def _raising_is_running(_step):
    raise RuntimeError("liveness check unavailable")


# ── nothing running: unchanged behaviour ────────────────────────────────

def test_nothing_running_quits_immediately():
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([])
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 200, f"expected 200 with nothing running: {r.get_json()}")
        check(r.get_json().get("success") is True, "the success flag is set")
    finally:
        _teardown(tmp)


def test_no_project_loaded_quits_as_before():
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([])
    appmod.current_project = None
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 200, f"expected 200 with no project loaded: {r.get_json()}")
    finally:
        _teardown(tmp)


# ── one step running: refused, named, nothing killed ────────────────────

def test_one_step_running_asks_before_stopping():
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([6])
    kill_calls = []
    orig_kill_all = appmod.runner.kill_all
    appmod.runner.kill_all = lambda: kill_calls.append(1)
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409 with Train Model running: {r.status_code}")
        body = r.get_json()
        check(body.get("needs_confirmation") is True, f"the body says confirmation is needed: {body}")
        running = body.get("running") or []
        check(running == [{"key": 6, "label": "Train Model"}],
              f"the running step is named by its sidebar title: {running}")
        check(not kill_calls, "nothing was killed while unconfirmed")
        check(appmod.current_project is not None, "the project stays open while unconfirmed")
    finally:
        appmod.runner.kill_all = orig_kill_all
        _teardown(tmp)


def test_an_internal_key_never_reaches_the_reader():
    """step4loop and editmasks carry no STEP_DISPLAY number, but they must
    still be named by their STEP_TITLES label, never their raw runner key."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["step4loop"])
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409: {r.status_code}")
        running = r.get_json().get("running") or []
        check(running == [{"key": "step4loop", "label": "Refine (model loop)"}],
              f"named by title, not by the internal key string: {running}")
        check(not any("step4loop" == entry.get("label") for entry in running),
              "the raw key never stands in for the label")
    finally:
        _teardown(tmp)


def test_editmasks_is_named_too():
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["editmasks"])
    try:
        r = client.post("/api/project/quit", json={})
        running = r.get_json().get("running") or []
        check(running == [{"key": "editmasks", "label": "Edit Masks"}], f"named Edit Masks: {running}")
    finally:
        _teardown(tmp)


# ── two steps running: both named, in rail order ────────────────────────

def test_two_steps_running_names_both_in_order():
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([7, 6])  # deliberately out of rail order; the response is not
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409: {r.status_code}")
        running = r.get_json().get("running") or []
        check(running == [{"key": 6, "label": "Train Model"}, {"key": 7, "label": "Evaluate Model"}],
              f"both named, in SAVE_CLOSE_STEP_KEYS order regardless of patch order: {running}")
    finally:
        _teardown(tmp)


def test_every_tracked_key_can_be_named():
    """Adversarial: every one of the nine keys reports running at once; all
    nine must be named, none silently dropped."""
    client, tmp, state, export_dir = fbk._client_with_project()
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409: {r.status_code}")
        running = r.get_json().get("running") or []
        check(len(running) == len(appmod.SAVE_CLOSE_STEP_KEYS),
              f"all nine tracked keys are named: {running}")
        labels = {entry["label"] for entry in running}
        check(len(labels) == len(running), f"every label is distinct: {running}")
    finally:
        _teardown(tmp)


# ── confirm: true proceeds ───────────────────────────────────────────────

def test_confirmed_quit_proceeds_and_kills():
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([6])
    kill_calls = []
    orig_kill_all = appmod.runner.kill_all
    appmod.runner.kill_all = lambda: kill_calls.append(1)
    try:
        r = client.post("/api/project/quit", json={"confirm": True})
        check(r.status_code == 200, f"expected 200 once confirmed: {r.get_json()}")
        check(r.get_json().get("success") is True, "the success flag is set")
        check(kill_calls == [1], "kill_all ran exactly once, now that it was confirmed")
        check(appmod.current_project is None, "the project is closed")
    finally:
        appmod.runner.kill_all = orig_kill_all
        _teardown(tmp)


def test_confirm_with_a_falsy_value_still_asks():
    """Adversarial: confirm: false (or 0, or "") is not confirm: true."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([6])
    try:
        for bad in (False, 0, "", None):
            r = client.post("/api/project/quit", json={"confirm": bad})
            check(r.status_code == 409, f"confirm={bad!r} must still ask: {r.status_code}")
    finally:
        _teardown(tmp)


def test_a_malformed_body_is_treated_as_no_confirmation():
    """Adversarial: no body at all, or a body that is not JSON, never
    crashes the route and never counts as confirmed."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([6])
    try:
        r = client.post("/api/project/quit", data=b"not json",
                        content_type="application/json")
        check(r.status_code == 409, f"an unparseable body still asks rather than crashing: {r.status_code}")
        r2 = client.post("/api/project/quit")
        check(r2.status_code == 409, f"a missing body still asks: {r2.status_code}")
    finally:
        _teardown(tmp)


# ── the runner reporting an error ────────────────────────────────────────

def test_an_unreadable_liveness_check_fails_closed_to_asking():
    """Adversarial: is_running() raising for one key is treated as that key
    may be running, not as nothing running; the route still asks."""
    client, tmp, state, export_dir = fbk._client_with_project()
    appmod.runner.is_running = _raising_is_running
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"an unreadable liveness check still asks: {r.status_code}")
        running = r.get_json().get("running") or []
        check(len(running) == len(appmod.SAVE_CLOSE_STEP_KEYS),
              f"every key is named when none can be confirmed stopped: {running}")
    finally:
        _teardown(tmp)


def test_an_unreadable_liveness_check_still_stops_once_confirmed():
    """The same raising runner, confirmed: Save and Close must still be able
    to close the project when the operator accepts the warning."""
    client, tmp, state, export_dir = fbk._client_with_project()
    appmod.runner.is_running = _raising_is_running
    try:
        r = client.post("/api/project/quit", json={"confirm": True})
        check(r.status_code == 200, f"expected 200 once confirmed, even with a raising liveness check: {r.get_json()}")
    finally:
        _teardown(tmp)


# ── round 2 (2026-11-05 review), D3: the routing pass and Annotate Images ──

def test_step4test_route_is_named_when_running():
    """review D3: a live probe found Save and Close stopping the Place +
    Segment routing pass (a GPU pass over every chosen image) with no
    warning, because it was not in SAVE_CLOSE_STEP_KEYS at all."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["step4test_route"])
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409: {r.status_code}")
        running = r.get_json().get("running") or []
        check(running == [{"key": "step4test_route", "label": "Place + Segment routing"}],
              f"the routing pass is named by its own title, not its internal key: {running}")
    finally:
        _teardown(tmp)


def test_annotate_is_named_when_running_with_no_port_tracked():
    """review D3: the standalone Annotate Images session must be named even
    when it has no port to flush (runner.ports carries nothing for it): a
    name comes from is_running() alone, a flush is a separate, later step."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["annotate"])
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409: {r.status_code}")
        running = r.get_json().get("running") or []
        check(running == [{"key": "annotate", "label": "Annotate Images"}],
              f"Annotate Images is named: {running}")
    finally:
        _teardown(tmp)


def test_annotate_with_no_tracked_port_closes_cleanly_once_confirmed():
    """Nothing to flush (no port on record) is not an error: the close
    proceeds once confirmed, same as any other named, confirmed step."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["annotate"])
    kill_calls = []
    orig_kill_all = appmod.runner.kill_all
    appmod.runner.kill_all = lambda: kill_calls.append(1)
    try:
        r = client.post("/api/project/quit", json={"confirm": True})
        check(r.status_code == 200, f"expected 200: {r.get_json()}")
        check(kill_calls == [1], "kill_all still ran once confirmed")
    finally:
        appmod.runner.kill_all = orig_kill_all
        _teardown(tmp)


def test_annotate_is_flushed_before_the_close_proceeds():
    """A tracked port for annotate is flushed before kill_all(), the same
    discipline step4test/step4loop/editmasks already had."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["annotate"])
    appmod.runner.ports = {"annotate": 5096}
    calls = []
    orig_flush = appmod._flush_annotator
    orig_kill_all = appmod.runner.kill_all
    appmod._flush_annotator = lambda port: (calls.append(("flush", port)) or (True, None))
    appmod.runner.kill_all = lambda: calls.append(("kill_all",))
    try:
        r = client.post("/api/project/quit", json={"confirm": True})
        check(r.status_code == 200, f"expected 200: {r.get_json()}")
        check(("flush", 5096) in calls, f"annotate's port was flushed: {calls}")
        check(calls.index(("flush", 5096)) < calls.index(("kill_all",)),
              f"the flush precedes kill_all: {calls}")
    finally:
        appmod._flush_annotator = orig_flush
        appmod.runner.kill_all = orig_kill_all
        appmod.runner.ports = {}
        _teardown(tmp)


def test_annotate_flush_failure_refuses_the_close_and_names_it():
    """review D3: "saves (flushes) Annotate Images before stopping it, or
    refuses with its name if it cannot". A failed flush must stop the whole
    close, not just log a note and proceed: nobody's unsaved Annotate
    Images edits are lost for a project they may not even know is closing."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only(["annotate"])
    appmod.runner.ports = {"annotate": 5096}
    kill_calls = []
    orig_flush = appmod._flush_annotator
    orig_kill_all = appmod.runner.kill_all
    appmod._flush_annotator = lambda port: (False, "connection refused")
    appmod.runner.kill_all = lambda: kill_calls.append(1)
    try:
        r = client.post("/api/project/quit", json={"confirm": True})
        check(r.status_code == 409, f"a failed flush refuses, it does not proceed: {r.status_code}")
        body = r.get_json()
        check(not body.get("success"), f"no success flag on a refusal: {body}")
        check("Annotate Images" in (body.get("error") or ""),
              f"the refusal names Annotate Images: {body}")
        check(not kill_calls, "kill_all never ran: nothing was stopped on an unsaved annotator")
        check(appmod.current_project is not None, "the project stays open")
    finally:
        appmod._flush_annotator = orig_flush
        appmod.runner.kill_all = orig_kill_all
        appmod.runner.ports = {}
        _teardown(tmp)


def test_a_key_outside_save_close_step_keys_is_still_named_via_the_live_union():
    """review D3's underlying fix: the checked key set is a union of
    SAVE_CLOSE_STEP_KEYS and whatever runner.processes actually holds, so a
    key this file has not caught up with (the probe used the archived chain
    slot 4) is still reported, not silently dropped, even with no title."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([4])
    orig_processes = appmod.runner.processes
    appmod.runner.processes = {4: object()}
    try:
        r = client.post("/api/project/quit", json={})
        check(r.status_code == 409, f"expected 409: {r.status_code}")
        running = r.get_json().get("running") or []
        check(running == [{"key": 4, "label": "another running step"}],
              f"an untitled but live key is named generically, never by its raw key: {running}")
    finally:
        appmod.runner.processes = orig_processes
        _teardown(tmp)


def test_live_union_adds_nothing_when_processes_is_empty():
    """The common case (the house fixture's own is_running=True stub, no
    processes populated): the union contributes nothing beyond
    SAVE_CLOSE_STEP_KEYS, so this suite's other counts stay exact."""
    client, tmp, state, export_dir = fbk._client_with_project()
    try:
        r = client.post("/api/project/quit", json={})
        running = r.get_json().get("running") or []
        check(len(running) == len(appmod.SAVE_CLOSE_STEP_KEYS),
              f"no extra key appears when runner.processes is empty: {len(running)}")
    finally:
        _teardown(tmp)


# ── round 2 (2026-11-05 review), D5: confirm must be the JSON boolean true ──

def test_confirm_as_a_string_never_confirms():
    """review D5: bool("false") and bool("0") are both True in Python, so
    the round 1 code (bool(data.get("confirm"))) read every one of these
    strings as confirmed. Only the literal JSON boolean true may confirm."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([6])
    try:
        for bad in ("false", "0", "no", "False", "FALSE", "true-ish"):
            r = client.post("/api/project/quit", json={"confirm": bad})
            check(r.status_code == 409, f"confirm={bad!r} (a string) must still ask: {r.status_code}")
        r = client.post("/api/project/quit", json={"confirm": True})
        check(r.status_code == 200, f"the real boolean True still confirms: {r.status_code}")
    finally:
        _teardown(tmp)


def test_confirm_as_the_number_one_never_confirms():
    """Only True, not merely truthy, confirms: 1 == True in Python but is
    not True by identity, and JSON's 1 decodes to the int 1, not a bool."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([6])
    try:
        r = client.post("/api/project/quit", json={"confirm": 1})
        check(r.status_code == 409, f"confirm=1 (an int) must still ask: {r.status_code}")
    finally:
        _teardown(tmp)


def test_a_non_object_json_body_is_a_400_not_a_crash():
    """review D5: a JSON array or a bare string used to reach
    data.get("confirm") and raise AttributeError, a 500 for what is really
    a 400: the caller sent the wrong shape, not a server bug."""
    client, tmp, state, export_dir = fbk._client_with_project()
    _running_only([])
    try:
        for bad_body, label in (([1, 2], "a JSON array"), ('"yes"', "a bare JSON string"),
                                (3, "a bare JSON number"), ("true", "a bare JSON boolean")):
            r = client.post("/api/project/quit", data=bad_body if isinstance(bad_body, str) else None,
                            json=bad_body if not isinstance(bad_body, str) else None,
                            content_type="application/json")
            check(r.status_code == 400, f"{label} is refused with 400, not a crash: got {r.status_code}")
            check("JSON object" in (r.get_json() or {}).get("error", ""),
                  f"{label}: the refusal names the expected shape in one plain sentence: {r.get_json()}")
    finally:
        _teardown(tmp)


def main():
    print("SAVE AND CLOSE CONFIRM (T20261103-224609):")
    for name, fn in [
        ("test_nothing_running_quits_immediately", test_nothing_running_quits_immediately),
        ("test_no_project_loaded_quits_as_before", test_no_project_loaded_quits_as_before),
        ("test_one_step_running_asks_before_stopping", test_one_step_running_asks_before_stopping),
        ("test_an_internal_key_never_reaches_the_reader", test_an_internal_key_never_reaches_the_reader),
        ("test_editmasks_is_named_too", test_editmasks_is_named_too),
        ("test_two_steps_running_names_both_in_order", test_two_steps_running_names_both_in_order),
        ("test_every_tracked_key_can_be_named", test_every_tracked_key_can_be_named),
        ("test_confirmed_quit_proceeds_and_kills", test_confirmed_quit_proceeds_and_kills),
        ("test_confirm_with_a_falsy_value_still_asks", test_confirm_with_a_falsy_value_still_asks),
        ("test_a_malformed_body_is_treated_as_no_confirmation", test_a_malformed_body_is_treated_as_no_confirmation),
        ("test_an_unreadable_liveness_check_fails_closed_to_asking", test_an_unreadable_liveness_check_fails_closed_to_asking),
        ("test_an_unreadable_liveness_check_still_stops_once_confirmed", test_an_unreadable_liveness_check_still_stops_once_confirmed),
        ("test_step4test_route_is_named_when_running", test_step4test_route_is_named_when_running),
        ("test_annotate_is_named_when_running_with_no_port_tracked", test_annotate_is_named_when_running_with_no_port_tracked),
        ("test_annotate_with_no_tracked_port_closes_cleanly_once_confirmed", test_annotate_with_no_tracked_port_closes_cleanly_once_confirmed),
        ("test_annotate_is_flushed_before_the_close_proceeds", test_annotate_is_flushed_before_the_close_proceeds),
        ("test_annotate_flush_failure_refuses_the_close_and_names_it", test_annotate_flush_failure_refuses_the_close_and_names_it),
        ("test_a_key_outside_save_close_step_keys_is_still_named_via_the_live_union", test_a_key_outside_save_close_step_keys_is_still_named_via_the_live_union),
        ("test_live_union_adds_nothing_when_processes_is_empty", test_live_union_adds_nothing_when_processes_is_empty),
        ("test_confirm_as_a_string_never_confirms", test_confirm_as_a_string_never_confirms),
        ("test_confirm_as_the_number_one_never_confirms", test_confirm_as_the_number_one_never_confirms),
        ("test_a_non_object_json_body_is_a_400_not_a_crash", test_a_non_object_json_body_is_a_400_not_a_crash),
    ]:
        run(name, fn)
    print(f"\n{_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
