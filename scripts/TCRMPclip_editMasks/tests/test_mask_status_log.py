"""Mask status log + change-only dirty mark (T20261016-223000, first slice).

Two things update_masks does for every status write, in this file's scope:
  (2) A CHANGED mask's old and new status, species and reviewer are appended
      as one JSON line to <export_dir>/mask_status_log.jsonl: a 2026-10-16
      review found no record of individual status writes existed, since
      segmentations.json keeps only the final state. Shared with the
      combined annotator, which produced the same project's masks.
  (4) A save that changes nothing (a frame-switch resend of the mask's own
      CURRENT status) no longer marks the frame dirty: today every frame
      switch re-sends every mask's own status, and the dirty mark it leaves
      diverts a later expert-ID import to the conflict file for no reason.
The server-side mask-fingerprint refusal (1) and the nightly integrity rules
(3) are a later slice and are not covered here.

No pytest. Run with the unified env python:
    env/bin/python scripts/TCRMPclip_editMasks/tests/test_mask_status_log.py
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
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import app as A
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "TCRMPclip_combinedAnnotate", "tests"))
import _bound_client  # noqa: E402  binds each frame change as the page does (A03b)
_bound_client.install(A)

_fail = 0


def check(c, m):
    global _fail
    print(("  PASS " if c else "  FAIL ") + m)
    if not c:
        _fail += 1


def _mask(mid, status, species='PA', reviewer='', **extra):
    """One mask dict with the fields update_masks and the log reads."""
    m = {'id': mid, 'status': status, 'species': species, 'category': 'Hard coral',
         'name': 'Porites astreoides'}
    if reviewer:
        m['reviewer'] = reviewer
    m.update(extra)
    return m


def _boot(export_dir, frame, masks):
    """Load one frame's masks straight into the module-global session and
    reset the dirty counters, mirroring the state configure() leaves just
    after a project opens, without needing a real segmentations.json."""
    A.session['export_dir'] = export_dir
    A.session['segmentations'] = {frame: {'masks': masks, 'reviewed': False}}
    A.session['reviewer'] = 'LO'
    A._segmentations_saved_version = A._segmentations_dirty_counter
    A._dirty_frames.clear()


def _log_lines(export_dir):
    path = os.path.join(export_dir, A.MASK_STATUS_LOG_NAME)
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


# ── _append_mask_status_log: unit tests ─────────────────────────────────────
_unit_dir = tempfile.mkdtemp(prefix="mask_status_log_unit_")
try:
    A._append_mask_status_log(_unit_dir, 'F1.jpg', 5, 'pending', 'accepted', 'PA', 'LO')
    lines = _log_lines(_unit_dir)
    check(len(lines) == 1, f"one call appends one line (got {len(lines)})")
    rec = lines[0]
    check(rec['frame'] == 'F1.jpg' and rec['mask_id'] == 5 and rec['old_status'] == 'pending'
          and rec['new_status'] == 'accepted' and rec['species'] == 'PA' and rec['reviewer'] == 'LO'
          and isinstance(rec.get('at'), str) and rec['at'],
          f"the line carries every field the entry names (got {rec})")

    A._append_mask_status_log(_unit_dir, 'F1.jpg', 6, 'accepted', 'rejected', 'AT', '')
    lines = _log_lines(_unit_dir)
    check(len(lines) == 2 and lines[0]['mask_id'] == 5 and lines[1]['mask_id'] == 6,
          f"a second call appends, never rewrites, the first line (got {lines})")
    check(lines[1]['species'] == 'AT' and lines[1]['reviewer'] == '',
          f"a blank reviewer is stored as '', not dropped (got {lines[1]})")

    # Adversarial: a mask with no label yet (species=None) and no reviewer
    # (None) must not raise, and both are stored as ''.
    A._append_mask_status_log(_unit_dir, 'F1.jpg', 7, 'pending', 'rejected', None, None)
    lines = _log_lines(_unit_dir)
    check(len(lines) == 3 and lines[2]['species'] == '' and lines[2]['reviewer'] == '',
          f"a None species/reviewer is stored as '' (got {lines[2] if len(lines) > 2 else None})")

    # Adversarial: a hostile frame name (quotes, a newline, a non-ASCII
    # character) round-trips through the JSON line unharmed.
    hostile = 'weird "name"\nwith a newline and a non-ascii char café.jpg'
    A._append_mask_status_log(_unit_dir, hostile, 1, 'pending', 'accepted', 'PA', 'LO')
    lines = _log_lines(_unit_dir)
    check(lines[-1]['frame'] == hostile,
          f"a hostile frame name round-trips through JSON (got {lines[-1]['frame']!r})")

    # Adversarial: a species value carrying an unpaired UTF-16 surrogate
    # reaches here unvalidated, since relabel accepts any JSON string
    # (json.loads parses "\ud800" with no error). Encoding it as UTF-8
    # raises UnicodeEncodeError, a UnicodeError, not an OSError: must be
    # swallowed the same way, or update_masks's own status change (already
    # applied in memory before this call) is left with no dirty mark and is
    # silently lost on a graceful exit.
    n_before = len(_log_lines(_unit_dir))
    try:
        A._append_mask_status_log(_unit_dir, 'F1.jpg', 9, 'pending', 'accepted', '\ud800', 'LO')
    except Exception as exc:
        check(False, f"a species that cannot be UTF-8 encoded must be swallowed, not raised (got {exc!r})")
    else:
        check(len(_log_lines(_unit_dir)) == n_before,
              "a species that cannot be UTF-8 encoded writes no line but raises nothing")
finally:
    shutil.rmtree(_unit_dir, ignore_errors=True)

# Adversarial: the log path is a directory, not a file (IsADirectoryError, an
# OSError subclass): swallowed and reported through log(), never raised, so
# a logging hiccup never blocks the status change it describes from saving.
_bad_dir = tempfile.mkdtemp(prefix="mask_status_log_bad_")
try:
    os.mkdir(os.path.join(_bad_dir, A.MASK_STATUS_LOG_NAME))
    logged = []
    _orig_log = A.log
    A.log = lambda m: logged.append(m)
    try:
        A._append_mask_status_log(_bad_dir, 'F1.jpg', 1, 'pending', 'accepted', 'PA', 'LO')
    except Exception as exc:
        check(False, f"a log write failure must be swallowed, not raised (got {exc!r})")
    else:
        check(any('non-fatal' in m and 'mask 1' in m for m in logged),
              f"a log write failure is reported through log(), non-fatal (got {logged})")
    finally:
        A.log = _orig_log
finally:
    shutil.rmtree(_bad_dir, ignore_errors=True)

# ── update_masks via the Flask test client: real server behaviour ──────────
A.app.config['TESTING'] = True
_root = tempfile.mkdtemp(prefix="mask_status_log_route_")
try:
    export_dir = os.path.join(_root, 'proj')
    os.makedirs(export_dir, exist_ok=True)

    # A real status change: one matching log line, the frame marked dirty.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'pending'), _mask(1, 'accepted', species='AT')])
    with A.app.test_client() as c:
        counter_before = A._segmentations_dirty_counter
        r = c.put('/api/image/F1.jpg/masks', json={'updates': {'0': 'accepted'}})
        check(r.status_code == 200 and r.get_json().get('ok') is True,
              f"a real status change answers 200 ok=True (got {r.status_code} {r.get_json()})")
        lines = _log_lines(export_dir)
        check(len(lines) == 1
              and lines[0]['frame'] == 'F1.jpg' and lines[0]['mask_id'] == 0
              and lines[0]['old_status'] == 'pending' and lines[0]['new_status'] == 'accepted'
              and lines[0]['species'] == 'PA' and lines[0]['reviewer'] == 'LO',
              f"a real change writes exactly one matching log line (got {lines})")
        check('F1.jpg' in A._dirty_frames and A._segmentations_dirty_counter > counter_before,
              "a real change marks the frame dirty")

    # A resend of the identical status (exactly what a frame switch sends
    # for every mask): no new log line, and no dirty mark.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'accepted'), _mask(1, 'accepted', species='AT')])
    with A.app.test_client() as c:
        counter_before = A._segmentations_dirty_counter
        n_lines_before = len(_log_lines(export_dir))
        r = c.put('/api/image/F1.jpg/masks', json={'updates': {'0': 'accepted', '1': 'accepted'}})
        check(r.status_code == 200 and r.get_json().get('ok') is True,
              f"a no-op resend still answers 200 ok=True (got {r.status_code} {r.get_json()})")
        check(len(_log_lines(export_dir)) == n_lines_before,
              "a resend of the unchanged status writes no new log line")
        check('F1.jpg' not in A._dirty_frames and A._segmentations_dirty_counter == counter_before,
              "a resend of the unchanged status does not mark the frame dirty (the fix: a frame "
              "switch no longer diverts a later expert-ID import to the conflict file)")

    # A mixed save, one mask changes and one does not: exactly one log line,
    # for the mask that changed, and the frame is still marked dirty.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'pending'), _mask(1, 'accepted', species='AT')])
    with A.app.test_client() as c:
        n_lines_before = len(_log_lines(export_dir))
        r = c.put('/api/image/F1.jpg/masks', json={'updates': {'0': 'rejected', '1': 'accepted'}})
        check(r.status_code == 200, f"mixed save answers 200 (got {r.status_code})")
        new_lines = _log_lines(export_dir)[n_lines_before:]
        check(len(new_lines) == 1 and new_lines[0]['mask_id'] == 0
              and new_lines[0]['old_status'] == 'pending' and new_lines[0]['new_status'] == 'rejected',
              f"only the mask that actually changed is logged (got {new_lines})")
        check('F1.jpg' in A._dirty_frames, "a mixed save still marks the frame dirty")

    # A refused accept (no species) changes nothing: no log line, no dirty mark.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'pending', species='')])
    with A.app.test_client() as c:
        counter_before = A._segmentations_dirty_counter
        n_lines_before = len(_log_lines(export_dir))
        r = c.put('/api/image/F1.jpg/masks', json={'updates': {'0': 'accepted'}})
        body = r.get_json()
        check(r.status_code == 200 and body.get('needs_species') == [0],
              f"an accept with no species is refused via needs_species (got {body})")
        check(len(_log_lines(export_dir)) == n_lines_before,
              "a refused accept (needs_species) writes no log line")
        check('F1.jpg' not in A._dirty_frames and A._segmentations_dirty_counter == counter_before,
              "a refused accept (needs_species) does not mark the frame dirty")

    # editMasks-only: a mask out with expert review is read-only here. Its
    # status update is refused whole (locked_ids), left completely
    # unchanged: no log line, no dirty mark.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'pending', review=True)])
    with A.app.test_client() as c:
        counter_before = A._segmentations_dirty_counter
        n_lines_before = len(_log_lines(export_dir))
        r = c.put('/api/image/F1.jpg/masks', json={'updates': {'0': 'accepted'}})
        body = r.get_json()
        check(r.status_code == 200 and body.get('locked_ids') == [0],
              f"an expert-locked mask's update is refused via locked_ids (got {body})")
        check(len(_log_lines(export_dir)) == n_lines_before,
              "an expert-locked mask's refused update writes no log line")
        check('F1.jpg' not in A._dirty_frames and A._segmentations_dirty_counter == counter_before,
              "an expert-locked mask's refused update does not mark the frame dirty")

    # An unknown frame: 404, no crash, no line.
    with A.app.test_client() as c:
        n_lines_before = len(_log_lines(export_dir))
        r = c.put('/api/image/does_not_exist.jpg/masks', json={'updates': {'0': 'accepted'}})
        check(r.status_code == 404, f"an unknown frame answers 404 (got {r.status_code})")
        check(len(_log_lines(export_dir)) == n_lines_before, "a 404 writes no log line")

    # Adversarial: an empty updates dict changes nothing (no masks touched
    # at all): no line, no dirty mark, still a plain 200.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'pending')])
    with A.app.test_client() as c:
        counter_before = A._segmentations_dirty_counter
        n_lines_before = len(_log_lines(export_dir))
        r = c.put('/api/image/F1.jpg/masks', json={'updates': {}})
        check(r.status_code == 200, f"an empty updates body answers 200 (got {r.status_code})")
        check(len(_log_lines(export_dir)) == n_lines_before, "an empty updates body writes no log line")
        check('F1.jpg' not in A._dirty_frames and A._segmentations_dirty_counter == counter_before,
              "an empty updates body does not mark the frame dirty")

    # Adversarial, against the real route: a relabel species carrying an
    # unpaired UTF-16 surrogate, sent together with a status change for
    # the SAME mask (the shape that reaches _append_mask_status_log with a
    # value raising UnicodeEncodeError on write). The request must
    # still answer 200, the status change must still apply, and the frame
    # must still be marked dirty: a failed audit line must never cost the
    # edit it was only trying to describe. Sent as a raw body (not the
    # json= kwarg) so the lone surrogate reaches request.json unescaped,
    # exactly as a hostile client would send it.
    _boot(export_dir, 'F1.jpg', [_mask(0, 'pending'), _mask(1, 'accepted', species='AT')])
    with A.app.test_client() as c:
        counter_before = A._segmentations_dirty_counter
        n_lines_before = len(_log_lines(export_dir))
        raw_body = b'{"relabel": {"0": {"species": "\\ud800"}}, "updates": {"0": "accepted"}}'
        r = c.put('/api/image/F1.jpg/masks', data=raw_body, content_type='application/json')
        check(r.status_code == 200 and r.get_json().get('ok') is True,
              f"a hostile (surrogate) species alongside a status change answers 200, not a "
              f"crash (got {r.status_code})")
        check(A.session['segmentations']['F1.jpg']['masks'][0]['status'] == 'accepted',
              "the status change is applied even though its own log line could not be written")
        check('F1.jpg' in A._dirty_frames and A._segmentations_dirty_counter > counter_before,
              "the frame is still marked dirty, so the edit is not silently lost on a graceful exit")
        check(len(_log_lines(export_dir)) == n_lines_before,
              "the hostile species write fails silently: no new log line, but no crash either")
finally:
    shutil.rmtree(_root, ignore_errors=True)

if _fail:
    print(f"\nFAILED ({_fail} checks failed)")
    sys.exit(1)
print("\nPASS (all checks passed)")
