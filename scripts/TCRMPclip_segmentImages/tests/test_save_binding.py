"""Module: test_save_binding.py

Purpose: an edit in the segment images app (Step 5) saves only to the frame
whose picture the browser decoded, and only over the state that frame was
shown with: the same save binding the combined annotator and Edit Masks
carry. Every request that changes a frame carries the identity of the
decoded picture (X-Annotator-Image) and the frame's revision
(X-Annotator-Revision: the project part, from the project folder and its
label set, then the frame part, from the frame's own content). The server
refuses, with a sentence a person reads, any change whose picture or
revision no longer matches what it holds, and changes nothing.

Cases: the frame GET and the review batch give the binding; a bound save
goes through and answers the next revision; a replayed save; a missing,
malformed or hostile identity; another frame's picture; a label set change;
two saves racing from one revision; the picture route refuses a picture
whose identity moved; Reload IDs answers the revision after it; every frame write route is bound; the refusal
sentences read without machinery words.

Inputs: none (made-up frames in a temporary folder). Outputs: PASS/FAIL
lines; exit 1 on any failure. No pytest, no graphics card, no model.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_segmentImages/tests/test_save_binding.py
"""
# Keep this suite off the live label stores and the live event database.
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import os
import re
import shutil
import sys
import tempfile
import threading

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'src'))

import app as A  # noqa: E402

IMAGE_HEADER = 'X-Annotator-Image'
REVISION_HEADER = 'X-Annotator-Revision'
JARGON = re.compile(r'revision|header|binding|X-Annotator|\b4\d\d\b|token|hash', re.I)
YEAR = '2020'
F1, F2 = 'TCRMP20201022_clip_SCP_T101.jpg', 'TCRMP20201022_clip_SCP_T102.jpg'
IMAGE_ID_RE = re.compile(r'[0-9a-f]{16}')
REVISION_RE = re.compile(r'[0-9a-f]{16}-[0-9a-f]{16}')
# The routes that change one frame: every one of them is bound.
FRAME_WRITE_ROUTES = ('masks', 'accept_all', 'refine', 'rebox', 'draw_edit', 'undo_refine',
                      'reset_mask', 'merge', 'merge_same_id', 'exemplar', 'scrap', 'unscrap', 'add')

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(('  PASS ' if cond else '  FAIL ') + msg)
    if not cond:
        _fail += 1


def _frame(folder, name, shade):
    """One frame record with its picture written to `folder`."""
    path = os.path.join(folder, name)
    Image.new('RGB', (40, 30), (shade, shade, shade)).save(path)
    return {'image_path': name, 'image_path_abs': path, 'image_width': 40, 'image_height': 30,
            'masks': [{'id': 1, 'label': 'A', 'species': 'PA', 'category': 'Coral', 'status': 'pending'},
                      {'id': 2, 'label': 'B', 'species': 'PA', 'category': 'Coral', 'status': 'pending'}],
            'reviewed': False, 'exported': False}


def fresh_session(tmp):
    """Two frames of one project, loaded as a resume leaves them."""
    A.session['export_dir'] = tmp
    A.session['segmentations_by_year'] = {YEAR: {F1: _frame(tmp, F1, 40), F2: _frame(tmp, F2, 200)}}
    A.session['review_files'] = [F1, F2]
    A.session['review_offset'] = 0
    A.session['review_batch_size'] = 10
    A.session['class_map'] = {}


def load(c, name):
    """The frame GET as the page makes it."""
    return c.get('/api/image/' + name).get_json() or {}


def put(c, name, updates, image, revision):
    """A status save bound to `image` and `revision` (either may be None)."""
    headers = {}
    if image is not None:
        headers[IMAGE_HEADER] = image
    if revision is not None:
        headers[REVISION_HEADER] = revision
    return c.put('/api/image/' + name + '/masks', json={'updates': updates}, headers=headers)


def status_of(name, mask_id):
    """The in-memory status of one mask."""
    seg = A.session['segmentations_by_year'][YEAR][name]
    return next(m['status'] for m in seg['masks'] if m['id'] == mask_id)


def refusal(r, name, kind, status):
    """The answer is the named refusal, in plain words, naming the frame."""
    body = r.get_json() or {}
    text = str(body.get('error') or '')
    return (r.status_code == status and body.get('ok') is False and body.get('binding') == kind
            and (name in text or kind in ('missing', 'malformed')) and not JARGON.search(text)
            and REVISION_HEADER not in r.headers)


def case_binding_given(c):
    data = load(c, F1)
    check(bool(IMAGE_ID_RE.fullmatch(str(data.get('image_id')))), f"the frame GET gives the picture identity: {data.get('image_id')!r}")
    check(bool(REVISION_RE.fullmatch(str(data.get('revision')))), f"and the frame's revision: {data.get('revision')!r}")
    batch = c.get('/api/review_batch').get_json() or {}
    ids = {i.get('filename'): i.get('image_id') for i in batch.get('images', [])}
    check(ids.get(F1) == data.get('image_id') and ids.get(F2) and ids.get(F2) != ids.get(F1),
          f'the review batch lists each frame with its own picture identity: {ids}')


def case_bound_save(c):
    data = load(c, F1)
    r = put(c, F1, {'1': 'accepted'}, data['image_id'], data['revision'])
    nxt = r.headers.get(REVISION_HEADER)
    check(r.status_code == 200 and status_of(F1, 1) == 'accepted', f'a bound save goes through ({r.status_code})')
    check(bool(nxt) and nxt != data['revision'] and REVISION_RE.fullmatch(nxt),
          f'and answers the next revision ({nxt!r})')
    again = put(c, F1, {'2': 'rejected'}, data['image_id'], data['revision'])
    check(refusal(again, F1, 'frame', 409) and status_of(F1, 2) == 'pending',
          f'a replay of the old revision is refused and changes nothing ({again.status_code} {again.get_json()})')
    follow = put(c, F1, {'2': 'rejected'}, data['image_id'], nxt)
    check(follow.status_code == 200 and status_of(F1, 2) == 'rejected', 'the answered revision saves the next change')


def case_bad_bindings(c):
    data = load(c, F1)
    r = put(c, F1, {'1': 'rejected'}, None, None)
    check(refusal(r, F1, 'missing', 428) and status_of(F1, 1) == 'pending',
          f'a change that names no frame is refused, never guessed ({r.status_code})')
    r = put(c, F1, {'1': 'rejected'}, '../../etc/passwd', 'x' * 5000)
    check(refusal(r, F1, 'malformed', 400) and status_of(F1, 1) == 'pending',
          f'a hostile identity is refused as malformed ({r.status_code})')
    other = load(c, F2)
    r = put(c, F1, {'1': 'rejected'}, other['image_id'], data['revision'])
    check(refusal(r, F1, 'image', 409) and status_of(F1, 1) == 'pending',
          f"another frame's picture is refused ({r.status_code})")


def case_label_set_moves_project(c):
    data = load(c, F1)
    saved = list(A.TARGET_SPECIES)
    try:
        A.TARGET_SPECIES[:] = saved + ['OFAV']
        r = put(c, F1, {'1': 'rejected'}, data['image_id'], data['revision'])
        check(refusal(r, F1, 'project', 409) and status_of(F1, 1) == 'pending',
              f'a label set change refuses every window loaded before it ({r.status_code})')
    finally:
        A.TARGET_SPECIES[:] = saved


def case_race(c):
    data = load(c, F1)
    codes = []

    def racer(status):
        with A.app.test_client() as own:
            codes.append(put(own, F1, {'1': status}, data['image_id'], data['revision']).status_code)

    threads = [threading.Thread(target=racer, args=(s,)) for s in ('accepted', 'rejected')]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    check(sorted(codes) == [200, 409], f'two saves sent from one revision: exactly one goes through ({codes})')


def case_picture_route(c):
    data = load(c, F1)
    ok = c.get('/images/' + F1 + '?image=' + data['image_id'])
    check(ok.status_code == 200, f'the picture is served under its own identity ({ok.status_code})')
    stale = c.get('/images/' + F1 + '?image=' + '0' * 16)
    check(stale.status_code == 409, f'and refused under an identity it no longer has ({stale.status_code})')


def case_reload_answers_revision(c):
    data = load(c, F1)
    folder = os.path.join(A.session['export_dir'], 'segmentations', YEAR)
    os.makedirs(folder, exist_ok=True)
    A.save_segmentations(A.session['export_dir'], YEAR, A.session['segmentations_by_year'][YEAR])
    r = c.post('/api/reload_segmentations', json={'filename': F1})
    body = r.get_json() or {}
    check(r.status_code == 200 and body.get('revision') == A.frame_revision(F1),
          f"Reload IDs answers the frame's revision after it ({r.status_code} {body.get('revision')!r})")
    nxt = put(c, F1, {'1': 'accepted'}, data['image_id'], body.get('revision'))
    check(nxt.status_code == 200, f'and that revision saves the next change ({nxt.status_code})')


def case_every_route_bound():
    for route in FRAME_WRITE_ROUTES:
        rule = '/api/image/<path:filename>/' + route
        endpoints = [r.endpoint for r in A.app.url_map.iter_rules() if r.rule == rule]
        bound = bool(endpoints) and all(getattr(A.app.view_functions[e], 'binds_loaded_frame', False)
                                        for e in endpoints)
        check(bound, f'{rule} refuses an unbound change')


def main():
    """Run every case on a fresh two-frame project; exit 1 on any failure."""
    A.app.config['TESTING'] = True
    case_every_route_bound()
    for case in (case_binding_given, case_bound_save, case_bad_bindings, case_label_set_moves_project,
                 case_race, case_picture_route, case_reload_answers_revision):
        tmp = tempfile.mkdtemp(prefix='si_binding_')
        print(case.__name__)
        try:
            fresh_session(tmp)
            case(A.app.test_client())
        except Exception as exc:  # noqa: BLE001 - one raised case is one failure; the rest still run
            check(False, f'{case.__name__} raised {type(exc).__name__}: {exc}')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print('PASS' if _fail == 0 else f'{_fail} FAILED')
    return 1 if _fail else 0


if __name__ == '__main__':
    sys.exit(main())
