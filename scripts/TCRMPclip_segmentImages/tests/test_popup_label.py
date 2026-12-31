"""Module: test_popup_label.py

Purpose: the label picked in Step 5's category popup is saved with the
accept it confirms, through the bound masks route, and is read back on
reload and written by the export. A label the popup does not offer, or a
request for an expert-review tag, is refused whole with a sentence and
changes nothing; so is a save bound to an older revision.

Cases: a target label saved and read back from the frame GET and from the
file on disk; a popup category saved; the label reaches the YOLO export; a
code outside the project's labels refused with 400; a review tag refused
with the shared 409; an unbound or stale save refused; a relabel body that
is not a mapping refused.

Inputs: none (made-up frames in a temporary folder). Outputs: PASS/FAIL
lines; exit 1 on any failure. No pytest, no graphics card, no model.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_segmentImages/tests/test_popup_label.py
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
import shutil
import sys
import tempfile

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'src'))
os.environ['TCRMP_TARGET_SPECIES'] = 'PA,OA'

import app as A  # noqa: E402

IMAGE_HEADER = 'X-Annotator-Image'
REVISION_HEADER = 'X-Annotator-Revision'
YEAR = '2020'
F1 = 'TCRMP20201022_clip_SCP_T101.jpg'
POLY = [[0.1, 0.1, 0.5, 0.1, 0.5, 0.5]]

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(('  PASS ' if cond else '  FAIL ') + msg)
    if not cond:
        _fail += 1


def fresh_session(tmp):
    """One frame holding mask C, added by a click with no label yet."""
    path = os.path.join(tmp, F1)
    Image.new('RGB', (40, 30), (90, 90, 90)).save(path)
    seg = {'image_path': F1, 'image_path_abs': path, 'image_width': 40, 'image_height': 30,
           'masks': [{'id': 3, 'label': 'C', 'species': '', 'category': '', 'status': 'pending',
                      'source_type': 'manual_click', 'polygon_norm': POLY}],
           'reviewed': False, 'exported': False}
    A.session['export_dir'] = tmp
    A.session['segmentations_by_year'] = {YEAR: {F1: seg}}
    A.session['review_files'] = [F1]
    A.session['review_offset'] = 0
    A.session['review_batch_size'] = 10
    A.session['class_map'] = {}
    A.session['reviewer'] = 'AT'


def mask_c():
    """Mask C as the server holds it."""
    return A.session['segmentations_by_year'][YEAR][F1]['masks'][0]


def bound_put(c, body, stale=False, unbound=False):
    """A masks PUT bound to the frame as the GET gives it."""
    data = c.get('/api/image/' + F1).get_json() or {}
    headers = {} if unbound else {IMAGE_HEADER: data.get('image_id'),
                                  REVISION_HEADER: data.get('revision') + ('0' if stale else '')}
    return c.put('/api/image/' + F1 + '/masks', json=body, headers=headers)


def accept_as(code, category, name):
    """The body the popup sends for mask C."""
    return {'updates': {'3': 'accepted'}, 'relabel': {'3': {'species': code, 'category': category, 'name': name}}}


def case_target_label(c, tmp):
    r = bound_put(c, accept_as('PA', 'Coral', 'PA'))
    check(r.status_code == 200 and (r.get_json() or {}).get('ok') is True, f'the popup save goes through ({r.status_code})')
    check(mask_c()['status'] == 'accepted' and mask_c()['species'] == 'PA' and mask_c()['category'] == 'Coral',
          f"mask C is accepted as PA: {mask_c()['status']} {mask_c()['species']!r}")
    got = c.get('/api/image/' + F1).get_json() or {}
    check(any(m.get('id') == 3 and m.get('species') == 'PA' for m in got.get('masks', [])),
          'the frame GET reads PA back')
    on_disk = A.load_segmentations(tmp, YEAR).get(F1) or {}
    check(any(m.get('id') == 3 and m.get('species') == 'PA' for m in on_disk.get('masks', [])),
          'the file on disk holds PA, so a reload reads it')
    out = os.path.join(tmp, 'export')
    stats = A.export_batch({F1: A.session['segmentations_by_year'][YEAR][F1]}, out, {}, symlink=False, reviewer='AT')
    label_file = os.path.join(out, 'all_labels', os.path.splitext(F1)[0] + '.txt')
    lines = open(label_file).read().split() if os.path.exists(label_file) else []
    check(stats.get('exported_masks') == 1 and lines[:1] == ['0'] and 'PA' in (stats.get('class_map') or {'PA': 0}),
          f'the export writes mask C under PA: {stats.get("exported_masks")} {lines[:1]}')


def case_category(c):
    r = bound_put(c, accept_as('SPO', 'Sponge', ''))
    check(r.status_code == 200 and mask_c()['species'] == 'SPO' and mask_c()['category'] == 'Sponge',
          f'a popup category is saved: {r.status_code} {mask_c()["species"]!r}')


def case_refusals(c):
    before = dict(mask_c())
    r = bound_put(c, accept_as('ZZ', 'Coral', 'ZZ'))
    body = r.get_json() or {}
    check(r.status_code == 400 and body.get('ok') is False and 'ZZ' in str(body.get('error'))
          and 'PA' in str(body.get('error')), f'a code the popup does not offer is refused with a sentence: {body}')
    check(mask_c() == before, 'and nothing on mask C changed')
    r = bound_put(c, accept_as('REVIEW', 'Coral', 'REVIEW'))
    check(r.status_code == 409 and (r.get_json() or {}).get('review_locked') is True and mask_c() == before,
          f'a review tag is refused with the shared 409 and changes nothing ({r.status_code})')
    r = bound_put(c, {'updates': {'3': 'accepted'}, 'relabel': {'3': {'species': 'PA', 'review': True}}})
    check(r.status_code == 409 and mask_c() == before, f'a review flag in the relabel is refused too ({r.status_code})')
    r = bound_put(c, {'updates': {'3': 'accepted'}, 'relabel': ['PA']})
    check(r.status_code == 400 and mask_c() == before, f'a relabel that is not a mapping is refused ({r.status_code})')
    r = bound_put(c, accept_as('PA', 'Coral', 'PA'), unbound=True)
    check(r.status_code == 428 and mask_c() == before, f'an unbound label save is refused ({r.status_code})')
    r = bound_put(c, accept_as('PA', 'Coral', 'PA'), stale=True)
    check(r.status_code in (400, 409) and mask_c() == before, f'a stale label save is refused ({r.status_code})')


def main():
    tmp = tempfile.mkdtemp(prefix='step5_popup_')
    try:
        c = A.app.test_client()
        for case in (case_target_label, case_category, case_refusals):
            fresh_session(tmp)
            print(f'\n{case.__name__}')
            if case is case_target_label:
                case(c, tmp)
            else:
                case(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check(not os.path.exists(tmp), 'temp folder removed')
    print('\nPASS' if not _fail else f'\n{_fail} FAILED')
    sys.exit(1 if _fail else 0)


if __name__ == '__main__':
    main()
