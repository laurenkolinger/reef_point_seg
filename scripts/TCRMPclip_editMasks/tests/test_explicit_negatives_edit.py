"""Edit Masks' export route writes a negative only for a frame a person
recorded absent, as the combined annotator's does (A04).

A pending, unanswered, unsigned, unlabelled or conflicting frame is not
marked exported, stays in the review queue and gets a manifest row naming
why; a frame whose accepted masks give no outline is left out the same way
and the export does not fail on it. Run with env/bin/python, no graphics
card (the SAM engine is never loaded).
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

import csv
import os
import sys
import tempfile
import traceback

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
os.environ.setdefault('TCRMP_TARGET_SPECIES', 'PA')
os.environ.setdefault('TCRMP_REVIEW_BATCH_SIZE', '20')
import app as A  # noqa: E402

_fail = 0
_pass = 0


def check(c, m):
    global _fail, _pass
    print(("  PASS " if c else "  FAIL ") + m)
    if c:
        _pass += 1
    else:
        _fail += 1


AT = '2026-10-05T20:37:00-04:00'
POLY = [[0.1, 0.1, 0.4, 0.1, 0.4, 0.4]]


def absent(reviewer='AT'):
    return {'outcome': 'not_found', 'reviewed': True, 'source': 'edit', 'reviewer': reviewer, 'at': AT}


def main():
    d = tempfile.mkdtemp(prefix='a04_edit_')

    def f(name, **kw):
        p = os.path.join(d, name)
        Image.new('RGB', (64, 48), (1, 2, 3)).save(p)
        seg = {'image_path': name, 'image_path_abs': p, 'image_width': 64, 'image_height': 48,
               'masks': [], 'reviewed': True, 'label_outcomes': {'PA': absent()}}
        seg.update(kw)
        return seg

    segs = {
        'CONF.jpg': f('CONF.jpg'),
        'OCT.jpg': f('OCT.jpg', reviewed=False),
        'PEND.jpg': f('PEND.jpg', masks=[{'id': 1, 'status': 'pending', 'species': 'PA', 'polygon_norm': POLY}]),
        'UNSIGNED.jpg': f('UNSIGNED.jpg', label_outcomes={'PA': absent(reviewer='')}),
        'FLAT.jpg': f('FLAT.jpg', masks=[{'id': 1, 'status': 'accepted', 'species': 'PA', 'reviewer': 'AT',
                                         'polygon_norm': [[0.1, 0.1]]}]),
        'POS.jpg': f('POS.jpg', masks=[{'id': 1, 'status': 'accepted', 'species': 'PA', 'reviewer': 'AT',
                                        'polygon_norm': POLY}]),
    }
    A.session['export_dir'] = d
    A.session['input_dir'] = d
    A.session['segmentations'] = segs
    A.session['class_map'] = {}
    A.session['review_batch_size'] = 20
    A.session['shuffle'] = False
    A.session['configured'] = True
    A.session['phase'] = 'review'
    A.session['contacts'] = []
    A.session['reviewer'] = 'AT'
    A._build_review_list()
    r = A.app.test_client().post('/api/export_batch')
    data = r.get_json() or {}
    check(r.status_code == 200 and data.get('ok'), f"export answers 200 ok: {r.status_code} {data.get('error')}")
    check(data.get('left_out') == {'unanswered': 1, 'pending': 1, 'unsigned': 1, 'unreadable': 1},
          f"the answer counts the left-out frames by reason: {data.get('left_out')}")
    check('left_out_frames' not in data, "the per-frame list stays on the server")
    exported = sorted(fn for fn, s in A.session['segmentations'].items() if s.get('exported'))
    check(exported == ['CONF.jpg', 'POS.jpg'], f"only CONF and POS are marked exported: {exported}")
    # Edit Masks keeps exported frames in its list too, so only membership is checked.
    check({'FLAT.jpg', 'OCT.jpg', 'PEND.jpg', 'UNSIGNED.jpg'} <= set(A.session['review_files']),
          f"the left-out frames stay in the queue: {A.session['review_files']}")
    with open(os.path.join(d, 'export_manifest.csv'), newline='') as fh:
        rows = {row['basename']: row for row in csv.DictReader(fh)}
    check(rows['OCT']['outcome'] == 'left_out_unanswered' and rows['OCT']['label_file'] == '',
          f"OCT's row says why and names no label file: {rows['OCT']['outcome']}")
    check(rows['FLAT']['outcome'] == 'left_out_unreadable', f"FLAT's row says unreadable: {rows['FLAT']['outcome']}")
    check(rows['CONF']['outcome'] == 'exported_empty', "CONF exports as the confirmed negative")
    labels = sorted(os.listdir(os.path.join(d, 'all_labels')))
    check(labels == ['CONF.txt', 'POS.txt'], f"label files only for CONF and POS: {labels}")

    # A04-1 and A04-3: the export names its labels (PA and OA here), so a frame
    # answered absent only for PA is unanswered, and a frame with an OA
    # outline beside an undecided PA mask is pending.
    d2 = tempfile.mkdtemp(prefix='a04_edit2_')
    oa = {'id': 1, 'status': 'accepted', 'species': 'OA', 'reviewer': 'AT', 'polygon_norm': POLY}
    fresh = {}
    for name, kw in (('PAONLY.jpg', {}),
                     ('MIXED.jpg', {'masks': [oa, {'id': 2, 'status': 'pending', 'species': 'PA',
                                                   'polygon_norm': POLY}]})):
        p = os.path.join(d2, name)
        Image.new('RGB', (64, 48), (1, 2, 3)).save(p)
        seg = {'image_path': name, 'image_path_abs': p, 'image_width': 64, 'image_height': 48,
               'masks': [], 'reviewed': True, 'label_outcomes': {'PA': absent()}}
        seg.update(kw)
        fresh[name] = seg
    A.session['segmentations'] = fresh
    A.session['export_dir'] = d2
    A.session['input_dir'] = d2
    A.session['class_map'] = {}
    A.session['target_labels'] = [{'code': 'PA'}, {'code': 'OA'}]
    A._build_review_list()
    r2 = A.app.test_client().post('/api/export_batch')
    data2 = r2.get_json() or {}
    check(data2.get('left_out') == {'unanswered': 1, 'pending': 1},
          f"with PA and OA as the export's labels, PAONLY is unanswered and MIXED pending: {data2.get('left_out')}")
    check(not os.path.exists(os.path.join(d2, 'all_labels')) or os.listdir(os.path.join(d2, 'all_labels')) == [],
          "no label file is written for either")
    A.session['target_labels'] = []

    # A04-6 and A04-7: a project asking about PA alone, one accepted MC mask in
    # the batch, and an OA outline beside a mask waiting for an expert ID.
    d3 = tempfile.mkdtemp(prefix='a04_edit3_')
    mc = {'id': 1, 'status': 'accepted', 'species': 'MC', 'reviewer': 'AT', 'polygon_norm': POLY}
    flag = {'id': 2, 'status': 'accepted', 'review': True, 'species': 'REVIEW', 'polygon_norm': POLY}
    third = {}
    for name, kw in (('N1.jpg', {}), ('N2.jpg', {}), ('MCX.jpg', {'masks': [mc]}),
                     ('EXP.jpg', {'masks': [dict(oa), flag]})):
        p = os.path.join(d3, name)
        Image.new('RGB', (64, 48), (1, 2, 3)).save(p)
        seg = {'image_path': name, 'image_path_abs': p, 'image_width': 64, 'image_height': 48,
               'masks': [], 'reviewed': True, 'label_outcomes': {'PA': absent()}}
        seg.update(kw)
        third[name] = seg
    A.session['segmentations'] = third
    A.session['export_dir'] = d3
    A.session['input_dir'] = d3
    A.session['class_map'] = {'PA': 0}
    A.session['target_labels'] = [{'code': 'PA'}]
    A._build_review_list()
    r3 = A.app.test_client().post('/api/export_batch')
    data3 = r3.get_json() or {}
    labels3 = sorted(os.listdir(os.path.join(d3, 'all_labels')))
    check(labels3 == ['MCX.txt', 'N1.txt', 'N2.txt'],
          f"N1 and N2 stay negatives beside the unasked MC outline, EXP is not written: {labels3}")
    check(data3.get('left_out') == {'expert_beside_outline': 1},
          f"EXP is left out, waiting for the expert: {data3.get('left_out')}")
    check(not A.session['segmentations']['EXP.jpg'].get('exported') and 'EXP.jpg' in A.session['review_files'],
          "EXP is not marked exported and stays in the queue")
    with open(os.path.join(d3, 'export_manifest.csv'), newline='') as fh:
        rows3 = {row['basename']: row for row in csv.DictReader(fh)}
    check(rows3['EXP']['outcome'] == 'left_out_expert_beside_outline' and rows3['EXP']['label_file'] == '',
          f"EXP's row says why and names no label file: {rows3['EXP']['outcome']}")
    A.session['target_labels'] = []


try:
    main()
except Exception:
    traceback.print_exc()
    _fail += 1
print(f"\n{_pass} passed, {_fail} failed")
sys.exit(1 if _fail else 0)
