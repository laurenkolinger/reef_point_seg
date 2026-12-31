# CA/tests/test_explicit_negatives.py
"""A frame is exported as a negative only when a person recorded it absent.

Mandatory regression case "Conflicting label decisions" (A04): missing,
pending and unanswered frames never become confirmed negatives, an export
says how many frames it left out and why, by reason, in its summary, its log
line, its EML description and its manifest rows, and a frame it left out
stays in the review queue. The label ledger writes an absent answer only for
a frame a person reviewed.

Run with env/bin/python, no graphics card (the SAM engine is never loaded).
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

import copy
import csv
import json
import os
import sys
import tempfile
import traceback

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'src'))
os.environ.setdefault('TCRMP_TARGET_SPECIES', 'PA')
os.environ.setdefault('TCRMP_MANUAL_ANNOTATE', '1')
os.environ.setdefault('TCRMP_REVIEW_BATCH_SIZE', '20')

import export_yolo as EY  # noqa: E402
import provenance as PV  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
from _reefreview import negatives as NEG  # noqa: E402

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


def absent(reviewer='AT', at=AT):
    return {'outcome': 'not_found', 'reviewed': True, 'source': 'step4test',
            'reviewer': reviewer, 'at': at}


def img(d, name):
    p = os.path.join(d, name)
    Image.new('RGB', (64, 48), (1, 2, 3)).save(p)
    return p


def frames(d):
    """One frame per case, each with a real picture file."""
    def f(name, **kw):
        seg = {'image_path': name, 'image_path_abs': img(d, name), 'image_width': 64,
               'image_height': 48, 'masks': [], 'reviewed': True,
               'label_outcomes': {'PA': absent()}}
        seg.update(kw)
        return seg
    return {
        'CONF.jpg': f('CONF.jpg'),
        'OCT.jpg': f('OCT.jpg', reviewed=False, exported=False),
        'OLD.jpg': f('OLD.jpg', label_outcomes=None),
        'PEND.jpg': f('PEND.jpg', masks=[{'id': 1, 'status': 'pending', 'species': 'PA',
                                          'polygon_norm': POLY}]),
        'UNLAB.jpg': f('UNLAB.jpg', masks=[{'id': 1, 'status': 'accepted', 'species': '',
                                            'polygon_norm': POLY}]),
        'UNSIGNED.jpg': f('UNSIGNED.jpg', label_outcomes={'PA': absent(reviewer='')}),
        'CONFL.jpg': f('CONFL.jpg', label_outcomes={'PA': dict(absent(), outcome='found_manual')}),
        'REV.jpg': f('REV.jpg', masks=[{'id': 1, 'status': 'accepted', 'review': True,
                                        'species': 'REVIEW', 'polygon_norm': POLY}]),
        'BAD.jpg': f('BAD.jpg', masks='not a list'),
        'POS.jpg': f('POS.jpg', masks=[{'id': 1, 'status': 'accepted', 'species': 'PA',
                                        'reviewer': 'AT', 'polygon_norm': POLY}]),
    }


EXPECT_LEFT = {'unanswered': 2, 'pending': 1, 'awaiting_expert': 1, 'unlabelled': 1,
               'unsigned': 1, 'conflicting': 1, 'unreadable': 1}


def section(t):
    print(f"\n{t}")


def test_export_batch():
    section("1. export_batch writes an empty label file only for a confirmed negative")
    d = tempfile.mkdtemp(prefix='a04_exp_')
    out = os.path.join(d, 'out')
    segs = frames(d)
    before = copy.deepcopy({k: v for k, v in segs.items()})
    stats = EY.export_batch(segs, out, {}, symlink=False, reviewer='AT')
    labels = sorted(os.listdir(os.path.join(out, 'all_labels')))
    images = sorted(os.listdir(os.path.join(out, 'all_images')))
    check(labels == ['CONF.txt', 'POS.txt'], f"label files only for CONF and POS: {labels}")
    check(images == ['CONF.jpg', 'POS.jpg'], f"pictures only for CONF and POS: {images}")
    with open(os.path.join(out, 'all_labels', 'CONF.txt')) as fh:
        check(fh.read() == '', "CONF's label file is empty (the confirmed negative)")
    check(stats.get('exported_empty') == 1, f"one negative counted: {stats.get('exported_empty')}")
    check(stats.get('exported_images') == 2, f"two pictures exported: {stats.get('exported_images')}")
    check(stats.get('left_out') == EXPECT_LEFT, f"left out by reason: {stats.get('left_out')}")
    check(stats.get('left_out_total') == 8, f"eight frames left out: {stats.get('left_out_total')}")
    check(stats.get('review_only_skipped') == 1, "the review-only count still counts REV")
    check(stats.get('blocked_unlabeled') == 1, "the blocked count still counts UNLAB's mask")
    check('left out' in (stats.get('left_out_text') or ''), f"a plain sentence: {stats.get('left_out_text')}")
    check(stats.get('left_out_heading', '').startswith('8 frames left out')
          and len(stats.get('left_out_lines') or []) == len(stats.get('left_out') or {}),
          f"a heading and one line per reason for the summary on screen: {stats.get('left_out_lines')}")
    log_line = open(os.path.join(out, 'export_log.txt')).read().strip().splitlines()[-1]
    check('8 left out' in log_line and 'unanswered 2' in log_line,
          f"the export log line names the left-out counts: {log_line}")
    eml = os.path.join(out, 'eml.xml')
    eml_text = open(eml).read() if os.path.exists(eml) else ''
    check('8 frames left out' in eml_text, "the EML sidecar's description names the left-out frames")
    for k in ('OCT.jpg', 'OLD.jpg', 'PEND.jpg', 'UNSIGNED.jpg', 'CONFL.jpg'):
        check(segs[k].get('label_outcomes') == before[k].get('label_outcomes')
              and segs[k].get('reviewed') == before[k].get('reviewed'),
              f"{k}'s record is not rewritten by the export")

    section("2. hostile and malformed frame records")
    d2 = tempfile.mkdtemp(prefix='a04_bad_')
    out2 = os.path.join(d2, 'out')
    p = img(d2, 'X.jpg')
    hostile = {'STR.jpg': 'not a frame', 'NUM.jpg': 7,
               'NOLIST.jpg': {'image_path_abs': p, 'masks': {'a': 1}, 'reviewed': True},
               'LO.jpg': {'image_path_abs': p, 'masks': [], 'reviewed': True,
                          'label_outcomes': ['PA']}}
    try:
        st = EY.export_batch(hostile, out2, {}, symlink=False)
        check(st.get('left_out', {}).get('unreadable') == 4, f"four unreadable frames: {st.get('left_out')}")
        check(os.listdir(os.path.join(out2, 'all_labels')) == [], "no label file for any of them")
    except Exception as e:
        check(False, f"hostile records do not crash the export: {e!r}")

    section("3. a label set change does not make an old absent answer count for a new label")
    d3 = tempfile.mkdtemp(prefix='a04_ls_')
    out3 = os.path.join(d3, 'out')
    seg = {'image_path_abs': img(d3, 'L.jpg'), 'image_width': 64, 'image_height': 48,
           'masks': [], 'reviewed': True, 'label_outcomes': {}}
    st = EY.export_batch({'L.jpg': seg}, out3, {'PA': 0, 'MC': 1}, symlink=False)
    check(st.get('exported_empty') == 0 and st.get('left_out') == {'unanswered': 1},
          f"a reviewed frame with no absent answer on record is unanswered: {st.get('left_out')}")


def test_ledger_outcomes():
    section("4. the label ledger writes an absent answer only for a frame a person reviewed")
    targets = ['PA']
    unreviewed = {'masks': [], 'reviewed': False}
    out = PV.compute_label_outcomes(unreviewed, targets, 'step4test', reviewer='AT')
    check('PA' not in out, f"an unreviewed frame gets no absent answer at export: {out}")
    noflag = {'masks': []}
    check('PA' not in PV.compute_label_outcomes(noflag, targets, 'step4test', reviewer='AT'),
          "a frame with no review flag gets none")
    reviewed = {'masks': [], 'reviewed': True}
    out = PV.compute_label_outcomes(reviewed, targets, 'step4test', reviewer='AT')
    check(out.get('PA', {}).get('outcome') == 'not_found' and out['PA'].get('reviewer') == 'AT',
          f"a reviewed empty frame records PA absent with AT: {out}")
    pend = {'masks': [{'status': 'pending', 'species': 'PA'}], 'reviewed': True}
    check('PA' not in PV.compute_label_outcomes(pend, targets, 'step4test', reviewer='AT'),
          "a pending PA mask: no absent answer for PA")
    blank = {'masks': [{'status': 'pending', 'species': ''}], 'reviewed': True}
    check('PA' not in PV.compute_label_outcomes(blank, targets, 'step4test', reviewer='AT'),
          "a pending mask with no label: no absent answer for PA")
    acc_blank = {'masks': [{'status': 'accepted', 'species': ''}], 'reviewed': True}
    check('PA' not in PV.compute_label_outcomes(acc_blank, targets, 'step4test', reviewer='AT'),
          "an accepted mask with no label: no absent answer for PA")
    other = {'masks': [{'status': 'pending', 'species': 'MC'}], 'reviewed': True}
    check(PV.compute_label_outcomes(other, targets, 'step4test', reviewer='AT').get('PA', {}).get('outcome')
          == 'not_found', "a pending MC mask does not hold back PA's absent answer")
    found = {'masks': [{'status': 'accepted', 'species': 'PA', 'source_type': 'manual_click'}],
             'reviewed': False}
    check(PV.compute_label_outcomes(found, targets, 'step4test').get('PA', {}).get('outcome')
          == 'found_manual', "a found outcome is unchanged by the rule")
    rev = {'masks': [{'status': 'accepted', 'species': 'REVIEW', 'review': True,
                      'reviews': [{'code': 'PA', 'reviewer': 'AT'}]}], 'reviewed': True}
    check(PV.compute_label_outcomes(rev, targets, 'step4test').get('PA', {}).get('outcome')
          == 'pending_expert', "pending_expert is unchanged by the rule")


def _seed_app(app, d, segs):
    app.session['export_dir'] = d
    app.session['input_dir'] = d
    app.session['segmentations'] = segs
    app.session['class_map'] = {}
    app.session['review_batch_size'] = 20
    app.session['shuffle'] = False
    app.session['configured'] = True
    app.session['phase'] = 'review'
    app.session['contacts'] = []
    app.session['reviewer'] = 'AT'
    app._build_review_list()


def test_export_route():
    section("5. the export route: a left-out frame stays in the queue and its manifest row names why")
    import app
    d = tempfile.mkdtemp(prefix='a04_route_')
    segs = frames(d)
    segs.pop('BAD.jpg')
    _seed_app(app, d, segs)
    client = app.app.test_client()
    r = client.post('/api/export_batch')
    data = r.get_json() or {}
    check(r.status_code == 200 and data.get('ok'), f"export answers 200 ok: {r.status_code} {data.get('error')}")
    want = dict(EXPECT_LEFT)
    want.pop('unreadable')
    check(data.get('left_out') == want, f"the answer counts the left-out frames by reason: {data.get('left_out')}")
    check('left out' in (data.get('left_out_text') or ''), "the answer carries the plain sentence")
    exported = sorted(fn for fn, s in app.session['segmentations'].items() if s.get('exported'))
    check(exported == ['CONF.jpg', 'POS.jpg', 'REV.jpg'],
          f"only CONF, POS and the review-only REV (as before) are marked exported: {exported}")
    queue = sorted(app.session['review_files'])
    check(queue == sorted(['OCT.jpg', 'OLD.jpg', 'PEND.jpg', 'UNLAB.jpg', 'UNSIGNED.jpg',
                           'CONFL.jpg']),
          f"every left-out frame stays in the review queue: {queue}")
    with open(os.path.join(d, 'export_manifest.csv'), newline='') as fh:
        rows = {row['basename']: row for row in csv.DictReader(fh)}
    check(rows.get('CONF', {}).get('outcome') == 'exported_empty', "CONF's row says exported_empty")
    check(rows.get('OCT', {}).get('outcome') == 'left_out_unanswered', f"OCT's row says why: {rows.get('OCT')}")
    check(rows.get('PEND', {}).get('outcome') == 'left_out_pending', "PEND's row says pending")
    check(rows.get('UNSIGNED', {}).get('outcome') == 'left_out_unsigned', "UNSIGNED's row says unsigned")
    check(rows.get('CONFL', {}).get('outcome') == 'left_out_conflicting', "CONFL's row says conflicting")
    check(rows.get('UNLAB', {}).get('outcome') == 'left_out_unlabelled', "UNLAB's row says unlabelled")
    check(rows.get('REV', {}).get('outcome') == 'review_only', "REV keeps its review_only row")
    check(all(rows[k]['label_file'] == '' and rows[k]['image_file'] == ''
              for k in ('OCT', 'PEND', 'UNSIGNED', 'CONFL', 'UNLAB')),
          "a left-out row names no label file and no picture")
    oct_seg = app.session['segmentations']['OCT.jpg']
    check(oct_seg.get('label_outcomes') == {'PA': absent()},
          "the October-shape frame's stored record is not rewritten by the export")

    section("6. once a person reviews a left-out frame, the next export takes it as a negative")
    seg = app.session['segmentations']['OCT.jpg']
    # Open the frame the way the page does. Where the annotator binds a save
    # to the decoded picture and the revision it was loaded from (A03), the
    # GET carries both and the save sends them back; elsewhere none is sent.
    opened = client.get('/api/image/OCT.jpg').get_json() or {}
    bind = {h: opened[k] for h, k in (('X-Annotator-Image', 'image_id'), ('X-Annotator-Revision', 'revision'))
            if opened.get(k)}
    r = client.put('/api/image/OCT.jpg/masks', json={'masks': {}}, headers=bind)
    check(r.status_code == 200, f"the person's save of OCT answers 200: {r.status_code}")
    check(seg.get('reviewed') is True and seg.get('label_outcomes', {}).get('PA', {}).get('reviewer') == 'AT',
          "the save records PA absent by AT")
    app.session['review_files'] = ['OCT.jpg']
    app.session['review_offset'] = 0
    r = client.post('/api/export_batch')
    data = r.get_json() or {}
    check(data.get('exported_empty') == 1 and not data.get('left_out'),
          f"the reviewed frame exports as a confirmed negative: {data.get('exported_empty')} {data.get('left_out')}")


def test_export_labels_and_open_frames():
    """A04-1 and A04-3: an empty label file only when every label of the
    export is answered absent on the frame; a frame with an outline and an
    undecided mask of an export label stays out as pending."""
    section("8. every label of the export answered absent, and no undecided mask beside an outline")
    d = tempfile.mkdtemp(prefix='a04_labels_')
    out = os.path.join(d, 'out')

    def f(name, **kw):
        seg = {'image_path': name, 'image_path_abs': img(d, name), 'image_width': 64,
               'image_height': 48, 'masks': [], 'reviewed': True,
               'label_outcomes': {'PA': absent()}}
        seg.update(kw)
        return seg

    oa = {'id': 1, 'status': 'accepted', 'species': 'OA', 'reviewer': 'AT', 'polygon_norm': POLY}
    segs = {
        'XX.jpg': f('XX.jpg', label_outcomes={'XX': absent()}),
        'PAONLY.jpg': f('PAONLY.jpg'),
        'BOTH.jpg': f('BOTH.jpg', label_outcomes={'PA': absent(), 'OA': absent()}),
        'M1.jpg': f('M1.jpg', masks=[oa, {'id': 2, 'status': 'pending', 'species': 'PA', 'polygon_norm': POLY}]),
        'M2.jpg': f('M2.jpg', masks=[oa, {'id': 2, 'status': 'pending', 'species': '', 'polygon_norm': POLY}]),
        'M3.jpg': f('M3.jpg', masks=[oa, {'id': 2, 'status': 'pending', 'species': 'ZZ', 'polygon_norm': POLY}]),
    }
    st = EY.export_batch(segs, out, {'PA': 0, 'OA': 1}, symlink=False, reviewer='AT', labels=['PA', 'OA'])
    written = sorted(os.listdir(os.path.join(out, 'all_labels')))
    check(written == ['BOTH.txt', 'M3.txt'],
          f"label files only for BOTH (PA and OA absent) and M3 (its open mask is no export label): {written}")
    check(st.get('exported_empty') == 1, f"one negative, BOTH: {st.get('exported_empty')}")
    check(st.get('left_out') == {'unanswered': 2, 'pending': 2},
          f"XX and PAONLY unanswered, M1 and M2 pending: {st.get('left_out')}")
    check(set(st.get('left_out_frames') or {}) == {'XX.jpg', 'PAONLY.jpg', 'M1.jpg', 'M2.jpg'},
          f"the left-out frames are named: {sorted(st.get('left_out_frames') or {})}")

    out2 = os.path.join(d, 'out2')
    seg = {'PA.jpg': f('PA.jpg')}
    st2 = EY.export_batch(seg, out2, {}, symlink=False, labels=['PA', 'OA'])
    check(st2.get('exported_empty') == 0 and st2.get('left_out') == {'unanswered': 1},
          f"a label added to the set after the review makes the old frame unanswered, not a negative: {st2.get('left_out')}")
    out3 = os.path.join(d, 'out3')
    st3 = EY.export_batch({'N.jpg': f('N.jpg')}, out3, {}, symlink=False)
    check(st3.get('exported_empty') == 0 and st3.get('left_out') == {'unanswered': 1},
          f"an export that names no label confirms no negative: {st3.get('left_out')}")


def test_unasked_label_and_expert_flag_beside_outline():
    """A04-6: one accepted mask of a label the project does not ask about
    never turns the project's signed negatives into unanswered frames; the
    rule runs over the export's labels only, in this batch and the next.
    A04-7: an outline beside a mask waiting for an expert ID is left out,
    counted and named, and stays in the queue."""
    section("9. a project asking PA and OA, one accepted MC mask, and an outline beside an expert flag")
    d = tempfile.mkdtemp(prefix='a04_unasked_')
    out = os.path.join(d, 'out')

    def f(name, **kw):
        seg = {'image_path': name, 'image_path_abs': img(d, name), 'image_width': 64,
               'image_height': 48, 'masks': [], 'reviewed': True,
               'label_outcomes': {'PA': absent(), 'OA': absent()}}
        seg.update(kw)
        return seg

    mc = {'id': 1, 'status': 'accepted', 'species': 'MC', 'reviewer': 'AT', 'polygon_norm': POLY}
    oa = {'id': 1, 'status': 'accepted', 'species': 'OA', 'reviewer': 'AT', 'polygon_norm': POLY}
    flag = {'id': 2, 'status': 'accepted', 'review': True, 'species': 'REVIEW', 'polygon_norm': POLY}
    segs = {
        'N1.jpg': f('N1.jpg'),
        'N2.jpg': f('N2.jpg'),
        'MC.jpg': f('MC.jpg', masks=[mc],
                    label_outcomes={'PA': absent(), 'OA': absent(), 'MC': dict(absent(), outcome='found_manual')}),
        'EXP.jpg': f('EXP.jpg', masks=[oa, flag]),
    }
    st = EY.export_batch(segs, out, {'PA': 0, 'OA': 1}, symlink=False, reviewer='AT', labels=['PA', 'OA'])
    written = sorted(os.listdir(os.path.join(out, 'all_labels')))
    check(written == ['MC.txt', 'N1.txt', 'N2.txt'],
          f"N1 and N2 are negatives beside the MC outline; EXP is not written: {written}")
    check(st.get('exported_empty') == 2, f"two negatives, N1 and N2: {st.get('exported_empty')}")
    ebo = getattr(NEG, 'EXPERT_BESIDE_OUTLINE', 'expert_beside_outline')
    check(st.get('left_out') == {ebo: 1} and (st.get('left_out_frames') or {}) == {'EXP.jpg': ebo},
          f"EXP is left out, waiting for the expert: {st.get('left_out')} {st.get('left_out_frames')}")
    lines = st.get('left_out_lines') or []
    check(len(lines) == 1 and 'expert' in lines[0] and ': ' in lines[0],
          f"its line names the reason and how it is settled: {lines}")

    out2 = os.path.join(d, 'out2')
    st2 = EY.export_batch({'N3.jpg': f('N3.jpg')}, out2, {'PA': 0, 'OA': 1, 'MC': 2}, symlink=False,
                          reviewer='AT', labels=['PA', 'OA'])
    check(st2.get('exported_empty') == 1 and not st2.get('left_out'),
          f"a later batch whose class map holds MC still writes the signed negative: {st2.get('left_out')}")


def test_left_out_frame_withdraws_its_earlier_export():
    """A frame exported before and left out on a later export (sent back for
    review, then still undecided) leaves the training set: its earlier label
    file and image move into the export's _superseded folder, unchanged, so
    an old empty label file never trains as a negative and nothing is
    deleted. A frame never exported before moves nothing."""
    section("10. a frame exported before, left out on the next export")
    d = tempfile.mkdtemp(prefix='a04_withdraw_')
    out = os.path.join(d, 'out')
    os.makedirs(os.path.join(out, 'all_labels'))
    os.makedirs(os.path.join(out, 'all_images'))
    old_label = os.path.join(out, 'all_labels', 'R.txt')
    with open(old_label, 'w') as fh:
        fh.write('')
    old_image = os.path.join(out, 'all_images', 'R.jpg')
    Image.new('RGB', (8, 8), (1, 2, 3)).save(old_image)
    blank = {'id': 0, 'status': 'pending', 'species': '', 'reviewer': 'AT', 'polygon_norm': POLY}
    pa = {'id': 1, 'status': 'accepted', 'species': 'PA', 'reviewer': 'AT', 'polygon_norm': POLY}
    segs = {
        'R.jpg': {'image_path': 'R.jpg', 'image_path_abs': img(d, 'R.jpg'), 'image_width': 64,
                  'image_height': 48, 'masks': [blank, pa], 'reviewed': True},
        'U.jpg': {'image_path': 'U.jpg', 'image_path_abs': img(d, 'U.jpg'), 'image_width': 64,
                  'image_height': 48, 'masks': [], 'reviewed': True},
    }
    st = EY.export_batch(segs, out, {'PA': 0}, symlink=False, reviewer='AT', labels=['PA'])
    check((st.get('left_out_frames') or {}) == {'R.jpg': NEG.PENDING, 'U.jpg': NEG.UNANSWERED},
          f"R waits on its blank outline, U has no answer: {st.get('left_out_frames')}")
    check(sorted(os.listdir(os.path.join(out, 'all_labels'))) == []
          and sorted(os.listdir(os.path.join(out, 'all_images'))) == [],
          f"R's earlier label file and image left the training set: "
          f"{os.listdir(os.path.join(out, 'all_labels'))} {os.listdir(os.path.join(out, 'all_images'))}")
    held = []
    for root, _dirs, files in os.walk(os.path.join(out, '_superseded')):
        held += [os.path.relpath(os.path.join(root, n), out).split(os.sep, 2)[2] for n in files]
    check(sorted(held) == [os.path.join('all_images', 'R.jpg'), os.path.join('all_labels', 'R.txt')],
          f"both moved into _superseded/<time>/, nothing for U: {sorted(held)}")
    check(st.get('withdrawn') == 1, f"the stats count one withdrawn frame: {st.get('withdrawn')}")


def test_summary_line_in_both_pages():
    """Both annotators' export summary shows the left-out sentence (markup
    only: the line is rendered by doExport from the route's answer)."""
    section("7. the export summary of both annotators names the frames left out")
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ('TCRMPclip_combinedAnnotate', 'TCRMPclip_editMasks'):
        page = os.path.join(here, '..', '..', name, 'src', 'templates', 'index.html')
        src = open(page, encoding='utf-8').read()
        start = src.find('async function doExport(')
        body = src[start:src.find('\n}\n', start)] if start >= 0 else ''
        check('data.left_out_total' in body and 'data.left_out_heading' in body
              and "(data.left_out_lines || []).join('<br>')" in body
              and 'They stay in the queue.' in body,
              f"{name}: doExport shows the heading, one line per reason, and says the frames stay in the queue")


for fn in (test_export_batch, test_ledger_outcomes, test_export_route, test_export_labels_and_open_frames,
           test_unasked_label_and_expert_flag_beside_outline, test_left_out_frame_withdraws_its_earlier_export,
           test_summary_line_in_both_pages):
    try:
        fn()
    except Exception:
        traceback.print_exc()
        _fail += 1
        print(f"  FAIL {fn.__name__} raised")

print(f"\n{_pass} passed, {_fail} failed")
sys.exit(1 if _fail else 0)
