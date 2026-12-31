"""Shared cases for the two annotators' export routes under a cut (A05).

Imported by TCRMPclip_combinedAnnotate/tests/test_export_cut.py and
TCRMPclip_editMasks/tests/test_export_cut.py, which each pass their own
Flask app module, so the combined annotator and Edit Masks are held to the
same rule: an export cut at any point (an exception inside the exporter, a
failed reconcile, the process killed) leaves the last complete export
exactly as it was, marks no frame of the cut batch exported, and the next
export publishes and says in one sentence that the earlier attempt was cut.
"""
import csv
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import tempfile

from PIL import Image

AT = '2026-10-05T20:37:00-04:00'
POLY = [[0.1, 0.1, 0.4, 0.1, 0.4, 0.4]]


def _absent():
    return {'outcome': 'not_found', 'reviewed': True, 'source': 'step4test', 'reviewer': 'AT', 'at': AT}


def _frame(d, name, **kw):
    p = os.path.join(d, 'pictures', name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Image.new('RGB', (64, 48), (1, 2, 3)).save(p)
    seg = {'image_path': name, 'image_path_abs': p, 'image_width': 64, 'image_height': 48,
           'masks': [], 'reviewed': True, 'label_outcomes': {'PA': _absent()}}
    seg.update(kw)
    return seg


def _positive(d, name):
    return _frame(d, name, masks=[{'id': 1, 'status': 'accepted', 'species': 'PA', 'reviewer': 'AT',
                                   'polygon_norm': POLY}])


def _seed(A, d, segs):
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


def _add(A, d, names):
    for n in names:
        A.session['segmentations'][n] = _positive(d, n) if n.startswith('POS') else _frame(d, n)
    A.session['review_offset'] = 0
    A._build_review_list()


def _view(d):
    out = {}
    for sub in ('all_images', 'all_labels'):
        p = os.path.join(d, sub)
        for n in sorted(os.listdir(p)):
            with open(os.path.join(p, n), 'rb') as fh:
                out[sub + '/' + n] = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(d, 'export_manifest.csv'), 'rb') as fh:
        out['export_manifest.csv'] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _disk_exported(d):
    p = os.path.join(d, 'segmentations', 'segmentations.json')
    if not os.path.exists(p):
        return set()
    with open(p) as fh:
        data = json.load(fh)
    segs = data.get('segmentations', data) if isinstance(data, dict) else {}
    return {k for k, v in segs.items() if isinstance(v, dict) and v.get('exported')}


def _child(A, kill_at):
    import _export_release as R

    def hook(name):
        if name == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)
    R.FAULT_HOOK = hook
    A.app.test_client().post('/api/export_batch')
    os._exit(0)


def run_cases(A, check, prefix):
    """Run every case against the app module A; check(cond, message) records each."""
    import _export_release as R
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        _seed(A, d, {'CONF.jpg': _frame(d, 'CONF.jpg'), 'POS1.jpg': _positive(d, 'POS1.jpg')})
        client = A.app.test_client()
        r = client.post('/api/export_batch')
        data = r.get_json() or {}
        check(r.status_code == 200 and data.get('ok'), f"first export answers 200 ok: {r.status_code} {data.get('error')}")
        check(os.path.islink(os.path.join(d, 'all_labels')), "all_labels at the top is a link into the release")
        check(os.path.isfile(os.path.join(os.path.realpath(os.path.join(d, R.RELEASE_DIR, R.CURRENT)), R.RELEASE_FILE)),
              "the current generation holds release.json")
        check(not data.get('recovered'), "a first export reports nothing cut")
        before = _view(d)

        # 1. An exception inside the exporter, after part of the batch is written.
        _add(A, d, ['POS2.jpg', 'NEG2.jpg'])
        real = A.export_batch

        def half(segs, export_dir, *a, **k):
            first = dict(list(segs.items())[:1])
            real(first, export_dir, *a, **k)
            raise OSError(28, 'No space left on device')
        A.export_batch = half
        try:
            r = client.post('/api/export_batch')
        finally:
            A.export_batch = real
        data = r.get_json() or {}
        check(r.status_code == 500 and 'unchanged' in (data.get('error') or ''),
              f"a cut export answers 500 and says the last export is unchanged: {r.status_code} {data}")
        check(_view(d) == before, "the last complete export is exactly as it was")
        marked = {fn for fn, s in A.session['segmentations'].items() if s.get('exported')}
        check('POS2.jpg' not in marked and 'NEG2.jpg' not in marked,
              f"no frame of the cut batch is marked exported: {sorted(marked)}")
        check({'POS2.jpg', 'NEG2.jpg'} <= set(A.session['review_files']), "and both stay in the queue")

        # 2. A failed reconcile is a cut too.
        real_rec = A.reconcile_export

        def broken(*a, **k):
            raise AssertionError('all_images=1 != exported=2')
        A.reconcile_export = broken
        try:
            r = client.post('/api/export_batch')
        finally:
            A.reconcile_export = real_rec
        check(r.status_code == 500, f"a failed reconcile answers 500: {r.status_code}")
        check(_view(d) == before, "and the last export is still exactly as it was")

        # 3. The process killed at the last step before the switch.
        on_disk_before = _disk_exported(d)
        ctx = multiprocessing.get_context('fork')
        p = ctx.Process(target=_child, args=(A, 'release_written'))
        p.start()
        p.join(120)
        check(p.exitcode == -signal.SIGKILL, f"the child export was killed: {p.exitcode}")
        check(_view(d) == before, "killed before the switch, the last export is exactly as it was")
        check(_disk_exported(d) == on_disk_before, "and the saved record marks nothing new exported")

        # 4. The next export publishes and says, in one sentence, what happened.
        r = client.post('/api/export_batch')
        data = r.get_json() or {}
        check(r.status_code == 200 and data.get('ok'), f"the next export answers 200 ok: {r.status_code} {data.get('error')}")
        note = data.get('recovered') or ''
        check(note.count('.') == 1 and 'cut' in note and '_superseded' in note,
              f"its answer says the earlier attempt was cut and where the pieces went: {note!r}")
        with open(os.path.join(d, 'export_log.txt')) as fh:
            check(note and note in fh.read(), "the sentence is in export_log.txt")
        hold = os.path.join(d, '_superseded')
        check(os.path.isdir(hold) and any(files for _r, _d, files in os.walk(hold)),
              "the pieces were moved aside, never deleted")
        imgs = sorted(os.listdir(os.path.join(d, 'all_images')))
        check(imgs == ['CONF.jpg', 'NEG2.jpg', 'POS1.jpg', 'POS2.jpg'], f"the release holds all four frames: {imgs}")
        marked = {fn for fn, s in A.session['segmentations'].items() if s.get('exported')}
        check({'POS2.jpg', 'NEG2.jpg'} <= marked, "the published frames are marked exported")
        with open(os.path.join(d, 'export_manifest.csv'), newline='') as fh:
            rows = {row['basename']: row for row in csv.DictReader(fh)}
        check(rows.get('POS2', {}).get('outcome') == 'exported_with_masks', "the manifest names the new frames")
        v = R.training_view(d)
        check(sorted(v.names) == imgs and v.unnamed_images == [], f"Train sees exactly the release: {sorted(v.names)}")

        # 5. The integrity checker reads the release through the links and
        # finds nothing wrong with the export.
        import check_project_integrity as cic
        proj = cic.Project(d)
        proj.exp, proj.seg_path = d, os.path.join(d, 'segmentations', 'segmentations.json')
        for rule in (cic.rule_r05, cic.rule_r06, cic.rule_r07):
            fails = [f for f in (rule(proj) or []) if f[0] == cic.FAIL]
            check(not fails, f"integrity {rule.__name__} finds no fault in the published export: {fails}")
        seen = sorted((proj._label_stats or {}).keys())
        check(seen == ['CONF', 'NEG2', 'POS1', 'POS2'], f"and it read the four label files of the release: {seen}")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "fixture removed")



def _release(d):
    """The current release.json of the export at d, as written."""
    import _export_release as R
    gen = os.path.realpath(os.path.join(d, R.RELEASE_DIR, R.CURRENT))
    with open(os.path.join(gen, R.RELEASE_FILE), encoding='utf-8') as fh:
        return json.load(fh)


def _rows(d):
    with open(os.path.join(d, 'export_manifest.csv'), newline='') as fh:
        return {row['basename']: row for row in csv.DictReader(fh)}


def _link_view(d):
    """Like _view, but a link is read as where it points, so a link whose file
    has gone can be compared before and after."""
    out = {}
    for sub in ('all_images', 'all_labels'):
        p = os.path.join(d, sub)
        for n in sorted(os.listdir(p)):
            path = os.path.join(p, n)
            if os.path.islink(path):
                out[sub + '/' + n] = 'link:' + os.readlink(path)
                continue
            with open(path, 'rb') as fh:
                out[sub + '/' + n] = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(d, 'export_manifest.csv'), 'rb') as fh:
        out['export_manifest.csv'] = hashlib.sha256(fh.read()).hexdigest()
    import _export_release as R
    out['current'] = os.readlink(os.path.join(d, R.RELEASE_DIR, R.CURRENT))
    return out


def _one_sentence(text, path=''):
    words = text.replace(path, '') if path else text
    return bool(text) and (text[0].isupper() or text[0].isdigit()) and text.endswith('.') and '\n' not in text \
        and 'picture' not in words.lower() and 'frame' not in words.lower()


def run_gone_cases(A, check, prefix):
    """An image an earlier export linked whose file has gone, through the app's
    own export route: the export says it on the page (count, first name, what
    to do), release.json records it left out with reason file_gone, its
    manifest row reads image_missing, its exported mark is cleared so it
    returns to the queue once its file is back; a publish that would leave no
    image where the last release had some is refused and changes nothing."""
    import _export_release as R
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        names = ['POS1.jpg', 'POS2.jpg', 'POS3.jpg', 'POS4.jpg']
        _seed(A, d, {n: _positive(d, n) for n in names})
        client = A.app.test_client()
        r = client.post('/api/export_batch')
        check(r.status_code == 200 and len(_release(d)['images']) == 4,
              f"gone: the first export publishes four images: {r.status_code} {(r.get_json() or {}).get('error')}")
        moved = os.path.join(d, 'moved_away')
        os.makedirs(moved)
        os.rename(os.path.join(d, 'pictures', 'POS2.jpg'), os.path.join(moved, 'POS2.jpg'))
        _add(A, d, ['POS5.jpg'])
        r = client.post('/api/export_batch')
        data = r.get_json() or {}
        said = data.get('files_gone_sentence') or ''
        check(r.status_code == 200 and data.get('ok'), f"gone: the next export answers 200: {r.status_code} {data.get('error')}")
        check(_one_sentence(said, os.path.join(d, 'pictures', 'POS2.jpg')) and said.startswith('1 image') and 'POS2.jpg' in said
              and os.path.join(d, 'pictures', 'POS2.jpg') in said and 'back' in said,
              f"gone: the page is told the count, the first name, where it was and what to do: {said!r}")
        rel = _release(d)
        check(rel.get('left_out') == {'POS2.jpg': R.LEFT_OUT_FILE_GONE} and 'POS2.jpg' not in rel['images']
              and 'POS5.jpg' in rel['images'],
              f"gone: release.json records it left out with reason file_gone: {rel.get('left_out')} {sorted(rel['images'])}")
        row = _rows(d).get('POS2', {})
        check(row.get('outcome') == 'image_missing' and not row.get('image_file') and not row.get('label_file'),
              f"gone: its manifest row reads image_missing: {row}")
        seg = A.session['segmentations']['POS2.jpg']
        check(not seg.get('exported') and seg.get('image_missing_at'), f"gone: its exported mark is cleared: {seg.get('exported')}")
        check('POS2.jpg' not in _disk_exported(d), "gone: and the saved record no longer marks it exported")
        with open(os.path.join(d, 'export_log.txt'), encoding='utf-8') as fh:
            check('POS2.jpg' in fh.read(), "gone: the export log names it")
        os.rename(os.path.join(moved, 'POS2.jpg'), os.path.join(d, 'pictures', 'POS2.jpg'))
        A.session['review_offset'] = 0
        A._build_review_list()
        check('POS2.jpg' in A.session['review_files'], f"gone: with its file back it returns to the queue: {A.session['review_files']}")
        r = client.post('/api/export_batch')
        data = r.get_json() or {}
        rel = _release(d)
        check(r.status_code == 200 and 'POS2.jpg' in rel['images'] and not rel.get('left_out')
              and not data.get('files_gone_sentence'),
              f"gone: the next export publishes it again and says nothing more: {r.status_code} {data.get('error')} {rel.get('left_out')}")
        check(A.session['segmentations']['POS2.jpg'].get('exported'), "gone: and marks it exported again")

        # The whole image folder moved: no image would be left.
        before = _link_view(d)
        _add(A, d, ['POS6.jpg'])
        os.rename(os.path.join(d, 'pictures'), os.path.join(d, 'pictures_moved'))
        marked = {fn for fn, s in A.session['segmentations'].items() if s.get('exported')}
        r = client.post('/api/export_batch')
        data = r.get_json() or {}
        err = data.get('error') or ''
        check(r.status_code == 500 and 'image folder cannot be found' in err
              and os.path.join(d, 'pictures') in err and 'back' in err and 'unchanged' in err,
              f"folder gone: a publish that would leave no image is refused, naming the cause and the fix: {r.status_code} {err!r}")
        check(_link_view(d) == before, "folder gone: the last release is exactly as it was")
        check({fn for fn, s in A.session['segmentations'].items() if s.get('exported')} == marked,
              "folder gone: and no exported mark changes")
        os.rename(os.path.join(d, 'pictures_moved'), os.path.join(d, 'pictures'))
        r = client.post('/api/export_batch')
        check(r.status_code == 200 and len(_release(d)['images']) == 6,
              f"folder gone: with the folder back the next export publishes all six: {r.status_code} {(r.get_json() or {}).get('error')}")
        tpl_path = os.path.join(os.path.dirname(os.path.abspath(A.__file__)), 'templates', 'index.html')
        with open(tpl_path, encoding='utf-8') as fh:
            tpl = fh.read()
        at = tpl.find('async function doExport()')
        body = tpl[at:tpl.find('\n}\n', at)]
        check("setStatus(data.error || 'Export failed')" in body,
              "page: a stopped export shows its sentence, not only 'Export failed'")
        check('data.files_gone_sentence' in body and 'gone.appendChild(document.createTextNode(part))' in body,
              "page: the gone-image sentence is shown on the export result, set as text")
        check('(data.files_gone || []).length' in body,
              "page: and the generic missing-image line counts only the other missing images")
        check('frame(s)' not in body, "page: the export result says image, never frame(s)")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "gone: fixture removed")
