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


def _content_files(d):
    """{sha256: path} of every image and label file with content under d
    (links not followed), the images-never-deleted ledger of a case. Records
    an export rewrites by design (its manifest, log, the saved store) are not
    images or labels and are not in it."""
    out = {}
    for root, _dirs, files in os.walk(d):
        for n in files:
            p = os.path.join(root, n)
            if os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) == 0:
                continue
            if not (n.endswith('.jpg') or os.path.basename(root) == 'all_labels'):
                continue
            with open(p, 'rb') as fh:
                out.setdefault(hashlib.sha256(fh.read()).hexdigest(), p)
    return out


def _gen(d):
    import _export_release as R
    return os.path.realpath(os.path.join(d, R.RELEASE_DIR, R.CURRENT))


def _integrity_fails(d):
    import check_project_integrity as cic
    proj = cic.Project(d)
    proj.exp, proj.seg_path = d, os.path.join(d, 'segmentations', 'segmentations.json')
    return [f for rule in (cic.rule_r05, cic.rule_r06, cic.rule_r07) for f in (rule(proj) or []) if f[0] == cic.FAIL]


def _restart(A, d):
    """What a restart reads: the saved record, not the memory of the killed process."""
    data = A.load_segmentations(d)
    A.session['segmentations'] = data.get('segmentations', data) if isinstance(data, dict) else {}
    A.session['review_offset'] = 0
    A._build_review_list()


def _frame_in(d, folder, name):
    p = os.path.join(d, folder, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Image.new('RGB', (64, 48), (4, 5, 6)).save(p)
    return {'image_path': name, 'image_path_abs': p, 'image_width': 64, 'image_height': 48, 'reviewed': True,
            'label_outcomes': {'PA': _absent()},
            'masks': [{'id': 1, 'status': 'accepted', 'species': 'PA', 'reviewer': 'AT', 'polygon_norm': POLY}]}


def _left_one_out(A, d, client):
    """Four images exported, POS2's file moved away, POS5 added and exported."""
    _seed(A, d, {n: _positive(d, n) for n in ('POS1.jpg', 'POS2.jpg', 'POS3.jpg', 'POS4.jpg')})
    client.post('/api/export_batch')
    os.makedirs(os.path.join(d, 'moved_away'), exist_ok=True)
    os.rename(os.path.join(d, 'pictures', 'POS2.jpg'), os.path.join(d, 'moved_away', 'POS2.jpg'))
    _add(A, d, ['POS5.jpg'])


def _put_back(d):
    os.rename(os.path.join(d, 'moved_away', 'POS2.jpg'), os.path.join(d, 'pictures', 'POS2.jpg'))


def _kill_child(A, kill_at):
    import _export_release as R

    def hook(name):
        if name == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)
    R.FAULT_HOOK = hook
    A.app.test_client().post('/api/export_batch')
    os._exit(0)


KILL_STEPS = ('publish_started', 'release_written', 'switched', 'linked', 'rotated')


def run_put_back_cases(A, check, prefix, queue_mode=None):
    """The person does what the sentence says and puts the file back, through
    the app's own export route: the export that left the image out took its
    link and label entry out of the new generation only (every file with
    content kept, the previous generation untouched), so with the file back
    every export succeeds, inside or outside the exported batch, for a folder
    larger than one batch, and after a cut at any step of the publish followed
    by a restart; the integrity checker passes on an export that left an
    image out. queue_mode(A, on) switches an app whose queue keeps exported
    frames (Edit Masks' edit mode) to the annotator queue for the batch case."""
    import _export_release as R
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        _left_one_out(A, d, client)
        old_gen = _gen(d)
        kept = _content_files(d)
        r = client.post('/api/export_batch')
        check(r.status_code == 200 and 'POS2.jpg' in (_release(d).get('left_out') or {}),
              f"put back: the export left POS2 out: {r.status_code} {(r.get_json() or {}).get('error')}")
        new_gen = _gen(d)
        check(not os.path.lexists(os.path.join(new_gen, 'all_images', 'POS2.jpg'))
              and not os.path.lexists(os.path.join(new_gen, 'all_labels', 'POS2.txt')),
              "put back: its link and label entry are out of the new generation")
        check(os.path.islink(os.path.join(old_gen, 'all_images', 'POS2.jpg'))
              and os.path.isfile(os.path.join(old_gen, 'all_labels', 'POS2.txt')),
              "put back: the previous generation still holds them")
        after = _content_files(d)
        check(set(kept) <= set(after), f"put back: no file with content was removed: {sorted(set(kept) - set(after))[:3]}")
        fails = _integrity_fails(d)
        check(not fails, f"put back: the integrity checker passes on an export that left an image out: {fails}")

        # The file put back, and the next export's batch does not hold it.
        _put_back(d)
        A.session['review_batch_size'] = 1
        _add(A, d, ['POS0.jpg'])
        r = client.post('/api/export_batch')
        data = r.get_json() or {}
        check(r.status_code == 200 and data.get('ok') and 'POS2.jpg' not in _release(d)['images'],
              f"put back: an export whose batch does not hold it succeeds: {r.status_code} {data.get('error')}")
        check((_release(d).get('left_out') or {}).get('POS2.jpg') == R.LEFT_OUT_FILE_GONE,
              f"put back: the release still records it left out until it is exported: {_release(d).get('left_out')}")
        fails = _integrity_fails(d)
        check(not fails, f"put back: and the integrity checker still passes: {fails}")
        check(os.path.islink(os.path.join(old_gen, 'all_images', 'POS2.jpg'))
              or any('POS2.jpg' in files for _r, _d, files in os.walk(os.path.join(d, '_superseded'))),
              "put back: the generation that held the link was moved aside, never deleted")
        A.session['review_batch_size'] = 20
        A.session['review_offset'] = 0
        A._build_review_list()
        r = client.post('/api/export_batch')
        rel = _release(d)
        check(r.status_code == 200 and 'POS2.jpg' in rel['images'] and not rel.get('left_out'),
              f"put back: the export that holds it publishes it again: {r.status_code} {(r.get_json() or {}).get('error')} {rel.get('left_out')}")
        check(set(kept) <= set(_content_files(d)), "put back: still no file with content removed")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "put back: fixture removed")

    # A moved folder larger than one batch comes back.
    d = tempfile.mkdtemp(prefix=prefix + 'big_')
    if queue_mode:
        queue_mode(A, True)
    try:
        client = A.app.test_client()
        segs = {f'P{i:02d}.jpg': _positive(d, f'P{i:02d}.jpg') for i in range(1, 26)}
        segs['ZKEEP.jpg'] = _frame_in(d, 'other', 'ZKEEP.jpg')
        _seed(A, d, segs)
        for _ in range(2):
            client.post('/api/export_batch')
        check(len(_release(d)['images']) == 26, f"big: 26 images exported 20 at a time: {len(_release(d)['images'])}")
        os.rename(os.path.join(d, 'pictures'), os.path.join(d, 'pictures_moved'))
        A.session['segmentations']['ZNEW.jpg'] = _frame_in(d, 'other', 'ZNEW.jpg')
        A.session['review_offset'] = 0
        A._build_review_list()
        r = client.post('/api/export_batch')
        rel = _release(d)
        check(r.status_code == 200 and len(rel.get('left_out') or {}) == 25 and sorted(rel['images']) == ['ZKEEP.jpg', 'ZNEW.jpg'],
              f"big: the folder gone, 25 are left out: {r.status_code} {(r.get_json() or {}).get('error')} {len(rel.get('left_out') or {})}")
        os.rename(os.path.join(d, 'pictures_moved'), os.path.join(d, 'pictures'))
        A.session['review_offset'] = 0
        A._build_review_list()
        codes = []
        for _ in range(2):
            r = client.post('/api/export_batch')
            codes.append((r.status_code, (r.get_json() or {}).get('error')))
        rel = _release(d)
        back = [n for n in segs if n.startswith('P') and n in rel['images']]
        check(all(c == 200 for c, _e in codes) and len(back) == 25 and not rel.get('left_out'),
              f"big: with the folder back every export succeeds and all 25 are in the release after two: {codes} {len(back)}")
    finally:
        if queue_mode:
            queue_mode(A, False)
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "big: fixture removed")

    # A cut at each step of the publish, a restart, the file put back.
    for step in KILL_STEPS:
        d = tempfile.mkdtemp(prefix=prefix + 'kill_')
        try:
            client = A.app.test_client()
            _left_one_out(A, d, client)
            ctx = multiprocessing.get_context('fork')
            p = ctx.Process(target=_kill_child, args=(A, step))
            p.start()
            p.join(120)
            _restart(A, d)
            _put_back(d)
            A._build_review_list()
            check('POS2.jpg' in A.session['review_files'],
                  f"kill at {step}: after a restart with the file back it is in the queue: {A.session['review_files']}")
            r = client.post('/api/export_batch')
            check(r.status_code == 200, f"kill at {step}: the next export succeeds: {r.status_code} {(r.get_json() or {}).get('error')}")
            check('POS2.jpg' in _release(d)['images'], f"kill at {step}: and publishes it: {sorted(_release(d)['images'])}")
            fails = _integrity_fails(d)
            check(not fails, f"kill at {step}: the integrity checker passes: {fails}")
        finally:
            shutil.rmtree(d, ignore_errors=True)

    # A hand-made label link that dangles: the sentence says what to do.
    d = tempfile.mkdtemp(prefix=prefix + 'lbl_')
    try:
        client = A.app.test_client()
        _seed(A, d, {n: _positive(d, n) for n in ('POS1.jpg', 'POS3.jpg')})
        client.post('/api/export_batch')
        lbl = os.path.join(_gen(d), 'all_labels', 'POS3.txt')
        os.unlink(lbl)
        os.symlink(os.path.join(d, 'nowhere', 'POS3.txt'), lbl)
        A.session['review_batch_size'] = 1
        _add(A, d, ['POS0.jpg'])
        r = client.post('/api/export_batch')
        err = (r.get_json() or {}).get('error') or ''
        check(r.status_code == 500 and 'POS3.txt' in err and os.path.join(d, 'nowhere', 'POS3.txt') in err
              and 'put the file back' in err and 'export again' in err,
              f"label link: the stop names the label file, where it pointed, and what to do: {r.status_code} {err!r}")
    finally:
        A.session['review_batch_size'] = 20
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "label link: fixture removed")


def run_edit_mode_put_back_case(A, check, prefix):
    """Edit Masks' edit mode keeps exported frames in its queue and always
    exports the first batch of it. A released image past the first batch,
    left out while its file was gone and then put back, is not marked
    exported, so it is put ahead of the exported frames and is in the
    release after the next export."""
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        segs = {f'P{i:02d}.jpg': _positive(d, f'P{i:02d}.jpg') for i in range(1, 26)}
        _seed(A, d, segs)
        for _ in range(2):
            client.post('/api/export_batch')
        check(len(_release(d)['images']) == 25, f"edit mode: all 25 images are released: {len(_release(d)['images'])}")
        os.makedirs(os.path.join(d, 'moved_away'))
        os.rename(os.path.join(d, 'pictures', 'P23.jpg'), os.path.join(d, 'moved_away', 'P23.jpg'))
        A.session['review_offset'] = 0
        A._build_review_list()
        check(A.session['review_files'].index('P23.jpg') >= 20, "edit mode: P23 sits past the first batch")
        r = client.post('/api/export_batch')
        check(r.status_code == 200 and 'P23.jpg' in (_release(d).get('left_out') or {}),
              f"edit mode: the export leaves P23 out: {r.status_code} {(r.get_json() or {}).get('error')}")
        os.rename(os.path.join(d, 'moved_away', 'P23.jpg'), os.path.join(d, 'pictures', 'P23.jpg'))
        A.session['review_offset'] = 0
        A._build_review_list()
        check(A.session['review_files'].index('P23.jpg') < 20,
              f"edit mode: with its file back it is ahead of the exported frames: {A.session['review_files'].index('P23.jpg')}")
        r = client.post('/api/export_batch')
        rel = _release(d)
        check(r.status_code == 200 and 'P23.jpg' in rel['images'] and not rel.get('left_out'),
              f"edit mode: P23 is in the release after the next export: {r.status_code} {(r.get_json() or {}).get('error')} {rel.get('left_out')}")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "edit mode: fixture removed")


def run_checker_contradiction_cases(A, check, prefix):
    """The integrity checker excuses a left-out image only while its frame is
    not marked exported and the release does not also name it."""
    import check_project_integrity as cic
    import _export_release as R
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        _left_one_out(A, d, client)
        client.post('/api/export_batch')
        proj = cic.Project(d)
        proj.exp, proj.seg_path = d, os.path.join(d, 'segmentations', 'segmentations.json')
        warns = [f for f in (cic.rule_r07(proj) or []) if f[0] == cic.WARN and 'POS2' in f[2]]
        check(not _integrity_fails(d) and warns and 'put the files back' in warns[0][2],
              f"checker: the honest left-out state passes with its warning: {_integrity_fails(d)} {warns}")
        seg_path = os.path.join(d, 'segmentations', 'segmentations.json')
        with open(seg_path, encoding='utf-8') as fh:
            original = fh.read()
        data = json.loads(original)
        segs = data.get('segmentations', data)
        segs['POS2.jpg']['exported'] = True
        with open(seg_path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
        fails = _integrity_fails(d)
        check(any('POS2' in f[2] and 'marked exported' in f[2] and 'left out' in f[2] for f in fails),
              f"checker: a left-out image still marked exported fails, naming it: {fails}")
        with open(seg_path, 'w', encoding='utf-8') as fh:
            fh.write(original)
        rel_path = os.path.join(_gen(d), R.RELEASE_FILE)
        with open(rel_path, encoding='utf-8') as fh:
            rel = json.load(fh)
        rel['images']['POS2.jpg'] = 'POS2.txt'
        with open(rel_path, 'w', encoding='utf-8') as fh:
            json.dump(rel, fh)
        fails = _integrity_fails(d)
        check(any('POS2' in f[2] and 'names' in f[2] and 'left out' in f[2] for f in fails),
              f"checker: a left-out record naming an image the release also names fails, naming it: {fails}")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "checker: fixture removed")


def run_edit_mode_edited_case(A, check, prefix):
    """Edit Masks' edit mode: an exported frame edited again past the first
    batch is exported again by the next export, through Edit Masks' own
    export route, without the person rebuilding the list."""
    import _export_release as R
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        _seed(A, d, {f'P{i:02d}.jpg': _positive(d, f'P{i:02d}.jpg') for i in range(1, 26)})
        for _ in range(2):
            client.post('/api/export_batch')
        check(len(_release(d)['images']) == 25, f"edited: all 25 images are released: {len(_release(d)['images'])}")
        check(A.session['review_files'].index('P23.jpg') >= 20, "edited: P23 sits past the first batch")
        with open(os.path.join(d, 'all_labels', 'P02.txt'), encoding='utf-8') as fh:
            p02_before = fh.read()
        A.session['segmentations']['P23.jpg']['masks'][0]['polygon_norm'] = [[0.5, 0.5, 0.8, 0.5, 0.8, 0.8]]
        A._mark_dirty(filename='P23.jpg')
        r = client.post('/api/export_batch')
        with open(os.path.join(_gen(d), 'all_labels', 'P23.txt'), encoding='utf-8') as fh:
            p23 = fh.read()
        check(r.status_code == 200 and p23.startswith('0 0.500000 0.500000 0.800000'),
              f"edited: the next export carries the edit of P23 into the release: {r.status_code} {(r.get_json() or {}).get('error')} {p23[:40]!r}")
        with open(os.path.join(d, 'all_labels', 'P02.txt'), encoding='utf-8') as fh:
            check(fh.read() == p02_before, "edited: a frame nobody edited keeps its label file")
        check('P23.jpg' in _release(d)['images'] and len(_release(d)['images']) == 25, "edited: the release still holds all 25")
        A._build_review_list()
        check(A.session['review_files'].index('P23.jpg') >= 20,
              f"edited: once exported again it goes back behind: {A.session['review_files'].index('P23.jpg')}")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "edited: fixture removed")


def run_edit_mode_left_out_case(A, check, prefix):
    """Edit Masks' edit mode: 21 exported frames given a mask nobody decided
    are left out of the next exports, and they never keep their place ahead
    of a frame edited after its export, so its edit still reaches the release."""
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        _seed(A, d, {f'P{i:02d}.jpg': _positive(d, f'P{i:02d}.jpg') for i in range(1, 26)})
        for _ in range(2):
            client.post('/api/export_batch')
        check(len(_release(d)['images']) == 25, f"left out: all 25 released first: {len(_release(d)['images'])}")
        for i in range(1, 22):
            fn = f'P{i:02d}.jpg'
            A.session['segmentations'][fn]['masks'].append(
                {'id': 2, 'status': 'pending', 'species': 'PA', 'polygon_norm': [[0.6, 0.6, 0.9, 0.6, 0.9, 0.9]]})
            A._mark_dirty(filename=fn)
        A.session['segmentations']['P23.jpg']['masks'][0]['polygon_norm'] = [[0.5, 0.5, 0.8, 0.5, 0.8, 0.8]]
        A._mark_dirty(filename='P23.jpg')
        for _ in range(2):
            client.post('/api/export_batch')
        rel = _release(d)
        with open(os.path.join(_gen(d), 'all_labels', 'P23.txt'), encoding='utf-8') as fh:
            p23 = fh.read()
        check(p23.startswith('0 0.500000 0.500000 0.800000'),
              f"left out: the edit of P23 reaches the release within two exports: {p23[:40]!r}")
        check(not any(f'P{i:02d}.jpg' in rel['images'] for i in range(1, 22)),
              f"left out: the 21 frames with an undecided mask are out of the release: {sorted(rel['images'])[:5]}")
        check(not any(A._edited_since_export(f'P{i:02d}.jpg', A.session['segmentations'][f'P{i:02d}.jpg'])
                      for i in range(1, 22)),
              "left out: a frame the export leaves out, with no label file published, is not edited")
        A.session['segmentations']['P05.jpg']['masks'][1]['status'] = 'accepted'
        A._mark_dirty(filename='P05.jpg')
        check(A._edited_since_export('P05.jpg', A.session['segmentations']['P05.jpg']),
              "left out: once its mask is decided the frame is edited again and goes ahead")
        client.post('/api/export_batch')
        check('P05.jpg' in _release(d)['images'], "left out: and the next export puts it back in the release")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "left out: fixture removed")


def _label(d, name):
    with open(os.path.join(_gen(d), 'all_labels', os.path.splitext(name)[0] + '.txt'), encoding='utf-8') as fh:
        return fh.read()


def run_edit_mode_never_exported_case(A, check, prefix):
    """Edit Masks' edit mode: 45 never-exported frames the export leaves out
    (more than two batches) never hold the front, so an edit made after an
    export reaches the release with the next export; frames that leave the
    release with an open question are counted in one plain line; changed
    frames past the batch are named as waiting."""
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        _seed(A, d, {f'P{i:02d}.jpg': _positive(d, f'P{i:02d}.jpg') for i in range(1, 26)})
        for _ in range(2):
            client.post('/api/export_batch')
        check(len(_release(d)['images']) == 25, f"never exported: all 25 released first: {len(_release(d)['images'])}")
        for i in range(1, 46):
            A.session['segmentations'][f'U{i:02d}.jpg'] = _frame(d, f'U{i:02d}.jpg', label_outcomes={}, reviewed=False)
        for i in range(1, 4):
            A.session['segmentations'][f'P{i:02d}.jpg']['masks'].append(
                {'id': 2, 'status': 'pending', 'species': 'PA', 'polygon_norm': [[0.6, 0.6, 0.9, 0.6, 0.9, 0.9]]})
        A.session['segmentations']['P23.jpg']['masks'][0]['polygon_norm'] = [[0.5, 0.5, 0.8, 0.5, 0.8, 0.8]]
        for fn in list(A.session['segmentations']):
            A._mark_dirty(filename=fn)
        r = client.post('/api/export_batch')
        body = r.get_json() or {}
        check(_label(d, 'P23.jpg').startswith('0 0.500000 0.500000 0.800000'),
              f"never exported: one export carries P23's edit past 45 left-out frames: {_label(d, 'P23.jpg')[:40]!r}")
        check(not any(f'P{i:02d}.jpg' in _release(d)['images'] for i in range(1, 4)),
              "never exported: the three frames given an undecided mask leave the release")
        line = body.get('withdrawn_text') or ''
        check(line.startswith('3 frames') and 'open question' in line and '\n' not in line,
              f"never exported: the answer says in one line that 3 frames with an open question left: {line!r}")
        check(not any(f'U{i:02d}.jpg' in _release(d)['images'] for i in range(1, 46))
              and all(f'U{i:02d}.jpg' in A.session['review_files'] for i in range(1, 46)),
              "never exported: the 45 unanswered frames stay out of the release and in the list")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "never exported: fixture removed")
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        client = A.app.test_client()
        _seed(A, d, {f'P{i:02d}.jpg': _positive(d, f'P{i:02d}.jpg') for i in range(1, 26)})
        for _ in range(2):
            client.post('/api/export_batch')
        for i in range(1, 23):
            A.session['segmentations'][f'P{i:02d}.jpg']['masks'][0]['polygon_norm'] = [[0.5, 0.5, 0.8, 0.5, 0.8, 0.8]]
            A._mark_dirty(filename=f'P{i:02d}.jpg')
        body = client.post('/api/export_batch').get_json() or {}
        waiting = body.get('waiting_text') or ''
        check(waiting.startswith('2 frames') and 'P21.jpg' in waiting and 'P22.jpg' in waiting,
              f"waiting: the answer names the 2 changed frames past this batch: {waiting!r}")
        body = client.post('/api/export_batch').get_json() or {}
        check(_label(d, 'P22.jpg').startswith('0 0.500000') and not body.get('waiting_text'),
              f"waiting: the next export carries them and says nothing waits: {body.get('waiting_text')!r}")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(not os.path.exists(d), "waiting: fixture removed")
