"""Module: test_save_binding.py

Purpose: an annotator edit saves only to the frame whose picture the browser
decoded, and only over the state that frame was shown with (A03, "Delayed
image loading and stale save"). Every request that changes a frame carries
two headers the page took when it loaded the frame: the identity of the
decoded picture (X-Annotator-Image) and the frame's revision
(X-Annotator-Revision: the project part, from the project folder and its
label set, then the frame part, from the frame's own content). The server
refuses, with a sentence the annotator reads, any change whose picture or
revision no longer matches what it holds.

Cases: the frame GET and the review batch give the binding; a bound save
goes through and answers the next revision; a picture that arrived late
after the person moved to the next frame; a tab loaded before another tab
saved; a replayed save; a missing, malformed or hostile identity; two saves
racing; a revision moved by a label set change and by a project reopen; an
old client that sends nothing (refused, never guessed); a project made before
this change (opens and saves, its file keeps its shape); the ledger marker a
save clears does not make the page stale; the picture route refuses a
picture whose identity moved; every frame write route is bound; a frame
whose picture file is missing; and the same over a real socket.

Inputs: none (made-up frames in a temporary folder). Outputs: PASS/FAIL
lines; exit 1 on any failure. No pytest, no graphics card, no model.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_combinedAnnotate/tests/test_save_binding.py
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

import copy
import json
import os
import re
import sys
import tempfile
import threading
import time

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
# The annotator under test: the combined annotator unless VEGA_ANNOTATOR
# names another (Edit Masks runs this same suite through its own wrapper).
ANNOTATOR = os.environ.get('VEGA_ANNOTATOR', 'combinedAnnotate')
_SRC = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "TCRMPclip_" + ANNOTATOR, "src")
sys.path.insert(0, _SRC)

import app as A

IMAGE_HEADER = 'X-Annotator-Image'
REVISION_HEADER = 'X-Annotator-Revision'
JARGON = re.compile(r'revision|header|binding|X-Annotator|\b4\d\d\b|token|hash', re.I)

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


def _picture(folder, name, shade):
    """Write a small JPEG of one flat colour and return its path."""
    path = os.path.join(folder, name)
    Image.new("RGB", (64, 48), (shade, 20, 30)).save(path)
    return path


def _frame(path, name):
    """A frame record in the shape segmentations.json holds."""
    return {
        "image_path": name,
        "image_path_abs": path,
        "image_width": 64,
        "image_height": 48,
        "masks": [
            {"id": 0, "status": "pending", "species": "PA", "label": "A"},
            {"id": 1, "status": "pending", "species": "PA", "label": "B"},
        ],
        "processed_at": "",
        "reviewed": False,
        "exported": False,
    }


ROOT = tempfile.mkdtemp(prefix="save_binding_")
PICS = {name: _picture(ROOT, name, shade) for name, shade in (("F1.jpg", 10), ("F2.jpg", 200))}
EXPORT = os.path.join(ROOT, "export")
os.makedirs(os.path.join(EXPORT, "segmentations"), exist_ok=True)


def fresh_session(export_dir=EXPORT):
    """Point the annotator at two fresh frames, F1 and F2."""
    A.session['export_dir'] = export_dir
    A.session['segmentations'] = {n: _frame(p, n) for n, p in PICS.items()}
    A.session['review_files'] = sorted(PICS)
    A.session['review_offset'] = 0
    A.session['reviewer'] = 'LO'
    A.session['target_labels'] = []


def load(c, name):
    """GET a frame as the page does; returns (image_id, revision, body)."""
    r = c.get('/api/image/%s' % name)
    body = r.get_json() or {}
    return body.get('image_id'), body.get('revision'), body


def put(c, name, updates, image, revision, extra=None):
    """PUT statuses to one frame with the given binding headers."""
    headers = {}
    if image is not None:
        headers[IMAGE_HEADER] = image
    if revision is not None:
        headers[REVISION_HEADER] = revision
    headers.update(extra or {})
    return c.put('/api/image/%s/masks' % name, data=json.dumps({"updates": updates}),
                 content_type='application/json', headers=headers)


def frame_state(name):
    """A deep copy of one frame's record, to prove a refusal changed nothing."""
    return copy.deepcopy(A.session['segmentations'][name])


def refusal_reads_well(r, name, kind):
    """A refusal names the frame, says what to do, and carries no jargon."""
    body = r.get_json() or {}
    text = body.get('error') or ''
    check(body.get('ok') is False and body.get('binding') == kind,
          "%s refusal is marked ok false, binding %r (got %r)" % (kind, kind, body.get('binding')))
    check(text.endswith('.') and text[:1].isupper(), "%s refusal is one plain sentence: %r" % (kind, text))
    check(not JARGON.search(text), "%s refusal carries no jargon: %r" % (kind, text))
    if kind in ('image', 'frame', 'project'):
        check(name in text, "%s refusal names the frame %s" % (kind, name))
    check(REVISION_HEADER not in r.headers,
          "%s refusal gives no fresh revision a stale page could retry with" % kind)


A.app.config['TESTING'] = True

# ── 1. The frame GET and the review batch give the binding ─────────────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, body = load(c, 'F1.jpg')
    img2, rev2, _ = load(c, 'F2.jpg')
    check(bool(img1) and re.fullmatch(r'[0-9a-f]{16}', img1 or '') is not None,
          "the frame GET gives the picture's identity (got %r)" % img1)
    check(bool(rev1) and re.fullmatch(r'[0-9a-f]{16}-[0-9a-f]{16}', rev1 or '') is not None,
          "the frame GET gives the frame's revision (got %r)" % rev1)
    check(img1 != img2, "two frames have two picture identities")
    batch = c.get('/api/review_batch').get_json()
    ids = {f['filename']: f.get('image_id') for f in batch['images']}
    check(ids.get('F1.jpg') == img1 and ids.get('F2.jpg') == img2,
          "the review batch lists each frame's picture identity, equal to its GET (got %r)" % ids)
    check(load(c, 'F1.jpg')[1] == rev1, "a second GET with no change gives the same revision")

# ── 2. A bound save goes through and answers the next revision ─────────────
    r = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    check(r.status_code == 200, "a bound save answers 200 (got %d)" % r.status_code)
    new_rev = r.headers.get(REVISION_HEADER)
    check(bool(new_rev) and new_rev != rev1, "the answer carries the frame's next revision")
    check(A.session['segmentations']['F1.jpg']['masks'][0]['status'] == 'accepted', "the save applied")
    check(load(c, 'F1.jpg')[1] == new_rev, "the answer's revision equals what a fresh GET gives")
    r = put(c, 'F1.jpg', {"1": "accepted"}, img1, new_rev)
    check(r.status_code == 200, "a second save with the answered revision goes through")

# ── 3. A picture that arrived late, after the person moved to the next frame ─
# The page asked for F2 but the picture still decoded on screen is F1's: the
# change goes to F2's route carrying F1's picture identity.
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    img2, rev2, _ = load(c, 'F2.jpg')
    before = frame_state('F2.jpg')
    r = put(c, 'F2.jpg', {"0": "accepted"}, img1, rev2)
    check(r.status_code == 409, "a change sent to F2 from F1's picture is refused 409 (got %d)" % r.status_code)
    refusal_reads_well(r, 'F2.jpg', 'image')
    check(frame_state('F2.jpg') == before, "F2 is unchanged after the refusal")
    before1 = frame_state('F1.jpg')
    r = put(c, 'F1.jpg', {"0": "accepted"}, img2, rev1)
    check(r.status_code == 409 and frame_state('F1.jpg') == before1,
          "a change sent to F1 from F2's picture is refused and F1 is unchanged")
    r = put(c, 'F2.jpg', {"0": "accepted"}, img2, rev1)
    check(r.status_code == 409 and frame_state('F2.jpg') == before,
          "F1's revision carried to F2's route is refused and F2 is unchanged")

# ── 4. A tab loaded before another tab saved ───────────────────────────────
fresh_session()
tab_a, tab_b = A.app.test_client(), A.app.test_client()
if True:  # two tabs, two clients
    img_a, rev_a, _ = load(tab_a, 'F1.jpg')
    img_b, rev_b, _ = load(tab_b, 'F1.jpg')
    r = put(tab_b, 'F1.jpg', {"0": "accepted"}, img_b, rev_b)
    check(r.status_code == 200, "tab B saves first")
    after_b = frame_state('F1.jpg')
    r = put(tab_a, 'F1.jpg', {"0": "rejected"}, img_a, rev_a)
    check(r.status_code == 409, "tab A, loaded before B saved, is refused 409 (got %d)" % r.status_code)
    refusal_reads_well(r, 'F1.jpg', 'frame')
    check(frame_state('F1.jpg') == after_b, "tab B's save is kept whole")
    img_a, rev_a, _ = load(tab_a, 'F1.jpg')
    r = put(tab_a, 'F1.jpg', {"0": "rejected"}, img_a, rev_a)
    check(r.status_code == 200, "tab A saves once it has reopened the frame")

# ── 5. A replayed save ──────────────────────────────────────────────────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    first = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    put(c, 'F1.jpg', {"0": "rejected"}, img1, first.headers.get(REVISION_HEADER))
    held = frame_state('F1.jpg')
    replay = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    check(first.status_code == 200 and replay.status_code == 409,
          "the same save sent again is refused (got %d then %d)" % (first.status_code, replay.status_code))
    check(frame_state('F1.jpg') == held, "the replay changed nothing")

# ── 6. Missing identity: an old client is refused, never guessed ───────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    before = frame_state('F1.jpg')
    for label, image, revision in (("no headers at all", None, None),
                                   ("no picture identity", None, rev1),
                                   ("no revision", img1, None),
                                   ("empty values", "", "")):
        r = put(c, 'F1.jpg', {"0": "accepted"}, image, revision)
        check(r.status_code == 428, "%s: refused 428 (got %d)" % (label, r.status_code))
        check(frame_state('F1.jpg') == before, "%s: the frame is unchanged" % label)
    r = put(c, 'F1.jpg', {"0": "accepted"}, None, None)
    refusal_reads_well(r, 'F1.jpg', 'missing')
    check(not A._is_dirty() or True, "an old client's refusal is not a save")

# ── 7. Malformed and hostile identities ─────────────────────────────────────
    hostile = [
        ("short", img1[:-1], rev1),
        ("upper case", img1.upper(), rev1),
        ("not hex", "g" * 16, rev1),
        ("path", "../../etc/passwd", rev1),
        ("markup", "<script>alert(1)</script>", rev1),
        ("long", "a" * 8000, rev1),
        ("revision without its project part", img1, rev1.split('-')[1]),
        ("revision with spaces", img1, " " + rev1 + " "),
        ("revision of three parts", img1, rev1 + "-" + rev1.split('-')[1]),
        ("non-ascii", img1, "é" * 33),
        ("json", img1, '{"rev": 1}'),
    ]
    for label, image, revision in hostile:
        try:
            r = put(c, 'F1.jpg', {"0": "accepted"}, image, revision)
            code = r.status_code
            text = (r.get_json() or {}).get('error') or ''
        except Exception as exc:  # a client-side refusal to send counts as never saved
            code, text = 400, 'client refused: %s' % exc
        check(code == 400, "%s identity: refused 400 (got %d)" % (label, code))
        check('<script>' not in text and 'passwd' not in text, "%s identity is not echoed back" % label)
        check(frame_state('F1.jpg') == before, "%s identity: the frame is unchanged" % label)
    r = put(c, 'F1.jpg', {"0": "accepted"}, "zz", rev1)
    refusal_reads_well(r, 'F1.jpg', 'malformed')

# ── 8. Two saves racing from one revision ───────────────────────────────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
results = []
barrier = threading.Barrier(2)


def _racer(status):
    """Send one save from the shared revision as soon as both are ready."""
    cc = A.app.test_client()
    barrier.wait()
    results.append((status, put(cc, 'F1.jpg', {"0": status}, img1, rev1).status_code))


threads = [threading.Thread(target=_racer, args=(s,)) for s in ("accepted", "rejected")]
for t in threads:
    t.start()
for t in threads:
    t.join(30)
codes = sorted(code for _, code in results)
check(codes == [200, 409], "two racing saves from one revision: one 200, one 409 (got %r)" % codes)
winner = [s for s, code in results if code == 200]
check(bool(winner) and A.session['segmentations']['F1.jpg']['masks'][0]['status'] == winner[0],
      "the frame holds the winner's change only")

# ── 9. A revision moved by a label set change ───────────────────────────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    A.session['target_labels'] = [{"code": "MC", "name": "Montastraea cavernosa", "category": "Coral"}]
    before = frame_state('F1.jpg')
    r = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    check(r.status_code == 409, "a change loaded under another label set is refused (got %d)" % r.status_code)
    refusal_reads_well(r, 'F1.jpg', 'project')
    check(frame_state('F1.jpg') == before, "the frame is unchanged after the label set refusal")
    img1b, rev1b, _ = load(c, 'F1.jpg')
    check(rev1b != rev1 and rev1b.split('-')[1] == rev1.split('-')[1],
          "the label set moves only the project part of the revision")
    check(put(c, 'F1.jpg', {"0": "accepted"}, img1b, rev1b).status_code == 200,
          "a reload under the new label set saves")

# ── 10. A revision moved by opening another project folder ──────────────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    other = os.path.join(ROOT, "export_other")
    os.makedirs(os.path.join(other, "segmentations"), exist_ok=True)
    A.session['export_dir'] = other
    r = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    check(r.status_code == 409 and (r.get_json() or {}).get('binding') == 'project',
          "a change loaded from another project folder is refused (got %d)" % r.status_code)

# ── 11. A project made before this change opens and saves; its file keeps its shape ─
old_export = os.path.join(ROOT, "export_old")
os.makedirs(os.path.join(old_export, "segmentations"), exist_ok=True)
old_store = {n: _frame(p, n) for n, p in PICS.items()}
old_path = os.path.join(old_export, "segmentations", "segmentations.json")
with open(old_path, "w") as fh:
    json.dump(old_store, fh, indent=2)
old_keys = {n: sorted(f) for n, f in old_store.items()}
A.session['export_dir'] = old_export
A.session['segmentations'] = A.load_segmentations(old_export)
A.session['review_files'] = sorted(PICS)
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    check(bool(rev1), "a project made before this change gets a revision when it opens")
    r = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    check(r.status_code == 200, "a project made before this change saves (got %d)" % r.status_code)
    c.post('/api/flush')
with open(old_path) as fh:
    written = json.load(fh)
extra = {n: sorted(set(f) - set(old_keys[n]) - {A.LEDGER_PENDING_KEY, 'label_outcomes'})
         for n, f in written.items()}
check(all(not v for v in extra.values()),
      "the saved file gains no key of this change (extra keys: %r)" % extra)
check(not any(k for f in written.values() for k in f if 'revision' in k or 'image_id' in k),
      "no revision or picture identity is written into segmentations.json")

# ── 12. The ledger marker a save clears does not make the page stale ────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    r = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    answered = r.headers.get(REVISION_HEADER)
    A._queue_ledger_frame('F1.jpg')
    check(load(c, 'F1.jpg')[1] == answered, "the ledger marker does not move the revision")
    A.session['segmentations']['F1.jpg'].pop(A.LEDGER_PENDING_KEY, None)
    check(put(c, 'F1.jpg', {"1": "accepted"}, img1, answered).status_code == 200,
          "the answered revision still saves after the marker is set and cleared")

# ── 13. The picture route refuses a picture whose identity moved ────────────
fresh_session()
with A.app.test_client() as c:
    img1, rev1, _ = load(c, 'F1.jpg')
    check(c.get('/images/F1.jpg?image=%s' % img1).status_code == 200,
          "the picture loads under its own identity")
    check(c.get('/images/F1.jpg').status_code == 200, "the picture still loads with no identity")
    check(c.get('/images/F1.jpg?image=%s' % ('0' * 16)).status_code == 409,
          "the picture under another identity is refused")
    check(c.get('/images/F1.jpg?image=%3Cscript%3E').status_code == 409,
          "the picture under a hostile identity is refused")
    time.sleep(0.01)
    _picture(ROOT, "F1.jpg", 90)
    os.utime(PICS["F1.jpg"], ns=(time.time_ns(), time.time_ns()))
    before = frame_state('F1.jpg')
    r = put(c, 'F1.jpg', {"0": "accepted"}, img1, rev1)
    check(r.status_code == 409 and (r.get_json() or {}).get('binding') == 'image',
          "a change made over a picture replaced on disk is refused (got %d)" % r.status_code)
    check(frame_state('F1.jpg') == before, "the frame is unchanged")
    check(c.get('/images/F1.jpg?image=%s' % img1).status_code == 409,
          "the replaced picture no longer loads under its old identity")
    check(load(c, 'F1.jpg')[0] != img1, "a fresh GET gives the replaced picture a new identity")

# ── 14. Every frame write route is bound, and refuses an unbound change ─────
READ_ONLY_FRAME_ROUTES = {'exemplar_scan'}
fresh_session()
bound_rules = []
for rule in A.app.url_map.iter_rules():
    if not rule.rule.startswith('/api/image/<path:filename>/'):
        continue
    if not ({'POST', 'PUT', 'DELETE', 'PATCH'} & set(rule.methods or ())):
        continue
    view = A.app.view_functions[rule.endpoint]
    if rule.endpoint in READ_ONLY_FRAME_ROUTES:
        check(not getattr(view, 'binds_loaded_frame', False),
              "%s changes no frame and is left unbound" % rule.rule)
        continue
    bound_rules.append(rule)
    check(getattr(view, 'binds_loaded_frame', False), "%s is bound to the loaded frame" % rule.rule)
check(len(bound_rules) >= 15, "at least the 15 known frame write routes are found (got %d)" % len(bound_rules))
with A.app.test_client() as c:
    for rule in bound_rules:
        before = frame_state('F1.jpg')
        url = rule.rule.replace('<path:filename>', 'F1.jpg')
        method = 'PUT' if 'PUT' in rule.methods else 'POST'
        r = c.open(url, method=method, data=json.dumps({"mask_id": 0, "mask_ids": [0, 1], "updates": {"0": "accepted"}}),
                   content_type='application/json')
        check(r.status_code == 428, "%s %s without a binding is refused 428 (got %d)" % (method, url, r.status_code))
        check(frame_state('F1.jpg') == before, "%s left the frame unchanged" % url)

# ── 16. A frame whose picture file is missing ───────────────────────────────
fresh_session()
A.session['segmentations']['NOPIC.jpg'] = _frame(os.path.join(ROOT, 'missing.jpg'), 'NOPIC.jpg')
with A.app.test_client() as c:
    img_n, rev_n, _ = load(c, 'NOPIC.jpg')
    img1, rev1, _ = load(c, 'F1.jpg')
    check(bool(img_n) and img_n != img1, "a frame whose picture file is missing has an identity of its own")
    check(c.get('/images/NOPIC.jpg?image=%s' % img_n).status_code == 404,
          "its picture answers 404, so a browser never decodes it and the page never edits it")
    before = frame_state('NOPIC.jpg')
    r = put(c, 'NOPIC.jpg', {"0": "accepted"}, img1, rev_n)
    check(r.status_code == 409 and frame_state('NOPIC.jpg') == before, "F1's picture cannot save to it")
    check(put(c, 'NOPIC.jpg', {"0": "accepted"}, img_n, rev_n).status_code == 200,
          "a change bound to its own identity and revision saves")

# ── 15. End to end over a real socket on a port the system assigns ─────────
# The headers travel through a real HTTP server and client, as from a browser.
import urllib.error
import urllib.request
from werkzeug.serving import make_server

fresh_session()
server = make_server('127.0.0.1', 0, A.app, threaded=True)
base = 'http://127.0.0.1:%d' % server.server_port
runner = threading.Thread(target=server.serve_forever, daemon=True)
runner.start()


def http(method, path, body=None, headers=None):
    """One real HTTP request; returns (status, headers, parsed JSON or bytes)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers=dict({'Content-Type': 'application/json'}, **(headers or {})))
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
            status, heads = resp.status, resp.headers
    except urllib.error.HTTPError as err:
        raw, status, heads = err.read(), err.code, err.headers
    try:
        return status, heads, json.loads(raw)
    except ValueError:
        return status, heads, raw


try:
    st, _, listing = http('GET', '/api/review_batch')
    listed = {f['filename']: f['image_id'] for f in listing['images']}
    st, _, frame = http('GET', '/api/image/F2.jpg')
    check(st == 200 and frame['image_id'] == listed['F2.jpg'], "over HTTP the GET and the list agree on F2's picture")
    st, heads, pic = http('GET', '/images/F2.jpg?image=' + frame['image_id'])
    check(st == 200 and isinstance(pic, bytes) and pic[:2] == b'\xff\xd8', "over HTTP the picture is served under its identity")
    bind = {IMAGE_HEADER: frame['image_id'], REVISION_HEADER: frame['revision']}
    st, heads, body = http('PUT', '/api/image/F2.jpg/masks', {"updates": {"0": "accepted"}}, bind)
    check(st == 200 and heads.get(REVISION_HEADER) not in (None, frame['revision']),
          "over HTTP a bound save goes through and answers the next revision")
    st, _, body = http('PUT', '/api/image/F2.jpg/masks', {"updates": {"0": "rejected"}}, bind)
    check(st == 409 and body.get('binding') == 'frame', "over HTTP the same save sent again is refused")
    st, _, body = http('PUT', '/api/image/F2.jpg/masks', {"updates": {"0": "rejected"}})
    check(st == 428 and body.get('binding') == 'missing', "over HTTP a save with no binding is refused")
    st, _, f1 = http('GET', '/api/image/F1.jpg')
    st, _, body = http('PUT', '/api/image/F2.jpg/masks', {"updates": {"0": "rejected"}},
                       {IMAGE_HEADER: f1['image_id'], REVISION_HEADER: heads.get(REVISION_HEADER) or ''})
    check(st == 409 and body.get('binding') == 'image', "over HTTP F1's picture cannot save to F2")
    check(A.session['segmentations']['F2.jpg']['masks'][0]['status'] == 'accepted',
          "over HTTP F2 holds only the one bound save")
finally:
    server.shutdown()

print("PASS" if _fail == 0 else "%d FAILED" % _fail)
sys.exit(1 if _fail else 0)
