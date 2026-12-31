"""Module: test_save_binding_e2e.py

Purpose: the annotator page's own JavaScript against the real annotator
server, end to end (A03 save binding). A throwaway annotator server runs in
this process on a port the system assigns, with two made-up frames; the
page's functions run under node (_annotator_page_harness.py) with a fetch and
an Image that make real HTTP requests to it, so the header names, the
picture identity in the picture URL, the revision the answers carry and the
refusal sentences are proven to agree between the page and the server.

Scenarios: a frame opens and saves; the next frame's picture arrives late
and editing stays off until it is decoded; a change from this window after
another window saved is refused with the server's sentence and the other
window's save is kept; reopening the frame saves again.

Inputs: none. Outputs: PASS/FAIL lines; exit 1 on any failure. No model, no
graphics card; nothing but loopback traffic to the throwaway server.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_combinedAnnotate/tests/test_save_binding_e2e.py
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
import subprocess
import sys
import tempfile
import threading

from PIL import Image
from werkzeug.serving import make_server

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
# The annotator under test: the combined annotator unless VEGA_ANNOTATOR
# names another (Edit Masks runs this same suite through its own wrapper).
ANNOTATOR = os.environ.get('VEGA_ANNOTATOR', 'combinedAnnotate')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(_HERE)), "TCRMPclip_" + ANNOTATOR, "src"))

import _annotator_page_harness as H
import app as A

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


# A fetch and an Image that go to the throwaway server over real HTTP. The
# Image fetches its URL and fires onload on a 2xx answer, onerror otherwise;
# holdPicture keeps one frame's picture waiting until releasePicture.
REAL_HTTP = r"""
const _http = require('http');
const BASE = process.env.A03_BASE;
function realFetch(url, o) {
  o = o || {};
  return new Promise((resolve, reject) => {
    const req = _http.request(new URL(BASE + url), {method: o.method || 'GET', headers: o.headers || {}}, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        resolve({ok: res.statusCode >= 200 && res.statusCode < 300, status: res.statusCode,
                 headers: {get: k => { const v = res.headers[String(k).toLowerCase()]; return v === undefined ? null : v; }},
                 json: async () => JSON.parse(text)});
      });
    });
    req.on('error', reject);
    if (o.signal) o.signal.addEventListener('abort', () => { req.destroy(); reject(o.signal.reason || new Error('aborted')); });
    if (o.body) req.write(o.body);
    req.end();
  });
}
globalThis.fetch = (url, o) => {
  fetchLog.push({url, method: (o || {}).method || 'GET', headers: Object.assign({}, (o || {}).headers || {})});
  return realFetch(url, o);
};
function _fetchPicture(pic) {
  realFetch(pic._src).then(r => {
    if (r.ok) { pic.complete = true; if (pic.onload) pic.onload(); } else if (pic.onerror) pic.onerror();
  }, () => { if (pic.onerror) pic.onerror(); });
}
releasePicture = (file) => {
  heldPictures.delete(file);
  const due = _waitingPictures.filter(p => _pictureFile(p) === file);
  _waitingPictures = _waitingPictures.filter(p => _pictureFile(p) !== file);
  due.forEach(_fetchPicture);
};
globalThis.Image = class {
  constructor() { this.complete = false; this.onload = null; this.onerror = null; this._src = ''; }
  set src(v) { this._src = v; if (heldPictures.has(_pictureFile(this))) _waitingPictures.push(this); else _fetchPicture(this); }
  get src() { return this._src; }
};
"""

SCENARIOS = r"""
const pa = () => targetLabelFields('PA');
async function waitFor(cond, ms) { for (let t = 0; t < ms; t += 10) { if (cond()) return true; await sleep(10); } return cond(); }
async function serverFrame(file) { return (await realFetch('/api/image/' + file)).json(); }
currentData = null; decodedPicture = null;
images = (await (await realFetch('/api/review_batch')).json()).images;
want(images.length === 2 && images.every(f => /^[0-9a-f]{16}$/.test(f.image_id)), 'the real review batch lists both frames with picture identities');

// A frame opens and saves.
await selectImage(0);
want(await waitFor(() => pictureOnScreenIsLoadedFrame(), 3000), 'F1 binds to the picture the real server served');
want(/^\/images\/F1\.jpg\?image=[0-9a-f]{16}$/.test(String(img.src)), 'the picture is asked for under its identity (' + img.src + ')');
const ok1 = await labelMask(currentData.masks[0], 'accepted', pa());
want(ok1, 'a change to F1 is saved by the real server');
want((await serverFrame('F1.jpg')).masks[0].status === 'accepted', 'the real server holds the accept');
want(currentData.revision === (await serverFrame('F1.jpg')).revision, "the page's revision is the server's");

// The next frame's picture arrives late.
holdPicture('F2.jpg');
await selectImage(1); await settle();
want(currentData.filename === 'F2.jpg' && editBlockedByLoad(), "F2's masks are loaded but editing is off before its picture");
want(fetchLog.filter(c => c.method === 'PUT' && String(c.url).includes('F2.jpg')).length === 0, 'nothing was sent to F2');
releasePicture('F2.jpg');
want(await waitFor(() => pictureOnScreenIsLoadedFrame(), 3000), "F2 binds once its picture arrives");
want(await labelMask(currentData.masks[1], 'accepted', pa()), 'a change to F2 is then saved');

// Another window saves F2; this window's next change is refused.
const other = await serverFrame('F2.jpg');
const otherSave = await realFetch('/api/image/F2.jpg/masks', {method: 'PUT',
  headers: {'Content-Type': 'application/json', 'X-Annotator-Image': other.image_id, 'X-Annotator-Revision': other.revision},
  body: JSON.stringify({updates: {'0': 'rejected'}})});
want(otherSave.status === 200, 'the other window saves F2');
const ok3 = await labelMask(currentData.masks[0], 'accepted', pa());
want(ok3 === false, "this window's change after the other window saved is refused");
want(statusEl().textContent.startsWith('Reopen F2.jpg to see what it holds'),
     "the status row shows the server's sentence (" + statusEl().textContent + ')');
want((await serverFrame('F2.jpg')).masks[0].status === 'rejected', "the other window's save is kept");

// Reopening the frame saves again.
await selectImage(0); await settle();
await waitFor(() => pictureOnScreenIsLoadedFrame(), 3000);
await selectImage(1); await settle();
want(await waitFor(() => pictureOnScreenIsLoadedFrame(), 3000), 'F2 reopens bound');
want(currentData.masks[0].status === 'rejected', "the reopened frame shows the other window's save");
want(await labelMask(currentData.masks[0], 'accepted', pa()), 'a change after reopening is saved');
"""


def _picture(folder, name, shade):
    """Write a small JPEG of one flat colour and return its path."""
    path = os.path.join(folder, name)
    Image.new("RGB", (64, 48), (shade, 20, 30)).save(path)
    return path


def main():
    """Start the throwaway server, run the page against it, stop it."""
    root = tempfile.mkdtemp(prefix='save_binding_e2e_')
    export = os.path.join(root, 'export')
    os.makedirs(os.path.join(export, 'segmentations'))
    A.app.config['TESTING'] = True
    A.session['export_dir'] = export
    A.session['segmentations'] = {}
    for name, shade in (('F1.jpg', 10), ('F2.jpg', 200)):
        A.session['segmentations'][name] = {
            'image_path': name, 'image_path_abs': _picture(root, name, shade),
            'image_width': 64, 'image_height': 48, 'processed_at': '', 'reviewed': False, 'exported': False,
            'masks': [{'id': 0, 'status': 'pending', 'species': 'PA', 'label': 'A'},
                      {'id': 1, 'status': 'pending', 'species': 'PA', 'label': 'B'}]}
    A.session['review_files'] = ['F1.jpg', 'F2.jpg']
    A.session['review_offset'] = 0
    A.session['reviewer'] = 'LO'
    A.session['target_labels'] = []
    server = make_server('127.0.0.1', 0, A.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ['A03_BASE'] = 'http://127.0.0.1:%d' % server.server_port
    try:
        H.run(H.build(ANNOTATOR, SCENARIOS, extra_prelude=REAL_HTTP), root, subprocess.run, check)
    finally:
        server.shutdown()
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if _fail == 0 else "%d FAILED" % _fail)
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
