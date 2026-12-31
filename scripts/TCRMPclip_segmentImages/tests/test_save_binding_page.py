"""Module: test_save_binding_page.py

Purpose: the segment images page (Step 5) binds every change it sends to the
frame whose picture is on screen, as the combined annotator's page does: the
change names the decoded picture and the revision the frame was shown at,
goes out after every change sent to that frame before it, and a refusal
stays on the status row, naming the frame when another one is open by the
time it arrives. The page's own JavaScript runs under node through the
shared harness (scripts/TCRMPclip_combinedAnnotate/tests/
_annotator_page_harness.py), against its fake server that refuses a change
whose binding is stale, as src/app.py does.

Scenarios:
  - every one of the page's 14 frame changes names the loaded frame's
    picture and revision;
  - the page holds no frame-change request outside the one bound sender;
  - two quick changes to one frame go out one after the other, the second
    carrying the revision the first answer gave;
  - while the next frame's masks or picture are loading, an edit sends
    nothing and says so;
  - the save of the frame being left carries that frame's binding;
  - a refusal stays on the row; one that arrives after the switch names its
    frame.

Inputs: none. Outputs: PASS/FAIL lines; exit 1 on any failure.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_segmentImages/tests/test_save_binding_page.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(_HERE)), 'TCRMPclip_combinedAnnotate', 'tests'))
import _annotator_page_harness as H  # noqa: E402

APP = 'segmentImages'
# The frame-change routes the page calls; each must go through frameRequest.
PAGE_WRITE_ROUTES = ('masks', 'accept_all', 'refine', 'rebox', 'draw_edit', 'undo_refine',
                     'reset_mask', 'merge', 'merge_same_id', 'exemplar', 'scrap', 'add')

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


# Browser globals the segment images page reads that the shared harness does
# not declare.
EXTRA_PRELUDE = r"""
globalThis.confirm = () => true;
globalThis.alert = () => {};
let drawPath = [];
let pendingAddClick = null;
const ADD_LABELS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
"""

SCENARIOS = r"""
const mk = (id, status) => ({id, status, species: 'PA', label: String.fromCharCode(65 + id),
                             refinement_clicks: [{x: 1, y: 1}], area: 10});
function frames() {
  return {'F1.jpg': {masks: [mk(0, 'pending'), mk(1, 'pending')], image_id: 'img-F1.jpg', revision: 'F1.jpg-r0'},
          'F2.jpg': {masks: [mk(0, 'pending'), mk(1, 'pending')], image_id: 'img-F2.jpg', revision: 'F2.jpg-r0'}};
}
// F1 open and its picture decoded, on the binding fake server.
async function start() {
  reset([], 'F1.jpg');
  serverFrames = frames(); serverBinding = true;
  currentData = null; currentIdx = -1;
  await selectImage(0); await settle();
}
const bound = (c, file, n) => c && c.headers['X-Annotator-Image'] === 'img-' + file
                              && c.headers['X-Annotator-Revision'] === file + '-r' + n;
const last = () => fetchLog[fetchLog.length - 1];

// 1. every frame change names the loaded frame's picture and revision.
const senders = [
  ['a status save', () => saveCurrentMasks()],
  ['one mask status', () => persistMaskStatus(0, 'accepted')],
  ['Accept all', () => acceptAllMasks()],
  ['a refine click', () => { selectedMask = 0; return doRefine(5, 5, 1); }],
  ['a box redraw', () => { selectedMask = 0; return doBoxRedraw([1, 1, 9, 9]); }],
  ['a merge of two', () => doMerge(0, 1)],
  ['a merge of the ticked', () => { checkedMaskIds = new Set([0, 1]); return mergeCheckedMasks(); }],
  ['Merge same ID', () => mergeSameId()],
  ['a scan', () => doExemplarScan('all')],
  ['an add', () => addMaskAt(5, 5)],
  ['an undo', () => { selectedMask = 0; return undoRefine(); }],
  ['a reset', () => { selectedMask = 0; return resetMask(); }],
  ['a drawn edit', () => { selectedMask = 0; return submitDrawEdit([{x: 1, y: 1}, {x: 9, y: 9}]); }],
  ['a scrap', () => scrapFrame()],
];
for (const [name, send] of senders) {
  await start();
  fetchLog = [];
  await send(); await quiet();
  const writes = fetchLog.filter(c => c.method !== 'GET');
  want(writes.length >= 1 && bound(writes[0], 'F1.jpg', 0),
       name + ' names F1’s picture and revision (' + JSON.stringify(writes[0] && writes[0].headers) + ')');
}

// 2. two quick changes go out in turn, the second on the first answer's revision.
await start();
fetchLog = [];
serverWriteTurns = 20;
persistMaskStatus(0, 'accepted'); persistMaskStatus(1, 'rejected');
await quiet();
const two = puts();
want(two.length === 2 && bound(two[0], 'F1.jpg', 0) && bound(two[1], 'F1.jpg', 1),
     'two quick changes go out in turn, the second on the revision the first answer gave');
serverWriteTurns = 0;

// 3. while the next frame loads, an edit sends nothing and says so.
await start();
gate('F2.jpg');
const loading = selectImage(1);
await settle();
fetchLog = [];
await acceptAllMasks();
want(fetchLog.filter(c => c.method !== 'GET').length === 0, 'an edit while the next frame’s masks load sends nothing');
want(/loading/i.test(statusEl().textContent), 'and the status row says the frame is loading: ' + statusEl().textContent);
holdPicture('F2.jpg');
openGate('F2.jpg'); await loading; await settle();
fetchLog = [];
await acceptAllMasks();
want(fetchLog.filter(c => c.method !== 'GET').length === 0, 'an edit before the next frame’s picture is on screen sends nothing');
releasePicture('F2.jpg'); await settle();
fetchLog = [];
await acceptAllMasks(); await quiet();
want(fetchLog.some(c => c.method === 'POST' && bound(c, 'F2.jpg', 0)), 'once its picture is on screen the edit goes to F2, bound to F2');

// 4. the save of the frame being left carries that frame's binding.
await start();
fetchLog = [];
await selectImage(1); await quiet();
const leaving = puts();
want(leaving.length === 1 && leaving[0].url.includes('F1.jpg') && bound(leaving[0], 'F1.jpg', 0),
     'the save of the frame being left goes to F1 with F1’s binding');

// 5. a refusal stays; after a switch it names its frame.
await start();
serverFrames['F1.jpg'].revision = 'F1.jpg-r7';
await persistMaskStatus(0, 'accepted'); await quiet();
want(statusEl().textContent === STALE_TEXT && statusEl().cls.has('conflict'),
     'a refusal stays on the status row in the server’s words: ' + statusEl().textContent);
await start();
serverFrames['F1.jpg'].revision = 'F1.jpg-r7';
holdWrites();
const late = doMerge(0, 1);
await settle();
const moving = selectImage(1);
await settle();
releaseWrites(); await late; await moving; await quiet();
want(statusEl().textContent === 'Frame F1.jpg: ' + STALE_TEXT,
     'a refusal that arrives after the switch names the frame it belongs to: ' + statusEl().textContent);

// 6. the category popup saves the label it confirms, and it reads back on reopen (A03b-2).
async function startWithNew() {
  reset([], 'F1.jpg');
  serverFrames = frames(); serverBinding = true;
  serverFrames['F1.jpg'].masks.push({id: 2, status: 'pending', species: '', label: 'C',
                                     refinement_clicks: [], area: 10});
  currentData = null; currentIdx = -1;
  await selectImage(0); await settle();
  pendingAddMaskIdx = currentData.masks.findIndex(m => m.id === 2);
}
const popupPut = () => fetchLog.filter(c => c.method === 'PUT' && c.url === '/api/image/F1.jpg/masks').pop();
await startWithNew();
fetchLog = [];
stickyAddMode = false; autoAdvance = false;
assignNewMaskSpecies('PA'); await quiet();
const sent = popupPut();
want(sent && sent.body.updates && sent.body.updates['2'] === 'accepted'
     && sent.body.relabel && sent.body.relabel['2'] && sent.body.relabel['2'].species === 'PA',
     'the popup sends the picked label with the accept: ' + JSON.stringify(sent && sent.body));
want(bound(sent, 'F1.jpg', 0), 'under F1’s picture and revision');
want(serverFrames['F1.jpg'].masks.find(m => m.id === 2).species === 'PA', 'the server holds PA on mask C');
await selectImage(1); await settle(); await selectImage(0); await settle();
want(currentData.masks.find(m => m.id === 2).species === 'PA', 'reopened, mask C still reads PA');

await startWithNew();
fetchLog = [];
assignNewMaskCategory('Sponge'); await quiet();
const sponge = popupPut();
want(sponge && sponge.body.relabel && sponge.body.relabel['2'].species === 'SPO'
     && sponge.body.relabel['2'].category === 'Sponge', 'a popup category is sent too: ' + JSON.stringify(sponge && sponge.body));

// 7. a refused label puts the mask back as it was and says why.
await startWithNew();
// The fake server applies every masks PUT; with it set aside, the queued
// refusal is the answer.
const heldServer = serverFrames;
serverFrames = null;
respondWith({url: '/api/image/F1.jpg/masks', status: 400,
             body: {ok: false, error: 'ZZ is not one of this project’s labels, so mask C was not saved.'}});
assignNewMaskSpecies('ZZ'); await settle(); await settle();
serverFrames = heldServer;
const back = currentData.masks.find(m => m.id === 2);
want(back.status === 'pending' && back.species === '', 'the refused mask is back to pending with no label: '
     + back.status + ' ' + JSON.stringify(back.species));
want(statusEl().textContent === 'ZZ is not one of this project’s labels, so mask C was not saved.'
     && statusEl().cls.has('conflict'), 'the refusal stays on the status row: ' + statusEl().textContent);
"""


def static_checks(text):
    """The page sends no frame change outside its one bound sender."""
    raw = re.findall(r"fetch\(`/api/image/\$\{encodeURIComponent\([^)]*\)\}/(\w+)`", text)
    stray = sorted(set(raw) & set(PAGE_WRITE_ROUTES))
    check(not stray, f'no frame change is sent around the bound sender ({stray})')
    check('function frameRequest(' in text, 'the page has one bound sender for frame changes')


def main():
    """Run the static checks and the page scenarios."""
    with open(H.template_path(APP), encoding='utf-8') as fh:
        static_checks(fh.read())
    root = tempfile.mkdtemp(prefix='si_binding_page_')
    try:
        H.run(H.build(APP, SCENARIOS, extra_prelude=EXTRA_PRELUDE), root, subprocess.run, check)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if _fail == 0 else "%d FAILED" % _fail)
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
