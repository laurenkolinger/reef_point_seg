"""Module: test_save_binding_page.py

Purpose: the annotator page enables editing only once the picture on screen
is the loaded frame's own picture, and every change it sends names that
picture and the revision the frame was shown at (A03, "Delayed image loading
and stale save"). The page's own JavaScript runs under node through
_annotator_page_harness.py, against a fake server that refuses a change whose
binding is stale, as src/app.py does.

Scenarios:
  - the next frame's picture arrives late: its masks are loaded but editing
    stays off, and no save goes to it, until its own picture is decoded;
  - the left frame's picture arrives late, after the switch: it never counts
    as the next frame's picture;
  - the picture is asked for under the identity the server listed, the next
    frame's prefetch too, and a picture replaced since the list is asked for
    again under its new identity before editing opens;
  - two quick changes to one frame go out one after the other, the second
    carrying the revision the first answer gave;
  - a change from a window loaded before another window saved is refused
    with the server's own sentence, and the mask is put back;
  - the save of the frame being left carries that frame's binding;
  - a frame whose picture never arrived sends no save at all;
  - a picture that fails to load keeps editing off and says so;
  - a frame request (a merge) waits for the write before it and carries the
    revision that write's answer gave.

Inputs: none. Outputs: PASS/FAIL lines; exit 1 on any failure.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_combinedAnnotate/tests/test_save_binding_page.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _annotator_page_harness as H

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        _fail += 1


SCENARIOS = r"""
const mk = (id, status) => ({id, status, species: 'PA', label: String.fromCharCode(65 + id)});
function frames() {
  return {'F1.jpg': {masks: [mk(0, 'pending'), mk(1, 'pending')], image_id: 'img-F1.jpg', revision: 'F1.jpg-r0'},
          'F2.jpg': {masks: [mk(0, 'pending'), mk(1, 'pending')], image_id: 'img-F2.jpg', revision: 'F2.jpg-r0'},
          'F3.jpg': {masks: [mk(0, 'pending')], image_id: 'img-F3.jpg', revision: 'F3.jpg-r0'}};
}
// A fresh page with nothing open, on the binding fake server.
function start() {
  reset([], 'F1.jpg');
  currentData = null; decodedPicture = null;
  images = [{filename: 'F1.jpg', image_id: 'img-F1.jpg'}, {filename: 'F2.jpg', image_id: 'img-F2.jpg'},
            {filename: 'F3.jpg', image_id: 'img-F3.jpg'}];
  serverBinding = true; serverFrames = frames();
}
const bound = () => typeof pictureOnScreenIsLoadedFrame === 'function' && pictureOnScreenIsLoadedFrame();
async function openFrame(i) { await selectImage(i); await settle(); }
const putsTo = (file) => fetchLog.filter(c => c.method === 'PUT' && c.url === `/api/image/${file}/masks`);
const pa = () => targetLabelFields('PA');

// 1. The next frame's picture arrives late.
start();
await openFrame(0);
want(bound(), 'F1 opens bound to its own picture');
holdPicture('F2.jpg');
await openFrame(1);
want(currentData.filename === 'F2.jpg', 'the masks of F2 are loaded');
want(!bound(), "F2 is not bound while its picture has not arrived");
want(editBlockedByLoad() === true, "an edit is refused while F2's picture has not arrived");
want(/picture is still loading/.test(statusEl().textContent),
     'the status row says the picture is still loading (got: ' + statusEl().textContent + ')');
await saveCurrentMasks();
want(putsTo('F2.jpg').length === 0, 'no save goes to F2 before its picture arrives');
releasePicture('F2.jpg'); await settle();
want(bound() && editBlockedByLoad() === false, "editing opens once F2's own picture is decoded");
const ok1 = await labelMask(currentData.masks[0], 'accepted', pa());
const sent1 = putsTo('F2.jpg')[0];
want(ok1 && sent1 && sent1.headers['X-Annotator-Image'] === 'img-F2.jpg'
     && sent1.headers['X-Annotator-Revision'] === 'F2.jpg-r0',
     "the change to F2 names F2's picture and the revision it was shown");
want(currentData.revision === 'F2.jpg-r1', 'the page keeps the revision the answer gave');
want(serverFrames['F2.jpg'].masks[0].status === 'accepted', 'the server holds the change');

// 2. The left frame's picture arrives late, after the switch.
start();
holdPicture('F1.jpg');
await openFrame(0);
want(!bound() && editBlockedByLoad(), 'F1 is not editable before its picture arrives');
holdPicture('F2.jpg');
await openFrame(1);
releasePicture('F1.jpg'); await settle();
want(!(decodedPicture && decodedPicture.filename === 'F2.jpg'), "F1's late picture is not taken as F2's");
want(!currentData.decodedImageId && editBlockedByLoad(), "F2 stays uneditable while only F1's picture arrived");
releasePicture('F2.jpg'); await settle();
want(bound() && currentData.decodedImageId === 'img-F2.jpg', 'F2 binds once its own picture arrives');

// 3. The picture is asked for under its identity, and a replaced one again.
start();
await openFrame(0);
want(String(img.src) === '/images/F1.jpg?image=img-F1.jpg', 'the picture is asked for under its identity (got ' + img.src + ')');
want(_prefetchImg && String(_prefetchImg.src) === '/images/F2.jpg?image=img-F2.jpg',
     "the next frame's prefetch uses the same identity, so the switch paints from cache");
images[1].image_id = 'img-old';
holdPicture('F2.jpg');
await openFrame(1);
releasePicture('F2.jpg'); await settle();
want(String(img.src) === '/images/F2.jpg?image=img-F2.jpg', 'a picture replaced since the list is asked for under its new identity');
want(bound() && currentData.decodedImageId === 'img-F2.jpg', 'editing opens only on the picture of the new identity');

// 4. Two quick changes go out one after the other.
start();
await openFrame(0);
serverWriteDelayMs = 20;
const both = await Promise.all([labelMask(currentData.masks[0], 'accepted', pa()),
                                labelMask(currentData.masks[1], 'accepted', pa())]);
const revs = putsTo('F1.jpg').map(c => c.headers['X-Annotator-Revision']);
want(both[0] && both[1], 'two quick changes are both saved (got ' + both + ')');
want(revs.join(',') === 'F1.jpg-r0,F1.jpg-r1', 'the second carries the revision the first answer gave (got ' + revs + ')');
want(currentData.revision === 'F1.jpg-r2', 'the page ends on the latest revision');

// 5. A change from a window loaded before another window saved.
start();
await openFrame(0);
serverFrames['F1.jpg'].revision = 'F1.jpg-r7';
serverFrames['F1.jpg'].masks[0].status = 'rejected';
const ok5 = await labelMask(currentData.masks[0], 'accepted', pa());
want(ok5 === false, 'the stale change is refused');
want(currentData.masks[0].status === 'pending', 'the mask is put back the way it was shown');
want(serverFrames['F1.jpg'].masks[0].status === 'rejected', "the other window's save is kept");
want(statusEl().textContent.includes('Reopen the frame to see what it holds'),
     "the status row shows the server's own sentence (got: " + statusEl().textContent + ')');
want(!statusEl().textContent.includes('server refused it'), 'the sentence is not wrapped in a generic refusal');

// 6. The save of the frame being left carries that frame's binding.
start();
await openFrame(0);
await labelMask(currentData.masks[0], 'accepted', pa());
holdPicture('F2.jpg');
await openFrame(1);
const left = putsTo('F1.jpg');
const last = left[left.length - 1];
want(left.length === 2 && last.headers['X-Annotator-Image'] === 'img-F1.jpg'
     && last.headers['X-Annotator-Revision'] === 'F1.jpg-r1',
     "the save of F1 on the switch names F1's picture and its latest revision");
want(fetchLog.filter(c => c.method !== 'GET' && c.headers['X-Annotator-Image'] === 'img-F1.jpg'
                          && !String(c.url).includes('F1.jpg')).length === 0,
     "nothing is sent to another frame under F1's picture");
want(serverFrames['F1.jpg'].masks[0].status === 'accepted', 'F1 keeps its accept');

// 7. A frame whose picture never arrived sends no save.
start();
holdPicture('F1.jpg');
await openFrame(0);
holdPicture('F2.jpg');
await openFrame(1);
want(putsTo('F1.jpg').length === 0, 'leaving a frame whose picture never arrived sends no save');

// 8. A picture that fails to load.
start();
await openFrame(0);
failedPictures.add('F2.jpg');
await openFrame(1);
want(!bound() && editBlockedByLoad(), 'a picture that failed to load keeps editing off');
failedPictures.delete('F2.jpg');
start();
await openFrame(0);
failedPictures.add('F2.jpg');
await selectImage(1); await settle();
want(/F2\.jpg: its picture did not load/.test(document.getElementById('status-text').textContent)
     || /picture did not load/.test(statusEl().textContent),
     'the status row says the picture did not load (got: ' + statusEl().textContent + ')');

// 9. A frame request waits for the write before it and carries its revision.
start();
await openFrame(0);
serverWriteDelayMs = 20;
const write = labelMask(currentData.masks[0], 'accepted', pa());
const req = beginFrameRequest('F1.jpg');
await writesSettledFor('F1.jpg', req);
const res = await req.send('/api/image/F1.jpg/merge_many', {method: 'POST',
  headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mask_ids: [0, 1]})});
req.end();
await write;
const merge = fetchLog.find(c => String(c.url).endsWith('/merge_many'));
want(res.ok && merge && merge.headers['X-Annotator-Revision'] === 'F1.jpg-r1'
     && merge.headers['X-Annotator-Image'] === 'img-F1.jpg',
     'the merge names the picture and the revision the earlier write answered');
want(currentData.revision === 'F1.jpg-r2', "the merge's answer moves the page's revision");

// 10. Closing the tab while a change is out or waiting warns, and a line shows it.
start();
await openFrame(0);
const pendingLine = () => document.getElementById('save-pending');
want(!closeTabWarns(), 'nothing out: closing the tab gives no warning');
serverWriteDelayMs = 60;
const slow = beginFrameRequest('F1.jpg');
const slowSent = slow.send('/api/image/F1.jpg/draw_edit', {method: 'POST',
  headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mask_id: 0, path: []})});
const queued = labelMask(currentData.masks[0], 'accepted', pa());
want(closeTabWarns(), 'a model edit out and an accept waiting behind it: closing the tab warns');
want(pendingLine().hidden === false && /^Saving 2 changes/.test(pendingLine().textContent),
     'a line says two changes are not saved yet (got: ' + pendingLine().textContent + ')');
await slowSent; slow.end(); await queued; await settle();
want(!closeTabWarns(), 'once both are answered: no warning');
want(pendingLine().hidden === true, 'and the line is gone');

// 11. An edit refused for its binding keeps the server's sentence on screen.
// A merge: a page that keeps a refused click add, box add or drawn edit to
// send again shows its own kept line for those (test_kept_edit_page.py).
start();
await openFrame(0);
currentData.revision = 'F1.jpg-r7';
await doMerge(0, 1);
want(/^Reopen the frame to see what it holds/.test(statusEl().textContent),
     'the refused merge shows the server sentence (got: ' + statusEl().textContent + ')');
want(statusEl().classList.contains('conflict'), 'in the lasting error style');
await sleep(3300);
want(/^Reopen the frame/.test(statusEl().textContent), 'and it is still on screen after 3 seconds');

// 12. A refused merge, add or undo says the same, in the same lasting line.
start();
await openFrame(0);
currentData.revision = 'F1.jpg-r7';
const bindingAnswer = {ok: false, binding: 'frame', error: 'Reopen F1.jpg to see what it holds, then make the change again: it changed after this window loaded it, so the change was not saved.'};
want(bindingRefused(bindingAnswer) === true && /^Reopen F1/.test(statusEl().textContent)
     && statusEl().classList.contains('conflict'), 'bindingRefused puts the sentence in the lasting line');
setStatus('');
want(bindingRefused({ok: false, error: 'no mask'}) === false && statusEl().textContent === '',
     'an ordinary failure is left to the caller');
want(bindingRefused(null) === false, 'no answer is left to the caller');

// 13. A refusal that arrives after the person moved to the next frame is shown,
// naming the frame it belongs to, on the new frame's screen (D3). A merge, as
// in 11: a kept edit's own line names its frame (test_kept_edit_page.py).
start();
await openFrame(0);
currentData.revision = 'F1.jpg-r7';
const shown = [];
const _realConflict = setConflictStatus;
setConflictStatus = (msg) => { shown.push(msg); _realConflict(msg); };
serverWriteDelayMs = MASK_WRITE_TIMEOUT_MS * 2;
const strokeOut = doMerge(0, 1);
await openFrame(1);
want(currentData.filename === 'F2.jpg', 'F2 opened while the merge on F1 was still out');
await strokeOut; await sleep(MASK_WRITE_TIMEOUT_MS * 3); await settle();
setConflictStatus = _realConflict;
want(shown.some(m => /^Frame F1\.jpg: Reopen the frame to see what it holds/.test(m)),
     "the merge's refusal is shown, naming F1 (got: " + JSON.stringify(shown) + ')');
want(currentData.filename === 'F2.jpg', 'and F2 stays open');
const onSameFrame = {ok: false, binding: 'frame', error: STALE_TEXT};
want(bindingRefused(onSameFrame, 'F2.jpg') === true && statusEl().textContent === STALE_TEXT,
     "a refusal for the frame on screen keeps the server's sentence as it is");
"""


# The annotator page under test: the combined annotator unless VEGA_ANNOTATOR
# names another (Edit Masks runs this same suite through its own wrapper).
ANNOTATOR = os.environ.get('VEGA_ANNOTATOR', 'combinedAnnotate')


def main():
    """Run the scenarios on the annotator page VEGA_ANNOTATOR names."""
    page = H.template_path(ANNOTATOR)
    with open(page, encoding='utf-8') as fh:
        text = fh.read()
    check("window.addEventListener('beforeunload', warnBeforeClose);" in text,
          'the page registers its close warning')
    check('id="save-pending"' in text and 'hidden' in text.split('id="save-pending"')[1][:20],
          'the saving chip is in the page and starts hidden')
    root = tempfile.mkdtemp(prefix='save_binding_page_')
    try:
        H.run(H.build(ANNOTATOR, SCENARIOS), root, subprocess.run, check)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if _fail == 0 else "%d FAILED" % _fail)
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
