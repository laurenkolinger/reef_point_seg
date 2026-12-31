"""Module: test_kept_edit_page.py

Purpose: a click add, a box add or a drawn edit that the server refused
because the frame changed after the window loaded it (another window or an
import saved it) is kept, so the person sends it again with one press instead
of redoing it; every other refusal keeps nothing and its lasting line says
what to redo (A03b). Runs the annotator page's own JavaScript under node
against the binding fake server of _annotator_page_harness.py.

Cases: each of the three keepable edits is kept and sent again, after the
frame is reopened, under the frame's new revision and with what was armed
when it was made; a drawn edit whose mask is gone is not sent and the line
says to draw it again; Drop discards and says so; two refused edits are both
kept and sent in order; a refusal the edit cannot survive (another picture,
no binding, a model edit or a merge) keeps nothing; the kept edit outlives a
switch to another frame; a frame that left the batch; a reopened picture that
does not arrive in time; closing the tab warns while an edit is kept; the
kept line and its buttons are in the page with tooltips and set no text
below 12 px; a drawn edit refused
after a switch to another frame is kept and its line names its frame; a
reopen of the frame on screen saves it before reading it.

Inputs: none. Outputs: PASS/FAIL lines; exit 1 on any failure.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_combinedAnnotate/tests/test_kept_edit_page.py
(VEGA_ANNOTATOR=editMasks runs it on Edit Masks; test_kept_edit_page_edit.py does that.)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _annotator_page_harness as H

# The annotator page under test: the combined annotator unless VEGA_ANNOTATOR
# names another.
ANNOTATOR = os.environ.get('VEGA_ANNOTATOR', 'combinedAnnotate')
# The legibility floor of the workflow-page design language: no rendered text
# below 12 px (docs/superpowers/specs/2026-09-02-workflow-page-design.md).
MIN_TEXT_PX = 12
# The page's own wait for a reopened frame's picture before Send again gives
# the edit back (the harness runs with a short one).
PAGE_PICTURE_WAIT_MS = 10000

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
          'F2.jpg': {masks: [mk(0, 'pending')], image_id: 'img-F2.jpg', revision: 'F2.jpg-r0'}};
}
function start() {
  reset([], 'F1.jpg');
  currentData = null; decodedPicture = null; numKeyDown = null; armedReview = false;
  images = [{filename: 'F1.jpg', image_id: 'img-F1.jpg'}, {filename: 'F2.jpg', image_id: 'img-F2.jpg'}];
  serverBinding = true; serverFrames = frames();
}
async function openFrame(i) { await selectImage(i); await settle(); }
// Another window saves F1: the server's revision moves past the one shown here.
function otherWindowSaves(file) { serverFrames[file].revision = file + '-r9'; }
const posts = (file, route) => fetchLog.filter(c => c.method === 'POST' && c.url === `/api/image/${file}/${route}`);
const kept = () => (typeof keptEdits === 'undefined' ? [] : keptEdits);
const keptLine = () => document.getElementById('kept-edit');
const keptText = () => document.getElementById('kept-edit-text').textContent;
const line = () => statusEl().textContent;
async function sendAgain() { if (typeof sendKeptEdits === 'function') { await sendKeptEdits(); await settle(); } }
function dropKept() { if (typeof dropKeptEdits === 'function') dropKeptEdits(); }
const stroke = [{x: 1, y: 1}, {x: 5, y: 1}, {x: 5, y: 5}];

// 1. A click add refused because the frame changed is kept, and the lasting line says how to send it.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
numKeyDown = 0;
await addMaskAt(12, 34);
const firstAdd = posts('F1.jpg', 'add')[0];
want(firstAdd && firstAdd.body.species === 'PA', 'the first add went out armed with PA');
want(kept().length === 1 && kept()[0].kind === 'add' && kept()[0].filename === 'F1.jpg', 'the refused click add is kept');
want(/^F1\.jpg changed after this window loaded it, so your click add was not saved\. It is kept: press Send again to send it to the frame as it is now\.$/.test(line()),
     'the lasting line says it is kept and how to send it (got: ' + line() + ')');
want(statusEl().classList.contains('conflict'), 'in the lasting error style');
want(keptLine().hidden === false && keptText() === '1 kept edit', 'the kept line shows one kept edit (got: ' + keptText() + ')');
want(closeTabWarns(), 'closing the tab warns while an edit is kept');

// 2. Send again reopens F1 and sends the same click, armed as it was, to the frame as it is now.
numKeyDown = 1;
fetchLog = [];
await sendAgain();
const resent = posts('F1.jpg', 'add');
want(fetchLog.findIndex(c => c.method === 'GET' && c.url === '/api/image/F1.jpg') >= 0
     && fetchLog.findIndex(c => c.method === 'GET' && c.url === '/api/image/F1.jpg')
        < fetchLog.findIndex(c => c.method === 'POST'), 'Send again reopens F1 before it sends');
want(resent.length === 1 && resent[0].body.click_x === 12 && resent[0].body.click_y === 34,
     'the same click point is sent again');
want(resent.length === 1 && resent[0].body.species === 'PA' && resent[0].body.category === firstAdd.body.category,
     'with the label armed when it was made, not the one armed now');
want(resent.length === 1 && resent[0].headers['X-Annotator-Revision'] === 'F1.jpg-r9'
     && resent[0].headers['X-Annotator-Image'] === 'img-F1.jpg',
     'under the revision and picture of the frame as it is now');
want(serverFrames['F1.jpg'].revision === 'F1.jpg-r10', 'the server took it');
want(kept().length === 0 && keptLine().hidden === true, 'nothing is kept once it is sent');
want(!closeTabWarns(), 'and closing the tab no longer warns');

// 3. A box add is kept and sent again with the same box.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
await doBoxAdd([10, 20, 30, 40]);
want(kept().length === 1 && kept()[0].kind === 'add_box', 'the refused box add is kept');
want(/so your box add was not saved/.test(line()), 'the line names the box add (got: ' + line() + ')');
fetchLog = [];
await sendAgain();
const box = posts('F1.jpg', 'add_box');
want(box.length === 1 && JSON.stringify(box[0].body.box) === '[10,20,30,40]'
     && box[0].headers['X-Annotator-Revision'] === 'F1.jpg-r9', 'the same box is sent under the new revision');

// 4. A drawn edit is kept and sent again while its mask is on the frame.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
selectedMask = 1;
await submitDrawEdit(stroke);
want(kept().length === 1 && kept()[0].kind === 'draw_edit' && kept()[0].maskId === 1, 'the refused drawn edit is kept with its mask');
want(/so your drawn edit was not saved/.test(line()), 'the line names the drawn edit (got: ' + line() + ')');
fetchLog = [];
await sendAgain();
const drawn = posts('F1.jpg', 'draw_edit');
want(drawn.length === 1 && drawn[0].body.mask_id === 1 && JSON.stringify(drawn[0].body.path) === '[[1,1],[5,1],[5,5]]'
     && drawn[0].headers['X-Annotator-Revision'] === 'F1.jpg-r9', 'the same stroke goes to the same mask under the new revision');

// 5. A drawn edit whose mask is gone after the reopen is not sent; the line says what to redo.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
selectedMask = 1;
await submitDrawEdit(stroke);
serverFrames['F1.jpg'].masks = serverFrames['F1.jpg'].masks.filter(m => m.id !== 1);
fetchLog = [];
await sendAgain();
want(posts('F1.jpg', 'draw_edit').length === 0, 'nothing is sent for a mask no longer on the frame');
want(/^Mask B is no longer on F1\.jpg, so its kept drawn edit was not sent: press Drop, then draw it again on the mask you want\.$/.test(line()),
     'the line names the mask and says to drop the edit and draw it again (got: ' + line() + ')');
want(statusEl().classList.contains('conflict') && kept().length === 1 && keptLine().hidden === false,
     'in the lasting line, with the edit still kept until Drop');
dropKept(); await settle();
want(kept().length === 0 && keptLine().hidden === true, 'Drop then discards it');

// 5b (K3). Another window merged mask B away and a new OA mask took id 1: the
// kept stroke made on B (PA) is not sent to that mask; it stays until Drop.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
selectedMask = 1;
await submitDrawEdit(stroke);
want(kept().length === 1 && kept()[0].maskId === 1, 'the stroke on B is kept');
serverFrames['F1.jpg'].masks = [mk(0, 'pending'), {id: 1, status: 'pending', species: 'OA', label: 'C'}];
fetchLog = [];
await sendAgain();
want(posts('F1.jpg', 'draw_edit').length === 0, 'nothing is sent to the new mask that took id 1');
want(/^Mask C on F1\.jpg is no longer the mask your stroke was drawn on, so its kept drawn edit was not sent: press Drop, then draw it again on the mask you want\.$/.test(line()),
     'one sentence says the mask changed and what to do (got: ' + line() + ')');
want(kept().length === 1 && keptLine().hidden === false && statusEl().classList.contains('conflict'),
     'the edit stays kept, beside Drop');
await sendAgain();
want(posts('F1.jpg', 'draw_edit').length === 0 && kept().length === 1, 'a second Send again still sends nothing');
dropKept(); await settle();
want(kept().length === 0 && keptLine().hidden === true, 'Drop discards it');

// 5c. The same mask relabelled from PA to OA by another window is not the
// mask the stroke was drawn on either.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
selectedMask = 1;
await submitDrawEdit(stroke);
serverFrames['F1.jpg'].masks = [mk(0, 'pending'), {id: 1, status: 'pending', species: 'OA', label: 'B'}];
fetchLog = [];
await sendAgain();
want(posts('F1.jpg', 'draw_edit').length === 0 && kept().length === 1,
     'a relabelled mask at the same id gets nothing, and the edit stays kept');
dropKept(); await settle();

// 6. Drop discards the kept edit, says so, and sends nothing.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
await addMaskAt(3, 4);
fetchLog = [];
dropKept(); await settle();
want(kept().length === 0 && keptLine().hidden === true && fetchLog.length === 0, 'Drop sends nothing and keeps nothing');
want(/^The kept click add on F1\.jpg was dropped\.$/.test(line()), 'the line says what was dropped (got: ' + line() + ')');
want(!closeTabWarns(), 'closing the tab no longer warns');

// 7. Two refused edits in a row are both kept and sent in order.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
await addMaskAt(3, 4);
await doBoxAdd([1, 2, 3, 4]);
want(kept().length === 2 && keptText() === '2 kept edits', 'both are kept (got: ' + keptText() + ')');
fetchLog = [];
await sendAgain();
const order = fetchLog.filter(c => c.method === 'POST').map(c => c.url.split('/').pop() + '@' + c.headers['X-Annotator-Revision']);
want(order.join(',') === 'add@F1.jpg-r9,add_box@F1.jpg-r10', 'they go out in order, each on the revision before it (got: ' + order + ')');
want(kept().length === 0, 'nothing is left kept');

// 8. A refusal the edit cannot survive keeps nothing; the server's sentence says what to redo.
start(); await openFrame(0);
decodedPicture.imageId = 'img-elsewhere'; currentData.decodedImageId = 'img-elsewhere';
await addMaskAt(3, 4);
want(kept().length === 0 && /^Reopen the frame/.test(line()) && statusEl().classList.contains('conflict'),
     'a click add made over another picture is not kept (got: ' + line() + ')');
start(); await openFrame(0);
currentData.revision = '';
await doBoxAdd([1, 2, 3, 4]);
want(kept().length === 0 && /^Reload the page/.test(line()), 'a box add that named no frame is not kept (got: ' + line() + ')');
const staleAnswer = {ok: false, binding: 'frame', error: STALE_TEXT};
for (const kind of ['refine', 'rebox', 'rerun', 'merge', 'merge_many', 'merge_same_id', 'undo_refine', 'reload', 'scan_keep']) {
  start(); await openFrame(0);
  const took = typeof keepRefusedEdit === 'function' ? keepRefusedEdit(staleAnswer, {kind, filename: 'F1.jpg'}) : false;
  want(took === true && kept().length === 0 && line() === STALE_TEXT && statusEl().classList.contains('conflict'),
       'a refused ' + kind + ' is not kept and the lasting line says to make it again');
}
want(typeof keepRefusedEdit === 'function' && keepRefusedEdit({ok: false, error: 'no mask'}, {kind: 'add', filename: 'F1.jpg'}) === false
     && kept().length === 0, 'an ordinary failure is left to the caller');

// 9. The kept edit outlives a switch to another frame; Send again reopens its own frame.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
await addMaskAt(5, 6);
await openFrame(1);
want(currentData.filename === 'F2.jpg' && kept().length === 1 && keptLine().hidden === false,
     'the kept edit stays while another frame is open');
fetchLog = [];
await sendAgain();
want(currentData.filename === 'F1.jpg' && posts('F1.jpg', 'add').length === 1 && posts('F2.jpg', 'add').length === 0,
     'Send again reopens F1 and sends it there, never to F2');

// 10. A kept edit whose frame left the batch is not sent; the line says to make it again.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
await addMaskAt(5, 6);
images = images.filter(im => im.filename !== 'F1.jpg');
fetchLog = [];
await sendAgain();
want(fetchLog.filter(c => c.method === 'POST').length === 0 && kept().length === 0,
     'nothing is sent for a frame no longer in the batch');
want(/^F1\.jpg is no longer in this batch, so the kept click add was not sent: open F1\.jpg and make it again\.$/.test(line()),
     'the line says to open the frame and make it again (got: ' + line() + ')');

// 11. A reopened picture that does not arrive in time gives the edit back to keep.
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
await addMaskAt(5, 6);
holdPicture('F1.jpg');
fetchLog = [];
await sendAgain();
want(posts('F1.jpg', 'add').length === 0 && kept().length === 1 && keptLine().hidden === false,
     'nothing is sent before the picture shows, and the edit stays kept');
want(/^F1\.jpg is still loading, so the kept click add was not sent\. Press Send again once its picture shows\.$/.test(line()),
     'the line says to press Send again once the picture shows (got: ' + line() + ')');
releasePicture('F1.jpg'); await settle();
fetchLog = [];
await sendAgain();
want(posts('F1.jpg', 'add').length === 1 && kept().length === 0, 'once it shows, Send again sends it');
// F1 is the frame on screen now: the reopen waits for its own save, or the
// read can come back with the revision from before that save.
const reopenOrder = fetchLog.filter(c => c.url === '/api/image/F1.jpg/masks' || c.url === '/api/image/F1.jpg')
  .map(c => c.method);
want(reopenOrder.join(',') === 'PUT,GET', 'reopening the frame on screen saves it before reading it (got: ' + reopenOrder + ')');

// 12. A drawn edit refused after the person moved to the next frame is kept,
// and its line names the frame it belongs to (D3 for a kept edit).
start(); await openFrame(0);
otherWindowSaves('F1.jpg');
selectedMask = 1;
serverWriteDelayMs = MASK_WRITE_TIMEOUT_MS * 2;
const strokeOut = submitDrawEdit(stroke);
await openFrame(1);
await strokeOut; await settle();
serverWriteDelayMs = 0;
want(currentData.filename === 'F2.jpg' && kept().length === 1 && kept()[0].filename === 'F1.jpg',
     'the stroke refused after the switch is kept for F1, and F2 stays open');
want(/^F1\.jpg changed after this window loaded it, so your drawn edit was not saved\. It is kept/.test(line()),
     'the lasting line names F1 (got: ' + line() + ')');
fetchLog = [];
await sendAgain();
want(currentData.filename === 'F1.jpg' && posts('F1.jpg', 'draw_edit').length === 1 && kept().length === 0,
     'Send again reopens F1 and sends the stroke there');
"""


def markup_checks(text):
    """The kept line and its two buttons are in the page, start hidden, and
    carry tooltips; the three keepable edits keep a refusal; the close
    warning counts kept edits; the page waits PAGE_PICTURE_WAIT_MS."""
    block = re.search(r'<span class="kept-edit" id="kept-edit" hidden[^>]*>(.*?)</span>\s*</span>', text, re.S)
    check(block is not None, 'the kept line is in the page and starts hidden')
    if block:
        span = text[block.start():text.index('>', block.start())]
        check('title="VICARIUS kept' in span, 'the kept line carries a tooltip naming what it holds')
        for label, fn in (('Send again', 'sendKeptEdits()'), ('Drop', 'dropKeptEdits()')):
            btn = re.search(r'<button[^>]*onclick="%s"[^>]*>%s</button>' % (re.escape(fn), label), block.group(1))
            check(btn is not None and 'title="Press this to' in btn.group(0),
                  'the %s button calls %s and carries a tooltip' % (label, fn))
    for fn in ('addMaskAt', 'doBoxAdd', 'submitDrawEdit'):
        body = re.search(r'async function %s\(.*?\n}\n' % fn, text, re.S)
        check(body is not None and 'keepRefusedEdit(data,' in body.group(0),
              '%s keeps a refusal through keepRefusedEdit' % fn)
    close = re.search(r'function warnBeforeClose\(.*?\n}\n', text, re.S)
    check(close is not None and 'keptEdits.length' in close.group(0), 'the close warning counts kept edits')
    rules = re.findall(r'^\.kept-edit[^{]*\{[^}]*\}', text, re.M)
    sizes = [float(v) for rule in rules for v in re.findall(r'font-size:\s*([0-9.]+)px', rule)]
    check(rules and sizes and min(sizes) >= MIN_TEXT_PX,
          'the kept line and its buttons set no text below %d px: %s' % (MIN_TEXT_PX, sizes))
    wait = re.search(r'const KEPT_PICTURE_WAIT_MS = (\d+);', text)
    check(wait is not None and int(wait.group(1)) == PAGE_PICTURE_WAIT_MS,
          'the page waits %d ms for a reopened picture' % PAGE_PICTURE_WAIT_MS)


def main():
    """Run the scenarios and the markup checks on the page VEGA_ANNOTATOR names."""
    with open(H.template_path(ANNOTATOR), encoding='utf-8') as fh:
        markup_checks(fh.read())
    root = tempfile.mkdtemp(prefix='kept_edit_page_')
    try:
        H.run(H.build(ANNOTATOR, SCENARIOS), root, subprocess.run, check)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if _fail == 0 else "%d FAILED" % _fail)
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
