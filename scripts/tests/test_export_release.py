"""scripts/_export_release.py: an interrupted export keeps the last valid release.

Mandatory case "Failed export and failed registry write" (A05). A training
export cut at any point (the process killed, the disk full, an exception
part way through) leaves the last complete export exactly as it was and
readable by Train; a half-written export is never read by Train; the next
export says in one sentence that the earlier attempt was cut and where its
pieces went (moved aside, never deleted); and Train reads only the pictures
and label files the release names. No picture is copied per export.

Covers: a first export; a second export cut by SIGKILL at every step and by
an exception at every step; a disk-full write; the move of an existing
top-level export (absolute and relative picture links) into its first
generation, killed at every step; two exports at once; hostile releases (a
pointer out of the folder, an unreadable release.json, a named label file
gone); Train's view over a release, an old export_manifest.csv and an old
cross-project composite.json; pinned_split.py end to end.

Run: env/bin/python scripts/tests/test_export_release.py   (CUDA_VISIBLE_DEVICES="")
"""
import csv
import errno
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import _isolation  # noqa: E402
_isolation.install()

_R = []
_TMP = []
MANIFEST_FIELDS = ['basename', 'n_masks', 'label_file', 'image_file', 'outcome',
                   'preview_file', 'batch_name', 'image_path']
PINNED = os.path.join(SCRIPTS, 'TCRMPtrain_oceankindCV', 'src', 'pinned_split.py')


def _rel():
    """The module under test, imported on first use so a missing module is a FAIL line."""
    import _export_release as R
    return R


def check(c, m):
    if not c:
        raise AssertionError(m)


def run(fn):
    try:
        fn()
        _R.append((fn.__name__, True, ""))
        print(f"  PASS {fn.__name__}")
    except Exception as e:  # noqa: BLE001
        _R.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {e}")
    finally:
        try:
            _rel().FAULT_HOOK = None
        except Exception:  # noqa: BLE001
            pass


def tmpdir(prefix):
    d = tempfile.mkdtemp(prefix=prefix)
    _TMP.append(d)
    return d


def frame_name(i):
    """A TCRMP frame name: T1xx is training, T5xx validation, T6xx test."""
    return f"TCRMP20240101_clip_BWR_T{[1, 5, 6][i % 3]}{i:02d}.jpeg"


def picture_store(root, n):
    """n small picture files under <root>/routed_input/raw, standing in for the real frames."""
    raw = os.path.join(root, 'routed_input', 'raw')
    os.makedirs(raw, exist_ok=True)
    paths = []
    for i in range(n):
        p = os.path.join(raw, frame_name(i))
        with open(p, 'wb') as fh:
            fh.write(b'\xff\xd8' + bytes([i % 256]) * 64)
        paths.append(p)
    return paths


def write_batch(gen_dir, pictures, labels, relative=False):
    """Write one batch into gen_dir the way the annotators' exporter does:
    a link per picture, a label file per frame written by rename, and the
    cumulative manifest merged by basename."""
    imgs = os.path.join(gen_dir, 'all_images')
    lbls = os.path.join(gen_dir, 'all_labels')
    os.makedirs(imgs, exist_ok=True)
    os.makedirs(lbls, exist_ok=True)
    rows = {}
    mpath = os.path.join(gen_dir, 'export_manifest.csv')
    if os.path.exists(mpath):
        with open(mpath, newline='') as fh:
            rows = {r['basename']: r for r in csv.DictReader(fh)}
    for pic, text in zip(pictures, labels):
        name = os.path.basename(pic)
        stem = os.path.splitext(name)[0]
        dest = os.path.join(imgs, name)
        if not os.path.lexists(dest):
            target = os.path.relpath(pic, imgs) if relative else pic
            os.symlink(target, dest)
        tmp = os.path.join(lbls, stem + '.txt.tmp')
        with open(tmp, 'w') as fh:
            fh.write(text)
        os.replace(tmp, os.path.join(lbls, stem + '.txt'))
        rows[stem] = {'basename': stem, 'n_masks': '1' if text else '0', 'label_file': stem + '.txt',
                      'image_file': name, 'outcome': 'exported_with_masks' if text else 'exported_empty',
                      'preview_file': '', 'batch_name': 'b', 'image_path': pic}
    with open(mpath, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])
    with open(os.path.join(gen_dir, 'data.yaml'), 'w') as fh:
        fh.write('path: x\ntrain: all_images\nval: all_images\nnc: 1\nnames:\n  0: PA\n')
    with open(os.path.join(gen_dir, 'export_log.txt'), 'a') as fh:
        fh.write(f'exported {len(pictures)}\n')


def export(export_dir, pictures, labels, relative=False):
    """One complete export through the release module; returns the attempt."""
    R = _rel()
    with R.ExportAttempt(export_dir) as a:
        write_batch(a.gen_dir, pictures, labels, relative=relative)
        a.publish()
    return a


def view_of(export_dir):
    """What a reader sees at the top of the export: every picture link's real
    target, every label file's bytes, the manifest and data.yaml bytes."""
    out = {}
    imgs = os.path.join(export_dir, 'all_images')
    lbls = os.path.join(export_dir, 'all_labels')
    for n in sorted(os.listdir(imgs)):
        out['img:' + n] = os.path.realpath(os.path.join(imgs, n))
        check(os.path.exists(os.path.join(imgs, n)), f"picture link {n} resolves")
    for n in sorted(os.listdir(lbls)):
        with open(os.path.join(lbls, n), 'rb') as fh:
            out['lbl:' + n] = hashlib.sha256(fh.read()).hexdigest()
    for n in ('export_manifest.csv', 'data.yaml'):
        p = os.path.join(export_dir, n)
        if os.path.exists(p):
            with open(p, 'rb') as fh:
                out[n] = hashlib.sha256(fh.read()).hexdigest()
    return out


def files_under(path):
    n = 0
    for _root, dirs, files in os.walk(path):
        n += len(files) + sum(1 for d in dirs if os.path.islink(os.path.join(_root, d)))
    return n


def first_release(prefix, n=6):
    d = tmpdir(prefix)
    exp = os.path.join(d, 'step4test_combinedAnnotate')
    os.makedirs(exp)
    pics = picture_store(d, n + 4)
    export(exp, pics[:n], ['0 0.1 0.1 0.2 0.1 0.2 0.2\n' if i % 2 else '' for i in range(n)])
    return d, exp, pics


def _child_export(export_dir, pictures, labels, kill_at, kill_mid_labels):
    """Runs in a forked child: an export that SIGKILLs itself at one step."""
    R = _rel()

    def hook(name):
        if name == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)
    R.FAULT_HOOK = hook
    with R.ExportAttempt(export_dir) as a:
        if kill_mid_labels:
            write_batch(a.gen_dir, pictures[:1], labels[:1])
            os.kill(os.getpid(), signal.SIGKILL)
        write_batch(a.gen_dir, pictures, labels)
        a.publish()


def killed_export(export_dir, pictures, labels, kill_at=None, kill_mid_labels=False):
    ctx = multiprocessing.get_context('fork')
    p = ctx.Process(target=_child_export, args=(export_dir, pictures, labels, kill_at, kill_mid_labels))
    p.start()
    p.join(60)
    return p.exitcode


STEPS = ('locked', 'recovered', 'seeded', 'release_written', 'switched', 'linked', 'rotated')


def test_first_export_publishes_a_generation_behind_fixed_links():
    R = _rel()
    d, exp, pics = first_release('a05_first_')
    cur = os.path.join(exp, R.RELEASE_DIR, R.CURRENT)
    check(os.path.islink(cur), "_export/current is a link")
    gen = os.path.realpath(cur)
    check(os.path.isfile(os.path.join(gen, R.RELEASE_FILE)), "the generation holds release.json")
    for name in ('all_images', 'all_labels', 'data.yaml', 'export_manifest.csv', 'export_log.txt'):
        top = os.path.join(exp, name)
        check(os.path.islink(top), f"{name} at the top is a link")
        check(not os.path.isabs(os.readlink(top)), f"{name}'s link is relative: {os.readlink(top)}")
        check(os.path.realpath(top) == os.path.join(gen, name), f"{name} resolves into the current generation")
    with open(os.path.join(gen, R.RELEASE_FILE)) as fh:
        rel = json.load(fh)
    check(sorted(rel['images']) == sorted(os.path.basename(p) for p in pics[:6]),
          f"release.json names the six pictures: {sorted(rel['images'])}")
    check(rel['images'][frame_name(0)] == os.path.splitext(frame_name(0))[0] + '.txt', "and each one's label file")


def test_second_export_reuses_links_and_copies_no_picture():
    R = _rel()
    d, exp, pics = first_release('a05_links_')
    g1 = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    export(exp, pics[6:8], ['', '0 0.3 0.3 0.4 0.3 0.4 0.4\n'])
    g2 = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    check(g1 != g2, "a new generation is current")
    lbl = os.path.splitext(frame_name(1))[0] + '.txt'
    check(os.stat(os.path.join(g1, 'all_labels', lbl)).st_ino == os.stat(os.path.join(g2, 'all_labels', lbl)).st_ino,
          "an unchanged label file is a hard link, not a copy")
    for n in os.listdir(os.path.join(g2, 'all_images')):
        check(os.path.islink(os.path.join(g2, 'all_images', n)), f"picture {n} is a link")
    check(len(os.listdir(os.path.join(exp, 'all_images'))) == 8, "the release holds all eight pictures")
    check(os.path.isdir(g1), "the generation before stays for a rollback")


def test_kill_at_every_step_keeps_the_last_release():
    R = _rel()
    for step in STEPS + ('mid_labels',):
        d, exp, pics = first_release('a05_kill_')
        before = view_of(exp)
        code = killed_export(exp, pics[6:9], ['', '0 0.5 0.5 0.6 0.5 0.6 0.6\n', ''],
                             kill_at=None if step == 'mid_labels' else step,
                             kill_mid_labels=(step == 'mid_labels'))
        check(code == -signal.SIGKILL, f"{step}: the child was killed ({code})")
        after = view_of(exp)
        published = step in ('switched', 'linked', 'rotated')
        if published:
            check(len([k for k in after if k.startswith('img:')]) == 9,
                  f"{step}: killed after the switch, the new release is whole")
        else:
            check(after == before, f"{step}: the last release is exactly as it was")
        v = R.training_view(exp)
        check(sorted(v.names) == sorted(k[4:] for k in after if k.startswith('img:')),
              f"{step}: Train reads exactly the published release")
        a = export(exp, pics[9:10], [''])
        if published:
            check(a.notice == '', f"{step}: a published export is not reported as cut: {a.notice!r}")
        elif step in ('locked', 'recovered'):
            # Killed before the new generation existed: nothing was written,
            # so the sentence says the attempt was cut and nothing needed moving.
            check(a.notice.count('.') == 1 and 'cut' in a.notice and 'nothing to move' in a.notice,
                  f"{step}: the next export says in one sentence it was cut before writing: {a.notice!r}")
        else:
            check(a.notice.count('.') == 1 and 'cut' in a.notice and '_superseded' in a.notice,
                  f"{step}: the next export says in one sentence it was cut and where the pieces went: {a.notice!r}")
            hold = os.path.join(exp, '_superseded')
            check(os.path.isdir(hold) and files_under(hold) > 0, f"{step}: the pieces were moved aside, not deleted")
        with open(os.path.join(exp, 'export_log.txt')) as fh:
            log = fh.read()
        if a.notice:
            check(a.notice in log, f"{step}: the sentence is in export_log.txt")


def test_exception_at_every_step_keeps_the_last_release():
    R = _rel()
    for step in STEPS:
        d, exp, pics = first_release('a05_exc_')
        before = view_of(exp)

        def hook(name, _s=step):
            if name == _s:
                raise RuntimeError(f"injected at {_s}")
        R.FAULT_HOOK = hook
        raised = False
        try:
            export(exp, pics[6:8], ['', ''])
        except RuntimeError:
            raised = True
        R.FAULT_HOOK = None
        check(raised, f"{step}: the injected error reaches the caller")
        if step in ('switched', 'linked', 'rotated'):
            check(len(os.listdir(os.path.join(exp, 'all_images'))) == 8, f"{step}: after the switch the new release stands")
        else:
            check(view_of(exp) == before, f"{step}: the last release is exactly as it was")
        a = export(exp, pics[8:9], [''])
        check(os.path.exists(os.path.join(exp, 'all_images', frame_name(8))), f"{step}: the next export publishes")
        if step not in ('switched', 'linked', 'rotated', 'locked', 'recovered'):
            check('cut' in a.notice, f"{step}: and says the earlier attempt was cut: {a.notice!r}")


def test_disk_full_while_writing_keeps_the_last_release():
    R = _rel()
    d, exp, pics = first_release('a05_full_')
    before = view_of(exp)
    real_replace = os.replace
    calls = {'n': 0}

    def full(src, dst, *a, **k):
        if str(dst).endswith('.txt'):
            calls['n'] += 1
            if calls['n'] == 2:
                raise OSError(errno.ENOSPC, 'No space left on device', dst)
        return real_replace(src, dst, *a, **k)
    os.replace = full
    try:
        try:
            export(exp, pics[6:9], ['', '', ''])
            raise AssertionError("a full disk must stop the export")
        except OSError as e:
            check(e.errno == errno.ENOSPC, "the full-disk error reaches the caller")
    finally:
        os.replace = real_replace
    check(view_of(exp) == before, "the last release is exactly as it was")
    a = export(exp, pics[6:7], [''])
    check('cut' in a.notice, f"the next export says so: {a.notice!r}")


def _legacy_export(d, pics, relative):
    """An export written by the code before generations: real folders at the top."""
    exp = os.path.join(d, 'step4test_combinedAnnotate')
    os.makedirs(exp)
    write_batch(exp, pics, ['' if i % 2 else '0 0.1 0.1 0.2 0.1 0.2 0.2\n' for i in range(len(pics))],
                relative=relative)
    return exp


def test_existing_export_moves_into_its_first_generation():
    R = _rel()
    for relative in (False, True):
        d = tmpdir('a05_legacy_')
        pics = picture_store(d, 6)
        exp = _legacy_export(d, pics[:4], relative)
        before = view_of(exp)
        a = export(exp, pics[4:5], [''])
        check(os.path.islink(os.path.join(exp, 'all_labels')), f"relative={relative}: all_labels is now a link")
        after = view_of(exp)
        for k, v in before.items():
            if k.startswith(('img:', 'lbl:')):
                check(after.get(k) == v, f"relative={relative}: {k} unchanged after the move")
        check(len([k for k in after if k.startswith('img:')]) == 5, "the new frame joins the four old ones")
        hold = os.path.join(exp, '_superseded')
        check(files_under(hold) >= 8, f"relative={relative}: the old real folders were moved aside, not removed")


def test_kill_while_moving_an_existing_export():
    R = _rel()
    for step in ('migrate_seeded', 'migrate_switched', 'migrate_linked_all_images',
                 'migrate_linked_all_labels', 'migrate_done'):
        d = tmpdir('a05_legkill_')
        pics = picture_store(d, 6)
        exp = _legacy_export(d, pics[:4], True)
        before = view_of(exp)
        code = killed_export(exp, pics[4:5], [''], kill_at=step)
        check(code == -signal.SIGKILL, f"{step}: killed")
        mid = view_of(exp)
        check({k: v for k, v in mid.items() if k.startswith(('img:', 'lbl:'))}
              == {k: v for k, v in before.items() if k.startswith(('img:', 'lbl:'))},
              f"{step}: the old export reads the same at every instant")
        a = export(exp, pics[4:5], [''])
        check(len(os.listdir(os.path.join(exp, 'all_images'))) == 5, f"{step}: the next export finishes the move and publishes")
        if step in ('migrate_switched', 'migrate_linked_all_images'):
            check('nothing to move' not in a.notice and 'finished moving the old export in' in a.notice
                  and '_superseded/' in a.notice,
                  f"{step}: the next export says it finished the move and where the old flat files are: {a.notice!r}")


def test_a_disk_without_hard_links_is_said_plainly():
    """N2: an export folder whose disk refuses hard links stops every export
    with one plain sentence saying why and that nothing changed."""
    R = _rel()
    d, exp, pics = first_release('a05_nolink_')
    before = view_of(exp)
    real_link = os.link

    def refuse(src, dst, *a, **k):
        raise OSError(errno.EXDEV, 'Invalid cross-device link', dst)

    os.link = refuse
    try:
        try:
            export(exp, pics[6:7], [''])
            check(False, "an export with no hard links stops")
        except Exception as e:  # noqa: BLE001
            check(isinstance(e, R.ReleaseError), f"it stops with a release error: {type(e).__name__}")
            msg = R.failure_sentence(e)
            check(msg.startswith("The export stopped because the disk holding ") and "hard links" in msg
                  and "nothing changed" in msg and msg.endswith(".") and "[Errno" not in msg,
                  f"one plain sentence says why and that nothing changed: {msg!r}")
    finally:
        os.link = real_link
    check(view_of(exp) == before, "the last release is exactly as it was")
    other = R.failure_sentence(RuntimeError("boom"))
    check(other.startswith("The export stopped before it was published") and other.endswith("boom"),
          f"any other cut keeps its sentence: {other!r}")
    here = os.path.dirname(os.path.abspath(__file__))
    for sub in ('TCRMPclip_combinedAnnotate', 'TCRMPclip_editMasks'):
        with open(os.path.join(here, '..', sub, 'src', 'app.py'), encoding='utf-8') as fh:
            src = fh.read()
        check("failure_sentence(e)" in src, f"{sub} answers a cut export with that sentence")


def _child_plain(export_dir, pictures, labels, go):
    go.wait(30)
    export(export_dir, pictures, labels)


def test_two_exports_at_once_are_taken_in_turn():
    d, exp, pics = first_release('a05_two_')
    ctx = multiprocessing.get_context('fork')
    go = ctx.Event()
    ps = [ctx.Process(target=_child_plain, args=(exp, [pics[6 + i]], [''], go)) for i in range(2)]
    for p in ps:
        p.start()
    go.set()
    for p in ps:
        p.join(60)
    check([p.exitcode for p in ps] == [0, 0], f"both exports finished: {[p.exitcode for p in ps]}")
    names = sorted(os.listdir(os.path.join(exp, 'all_images')))
    check(frame_name(6) in names and frame_name(7) in names, "neither batch was lost to the other")


def test_lock_lives_off_the_synced_drive():
    R = _rel()
    d, exp, pics = first_release('a05_lockhome_')
    p = R.lock_path(exp)
    check(p.startswith(os.path.expanduser('~/.local/state/vicarius/')), f"the lock is under ~/.local/state/vicarius: {p}")
    for root, _dirs, files in os.walk(exp):
        check(not any(f.endswith('.lock') for f in files), f"no lock file inside the export: {root}")


def test_hostile_release_pointers_are_refused():
    R = _rel()
    d, exp, pics = first_release('a05_hostile_')
    cur = os.path.join(exp, R.RELEASE_DIR, R.CURRENT)
    os.replace(cur, cur + '.keep')
    os.symlink('../../..', cur)
    try:
        R.training_view(exp)
        raise AssertionError("a pointer out of _export must be refused")
    except R.ReleaseError as e:
        check('current' in str(e), f"the refusal names the pointer: {e}")
    os.unlink(cur)
    os.replace(cur + '.keep', cur)
    gen = os.path.realpath(cur)
    with open(os.path.join(gen, R.RELEASE_FILE), 'w') as fh:
        fh.write('{not json')
    try:
        R.training_view(exp)
        raise AssertionError("an unreadable release.json must be refused")
    except R.ReleaseError as e:
        check('release.json' in str(e), f"the refusal names the file: {e}")


def test_train_never_reads_a_file_the_release_does_not_name():
    R = _rel()
    d, exp, pics = first_release('a05_unnamed_')
    gen = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    stray = pics[9]
    os.symlink(stray, os.path.join(gen, 'all_images', os.path.basename(stray)))
    with open(os.path.join(gen, 'all_labels', os.path.splitext(os.path.basename(stray))[0] + '.txt'), 'w') as fh:
        fh.write('')
    v = R.training_view(exp)
    check(os.path.basename(stray) not in v.names, "the stray picture is not named")
    check(v.unnamed_images == [os.path.basename(stray)], f"and is counted as unnamed: {v.unnamed_images}")
    os.unlink(os.path.join(gen, 'all_labels', os.path.splitext(frame_name(0))[0] + '.txt'))
    try:
        R.training_view(exp)
        raise AssertionError("a named label file that is gone must stop Train")
    except R.ReleaseError as e:
        check('missing' in str(e), f"the refusal says a named file is missing: {e}")


def test_train_follows_an_old_export_manifest():
    R = _rel()
    d = tmpdir('a05_oldmanifest_')
    pics = picture_store(d, 4)
    exp = _legacy_export(d, pics[:3], False)
    # The 129 case: an empty label file left on disk while the manifest row says left out.
    os.symlink(pics[3], os.path.join(exp, 'all_images', os.path.basename(pics[3])))
    with open(os.path.join(exp, 'all_labels', os.path.splitext(os.path.basename(pics[3]))[0] + '.txt'), 'w') as fh:
        fh.write('')
    with open(os.path.join(exp, 'export_manifest.csv'), 'a', newline='') as fh:
        csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS).writerow(
            {'basename': os.path.splitext(os.path.basename(pics[3]))[0], 'n_masks': '0', 'label_file': '',
             'image_file': '', 'outcome': 'left_out_unanswered', 'preview_file': '', 'batch_name': 'b',
             'image_path': pics[3]})
    v = R.training_view(exp)
    check(v.source == 'export_manifest', f"an export from before generations is read by its manifest: {v.source}")
    check(sorted(v.names) == sorted(os.path.basename(p) for p in pics[:3]), f"only the exported rows: {sorted(v.names)}")
    check(os.path.basename(pics[3]) in v.unnamed_images, "the left-out frame's leftover files are not read")


def test_train_follows_an_old_cross_project_set():
    R = _rel()
    d = tmpdir('a05_oldset_')
    pics = picture_store(d, 4)
    cdir = os.path.join(d, '_composite', 'set_a')
    for sub in ('all_images', 'all_labels'):
        os.makedirs(os.path.join(cdir, sub))
    for p in pics:
        os.symlink(p, os.path.join(cdir, 'all_images', os.path.basename(p)))
        with open(os.path.join(cdir, 'all_labels', os.path.splitext(os.path.basename(p))[0] + '.txt'), 'w') as fh:
            fh.write('')
    stems = [os.path.splitext(os.path.basename(p))[0] for p in pics]
    with open(os.path.join(cdir, 'composite.json'), 'w') as fh:
        json.dump({'name': 'set_a', 'negatives': [stems[0]]}, fh)
    with open(os.path.join(cdir, 'composite_manifest.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['basename', 'label', 'project_id', 'uid', 'status', 'source_type', 'reviewer',
                    'chosen_by_preference', 'at'])
        w.writerow([stems[1], 'PA', 'p', 'u', 'accepted', 'manual_click', 'AT', '', ''])
    with open(os.path.join(cdir, 'data.yaml'), 'w') as fh:
        fh.write('names:\n  0: PA\n')
    v = R.training_view(cdir)
    check(v.source == 'composite', f"an old set is read by composite.json: {v.source}")
    check(sorted(v.names) == sorted(os.path.basename(p) for p in pics[:2]), f"only its negatives and masked frames: {v.names}")


def test_pinned_split_reads_only_the_release():
    R = _rel()
    d, exp, pics = first_release('a05_split_', n=9)
    gen = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    stray = pics[10]
    os.symlink(stray, os.path.join(gen, 'all_images', os.path.basename(stray)))
    with open(os.path.join(gen, 'all_labels', os.path.splitext(os.path.basename(stray))[0] + '.txt'), 'w') as fh:
        fh.write('')
    out = os.path.join(d, 'step6', 'dataset')
    os.makedirs(out)
    r = subprocess.run([sys.executable, '-B', PINNED, '--src', exp, '--out', out, '--min_samples', '0'],
                       capture_output=True, text=True, timeout=300)
    check(r.returncode == 0, f"pinned_split runs: {r.returncode} {r.stdout[-800:]} {r.stderr[-800:]}")
    written = []
    for split in ('train', 'valid', 'test'):
        written += os.listdir(os.path.join(out, split, 'images'))
    check(os.path.basename(stray) not in written, "the stray picture never reaches the dataset")
    check(len(written) == 9, f"every named picture does: {len(written)}")
    check('not named' in r.stdout, f"one warning line counts the unnamed file: {r.stdout[-600:]}")
    os.unlink(os.path.join(gen, 'all_labels', os.path.splitext(frame_name(0))[0] + '.txt'))
    out2 = os.path.join(d, 'step6b', 'dataset')
    os.makedirs(out2)
    r = subprocess.run([sys.executable, '-B', PINNED, '--src', exp, '--out', out2, '--min_samples', '0'],
                       capture_output=True, text=True, timeout=300)
    check(r.returncode == 2, f"a named label file that is gone stops the split: {r.returncode}")
    check(not os.listdir(out2) or not os.path.isdir(os.path.join(out2, 'train')), "and nothing is written")



def _split(src, d, tag):
    """Run the splitter on src into a fresh folder; (exit code, printed text, images written)."""
    out = os.path.join(d, tag, 'dataset')
    os.makedirs(out)
    r = subprocess.run([sys.executable, '-B', PINNED, '--src', src, '--out', out, '--min_samples', '0'],
                       capture_output=True, text=True, timeout=300)
    written = []
    for split in ('train', 'valid', 'test'):
        folder = os.path.join(out, split, 'images')
        if os.path.isdir(folder):
            written += os.listdir(folder)
    return r.returncode, r.stdout + r.stderr, sorted(written)


def _gone_link(path, d):
    """Replace path with a symbolic link to a file that is not there."""
    os.unlink(path)
    os.symlink(os.path.join(d, 'moved_away', os.path.basename(path)), path)


def test_a_dangling_link_in_a_release_is_a_missing_file():
    """Exports store images as links. A release whose image or label file is a
    link to a file that is gone is refused as a missing file, by the reader
    and by the splitter, with the same sentence, and the splitter writes nothing."""
    R = _rel()
    d, exp, pics = first_release('a05_dangle_rel_', n=6)
    os.unlink(pics[1])
    try:
        R.training_view(exp)
        raise AssertionError("a release whose image link points at nothing must stop Train")
    except R.ReleaseError as e:
        sentence = str(e)
    check(f"lists 1 file that is missing, the image {frame_name(1)}" in sentence, f"the image is named: {sentence}")
    code, text, written = _split(exp, d, 'img')
    check(code == 2 and sentence in text and not written,
          f"the splitter refuses with the same sentence and writes nothing: {code} {written} {text[-600:]}")
    with open(pics[1], 'wb') as fh:
        fh.write(b'\xff\xd8')
    gen = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    label = os.path.splitext(frame_name(2))[0] + '.txt'
    _gone_link(os.path.join(gen, 'all_labels', label), d)
    try:
        R.training_view(exp)
        raise AssertionError("a release whose label link points at nothing must stop Train")
    except R.ReleaseError as e:
        sentence = str(e)
    check(f"lists 1 file that is missing, the label file {label}" in sentence, f"the label file is named: {sentence}")
    code, text, written = _split(exp, d, 'lbl')
    check(code == 2 and sentence in text and not written,
          f"the splitter refuses with the same sentence and writes nothing: {code} {written} {text[-600:]}")


def test_a_dangling_link_in_an_old_manifest_is_skipped_with_a_line():
    """An export made before releases names an image whose link points at
    nothing: Train skips it, as it skips any file an old record names that is
    gone; the reader's line names it, and the splitter writes exactly the rest."""
    R = _rel()
    d = tmpdir('a05_dangle_man_')
    pics = picture_store(d, 4)
    exp = _legacy_export(d, pics[:4], False)
    os.unlink(pics[0])
    gone = os.path.basename(pics[0])
    v = R.training_view(exp)
    check(v.source == 'export_manifest', f"read by its manifest: {v.source}")
    check(gone not in v.names and v.missing_images == [gone], f"the gone image is skipped: {v.names} {v.missing_images}")
    check(gone not in v.unnamed_images, f"and never also called unnamed: {v.unnamed_images}")
    line = f"names the image {gone}, which is not in {v.image_dir}, so Train skips it."
    check(any(line in w for w in v.warning_lines()), f"one line names it: {v.warning_lines()}")
    code, text, written = _split(exp, d, 'man')
    check(code == 0 and written == sorted(v.names), f"the splitter writes exactly what the reader names: {code} {written}")
    check(line in text, f"and prints the same line: {text[-600:]}")


def test_a_release_is_never_written_naming_a_dangling_link():
    """The writers agree with the reader: write_release refuses a named image
    link that points at nothing, names_on_disk leaves one out, and an export
    whose earlier image is gone publishes without it, saying so in its log."""
    R = _rel()
    d = tmpdir('a05_dangle_write_')
    folder = os.path.join(d, 'set')
    for sub in ('all_images', 'all_labels'):
        os.makedirs(os.path.join(folder, sub))
    for name in ('a.jpg', 'b.jpg'):
        with open(os.path.join(folder, 'all_labels', os.path.splitext(name)[0] + '.txt'), 'w') as fh:
            fh.write('')
    with open(os.path.join(folder, 'all_images', 'a.jpg'), 'wb') as fh:
        fh.write(b'\xff\xd8')
    os.symlink(os.path.join(d, 'moved_away', 'b.jpg'), os.path.join(folder, 'all_images', 'b.jpg'))
    check(R.names_on_disk(folder) == {'a.jpg': 'a.txt'}, f"names_on_disk leaves the dangling link out: {R.names_on_disk(folder)}")
    try:
        R.write_release(folder, {'a.jpg': 'a.txt', 'b.jpg': 'b.txt'})
        raise AssertionError("write_release must refuse a named image link that points at nothing")
    except R.ReleaseError as e:
        check('b.jpg' in str(e), f"the refusal names it: {e}")
    check(not os.path.exists(os.path.join(folder, R.RELEASE_FILE)), "and writes no release")
    d, exp, pics = first_release('a05_dangle_export_', n=6)
    os.unlink(pics[1])
    a = export(exp, pics[6:7], ['0 0.1 0.1 0.2 0.1 0.2 0.2\n'])
    check(a.published, "the next export publishes")
    v = R.training_view(exp)
    check(frame_name(1) not in v.names and frame_name(6) in v.names,
          f"without the gone image and with the new one: {sorted(v.names)}")
    check(frame_name(1) not in v.unnamed_images and a.files_gone == [frame_name(1)],
          f"the gone image's link is taken out of the release's generation and recorded left out: {v.unnamed_images} {a.files_gone}")
    with open(os.path.join(a.gen_dir, 'export_log.txt'), encoding='utf-8') as fh:
        log = fh.read()
    check(frame_name(1) in log and 'gone' in log, f"the export's log names what it left out: {log[-400:]}")
    d = tmpdir('a05_dangle_movein_')
    pics = picture_store(d, 6)
    exp = _legacy_export(d, pics[:4], False)
    os.unlink(pics[0])
    export(exp, pics[4:5], [''])
    v = R.training_view(exp)
    check(os.path.basename(pics[0]) not in v.names and os.path.basename(pics[4]) in v.names,
          f"an old export with a dangling link moves in and publishes without it: {sorted(v.names)}")



def test_an_earlier_label_file_gone_is_said_as_its_label_file():
    """An earlier export's label link whose file has gone, its image still
    there: the image is left out and recorded as left_out_file_gone, and the
    sentence says its label file is gone and where that file was, not the
    image's own path, which is still there."""
    R = _rel()
    d, exp, pics = first_release('a05_gone_label_', n=6)
    gen = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    label = os.path.splitext(frame_name(2))[0] + '.txt'
    _gone_link(os.path.join(gen, 'all_labels', label), d)
    a = export(exp, pics[6:7], ['0 0.1 0.1 0.2 0.1 0.2 0.2\n'])
    check(a.published and a.files_gone == [frame_name(2)], f"published, the image left out: {a.files_gone}")
    rel = R.read_release(os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT)))
    check(rel.get('left_out') == {frame_name(2): R.LEFT_OUT_FILE_GONE}, f"recorded as left out: {rel.get('left_out')}")
    s = a.files_gone_sentence or ''
    where = os.path.join(d, 'moved_away', label)
    check('its label file is gone' in s and frame_name(2) in s and where in s,
          f"the sentence names the label file and where it was: {s}")
    check(pics[2] not in s, f"and not the image's own path, which is still there: {s}")



def _entries(folder):
    """Every name under folder, links included, relative to it."""
    out = set()
    for root, dirs, files in os.walk(folder):
        for n in dirs + files:
            out.add(os.path.relpath(os.path.join(root, n), folder))
    return out


def _contents(folder):
    """sha256 of every image and label file with content under folder (links
    not followed); records the publish rewrites by design (the manifest, the
    log) are not images or labels and are not counted."""
    out = set()
    for root, _dirs, files in os.walk(folder):
        for n in files:
            q = os.path.join(root, n)
            if not (os.path.basename(root) == 'all_labels' or n.lower().endswith(('.jpg', '.jpeg', '.png'))):
                continue
            if not os.path.islink(q) and os.path.isfile(q) and os.path.getsize(q):
                with open(q, 'rb') as fh:
                    out.add(hashlib.sha256(fh.read()).hexdigest())
    return out


def test_a_left_out_image_is_taken_out_of_the_new_generation_only():
    """Images never deleted: the publish that leaves out an image whose file
    has gone unlinks exactly its link and its label entry in the NEW,
    unpublished generation; the published generation keeps every entry and
    every file with content stays on disk. A label file whose only name is
    in the new generation is moved to _superseded, never deleted."""
    R = _rel()
    d, exp, pics = first_release('a05_takeout_', n=6)
    old = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    old_entries = _entries(old)
    os.unlink(pics[1])
    before = _contents(d)
    a = export(exp, pics[6:7], ['0 0.1 0.1 0.2 0.1 0.2 0.2\n'])
    gone, label = frame_name(1), os.path.splitext(frame_name(1))[0] + '.txt'
    check(a.taken_out == [(os.path.join(a.gen_dir, 'all_images', gone), 'unlinked'),
                          (os.path.join(a.gen_dir, 'all_labels', label), 'unlinked')],
          f"exactly its link and label entry in the new generation are unlinked: {a.taken_out}")
    check(not os.path.lexists(os.path.join(a.gen_dir, 'all_images', gone))
          and not os.path.lexists(os.path.join(a.gen_dir, 'all_labels', label)), "and they are gone from it")
    check(_entries(old) == old_entries, f"the generation published before keeps every entry: {sorted(old_entries - _entries(old))}")
    check(before <= _contents(d), "no file with content is removed")
    with open(pics[1], 'wb') as fh:
        fh.write(b'\xff\xd8')
    gen = a.gen_dir
    solo = os.path.join(gen, 'all_labels', os.path.splitext(frame_name(3))[0] + '.txt')
    with open(solo, 'rb') as fh:
        text = fh.read()
    os.unlink(solo)
    with open(solo, 'wb') as fh:
        fh.write(text + b'0 0.5 0.5 0.6 0.5 0.6 0.6\n')
    os.unlink(pics[3])
    b = export(exp, pics[7:8], [''])
    how = dict((os.path.basename(q), h) for q, h in b.taken_out)
    check(how.get(os.path.splitext(frame_name(3))[0] + '.txt') == 'unlinked',
          f"a label file another generation also names is unlinked, its content staying there: {b.taken_out}")
    check(os.path.isfile(solo), "the generation that held it keeps it")
    with R.ExportAttempt(exp) as att:
        write_batch(att.gen_dir, pics[8:9], [''])
        lone = os.path.join(att.gen_dir, 'all_labels', os.path.splitext(frame_name(5))[0] + '.txt')
        with open(lone, 'rb') as fh:
            data = fh.read()
        os.unlink(lone)
        with open(lone, 'wb') as fh:
            fh.write(data + b'0 0.2 0.2 0.3 0.2 0.3 0.3\n')
        os.unlink(pics[5])
        c_before = _contents(d)
        att.publish()
    how = dict((os.path.basename(q), h) for q, h in att.taken_out)
    check(how.get(os.path.basename(lone)) == 'set aside', f"a label file whose only name is there is set aside: {att.taken_out}")
    hold = os.path.join(exp, '_superseded')
    check(any(os.path.basename(lone) in files for _r, _d, files in os.walk(hold)), "into _superseded, never deleted")
    check(c_before <= _contents(d), "and still no file with content is removed")



def test_the_take_out_refuses_a_folder_holding_a_release():
    """The take-out step acts only on a new generation that holds no
    release.json: one that does is refused and nothing in it is touched."""
    R = _rel()
    d, exp, pics = first_release('a05_guard_rel_', n=4)
    with R.ExportAttempt(exp) as att:
        write_batch(att.gen_dir, pics[4:5], [''])
        os.unlink(pics[1])
        R.write_release(att.gen_dir, {os.path.basename(pics[4]): os.path.splitext(frame_name(4))[0] + '.txt'})
        before = _entries(att.gen_dir)
        try:
            att._take_out([frame_name(1)], {})
            raise AssertionError("a folder holding release.json must be refused")
        except R.ReleaseError as e:
            check('release' in str(e), f"refused, saying why: {e}")
        check(_entries(att.gen_dir) == before, "nothing in it is touched")


def test_the_take_out_refuses_a_folder_other_than_its_own_new_generation():
    """The take-out step acts only on the attempt's own new generation: the
    published generation, or any other folder put in gen_dir's place, is
    refused and nothing in it is touched."""
    R = _rel()
    d, exp, pics = first_release('a05_guard_own_', n=4)
    old = os.path.realpath(os.path.join(exp, R.RELEASE_DIR, R.CURRENT))
    other = os.path.join(d, 'elsewhere')
    shutil.copytree(old, other, symlinks=True)
    os.unlink(os.path.join(other, R.RELEASE_FILE))
    with R.ExportAttempt(exp) as att:
        write_batch(att.gen_dir, pics[4:5], [''])
        own = att.gen_dir
        for folder in (old, other):
            before = _entries(folder)
            att.gen_dir = folder
            try:
                att._take_out([frame_name(1)], {})
                raise AssertionError(f"a folder other than the attempt's own new generation must be refused: {folder}")
            except R.ReleaseError as e:
                check('new generation' in str(e), f"refused, saying why: {e}")
            check(_entries(folder) == before, f"nothing in {folder} is touched")
        att.gen_dir = own


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            run(fn)
    for t in _TMP:
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in _TMP if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)
