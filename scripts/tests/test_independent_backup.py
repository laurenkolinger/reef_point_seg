"""Tests for independent_backup.py (a copy of the annotation projects on another device).

Every fixture lives under a fresh tempfile.TemporaryDirectory(): a made-up
VICARIUS drive with an inprocess/ folder of two projects and the four shared
stores, a made-up outside file the projects link to, and a made-up backup
target. Device ids and free room are stood in for through the module's own
seams (device_of, free_bytes), because inside one temporary folder every path
is on one device. Nothing here reads or writes the real projects, the real
backup folder or any drive top.

Covers, unit: the text escape for paths, the SHA256SUMS line format and its
parser, the walk (excluded folders, image folder with --no-images), the link
decision (inside the set, outside on the drive, outside the drive, folder,
broken, loop), the project counts, the target checks.
Adversarial: target on the same device, not enough room, target in a drive top,
target inside the source, target inside the machine backup folder, a link loop,
a link out of the project, a link out of the drive, a file changing once during
the copy, a file that never stops changing, hostile file names (newline, tab,
backslash, bytes that are not UTF-8, HTML, a leading dash), a missing project,
a locked SQLite database, a tampered backup, a stray file in a backup.
End to end: dry run writes nothing; --run makes a backup whose links are all
relative and inside it; verify passes; restore-check reads the counts back
equal; a second run hard-links unchanged files to the first.

Run: <clone>/env/bin/python scripts/tests/test_independent_backup.py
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

import contextlib
import fcntl
import io
import json
from datetime import datetime
import re
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
import independent_backup as B  # noqa: E402

_pass = 0
_fail = 0

SOURCE_DEVICE = 1001
TARGET_DEVICE = 2002
PLENTY = 1 << 50


def check(condition, message):
    """Count and print one assertion."""
    global _pass, _fail
    print(("  PASS " if condition else "  FAIL ") + message)
    if condition:
        _pass += 1
    else:
        _fail += 1


def write(path, text):
    """Write text to path, making its parent folders; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


def make_project(inprocess, pid, species, frames, external_file):
    """Build one made-up project folder shaped like a VEGA project.

    frames: list of (stem, exported, accepted_count, pending_count). Images go
    in routed_input/raw; all_images holds absolute links to them for exported
    frames; previews, overlays and _superseded hold files that must not be
    copied. Returns the project folder.
    """
    proj = Path(inprocess) / pid
    exp = proj / 'step4test_combinedAnnotate'
    raw = exp / 'routed_input' / 'raw'
    seg = {}
    for stem, exported, acc, pend in frames:
        name = f'{stem}.jpeg'
        write(raw / name, f'image bytes {stem}')
        masks = [{'id': f'{stem}-a{i}', 'species': species, 'status': 'accepted'} for i in range(acc)]
        masks += [{'id': f'{stem}-p{i}', 'species': species, 'status': 'pending'} for i in range(pend)]
        seg[name] = {'image_path': f'raw/{name}', 'image_path_abs': str(raw / name),
                     'masks': masks, 'reviewed': exported, 'exported': exported}
        if exported:
            (exp / 'all_images').mkdir(parents=True, exist_ok=True)
            os.symlink(str(raw / name), exp / 'all_images' / name)
            write(exp / 'all_labels' / f'{stem}.txt',
                  ''.join('0 0.1 0.1 0.2 0.1 0.2 0.2\n' for _ in range(acc)))
    write(exp / 'segmentations' / 'segmentations.json', json.dumps(seg))
    write(exp / 'class_map.json', json.dumps({species: 0}))
    write(exp / 'data.yaml', f'path: {exp}\nnc: 1\nnames:\n  0: {species}\n')
    write(exp / 'label_provenance.csv', 'basename,label,outcome\n')
    write(exp / 'previews' / 'p.jpg', 'preview')
    write(exp / 'segmentations' / 'overlays_reviewed' / 'o.jpg', 'overlay')
    write(exp / '_superseded' / '20261005-000000' / 'old.jpeg', 'set aside')
    write(proj / 'project.json', json.dumps({'id': pid, 'name': pid}))
    (proj / 'step1_makeAllPoints').mkdir(parents=True, exist_ok=True)
    os.symlink(str(external_file), proj / 'step1_makeAllPoints' / 'all_points.csv')
    return proj


@contextlib.contextmanager
def fixture():
    """A made-up drive: <tmp>/drive/inprocess with two projects and the shared stores.

    Yields (tmp, inprocess, target). device_of and free_bytes are stood in for
    so the source reads as one device and the target as another with plenty of
    room; both are restored afterwards.
    """
    saved = B.device_of, B.free_bytes
    saved_state = os.environ.get(B.STATE_ENV)
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp).resolve()
        os.environ[B.STATE_ENV] = str(tmp / 'state')
        drive = tmp / 'drive'
        inprocess = drive / 'inprocess'
        outside = write(drive / 'hopper' / 'all_points.csv', 'x,y\n1,2\n')
        make_project(inprocess, 'run_A_AT', 'PA',
                     [('f1', True, 2, 0), ('f2', True, 0, 1), ('f3', False, 1, 0)], outside)
        make_project(inprocess, 'run_B_AT', 'MC', [('g1', True, 3, 0)], outside)
        write(inprocess / '_mask_registry' / 'manifest.csv', 'mask_id,project\nm1,run_A_AT\n')
        comp = inprocess / '_composite' / 'c1' / 'all_images'
        comp.mkdir(parents=True)
        # A chain: composite link -> project all_images link -> raw image.
        os.symlink(str(inprocess / 'run_A_AT' / 'step4test_combinedAnnotate' / 'all_images' / 'f1.jpeg'),
                   comp / 'f1.jpeg')
        write(inprocess / '_expert_id_library' / 'lib.csv', 'a\n')
        write(inprocess / '_bbox' / 'b.txt', 'b\n')
        write(inprocess / '_models' / 'big.pt', 'weights')
        # A training project holds no annotation records: never discovered.
        write(inprocess / 'run_TRAIN_LO' / 'project.json', '{}')
        write(inprocess / 'run_TRAIN_LO' / 'step6_trainModel' / 'best.pt', 'weights')
        old = make_project(drive / 'archive', 'run_OLD_AT', 'PA', [('h1', True, 1, 0)], outside)
        # Shelving moved the project, so its image links name the old place and are broken.
        old_exp = old / 'step4test_combinedAnnotate'
        gone = inprocess / 'run_OLD_AT' / 'step4test_combinedAnnotate' / 'routed_input' / 'raw'
        (old_exp / 'all_images' / 'h1.jpeg').unlink()
        os.symlink(str(gone / 'h1.jpeg'), old_exp / 'all_images' / 'h1.jpeg')
        # One frame whose image only another project holds (as in run_26-07-03_LO_test_3july).
        seg = json.loads((old_exp / 'segmentations' / 'segmentations.json').read_text())
        seg['f1.jpeg'] = {'image_path': 'raw/f1.jpeg', 'exported': True, 'reviewed': True,
                          'masks': [{'id': 'x', 'species': 'PA', 'status': 'accepted'}]}
        (old_exp / 'segmentations' / 'segmentations.json').write_text(json.dumps(seg))
        os.symlink(str(gone / 'f1.jpeg'), old_exp / 'all_images' / 'f1.jpeg')
        write(drive / 'archive' / 'run_EMPTY' / 'project.json', '{}')
        write(inprocess / '_standalone' / 'session1' / 'segmentations.json', '{}')
        make_project(drive / 'hopper' / 'projects', 'april1', 'PA', [('k1', True, 1, 0)], outside)
        target = tmp / 'home' / 'vicarius_backups' / 'vega'
        target.parent.mkdir(parents=True)

        def device(path):
            return TARGET_DEVICE if str(Path(path)).startswith(str(tmp / 'home')) else SOURCE_DEVICE
        B.device_of = device
        B.free_bytes = lambda path: PLENTY
        try:
            yield tmp, inprocess, target
        finally:
            B.device_of, B.free_bytes = saved
            if saved_state is None:
                os.environ.pop(B.STATE_ENV, None)
            else:
                os.environ[B.STATE_ENV] = saved_state


def run(argv):
    """Call B.main(argv); return (exit code, stdout plus stderr text)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = B.main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue() + err.getvalue()


def place_args(inprocess, tmp):
    """The four project places of the fixture drive, as command-line options."""
    return ['--projects-dir', str(inprocess), '--archive-dir', str(tmp / 'drive' / 'archive'),
            '--standalone-dir', str(inprocess / '_standalone'),
            '--former-dir', str(tmp / 'drive' / 'hopper' / 'projects'), '--external-root', str(tmp / 'drive')]


def backup_args(inprocess, target, tmp, *extra):
    """The argument list of a backup of the two live fixture projects."""
    return ['backup', *place_args(inprocess, tmp), '--target', str(target),
            '--project', 'run_A_AT', '--project', 'run_B_AT', *extra]


def only_backup(target):
    """The one finished backup folder under target (asserts there is exactly one)."""
    found = [p for p in target.iterdir() if B.STAMP_PATTERN.fullmatch(p.name)]
    assert len(found) == 1, found
    return found[0]


def make_writable(path):
    """Give the owner write on every folder and file under path, so the temp folder can be removed."""
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            full = os.path.join(root, name)
            if not os.path.islink(full):
                os.chmod(full, 0o755 if os.path.isdir(full) else 0o644)
    os.chmod(path, 0o755)


# ---------------------------------------------------------------- unit
def test_escape_round_trip():
    names = ['plain.jpeg', 'tab\there', 'new\nline', 'back\\slash', 'cr\rhere',
             os.fsdecode(b'bad\xffbyte'), '<b>html</b>&"q"', '-leading']
    ok = all(B.unescape_text(B.escape_text(n)) == n for n in names)
    check(ok, 'escape_text and unescape_text round-trip hostile names')
    check('\t' not in B.escape_text('a\tb') and '\n' not in B.escape_text('a\nb'),
          'an escaped name holds no tab or newline, so a TSV row stays one row')


def test_sums_line_round_trip():
    for rel in [b'inprocess/a.txt', b'inprocess/new\nline', b'inprocess/back\\slash', b'inprocess/bad\xff']:
        line = B.sums_line(rel, 'ab' * 32)
        parsed = B.parse_sums(line)
        check(parsed == [(rel, 'ab' * 32)], f'SHA256SUMS line round-trips {rel!r}')
    check(B.sums_line(b'x/new\nline', 'cd' * 32).startswith(b'\\'),
          'a name with a newline is written in the GNU escaped form')
    try:
        B.parse_sums(b'nothex  file\n')
        check(False, 'a malformed SHA256SUMS line is refused')
    except B.BackupError:
        check(True, 'a malformed SHA256SUMS line is refused')


def test_walk_leaves_out_derived_folders():
    with fixture() as (tmp, inprocess, target):
        rels = {rel for rel, _, _ in B.walk_tree(inprocess / 'run_A_AT', 'inprocess/run_A_AT', images=True)}
        check(any('routed_input/raw/f1.jpeg' in r for r in rels), 'the image copies are walked')
        check(not any('/previews/' in r or '/overlays_reviewed/' in r or '/_superseded/' in r for r in rels),
              'previews, overlays and _superseded are left out')
        rels2 = {rel for rel, _, _ in B.walk_tree(inprocess / 'run_A_AT', 'inprocess/run_A_AT', images=False)}
        check(not any('routed_input/raw/' in r for r in rels2), '--no-images leaves routed_input/raw out')
        check(any(r.endswith('segmentations/segmentations.json') for r in rels2), 'records are still walked')


def test_link_decisions():
    with fixture() as (tmp, inprocess, target):
        roots = [B.CopyRoot('inprocess/run_A_AT', inprocess / 'run_A_AT', B.KIND_LIVE, images=True)]
        no_img = [B.CopyRoot('inprocess/run_A_AT', inprocess / 'run_A_AT', B.KIND_LIVE, images=False)]
        exp = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate'
        d = B.decide_link(exp / 'all_images' / 'f1.jpeg', roots, [tmp / 'drive'])
        check(d.status == B.LINK_INSIDE and d.backup_target == 'inprocess/run_A_AT/step4test_combinedAnnotate/routed_input/raw/f1.jpeg',
              f'a link into the copied set maps inside the backup ({d.status}, {d.backup_target})')
        d = B.decide_link(inprocess / 'run_A_AT' / 'step1_makeAllPoints' / 'all_points.csv', roots,
                          [tmp / 'drive'])
        check(d.status == B.LINK_EXTERNAL and d.backup_target.startswith('_external/'),
              f'a link to a file elsewhere on the drive is copied under _external ({d.status})')
        d = B.decide_link(exp / 'all_images' / 'f1.jpeg', no_img, [tmp / 'drive'])
        check(d.status == B.LINK_IMAGES_LEFT_OUT, 'with --no-images a link to an image copy is left out, not a finding')
        loop = exp / 'loop.jpeg'
        os.symlink('loop.jpeg', loop)
        d = B.decide_link(loop, roots, [tmp / 'drive'])
        check(d.status == B.LINK_BROKEN, f'a link loop is reported broken, never followed ({d.status}: {d.reason})')
        os.symlink('/etc/hostname', exp / 'out.txt')
        d = B.decide_link(exp / 'out.txt', roots, [tmp / 'drive'])
        check(d.status == B.LINK_OUTSIDE, 'a link out of the drive is not copied')
        os.symlink(str(tmp / 'drive' / 'hopper'), exp / 'folder_link')
        d = B.decide_link(exp / 'folder_link', roots, [tmp / 'drive'])
        check(d.status == B.LINK_FOLDER, 'a link to a folder outside the set is not copied')
        os.symlink(str(exp / 'previews' / 'p.jpg'), exp / 'to_preview.jpg')
        d = B.decide_link(exp / 'to_preview.jpg', roots, [tmp / 'drive'])
        check(d.status == B.LINK_EXTERNAL, 'a link into a left-out folder of a copied project is copied under _external')


def test_project_counts():
    with fixture() as (tmp, inprocess, target):
        c = B.project_counts(inprocess / 'run_A_AT', inprocess)
        check(c['frame_records'] == 3 and c['exported'] == 2, f'frame records and exported counted ({c})')
        check(c['accepted_outlines_on_exported'] == 2 and c['accepted_outlines'] == 3,
              'accepted outlines counted on exported frames and in all')
        check(c['label_files'] == 2 and c['label_lines'] == 2, 'label files and lines counted')
        check(c['image_links'] == 2 and c['image_links_resolving_inside'] == 2, 'image links counted')
        check(len(c['class_map_sha256']) == 64 and c['class_map'] == {'PA': 0}, 'class map read and hashed')


def test_discovery_follows_the_code_places():
    with fixture() as (tmp, inprocess, target):
        places = B.Places(projects_dir=inprocess, archive_dir=tmp / 'drive' / 'archive',
                          standalone_dir=inprocess / '_standalone',
                          former_dirs=[tmp / 'drive' / 'hopper' / 'projects'])
        roots, notes, found = B.discover(places, images=B.IMAGES_LIVE)
        names = {r.backup_prefix: r for r in roots}
        check({'inprocess/run_A_AT', 'inprocess/run_B_AT', 'archive/run_OLD_AT',
               'inprocess/_standalone/session1', 'former/projects/april1'} <= set(names),
              f'every project with annotation records is found in the four places ({sorted(names)})')
        check('inprocess/run_TRAIN_LO' not in names and 'archive/run_EMPTY' not in names,
              'a folder with no annotation records is not a project to back up')
        check({'inprocess/_mask_registry', 'inprocess/_composite', 'inprocess/_expert_id_library',
               'inprocess/_bbox'} <= set(names) and 'inprocess/_models' not in names,
              'the shared stores are copied and trained weights are not')
        check(names['inprocess/run_A_AT'].images and not names['archive/run_OLD_AT'].images
              and not names['former/projects/april1'].images,
              'with --images live, archived and former projects give their records only')
        roots_all, _, _ = B.discover(places, images=B.IMAGES_ALL)
        check(all(r.images for r in roots_all if r.kind != B.KIND_SHARED), '--images all takes every image copy')
        check(B.build_parser().parse_args(['backup']).images == B.IMAGES_ALL,
              'the default takes every image copy, archived projects included')
        missing = B.Places(projects_dir=inprocess, archive_dir=tmp / 'nope', standalone_dir=tmp / 'nope2',
                           former_dirs=[tmp / 'nope3'])
        roots_m, notes_m, _ = B.discover(missing, images=B.IMAGES_LIVE)
        check(len(notes_m) == 3 and any(r.backup_prefix == 'inprocess/run_A_AT' for r in roots_m),
              'a missing archive, standalone or former folder is a note, not a refusal')
        try:
            B.discover(B.Places(projects_dir=tmp / 'gone', archive_dir=None, standalone_dir=None, former_dirs=[]),
                       images=B.IMAGES_LIVE)
            check(False, 'a missing projects folder is refused')
        except B.Refused:
            check(True, 'a missing projects folder is refused')


def test_default_backup_takes_every_discovered_project():
    with fixture() as (tmp, inprocess, target):
        code, text = run(['backup', *place_args(inprocess, tmp), '--target', str(target), '--run'])
        check(code == B.EXIT_OK, f'a backup of everything found finishes (exit {code}): {text[-300:]}')
        bk = only_backup(target)
        check((bk / 'archive' / 'run_OLD_AT' / 'step4test_combinedAnnotate' / 'segmentations' / 'segmentations.json').is_file(),
              'an archived project is in the backup')
        aexp = bk / 'archive' / 'run_OLD_AT' / 'step4test_combinedAnnotate'
        check((aexp / 'routed_input' / 'raw' / 'h1.jpeg').is_file(), 'its image copies come by default')
        h1 = aexp / 'all_images' / 'h1.jpeg'
        check(h1.is_symlink() and os.path.realpath(h1) == str(aexp / 'routed_input' / 'raw' / 'h1.jpeg'),
              'a broken link to its old place is linked to the project\'s own copy of the image')
        f1 = aexp / 'all_images' / 'f1.jpeg'
        check(f1.is_symlink() and os.path.realpath(f1) == str(
            bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'routed_input' / 'raw' / 'f1.jpeg'),
              'a broken link whose image only another project holds is linked to that copy')
        rows = (bk / 'LINKS.tsv').read_text()
        check(B.LINK_RELINKED in rows, 'LINKS.tsv records the relinking with the old link text')
        meta = json.loads((bk / 'BACKUP.json').read_text())
        oc = meta['counts']['archive/run_OLD_AT']
        check(oc['accepted_frames'] == 2 and oc['accepted_frames_with_image'] == 2,
              f'every accepted frame of the archived project has its image in the backup ({oc})')
        check((bk / 'former' / 'projects' / 'april1' / 'project.json').is_file(), 'a former-place project is in the backup')
        check(not (bk / 'inprocess' / '_models').exists() and not (bk / 'inprocess' / 'run_TRAIN_LO').exists(),
              'trained weights and training projects are not copied')
        code, _ = run(['verify', str(bk)])
        check(code == B.EXIT_OK, 'verify passes on a backup of everything found')
        into = tmp / 'restore_all'
        code, text = run(['restore-check', str(bk), '--into', str(into)])
        check(code == B.EXIT_OK, f'restore-check passes on everything found (exit {code}): {text[-300:]}')
        make_writable(bk)


def test_missing_project_refused():
    with fixture() as (tmp, inprocess, target):
        code, text = run(['backup', *place_args(inprocess, tmp), '--target', str(target),
                          '--project', 'run_A_AT', '--project', 'run_GONE'])
        check(code == B.EXIT_REFUSED and 'run_GONE' in text, f'a missing project is refused by name (exit {code})')
        check(not any(target.iterdir()) if target.exists() else True, 'nothing was written')


def test_hostile_project_name_refused():
    with fixture() as (tmp, inprocess, target):
        code, text = run(['backup', *place_args(inprocess, tmp), '--target', str(target),
                          '--project', '../run_A_AT'])
        check(code == B.EXIT_REFUSED, f'a project name with a path in it is refused (exit {code})')


# ---------------------------------------------------------------- target checks
def test_same_device_refused():
    with fixture() as (tmp, inprocess, target):
        B.device_of = lambda path: SOURCE_DEVICE
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_REFUSED and 'same device' in text, f'a target on the live device is refused (exit {code})')
        check(not target.exists() or not any(target.iterdir()), 'nothing was written on a refusal')


def test_no_room_refused():
    with fixture() as (tmp, inprocess, target):
        B.free_bytes = lambda path: B.MARGIN_BYTES  # room for the margin only, not the copy
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_REFUSED and 'room' in text, f'a copy that does not fit with the margin is refused (exit {code})')


def test_drive_top_and_owned_targets_refused():
    with fixture() as (tmp, inprocess, target):
        for bad, why in [(Path('/mnt/newfolder'), 'drive top'), (Path('/'), 'root'),
                         (inprocess / 'inside', 'inside the source'),
                         (Path(B.MACHINE_BACKUP_ROOT) / 'reef_point_seg', 'machine backup folder')]:
            code, text = run(backup_args(inprocess, bad, tmp, '--run'))
            check(code == B.EXIT_REFUSED, f'a target {why} is refused ({bad}, exit {code})')
        check(not Path('/mnt/newfolder').exists(), 'no folder was made in a drive top')


# ---------------------------------------------------------------- end to end
def test_dry_run_writes_nothing():
    with fixture() as (tmp, inprocess, target):
        code, text = run(backup_args(inprocess, target, tmp))
        check(code == B.EXIT_OK and 'dry run' in text.lower(), f'the default is a dry run (exit {code})')
        check(not target.exists(), 'a dry run makes no folder')


def test_end_to_end_backup_verify_restore():
    with fixture() as (tmp, inprocess, target):
        before = {p: p.stat().st_mtime_ns for p in inprocess.rglob('*') if not p.is_symlink()}
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_OK, f'--run finishes (exit {code}): {text[-300:]}')
        bk = only_backup(target)
        for name in ('SHA256SUMS', 'SOURCES.tsv', 'LINKS.tsv', 'BACKUP.json', 'backup.log'):
            check((bk / name).is_file(), f'{name} written')
        check(not (bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'previews').exists(),
              'previews are not in the backup')
        links = [p for p in bk.rglob('*') if p.is_symlink()]
        check(len(links) == 6, f'every link is in the backup ({len(links)})')
        check(all(not os.path.isabs(os.readlink(p)) for p in links), 'every link in the backup is relative')
        check(all(os.path.realpath(p).startswith(str(bk) + os.sep) for p in links),
              'every link in the backup resolves inside the backup')
        check(all(str(inprocess) not in os.readlink(p) for p in links), 'no link names the live folder')
        ext = bk / '_external' / str(tmp / 'drive' / 'hopper' / 'all_points.csv').lstrip('/')
        check(ext.is_file() and ext.read_text() == 'x,y\n1,2\n', 'the outside file is copied once under _external')
        after = {p: p.stat().st_mtime_ns for p in inprocess.rglob('*') if not p.is_symlink()}
        check(before == after, 'no live file or folder changed during the backup')
        meta = json.loads((bk / 'BACKUP.json').read_text())
        check(meta['counts']['inprocess/run_A_AT']['accepted_outlines_on_exported'] == 2, 'BACKUP.json carries the counts')
        check(meta['target_device'] not in meta['source_devices'], 'BACKUP.json records two different devices')
        code, text = run(['verify', str(bk)])
        check(code == B.EXIT_OK, f'verify passes on a fresh backup (exit {code}): {text[-200:]}')
        sums = subprocess.run(['sha256sum', '--quiet', '-c', 'SHA256SUMS'], cwd=bk, capture_output=True)
        check(sums.returncode == 0, 'sha256sum -c accepts SHA256SUMS')
        into = tmp / 'restore'
        code, text = run(['restore-check', str(bk), '--into', str(into)])
        check(code == B.EXIT_OK, f'restore-check reads every count back equal (exit {code}): {text[-300:]}')
        result = json.loads((into / 'RESTORE_CHECK.json').read_text())
        check(result['all_equal'] and result['links_inside'], 'RESTORE_CHECK.json says equal and inside')
        restored_links = [p for p in into.rglob('*') if p.is_symlink()]
        check(restored_links and all(os.path.realpath(p).startswith(str(into) + os.sep) for p in restored_links),
              'every link in the restored copy resolves inside the restored copy')
        expect = write(tmp / 'expect.json', json.dumps({'run_A_AT': {'frame_records': 99}}))
        into2 = tmp / 'restore2'
        code, text = run(['restore-check', str(bk), '--into', str(into2), '--expect', str(expect)])
        check(code == B.EXIT_FINDINGS and 'frame_records' in text, f'an expected count that differs is a finding (exit {code})')
        code, text = run(['restore-check', str(bk), '--into', str(into)])
        check(code == B.EXIT_REFUSED, 'restore-check refuses a folder that is not empty')
        make_writable(bk)


def test_second_run_hard_links_unchanged_files():
    with fixture() as (tmp, inprocess, target):
        code, _ = run(backup_args(inprocess, target, tmp, '--run'))
        first = only_backup(target)
        os.rename(first, first.with_name('20200101-000000'))
        first = first.with_name('20200101-000000')
        changed = inprocess / 'run_B_AT' / 'step4test_combinedAnnotate' / 'class_map.json'
        changed.write_text(json.dumps({'MC': 0, 'X': 1}))
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_OK, f'a second run finishes (exit {code})')
        second = [p for p in target.iterdir() if B.STAMP_PATTERN.fullmatch(p.name) and p != first][0]
        rel = Path('inprocess/run_A_AT/project.json')
        check((first / rel).stat().st_ino == (second / rel).stat().st_ino, 'an unchanged file is a hard link to the last backup')
        rel2 = Path('inprocess/run_B_AT/step4test_combinedAnnotate/class_map.json')
        check((first / rel2).stat().st_ino != (second / rel2).stat().st_ino
              and json.loads((second / rel2).read_text()) == {'MC': 0, 'X': 1}, 'a changed file is copied anew')
        code, _ = run(['verify', str(second)])
        check(code == B.EXIT_OK, 'verify passes on the second backup')
        make_writable(first)
        make_writable(second)


def test_verify_finds_tampering_and_strays():
    with fixture() as (tmp, inprocess, target):
        run(backup_args(inprocess, target, tmp, '--run'))
        bk = only_backup(target)
        make_writable(bk)
        victim = bk / 'inprocess' / 'run_A_AT' / 'project.json'
        victim.write_text('{"tampered": true}')
        code, text = run(['verify', str(bk)])
        check(code == B.EXIT_FINDINGS and 'project.json' in text, f'verify finds a changed file (exit {code})')
        write(bk / 'inprocess' / 'stray.txt', 'stray')
        code, text = run(['verify', str(bk)])
        check(code == B.EXIT_FINDINGS and 'stray.txt' in text, 'verify finds a file SHA256SUMS does not list')
        link = bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'all_images' / 'f1.jpeg'
        link.unlink()
        os.symlink(str(inprocess / 'run_A_AT' / 'step4test_combinedAnnotate' / 'routed_input' / 'raw' / 'f1.jpeg'), link)
        code, text = run(['verify', str(bk)])
        check(code == B.EXIT_FINDINGS and 'absolute' in text, 'verify finds a link that leads out of the backup')
        code, text = run(['verify', str(tmp / 'nothing')])
        check(code == B.EXIT_REFUSED, 'verify refuses a folder that is not a backup')


def test_link_findings_exit_one():
    with fixture() as (tmp, inprocess, target):
        exp = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate'
        os.symlink('loop.jpeg', exp / 'loop.jpeg')
        os.symlink('/etc/hostname', exp / 'out.txt')
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_FINDINGS, f'a loop and a link out of the drive finish with findings (exit {code})')
        bk = only_backup(target)
        check(not os.path.lexists(bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'out.txt'),
              'the link out of the drive is not in the backup')
        rows = (bk / 'LINKS.tsv').read_text()
        check(B.LINK_BROKEN in rows and B.LINK_OUTSIDE in rows, 'LINKS.tsv names both')
        code, _ = run(['verify', str(bk)])
        check(code == B.EXIT_OK, 'the backup still verifies')
        make_writable(bk)


def test_hostile_file_names():
    with fixture() as (tmp, inprocess, target):
        exp = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate'
        names = ['new\nline.txt', 'tab\tname.txt', 'back\\slash.txt', '<b>x</b>&.txt', '-dash.txt']
        for n in names:
            write(exp / n, f'content of {n!r}')
        bad = str(exp) + '/' + os.fsdecode(b'bad\xffname.txt')  # the text form os.walk gives such a name
        fd = os.open(bad, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.write(fd, b'not utf-8 name')
        os.close(fd)
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_OK, f'hostile names are copied (exit {code}): {text[-300:]}')
        bk = only_backup(target)
        bexp = bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate'
        check(all((bexp / n).read_text() == f'content of {n!r}' for n in names), 'each hostile name copied byte for byte')
        check(os.path.exists(os.fsencode(str(bexp)) + b'/bad\xffname.txt'), 'a name that is not UTF-8 is copied')
        rows = (bk / 'SOURCES.tsv').read_text(encoding='utf-8').splitlines()
        check(all(len(r.split('\t')) == len(B.SOURCES_HEADER) for r in rows), 'every SOURCES.tsv row has its columns')
        code, _ = run(['verify', str(bk)])
        check(code == B.EXIT_OK, 'verify passes with hostile names')
        sums = subprocess.run(['sha256sum', '--quiet', '-c', 'SHA256SUMS'], cwd=bk, capture_output=True)
        check(sums.returncode == 0, 'sha256sum -c accepts the escaped names')
        make_writable(bk)


def test_file_changing_once_is_recopied():
    with fixture() as (tmp, inprocess, target):
        victim = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate' / 'segmentations' / 'segmentations.json'
        real_copy = B.copy_regular
        state = {'n': 0}

        def copy_then_save(src, dest):
            result = real_copy(src, dest)
            if Path(src) == victim and state['n'] == 0:
                state['n'] += 1
                data = json.loads(victim.read_text())
                data['f3.jpeg']['reviewed'] = True
                victim.write_text(json.dumps(data))
            return result
        B.copy_regular = copy_then_save
        try:
            code, text = run(backup_args(inprocess, target, tmp, '--run'))
        finally:
            B.copy_regular = real_copy
        check(code == B.EXIT_OK and 'copied again' in text, f'a file saved during the copy is copied again (exit {code})')
        bk = only_backup(target)
        copied = bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'segmentations' / 'segmentations.json'
        check(copied.read_bytes() == victim.read_bytes(), 'the backup holds the saved version')
        make_writable(bk)


def test_file_that_never_settles_is_refused():
    with fixture() as (tmp, inprocess, target):
        victim = inprocess / 'run_A_AT' / 'project.json'
        real_copy = B.copy_regular

        def copy_then_touch(src, dest):
            result = real_copy(src, dest)
            if Path(src) == victim:
                with open(victim, 'a', encoding='utf-8') as fh:
                    fh.write(' ')
            return result
        B.copy_regular = copy_then_touch
        try:
            code, text = run(backup_args(inprocess, target, tmp, '--run', '--max-rounds', '2'))
        finally:
            B.copy_regular = real_copy
        check(code == B.EXIT_REFUSED and 'kept changing' in text and 'project.json' in text,
              f'a file that changes on every copy is refused by name (exit {code})')
        check(not any(B.STAMP_PATTERN.fullmatch(p.name) for p in target.iterdir()),
              'no finished backup is left; only the partial')
        partial = [p for p in target.iterdir() if p.name.endswith(B.PARTIAL_SUFFIX)]
        check(len(partial) == 1, 'the unfinished copy is named .partial')
        for p in partial:
            make_writable(p)


def test_sqlite_copied_through_backup_api():
    with fixture() as (tmp, inprocess, target):
        db = inprocess / '_bbox' / 'cache.db'
        con = sqlite3.connect(db)
        con.execute('create table t (a text)')
        con.execute("insert into t values ('row one')")
        con.commit()
        con.close()
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_OK, f'a SQLite file is copied (exit {code}): {text[-300:]}')
        bk = only_backup(target)
        con = sqlite3.connect(f'file:{bk / "inprocess" / "_bbox" / "cache.db"}?mode=ro', uri=True)
        rows = con.execute('select a from t').fetchall()
        con.close()
        check(rows == [('row one',)], 'the copied database reads back')
        check('sqlite' in (bk / 'SOURCES.tsv').read_text(), 'SOURCES.tsv marks it as a SQLite copy')
        make_writable(bk)


def test_locked_sqlite_copied_committed_without_waiting():
    with fixture() as (tmp, inprocess, target):
        db = inprocess / '_bbox' / 'cache.db'
        holder = sqlite3.connect(db, isolation_level=None)
        holder.execute('pragma journal_mode=delete')
        holder.execute('create table t (a text)')
        holder.execute("insert into t values ('committed')")
        holder.execute('begin exclusive')
        holder.execute("insert into t values ('uncommitted')")
        before = sorted(os.listdir(db.parent))
        try:
            code, text = run(backup_args(inprocess, target, tmp, '--run'))
            after = sorted(os.listdir(db.parent))
        finally:
            holder.execute('rollback')
            holder.close()
        check(code == B.EXIT_OK, f'a database held in an exclusive transaction is copied (exit {code}): {text[-200:]}')
        check(before == after, f'no file appears beside the live database ({before} -> {after})')
        bk = only_backup(target)
        con = sqlite3.connect(f'file:{bk / "inprocess" / "_bbox" / "cache.db"}?mode=ro', uri=True)
        rows = con.execute('select a from t').fetchall()
        con.close()
        check(rows == [('committed',)], f'the copy holds the last committed state only ({rows})')
        make_writable(bk)


def test_wal_database_leaves_the_live_folder_alone():
    with fixture() as (tmp, inprocess, target):
        db = inprocess / '_bbox' / 'state.db'
        con = sqlite3.connect(db)
        con.execute('pragma journal_mode=wal')
        con.execute('create table t (a text)')
        con.execute("insert into t values ('one')")
        con.commit()
        con.close()
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in db.parent.iterdir()}
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in db.parent.iterdir()}
        check(code == B.EXIT_OK, f'a WAL database is copied (exit {code})')
        check(before == after, f'no -shm or -wal file is made beside a closed WAL database ({sorted(after)})')
        bk = only_backup(target)
        check(not (bk / B.SQLITE_STAGE).exists(), 'no staging folder is left in the backup')
        make_writable(bk)
    with fixture() as (tmp, inprocess, target):
        db = inprocess / '_bbox' / 'state.db'
        holder = sqlite3.connect(db)
        holder.execute('pragma journal_mode=wal')
        holder.execute('pragma wal_autocheckpoint=0')
        holder.execute('create table t (a text)')
        holder.execute("insert into t values ('in the wal')")
        holder.commit()
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in db.parent.iterdir()}
        try:
            code, text = run(backup_args(inprocess, target, tmp, '--run'))
            after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in db.parent.iterdir()}
        finally:
            holder.close()
        check(code == B.EXIT_OK, f'an open WAL database is copied (exit {code}): {text[-200:]}')
        check(before == after, 'the live database and its -wal and -shm files are untouched')
        bk = only_backup(target)
        con = sqlite3.connect(f'file:{bk / "inprocess" / "_bbox" / "state.db"}?mode=ro', uri=True)
        rows = con.execute('select a from t').fetchall()
        con.close()
        check(rows == [('in the wal',)], 'rows still only in the -wal file are in the copy')
        make_writable(bk)


def test_empty_and_unreadable_files():
    with fixture() as (tmp, inprocess, target):
        exp = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate'
        write(exp / 'empty.txt', '')
        locked = write(exp / 'no_read.txt', 'secret')
        os.chmod(locked, 0)
        try:
            code, text = run(backup_args(inprocess, target, tmp, '--run'))
        finally:
            os.chmod(locked, 0o644)
        check(code == B.EXIT_FINDINGS and 'no_read.txt' in text, f'an unreadable file is a finding by name (exit {code})')
        bk = only_backup(target)
        bexp = bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate'
        check((bexp / 'empty.txt').is_file() and (bexp / 'empty.txt').stat().st_size == 0, 'an empty file is copied')
        check(not (bexp / 'no_read.txt').exists(), 'the unreadable file leaves no half copy')
        code, _ = run(['verify', str(bk)])
        check(code == B.EXIT_OK, 'the backup verifies')
        make_writable(bk)


def test_empty_folders_and_folder_links_are_kept():
    with fixture() as (tmp, inprocess, target):
        exp = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate'
        (exp / 'empty_folder').mkdir()
        os.symlink(str(exp / 'segmentations'), exp / 'seg_link')
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_OK, f'a backup with an empty folder and a folder link finishes (exit {code})')
        bk = only_backup(target)
        bexp = bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate'
        check((bexp / 'empty_folder').is_dir(), 'an empty folder is kept')
        check((bexp / 'seg_link').is_symlink() and (bexp / 'seg_link' / 'segmentations.json').is_file(),
              'a link to a folder inside the set is a relative link to its copy')
        code, _ = run(['verify', str(bk)])
        check(code == B.EXIT_OK, 'the backup verifies')
        make_writable(bk)


def test_device_rechecked_after_the_folder_is_made():
    with fixture() as (tmp, inprocess, target):
        before = B.device_of
        B.device_of = lambda path: SOURCE_DEVICE if B.PARTIAL_SUFFIX in str(path) else before(path)
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_REFUSED and 'same device' in text,
              f'a new folder that turns out to be on the live device is refused (exit {code})')
        for p in target.iterdir():
            make_writable(p)


def test_leftover_partial_named_and_cleaned():
    with fixture() as (tmp, inprocess, target):
        victim = inprocess / 'run_A_AT' / 'project.json'
        real_copy = B.copy_regular

        def copy_then_touch(src, dest):
            result = real_copy(src, dest)
            if Path(src) == victim:
                with open(victim, 'a', encoding='utf-8') as fh:
                    fh.write(' ')
            return result
        B.copy_regular = copy_then_touch
        try:
            run(backup_args(inprocess, target, tmp, '--run', '--max-rounds', '1'))
        finally:
            B.copy_regular = real_copy
        partial = [p for p in target.iterdir() if p.name.endswith(B.PARTIAL_SUFFIX)][0]
        check((partial / B.PARTIAL_MARKER).is_file(), 'an unfinished copy carries the tool marker')
        fake = target / '20200101-000000.partial'
        fake.mkdir()
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_FINDINGS and partial.name in text, f'the next run names the leftover (exit {code})')
        bk = only_backup(target)
        meta = json.loads((bk / 'BACKUP.json').read_text())
        check(partial.name in json.dumps(meta['leftover_partials']), 'BACKUP.json lists the leftover')
        code, text = run(['clean-partial', '--target', str(target)])
        check(code == B.EXIT_OK and partial.name in text and partial.exists(), 'clean-partial lists it and removes nothing without --run')
        code, text = run(['clean-partial', '--target', str(target), '--run'])
        check(code == B.EXIT_OK and not partial.exists(), f'clean-partial --run removes the marked leftover (exit {code})')
        check(fake.is_dir() and bk.is_dir(), 'a folder without the marker and a finished backup stay')
        make_writable(bk)


def test_linked_project_folder_is_a_finding():
    with fixture() as (tmp, inprocess, target):
        os.symlink(str(inprocess / 'run_A_AT'), inprocess / 'run_LINKED')
        code, text = run(['backup', *place_args(inprocess, tmp), '--target', str(target), '--run'])
        check(code == B.EXIT_FINDINGS and 'run_LINKED' in text, f'a project folder that is a link is a finding (exit {code})')
        make_writable(only_backup(target))


def test_corrupt_segmentations_is_a_finding():
    with fixture() as (tmp, inprocess, target):
        seg = inprocess / 'run_B_AT' / 'step4test_combinedAnnotate' / 'segmentations' / 'segmentations.json'
        seg.write_text('{not json')
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_FINDINGS and 'segmentations.json' in text, f'an unreadable segmentations.json is a finding (exit {code})')
        make_writable(only_backup(target))


def test_restore_rewrites_paths_and_vega_opens_it():
    with fixture() as (tmp, inprocess, target):
        run(['backup', *place_args(inprocess, tmp), '--target', str(target), '--run'])
        bk = only_backup(target)
        into = tmp / 'elsewhere'
        code, text = run(['restore-check', str(bk), '--into', str(into)])
        check(code == B.EXIT_OK, f'restore-check passes (exit {code}): {text[-400:]}')
        seg = json.loads((into / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'segmentations'
                          / 'segmentations.json').read_text())
        paths = [f['image_path_abs'] for f in seg.values()]
        check(all(p.startswith(str(into) + os.sep) and os.path.exists(p) for p in paths),
              f'every image_path_abs names the restored image ({paths[:1]})')
        dy = (into / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'data.yaml').read_text()
        check(str(into) in dy and str(inprocess) not in dy, 'data.yaml names the restored folder')
        result = json.loads((into / 'RESTORE_CHECK.json').read_text())
        check(result['vega_reader']['opened'] >= 2 and not result['vega_reader']['errors'],
              f"VEGA's project reader opens the restored projects ({result['vega_reader']})")
        frames = result['frames_with_image']
        check(frames['inprocess/run_A_AT'] == [3, 3], f'the annotator finds every frame image ({frames})')
        check(result['text_files_naming_sources_after'] == 0, 'no restored text file names a source folder')
        check((bk / 'inprocess' / 'run_A_AT' / 'step4test_combinedAnnotate' / 'data.yaml').read_text().count(str(inprocess)) == 1,
              'the backup itself keeps the original bytes')
        into2 = tmp / 'plain'
        code, text = run(['restore', str(bk), '--into', str(into2)])
        check(code == B.EXIT_OK and (into2 / 'inprocess' / 'run_A_AT' / 'project.json').is_file(), 'restore alone restores')
        make_writable(bk)


def test_restore_rewrites_a_named_outside_file():
    with fixture() as (tmp, inprocess, target):
        outside = tmp / 'drive' / 'hopper' / 'all_points.csv'
        write(inprocess / 'run_A_AT' / 'step3_chooseImages' / 'reserve_frames.csv', f'frame,path\nf9,{outside}\n')
        run(['backup', *place_args(inprocess, tmp), '--target', str(target), '--run'])
        bk = only_backup(target)
        into = tmp / 'elsewhere'
        code, text = run(['restore-check', str(bk), '--into', str(into)])
        result = json.loads((into / 'RESTORE_CHECK.json').read_text())
        csv_text = (into / 'inprocess' / 'run_A_AT' / 'step3_chooseImages' / 'reserve_frames.csv').read_text()
        check(f'{into}/_external{outside}' in csv_text, 'a file copied under _external is named at its restored copy')
        check(code == B.EXIT_OK and result['text_files_naming_sources_after'] == 0,
              f'the restored copy of an outside file is not counted as naming the original (exit {code})')
        make_writable(bk)


def test_restore_refusals():
    with fixture() as (tmp, inprocess, target):
        run(backup_args(inprocess, target, tmp, '--run'))
        bk = only_backup(target)
        for into, why in [(inprocess / 'new', 'inside a live place'), (tmp / 'drive', 'over the live places'),
                          (tmp / 'q"uote', 'a quote in its name'), (tmp / 'a,b', 'a comma in its name'),
                          (bk / 'x', 'inside the backup'), (Path('relative'), 'a relative path')]:
            existed = os.path.lexists(into)
            code, text = run(['restore', str(bk), '--into', str(into)])
            check(code == B.EXIT_REFUSED and os.path.lexists(into) == existed, f'a restore {why} is refused (exit {code})')
        check(not (tmp / 'drive' / 'inprocess' / 'inprocess').exists(), 'nothing was written over the live places')
        busy = tmp / 'busy'
        write(busy / 'x.txt', 'x')
        code, _ = run(['restore', str(bk), '--into', str(busy)])
        check(code == B.EXIT_REFUSED, 'a restore into a folder that holds files is refused')
        make_writable(bk)
        (bk / 'inprocess' / 'run_A_AT' / 'project.json').write_text('{"changed": 1}')
        code, text = run(['restore', str(bk), '--into', str(tmp / 'fresh')])
        check(code == B.EXIT_REFUSED and not (tmp / 'fresh').exists(), 'a backup that does not verify is not restored')


def test_clean_partial_waits_for_a_running_backup():
    with fixture() as (tmp, inprocess, target):
        target.mkdir(parents=True)
        partial = target / '20200101-000000.partial'
        partial.mkdir()
        (partial / B.PARTIAL_MARKER).write_text(B.PARTIAL_MARKER_TEXT)
        holder = open(target / B.LOCK_NAME, 'a')
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            code, text = run(['clean-partial', '--target', str(target), '--run'])
        finally:
            holder.close()
        check(code == B.EXIT_REFUSED and partial.is_dir(), f'clean-partial refuses while a run holds the lock (exit {code})')
        (partial / B.PARTIAL_MARKER).write_text('someone else\n')
        code, text = run(['clean-partial', '--target', str(target), '--run'])
        check(code == B.EXIT_OK and partial.is_dir(), 'a marker with other text is not this tool\'s, so the folder stays')
        os.symlink(str(partial), target / '20200101-000001.partial')
        code, text = run(['clean-partial', '--target', str(target), '--run'])
        check(partial.is_dir() and (target / '20200101-000001.partial').is_symlink(), 'a linked .partial is never followed')


def test_target_from_the_locations_library():
    with fixture() as (tmp, inprocess, target):
        saved = B.locate_target
        B.locate_target = lambda: (target, '')
        try:
            code, text = run(['backup', *place_args(inprocess, tmp), '--project', 'run_A_AT', '--run'])
        finally:
            B.locate_target = saved
        check(code == B.EXIT_OK and str(target) in text, f'without --target the location reef_point_seg/independent_backup is used (exit {code})')
        make_writable(only_backup(target))
        def broken():
            raise RuntimeError('no record')
        saved_lib = B.load_location_library
        B.load_location_library = broken
        try:
            path, note = B.locate_target()
        finally:
            B.load_location_library = saved_lib
        check(path == B.DEFAULT_TARGET and 'no record' in note, 'an unreadable location falls back to the default with a note')


def test_account_home_refused_whatever_HOME_says():
    with fixture() as (tmp, inprocess, target):
        import pwd
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        B.device_of = lambda path: TARGET_DEVICE if str(path).startswith(str(home)) else SOURCE_DEVICE
        code, text = run(backup_args(inprocess, home, tmp))
        check(code == B.EXIT_REFUSED and 'home folder' in text, f'the account home itself is refused (exit {code})')


def test_log_holds_the_plan_and_set_is_rechecked():
    with fixture() as (tmp, inprocess, target):
        other = inprocess / 'run_B_AT' / 'step4test_combinedAnnotate' / 'label_provenance.csv'
        real_settle = B.settle
        state = {'n': 0}

        def settle_then_save(files, partial, max_rounds, log):
            again = real_settle(files, partial, max_rounds, log)
            if state['n'] == 0:
                state['n'] += 1
                time_ns = other.stat().st_mtime_ns + 1_000_000_000
                other.write_text('basename,label,outcome\nsaved,PA,found_manual\n')
                os.utime(other, ns=(time_ns, time_ns))
            return again
        B.settle = settle_then_save
        try:
            code, text = run(backup_args(inprocess, target, tmp, '--run'))
        finally:
            B.settle = real_settle
        bk = only_backup(target)
        copied = bk / 'inprocess' / 'run_B_AT' / 'step4test_combinedAnnotate' / 'label_provenance.csv'
        check(code == B.EXIT_OK and copied.read_bytes() == other.read_bytes(),
              f'a file saved after its check is caught by the last sweep and copied again (exit {code})')
        log = (bk / 'backup.log').read_text()
        check('files:' in log and 'room:' in log, 'backup.log holds the plan summary written before the folder existed')
        make_writable(bk)


def status_of(tmp):
    """The status file the tool writes for the desktop, parsed."""
    return json.loads((tmp / 'state' / B.STATUS_NAME).read_text())


def test_margin_floor():
    with fixture() as (tmp, inprocess, target):
        code, text = run(backup_args(inprocess, target, tmp, '--margin-gib', '5'))
        check(code == 2 and 'margin' in text and not target.exists(), f'a margin below the floor is refused (exit {code})')
        code, text = run(backup_args(inprocess, target, tmp, '--margin-gib', str(B.MIN_MARGIN_GIB)))
        check(code == B.EXIT_OK, 'the floor itself is accepted')


def test_room_checked_while_writing():
    with fixture() as (tmp, inprocess, target):
        def shrinking(path):
            writing = target.is_dir() and any(p.name.endswith(B.PARTIAL_SUFFIX) for p in target.iterdir())
            return B.MIN_MARGIN_GIB * B.GIB if writing else PLENTY
        B.free_bytes = shrinking
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        partial = [p for p in target.iterdir() if p.name.endswith(B.PARTIAL_SUFFIX)]
        check(code == B.EXIT_REFUSED and 'room' in text, f'a disk that fills during the copy stops the run (exit {code})')
        check(len(partial) == 1 and (partial[0] / B.PARTIAL_MARKER).is_file(), 'the stopped run leaves a marked .partial')
        st = status_of(tmp)
        check(st['state'] == 'refused' and 'room' in st['message'] and st['exit'] == B.EXIT_REFUSED,
              f'the status file says the run was refused and why ({st.get("state")})')


def test_needed_bytes_count_the_manifests():
    with fixture() as (tmp, inprocess, target):
        roots, _, _ = B.discover(B.Places(inprocess, None, None, []), B.IMAGES_LIVE)
        plan = B.build_plan(roots, [tmp / 'drive'])
        check(B.needed_bytes(plan, {}) >= sum(f.size for f in plan.files) + len(plan.files) * B.MANIFEST_BYTES_PER_FILE,
              'the bytes to write include the manifests and folders a run adds')


def test_status_file():
    with fixture() as (tmp, inprocess, target):
        code, _ = run(backup_args(inprocess, target, tmp))
        check(not (tmp / 'state' / B.STATUS_NAME).exists(), 'a dry run writes no status')
        code, _ = run(backup_args(inprocess, target, tmp, '--run'))
        st = status_of(tmp)
        check(st['state'] == 'done' and st['exit'] == 0 and st['backup'] == str(only_backup(target)),
              f'a finished run says done and names its backup ({st})')
        B.free_bytes = lambda path: 0
        code, _ = run(backup_args(inprocess, target, tmp, '--run'))
        st = status_of(tmp)
        check(st['state'] == 'refused' and st['last_good_backup'] == str(only_backup(target)),
              'a refused run says refused and still names the last good backup')
        B.free_bytes = lambda path: PLENTY
        (tmp / 'state' / B.STATUS_NAME).write_text('{not json')
        code, _ = run(backup_args(inprocess, target, tmp, '--run'))
        check(status_of(tmp)['state'] == 'done', 'an unreadable status file is replaced')
        for bk in B.finished_backups(target):
            make_writable(bk)


def test_status_folder_is_a_declared_location():
    import yaml
    block = yaml.safe_load((B.REPO_DIR / 'module.yaml').read_text())['locations'][B.STATE_LOCATION_KEY]
    check(block['kind'] == 'state' and block['env'] == B.STATE_ENV
          and block['default'].endswith('/.local/state/vicarius/reef_point_seg'),
          f'module.yaml declares the status folder as a state location named by the module id ({block})')
    with fixture() as (tmp, inprocess, target):
        os.environ.pop(B.STATE_ENV)
        where = tmp / 'library_state'

        class Library:
            @staticmethod
            def export(mid, live_locations=None):
                check(mid == 'reef_point_seg' and B.STATE_LOCATION_KEY in live_locations, 'the library is asked for the module')
                return {B.STATE_ENV: str(where), B.TARGET_ENV: str(target)}
        saved = B.load_location_library
        B.load_location_library = lambda: Library
        try:
            code, _ = run(backup_args(inprocess, target, tmp, '--run'))
        finally:
            B.load_location_library = saved
        check(code == B.EXIT_OK and (where / B.STATUS_NAME).is_file(),
              'the status file goes where the locations library resolves the declared location')
        make_writable(only_backup(target))


def test_last_good_backup_is_on_this_target():
    with fixture() as (tmp, inprocess, target):
        run(backup_args(inprocess, target, tmp, '--run'))
        first = only_backup(target)
        other = tmp / 'home' / 'vicarius_backups' / 'other'
        B.free_bytes = lambda path: 0
        run(backup_args(inprocess, other, tmp, '--run'))
        st = status_of(tmp)
        check(st['state'] == 'refused' and st['last_good_backup'] == '',
              f'a refused run on another target names no backup of the first target ({st["last_good_backup"]!r})')
        run(backup_args(inprocess, target, tmp, '--run'))
        check(status_of(tmp)['last_good_backup'] == str(first), 'a refused run names the newest backup on its own target')
        make_writable(first)
        moved = target / '20200101-000000'
        os.rename(first, moved)
        B.remove_tree(moved)
        run(backup_args(inprocess, target, tmp, '--run'))
        check(status_of(tmp)['last_good_backup'] == '', 'a removed backup is never named')


def test_rejected_command_line_writes_status():
    with fixture() as (tmp, inprocess, target):
        code, _ = run(backup_args(inprocess, target, tmp, '--run', '--margin-gib', '5'))
        st = status_of(tmp)
        check(code == 2 and st['state'] == 'refused' and 'command line' in st['message'],
              f'a rejected command line of a real run is a refused status ({st.get("message")})')


def test_running_status_goes_stale():
    with fixture() as (tmp, inprocess, target):
        dead = subprocess.Popen([sys.executable, '-c', 'pass'])
        dead.wait()
        B.write_status('running', -1, 'writing', 'then', str(target))
        path = tmp / 'state' / B.STATUS_NAME
        st = json.loads(path.read_text())
        check('stale_after' in st, 'a running status says when it goes stale')
        st['pid'] = dead.pid
        path.write_text(json.dumps(st))
        code, text = run(['status'])
        check(status_of(tmp)['state'] == 'stale' and 'stale' in text and code == B.EXIT_FINDINGS,
              f'a running status whose process is gone is marked stale (exit {code})')
        B.write_status('running', -1, 'writing', 'then', str(target))
        st = json.loads(path.read_text())
        st['stale_after'] = '2000-01-01 00:00:00 AST'
        path.write_text(json.dumps(st))
        run(['status'])
        check(status_of(tmp)['state'] == 'stale', f'a running status past its stated time ({B.RUNNING_STALE_AFTER_HOURS} h) is stale')
        B.write_status('running', -1, 'writing', 'then', str(target))
        code, text = run(['status'])
        check(status_of(tmp)['state'] == 'running' and code == B.EXIT_OK, 'a live, recent running status stays running')
        B.write_status('running', -1, 'writing', 'then', str(target))
        st = json.loads(path.read_text())
        st['pid'] = dead.pid
        path.write_text(json.dumps(st))
        code, text = run(backup_args(inprocess, target, tmp, '--run'))
        log = (only_backup(target) / 'backup.log').read_text()
        check('stale' in log and status_of(tmp)['state'] == 'done', 'the next run logs the stale run and writes its own outcome')
        make_writable(only_backup(target))


def tree_state(folder):
    """{relative path: (mode, bytes)} of every file under folder."""
    out = {}
    for root, dirs, files in os.walk(folder):
        for name in files:
            p = Path(root) / name
            if not p.is_symlink():
                out[str(p.relative_to(folder))] = (stat_mode(p), p.read_bytes())
    return out


def stat_mode(p):
    return os.stat(p).st_mode & 0o7777


def test_clean_partial_sizes_and_restore_keeps_project_json():
    with fixture() as (tmp, inprocess, target):
        target.mkdir(parents=True)
        partial = target / '20200101-000000.partial'
        partial.mkdir()
        (partial / B.PARTIAL_MARKER).write_text(B.PARTIAL_MARKER_TEXT)
        (partial / 'x.bin').write_bytes(b'x' * 1000)
        code, text = run(['clean-partial', '--target', str(target)])
        check('bytes' in text and '1,0' in text, f'clean-partial names the size it would free ({text.strip()[-120:]})')
    with fixture() as (tmp, inprocess, target):
        run(backup_args(inprocess, target, tmp, '--run'))
        bk = only_backup(target)
        into = tmp / 'r'
        code, _ = run(['restore-check', str(bk), '--into', str(into)])
        restored = json.loads((into / 'inprocess' / 'run_A_AT' / 'project.json').read_text())
        original = json.loads((bk / 'inprocess' / 'run_A_AT' / 'project.json').read_text())
        check(code == B.EXIT_OK and restored == original,
              'restore-check opens each project with VEGA and then puts its project.json back as restored')
        make_writable(bk)


def night_name(i):
    """The stamp of night i (03:45 AST), counted from 2026-12-31."""
    import datetime as _dt
    day = _dt.date(2026, 12, 31) + _dt.timedelta(days=i)
    return f'{day:%Y%m%d}-034500'


def make_backups(tmp, inprocess, target, names, extras=None, before=None):
    """Make one backup per name (full scope unless extras gives options), then rename them to names in order.

    Every backup is written first at today's clock and renamed after, so the names keep the
    order of the recorded sequence numbers. before: {index: callable} run before that backup.
    """
    made = []
    for i, name in enumerate(names):
        if before and i in before:
            before[i]()
        extra = (extras or {}).get(i, [])
        code, text = run(['backup', *place_args(inprocess, tmp), '--target', str(target), '--run', *extra])
        assert code in (B.EXIT_OK, B.EXIT_FINDINGS), text[-300:]
        made.append(sorted(p for p in target.iterdir() if B.STAMP_PATTERN.fullmatch(p.name) and p not in made)[-1])
    for old, name in zip(made, names):
        os.rename(old, target / name)
    return [target / n for n in names]


def prune_list(target, *extra):
    """Run prune (a listing); return (exit code, text, the list file it saved)."""
    code, text = run(['prune', '--target', str(target), *extra])
    found = re.search(r'removal list: (\S+)', text)
    return code, text, Path(found.group(1)) if found else None


def listed(text):
    """The backup paths a prune listing names for removal."""
    return re.findall(r'would remove: (\S+) \(', text)


def info(name, seq, files, full=True):
    return B.BackupInfo(name, seq, full, files)


def test_keep_rule_picks_the_monthly_copy_among_full_backups():
    a_img = {'inprocess/run_A_AT/raw/a.jpeg': 'img-a'}
    both = {**a_img, 'inprocess/run_A_AT/seg.json': 's1', 'inprocess/run_B_AT/seg.json': 't1'}
    entries = [info('20261231-060417', -2, {**a_img, 'inprocess/run_A_AT/seg.json': 's0'}, False),
               info('20261231-063657', -1, both)]
    entries += [info(night_name(i), i, both) for i in range(1, 16)]
    decision = B.decide_prune(entries, 14, 12)
    check('20261231-063657' not in decision.remove, 'the whole December backup is kept as the month\'s copy')
    check('20261231-060417' in decision.remove, 'the partial December backup, covered by newer whole ones, may go')
    legacy = [{'name': 'a', 'roots': ['x', 'y']}, {'name': 'b', 'roots': ['x']}]
    check(B.infer_legacy_full(legacy) == {'a': True, 'b': False}, 'the legacy scope rule')


def test_coverage_is_by_content():
    old = info('20270101-000000', 0, {'archive/run_OLD/raw/h1.jpeg': 'h1', 'archive/run_OLD/seg.json': 'v1'})
    no_images = info('20270102-000000', 1, {'archive/run_OLD/seg.json': 'v2'})
    other_image = info('20270103-000000', 2, {'archive/run_OLD/raw/h1.jpeg': 'DIFFERENT', 'archive/run_OLD/seg.json': 'v3'})
    d = B.decide_prune([old, no_images, other_image, info('20270104-000000', 3, None)], 1, 0)
    check('20270101-000000' not in d.remove, 'a backup is not covered by newer ones lacking its image or holding '
                                             'another file under the image\'s name')
    good = info('20270105-000000', 4, {'archive/run_OLD/raw/h1.jpeg': 'h1', 'archive/run_OLD/seg.json': 'v5'})
    d = B.decide_prune([old, no_images, good], 1, 0)
    check('20270101-000000' in d.remove, 'a newer backup holding the image by hash and a newer record covers it')
    gone = info('20270106-000000', 5, {'archive/run_OLD/raw/h1.jpeg': 'h1'})
    d = B.decide_prune([old, gone], 1, 0)
    check('20270101-000000' not in d.remove, 'a record file that no newer backup holds keeps the backup')
    d = B.decide_prune([old, info('20270107-000000', 6, None)], 1, 0)
    check('20270101-000000' not in d.remove and d.findings, 'a newer backup that does not verify covers nothing')


def test_no_prune_sequence_leaves_a_file_without_a_verified_copy():
    import random
    rng = random.Random(20261231)
    for trial in range(300):
        pool = [f'inprocess/run_{c}' for c in 'ABCDEFG']
        live = set(rng.sample(pool, 3))
        images = {p: f'{p}/raw/i.jpeg' for p in pool}
        version = {p: 0 for p in pool}
        present, made = [], {}
        need_images, need_records = set(), set()
        for night in range(rng.randint(5, 60)):
            if rng.random() < 0.15:
                live.add(rng.choice(pool))
            if rng.random() < 0.10 and len(live) > 1:
                live.discard(rng.choice(sorted(live)))
            for p in live:
                if rng.random() < 0.5:
                    version[p] += 1
            mode = rng.choice(['all', 'all', 'all', 'live', 'none', 'selected'])
            chosen = sorted(live) if mode != 'selected' else rng.sample(sorted(live), 1)
            files = {}
            for p in chosen:
                files[f'{p}/seg.json'] = f'{p}-v{version[p]}'
                if mode in ('all', 'selected') or (mode == 'live' and p < 'inprocess/run_D'):
                    files[images[p]] = f'{p}-image'
            ok = rng.random() > 0.08
            name = night_name(night)
            made[name] = info(name, night, files if ok else None, mode != 'selected')
            present.append(name)
            if ok:
                need_images |= {k for k in files if '/raw/' in k}
                need_records |= {k for k in files if '/raw/' not in k}
            decision = B.decide_prune([made[n] for n in present], rng.randint(1, 3), rng.randint(0, 2))
            removed_failing = [n for n in decision.remove if made[n].files is None]
            present = [n for n in present if n not in decision.remove]
            held = {}
            for n in present:
                for k, h in (made[n].files or {}).items():
                    held.setdefault(k, set()).add(h)
            lost = sorted(k for k in need_images if f'{k.split("/raw/")[0]}-image' not in held.get(k, set()))
            lost += sorted(k for k in need_records if k not in held)
            newest_ok = max((n for n in made if made[n].files is not None), default=None)
            if lost or removed_failing or (newest_ok and newest_ok not in present):
                check(False, f'trial {trial} night {night}: lost {lost[:3]}, removed failing {removed_failing}, '
                             f'newest verified {newest_ok} present {newest_ok in present}')
                return
    check(True, 'over 300 random sequences of up to 60 nights (images all, live, none or a selection, records '
                'changing), every image keeps a verified copy with its hash, every record file keeps a verified '
                'copy, no failing backup is listed and the newest verified one stays')


def test_checker_fixture_of_sixteen_backups():
    with fixture() as (tmp, inprocess, target):
        names = ['20261231-060417', '20261231-063657'] + [night_name(i) for i in range(1, 15)]
        make_backups(tmp, inprocess, target, names, {0: ['--project', 'run_A_AT']})
        code, text, saved = prune_list(target)
        check(str(target / '20261231-063657') not in listed(text), f'prune never lists the only whole December backup')
        check(str(target / '20261231-060417') in listed(text), 'the partial December backup is listed')
        meta = json.loads((target / names[0] / 'BACKUP.json').read_text())
        check(meta['scope'] == 'selected' and meta['selected_projects'] == ['run_A_AT'], 'the scope is recorded')
        seqs = [json.loads((target / n / 'BACKUP.json').read_text())['sequence'] for n in names]
        check(seqs == sorted(seqs) and len(set(seqs)) == len(seqs), f'each backup records a rising sequence ({seqs[:4]})')
        for b in names:
            make_writable(target / b)


def test_h1_images_left_out_never_cover():
    with fixture() as (tmp, inprocess, target):
        names = [night_name(i) for i in range(1, 18)]
        extras = {0: ['--images', 'none']}
        extras.update({i: ['--images', 'live'] for i in range(2, 17)})
        make_backups(tmp, inprocess, target, names, extras)
        code, text, saved = prune_list(target)
        check(str(target / names[1]) not in listed(text),
              f'the only backup holding the archived project\'s image copy is never listed: {listed(text)}')
        for b in names:
            make_writable(target / b)


@contextlib.contextmanager
def clock(when):
    """Stand in for the tool's clock: now_ast returns when (a 'YYYY-MM-DD HH:MM' text, AST)."""
    saved = B.now_ast
    fixed = datetime.strptime(when, '%Y-%m-%d %H:%M').replace(tzinfo=B.AST)
    B.now_ast = lambda: fixed
    try:
        yield
    finally:
        B.now_ast = saved


def full_run(inprocess, target, tmp):
    return run(['backup', *place_args(inprocess, tmp), '--target', str(target), '--run'])


def meta_of(backup):
    return json.loads((backup / 'BACKUP.json').read_text())


def test_order_is_the_sequence_never_the_names():
    entries = [info('20270105-000000', 1, {'a': '1'}), info('20270101-000000', 2, {'a': '2'})]
    d = B.decide_prune(entries, 1, 0)
    check(d.remove == ['20270105-000000'], f'prune orders by the recorded sequence, never by the names ({d.remove})')
    entries = [info('20270101-000000', 1, {'a': '1'}), info('20270105-000000', 1, {'a': '2'})]
    d = B.decide_prune(entries, 1, 0)
    check(d.remove == [] and 'sequence' in ' '.join(d.findings), 'two backups with one sequence number: nothing listed')


def test_k1_forward_jump_then_normal_nights():
    with fixture() as (tmp, inprocess, target):
        make_backups(tmp, inprocess, target, [night_name(i) for i in range(1, 4)])
        with clock('2027-09-01 03:45'):
            code, text = full_run(inprocess, target, tmp)
        check(code in (B.EXIT_OK, B.EXIT_FINDINGS) and (target / '20270901-034500').is_dir(), 'the jumped night is written')
        for day in ('2027-01-04', '2027-01-05', '2027-01-06'):
            with clock(f'{day} 03:45'):
                code, text = full_run(inprocess, target, tmp)
            name = day.replace('-', '') + '-034500'
            check(code in (B.EXIT_OK, B.EXIT_FINDINGS) and (target / name).is_dir(),
                  f'the night of {day} is written after the forward jump (exit {code})')
        seqs = [meta_of(target / n)['sequence'] for n in
                [night_name(1), night_name(2), night_name(3), '20270901-034500', '20270104-034500', '20270105-034500',
                 '20270106-034500']]
        check(seqs == list(range(seqs[0], seqs[0] + 7)), f'each new sequence is the highest plus one ({seqs})')
        fault = meta_of(target / '20270104-034500').get('clock_fault', '')
        check('clock' in fault and '20270901-034500' in fault, f'the first night after the jump records the fault: {fault}')
        check(not meta_of(target / '20270105-034500').get('clock_fault'), 'the next night is after its previous one: no fault')
        with clock('2027-01-06 04:00'):
            code, text, saved = prune_list(target, '--keep-newest', '2', '--keep-months', '0')
        check('clock fault' in text and '20270901-034500' in text,
              'prune shows the folder stamped months ahead as a clock fault')
        names = [Path(p).name for p in listed(text)]
        check('20270106-034500' not in names and '20270105-034500' not in names and '20270901-034500' in names,
              f'the two newest by sequence are kept and the folder stamped ahead may be listed ({names})')
        for b in B.finished_backups(target):
            make_writable(b)


def test_k1_backward_jump():
    with fixture() as (tmp, inprocess, target):
        make_backups(tmp, inprocess, target, [night_name(i) for i in range(1, 4)])
        with clock('2026-06-01 03:45'):
            code, text = full_run(inprocess, target, tmp)
        st = status_of(tmp)
        fault = meta_of(target / '20260601-034500').get('clock_fault', '')
        check((target / '20260601-034500').is_dir() and 'clock' in fault and 'clock' in st['message']
              and st['state'] == 'findings', f'a run with the clock behind is written and records the fault ({st["state"]}: '
                                             f'{st["message"][:120]})')
        with clock('2026-06-02 03:45'):
            code, text = full_run(inprocess, target, tmp)
            code, text, saved = prune_list(target, '--keep-newest', '2', '--keep-months', '0')
        names = [Path(p).name for p in listed(text)]
        check('20260601-034500' not in names and '20260602-034500' not in names,
              f'the two backups written last are the newest, whatever their names ({names})')
        check('clock fault' in text and night_name(1) in text, 'folders stamped after the clock are shown as clock faults')
        for b in B.finished_backups(target):
            make_writable(b)


def test_k2_lost_record_versions_are_named():
    with fixture() as (tmp, inprocess, target):
        seg = inprocess / 'run_A_AT' / 'step4test_combinedAnnotate' / 'segmentations' / 'segmentations.json'
        good = seg.read_bytes()
        names = [night_name(i) for i in range(1, 5)]
        make_backups(tmp, inprocess, target, names, before={1: lambda: seg.write_text('{}')})
        code, text, saved = prune_list(target, '--keep-newest', '3', '--keep-months', '0')
        rel = 'inprocess/run_A_AT/step4test_combinedAnnotate/segmentations/segmentations.json'
        check(listed(text) == [str(target / names[0])], f'the night with the good record is listed ({listed(text)})')
        line = f'older version of {rel} ({len(good):,} bytes) is lost if this backup is removed'
        check(line in text, f'the listing names the record whose older version would be lost')
        check('empty' in text and 'smaller' in text, 'the listing says the newer copy is smaller and empty')
        check(line in saved.read_text(), 'the saved list carries the same lines')
        check('older versions' in text, 'the listing says that removal loses older versions')
        for b in B.finished_backups(target):
            make_writable(b)
    a = info('20270101-000000', 1, {'r.json': 'old', 'raw/i.jpeg': 'i'})
    b = info('20270102-000000', 2, {'r.json': 'old', 'raw/i.jpeg': 'i'})
    c = info('20270103-000000', 3, {'r.json': 'new', 'raw/i.jpeg': 'i'})
    d = B.decide_prune([a, b, c], 1, 0)
    lost = d.lost
    check(d.remove == ['20270101-000000', '20270102-000000'] and [x[0] for x in lost['20270101-000000']] == ['r.json']
          and lost['20270101-000000'][0][4] == ['20270102-000000'],
          'a version held by two listed backups is named under each, with the other that holds it')


def test_k3_lock_holder_and_edited_list():
    with fixture() as (tmp, inprocess, target):
        backups = make_backups(tmp, inprocess, target, ['20261101-000000', '20261102-000000', '20261103-000000'])
        holder = B.take_lock(target, 'remove')
        try:
            code, text = full_run(inprocess, target, tmp)
        finally:
            B.release_lock(holder)
        check(code == B.EXIT_REFUSED and 'remove' in text and f'process {os.getpid()}' in text,
              f'the lock refusal names what holds it: {text.strip()[-160:]}')
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        first = listed(text)[0]
        copy = saved.with_name('copy.tsv')
        copy.write_bytes(saved.read_bytes())
        code, text = run(['remove', '--list', str(copy), first])
        check(code == B.EXIT_REFUSED and Path(first).is_dir(), f'a copy of a list is refused (exit {code})')
        saved.write_text(saved.read_text().replace('# keep rule\t1\t0', '# keep rule\t1\t1'))
        code, text = run(['remove', '--list', str(saved), first])
        check(code == B.EXIT_REFUSED and 'changed' in text and Path(first).is_dir(),
              f'an edited list is refused by its hash (exit {code})')
        for b in B.finished_backups(target):
            make_writable(b)


def forge(folder, meta):
    """Write a folder holding the tool's marker: BACKUP.json, a LINKS.tsv header and SHA256SUMS of both."""
    folder.mkdir()
    (folder / 'BACKUP.json').write_text(json.dumps(meta))
    (folder / 'LINKS.tsv').write_text('\t'.join(B.LINKS_HEADER) + '\n')
    reseal(folder)


def reseal(folder):
    """Rewrite SHA256SUMS over every file in folder but itself and backup.log."""
    lines = []
    for root, dirs, files in os.walk(folder):
        for name in files:
            p = Path(root) / name
            rel = str(p.relative_to(folder))
            if rel in ('SHA256SUMS', 'backup.log') or p.is_symlink():
                continue
            lines.append(f'{B.hash_file(p)}  {rel}')
    (folder / 'SHA256SUMS').write_text('\n'.join(sorted(lines, key=lambda l: l[66:])) + '\n')


def test_h3_claims_never_cover():
    with fixture() as (tmp, inprocess, target):
        backups = make_backups(tmp, inprocess, target, ['20261201-000000', '20261202-000000'],
                               {1: ['--project', 'run_A_AT']})
        meta = json.loads((backups[0] / 'BACKUP.json').read_text())
        forge(target / '20261203-000000', {**meta, 'sequence': 99})
        code, text = run(['verify', str(target / '20261203-000000')])
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        check(str(backups[0]) not in listed(text) and 'covers nothing' in text,
              f'a hand-made folder claiming every root covers nothing (listed {listed(text)})')
        os.chmod(backups[1], 0o755)
        claim = json.loads((backups[1] / 'BACKUP.json').read_text())
        os.chmod(backups[1] / 'BACKUP.json', 0o644)
        (backups[1] / 'BACKUP.json').write_text(json.dumps({**meta, 'sequence': claim['sequence']}))
        os.chmod(backups[1] / 'SHA256SUMS', 0o644)
        reseal(backups[1])
        B.remove_tree(target / '20261203-000000')
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        check(str(backups[0]) not in listed(text),
              'a selected backup resealed to claim every root does not cover the projects it does not hold')
        (backups[1] / 'BACKUP.json').write_text(json.dumps({**meta, 'roots': 'everything', 'sequence': 5}))
        reseal(backups[1])
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        check('Traceback' not in text and 'malformed' in text and str(backups[0]) not in listed(text),
              f'a malformed BACKUP.json gives a sentence, never a traceback (exit {code})')
        for b in backups:
            make_writable(b)


def test_removal_only_from_a_named_list():
    with fixture() as (tmp, inprocess, target):
        names = ['20261101-000000', '20261201-000000', '20261215-000000', '20261231-000000']
        backups = make_backups(tmp, inprocess, target, names)
        kept_before = {b.name: tree_state(b) for b in backups[1::2]}
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '1')
        check(code == B.EXIT_OK and saved and saved.is_file() and listed(text) == [str(backups[0]), str(backups[2])]
              and 'bytes' in text, f'prune lists with paths and sizes and saves the list ({listed(text)})')
        check(all(b.is_dir() for b in backups), 'prune removes nothing')
        code, text = run(['remove', '--list', str(saved), str(backups[1])])
        check(code == B.EXIT_REFUSED and 'not on' in text and all(b.is_dir() for b in backups),
              f'a path not on the list is refused and nothing is removed (exit {code})')
        code, text = run(['remove', '--list', str(saved), str(backups[0])])
        check(code == B.EXIT_OK and not backups[0].exists() and backups[2].is_dir(),
              f'remove takes exactly the named paths from the list (exit {code}): {text[-200:]}')
        code, text = run(['remove', '--list', str(saved), str(backups[2])])
        check(code == B.EXIT_REFUSED and backups[2].is_dir() and 'used' in text, 'a list serves one run only')
        st = json.loads((tmp / 'state' / B.REMOVAL_STATUS_NAME).read_text())
        check(st['command'] == 'remove' and st['state'] == 'refused', f'remove writes its status ({st["state"]})')
        after = {b.name: tree_state(b) for b in backups[1::2]}
        check(after == kept_before, 'every file of the kept backups keeps its mode and bytes')
        check(stat_mode(backups[3] / 'inprocess' / 'run_A_AT' / 'project.json') & 0o222 == 0, 'shared files stay read-only')
        for b in backups[1::2]:
            check(run(['verify', str(b)])[0] == B.EXIT_OK, f'{b.name} still verifies whole')
        for b in (backups[1], backups[2], backups[3]):
            make_writable(b)


def test_removal_rechecks_coverage_and_content():
    with fixture() as (tmp, inprocess, target):
        backups = make_backups(tmp, inprocess, target, ['20261101-000000', '20261102-000000', '20261103-000000'])
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        check(listed(text) == [str(backups[0]), str(backups[1])], f'two backups listed ({listed(text)})')
        os.chmod(backups[2], 0o755)
        (backups[2] / 'stray.txt').write_text('x')
        code, text = run(['remove', '--list', str(saved), str(backups[0]), str(backups[1])])
        check(code == B.EXIT_REFUSED and backups[0].is_dir() and backups[1].is_dir(),
              f'when the covering backup stops verifying, removal is refused (exit {code})')
        (backups[2] / 'stray.txt').unlink()
        code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        os.chmod(backups[0], 0o755)
        (backups[0] / 'extra.txt').write_text('x')
        code, text = run(['remove', '--list', str(saved), str(backups[0])])
        check(code == B.EXIT_REFUSED and backups[0].is_dir(),
              f'a listed backup whose content changed since the listing is not removed (exit {code})')
        code, text, saved2 = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        check(str(backups[0]) not in listed(text), 'a backup that no longer verifies is not listed')
        for b in backups:
            make_writable(b)


def test_prune_listing_waits_for_a_running_backup_and_reports_failures():
    with fixture() as (tmp, inprocess, target):
        backups = make_backups(tmp, inprocess, target, ['20261101-000000', '20261102-000000'])
        holder = open(target / B.LOCK_NAME, 'a')
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            code, text, saved = prune_list(target, '--keep-newest', '1', '--keep-months', '0')
        finally:
            holder.close()
        check(code == B.EXIT_REFUSED and saved is None, f'prune refuses while a run holds the lock (exit {code})')
        code, text = run(['prune', '--target', str(target), '--keep-newest', '0', '--keep-months', '0'])
        check(code == 2, 'a keep rule that keeps nothing is refused')
        code, text = run(['prune', '--target', str(target), '--run'])
        check(code == 2, 'prune has no --run: removal goes through remove and a list')
        os.chmod(backups[1], 0o755)
        (backups[1] / 'stray.txt').write_text('x')
        code, text, saved = prune_list(target)
        check(code == B.EXIT_FINDINGS and str(backups[1]) in text and 'does not verify' in text,
              f'prune reports that the newest backup does not verify (exit {code})')
        for b in backups:
            make_writable(b)


def test_status_details():
    with fixture() as (tmp, inprocess, target):
        run(backup_args(inprocess, target, tmp, '--run'))
        good = only_backup(target)
        saved = B.locate_target
        B.locate_target = lambda: (target, '')
        try:
            run(['backup', *place_args(inprocess, tmp), '--run', '--margin-gib', '5'])
        finally:
            B.locate_target = saved
        st = status_of(tmp)
        check(st['state'] == 'refused' and st['last_good_backup'] == str(good) and st['target'] == str(target),
              f'a refused command line keeps the target and the last good backup ({st["last_good_backup"]!r})')
        fake = target / '20991231-000000'
        fake.mkdir()
        (fake / 'BACKUP.json').write_text(json.dumps({'tool': B.TOOL_PATH}))
        (fake / 'SHA256SUMS').write_text('')
        B.free_bytes = lambda path: 0
        run(backup_args(inprocess, target, tmp, '--run'))
        check(status_of(tmp)['last_good_backup'] == str(good), 'a backup that does not verify is never the last good one')
        B.free_bytes = lambda path: PLENTY
        path = tmp / 'state' / B.STATUS_NAME
        for damaged in ('{not json', '[1, 2]'):
            path.write_text(damaged)
            code, text = run(['status'])
            check(code == B.EXIT_FINDINGS and 'damaged' in text and 'Traceback' not in text,
                  f'status says a damaged status file ({damaged}) is damaged (exit {code})')
        partial = target / '20261231-235959.partial'
        partial.mkdir()
        (partial / B.PARTIAL_MARKER).write_text(B.PARTIAL_MARKER_TEXT)
        dead = subprocess.Popen([sys.executable, '-c', 'pass'])
        dead.wait()
        B.write_status('running', -1, 'writing', 'then', str(target))
        st = json.loads(path.read_text())
        st['pid'] = dead.pid
        path.write_text(json.dumps(st))
        code, text = run(['status'])
        check(str(partial) in status_of(tmp)['message'] and str(partial) in text, 'the stale message names the unfinished folder')
        make_writable(good)


def test_second_run_leaves_a_running_status_alone():
    with fixture() as (tmp, inprocess, target):
        target.mkdir(parents=True)
        other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            B.write_status('running', -1, 'writing', 'then', str(target))
            path = tmp / 'state' / B.STATUS_NAME
            st = json.loads(path.read_text())
            st['pid'] = other.pid
            path.write_text(json.dumps(st))
            holder = open(target / B.LOCK_NAME, 'a')
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                code, text = run(backup_args(inprocess, target, tmp, '--run'))
            finally:
                holder.close()
            st = json.loads(path.read_text())
            check(code == B.EXIT_REFUSED and st['state'] == 'running' and st['pid'] == other.pid
                  and 'lock' in text.lower() and 'left as it is' in text,
                  f'a second run is refused by the lock and leaves the first run\'s status as it is (exit {code})')
        finally:
            other.kill()
            other.wait()
        code, text = run(backup_args(inprocess, target, tmp, '--ru'))
        check(code == 2 and not B.finished_backups(target), 'an abbreviated --run is refused, not taken as --run')


def test_concurrent_run_refused():
    with fixture() as (tmp, inprocess, target):
        target.mkdir(parents=True, exist_ok=True)
        import fcntl
        with open(target / B.LOCK_NAME, 'w') as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code, text = run(backup_args(inprocess, target, tmp, '--run'))
        check(code == B.EXIT_REFUSED and 'another' in text.lower(), f'a second run at the same time is refused (exit {code})')


def main():
    """Run every test function in this file in order; exit 1 on any failure."""
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f)]
    for name, fn in tests:
        print(name)
        try:
            fn()
        except Exception as exc:  # a crash is a failure, named
            check(False, f'{name} raised {type(exc).__name__}: {exc}')
    print(f'\n{_pass} passed, {_fail} failed')
    sys.exit(1 if _fail else 0)


if __name__ == '__main__':
    main()
