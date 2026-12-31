"""scripts/thesis_freeze.py: thesis classes, images, splits and exclusions frozen (A07).

Covers, on stand-in projects in a temporary folder (never the live inprocess
folder), each turned into a release by the decisions step of A06
(scripts/questionable_records.py apply):
- make writes one freeze file: the class list in the order given, every
  image with the sha256 of its picture and of its frozen label text, its
  split (transect 5 validation, transect 6 test, the rest training, or the
  pin of a split manifest), the labels its source asked for, the exclusions
  with their reasons, the decisions file's hash, and the holdout statement;
  a second read verifies it before make reports success;
- two releases with their own class 0 (a PA project and an MC project) map
  each code to its thesis class explicitly, and a picture in both is
  identified by its content and both sources, never silently doubled;
- make refuses, writing nothing: a label outside the thesis classes, two
  decisions files, a decisions file changed inside a release, two pictures
  under one name, one picture under two names, a folder that is not a
  decided release, bad class lists, an existing output, a reused version;
- verify passes on an untouched freeze and fails, naming what, when a
  picture, a label file, a release record or the freeze file itself
  changed, or a picture is gone;
- a new version records what it supersedes; nothing it reads is changed;
- every site code in an image name is read through the TCRMP site table
  (TCRMP_site_metadata, the release the temperature module pins), its
  aliases first, so one site under two codes (MRS and MSR, Meri Shoal) is
  one site in the holdout count and in the rule against a transect in two
  splits; a code the table cannot read, and an image name with no site
  code, refuse the freeze;
- the site table is read only from a release (a zip the package's release
  list holds), a package folder is refused, and the freeze keeps its own
  copy of the release zip and of the reader from the release's tag, so a
  freeze made with the default (the newest release) still verifies after
  the package's working folder moves on; verify checks both kept copies
  and reads every site from them; an older freeze made from a folder is
  said to be so, never reported as changed.

Run: env/bin/python scripts/tests/test_thesis_freeze.py   (CUDA_VISIBLE_DEVICES="")
"""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import _isolation  # noqa: E402
_isolation.install()
import test_questionable_records as QT  # noqa: E402
import run_snapshots_home as RSH  # noqa: E402

_R = []
SCRIPT = os.path.join(SCRIPTS, 'thesis_freeze.py')
PY = sys.executable
LINE = '0 0.100000 0.100000 0.400000 0.100000 0.400000 0.400000'
# The TCRMP site package release the temperature module pins, read only; every
# make in this file reads its site codes from it through the run-time setting.
SITE_ENV = 'VEGA_SITE_METADATA'


def _pinned_site_zip():
    """The pinned TCRMP_site_metadata 0.1.0 release under the platform tree the settings name."""
    root = RSH._read_settings(RSH.settings_file())['paths']['vicarius_root']
    return os.path.join(root, 'modules', 'tcrmp_temperature', 'github_repo', 'seed', 'reference',
                        'TCRMP_site_metadata_v0.1.0.zip')


PINNED_SITES = _pinned_site_zip()
os.environ[SITE_ENV] = PINNED_SITES


def _tf():
    import thesis_freeze as F
    return F


def check(c, m):
    if not c:
        raise AssertionError(m)


def run(fn):
    try:
        fn()
        _R.append((fn.__name__, True, ''))
        print(f"  PASS {fn.__name__}")
    except Exception as e:  # noqa: BLE001
        _R.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {str(e)[:300]}")


def _pos(code):
    return ({'masks': [QT._mask(code)], 'reviewed': True}, LINE + '\n')


def _neg(code):
    seg = {'masks': [], 'reviewed': True, 'label_outcomes': QT._absent(code)}
    return (seg, '')


PA_FRAMES = {'TCRMP20141208_clip_CRB_T108.jpeg': _pos('PA'),
             'TCRMP20141208_clip_CRB_T512.jpeg': _pos('PA'),
             'TCRMP20141208_clip_CRB_T618.jpeg': _neg('PA'),
             'TCRMP20151003_clip_CST_T201.jpeg': _pos('PA')}
MC_FRAMES = {'TCRMP20141208_clip_CRB_T108.jpeg': _pos('MC'),
             'TCRMP20201207_clip_GKT_T413.jpeg': _pos('MC'),
             'TCRMP20201207_clip_GKT_T604.jpeg': _pos('MC')}


def release_of(root, proj, out_name, keep_all=True):
    """Decide every record of proj with its proposal (keep for the rest) and build its release."""
    Q = QT._qr()
    rows = QT.decide_all(QT.listed(root))
    for r in rows:
        if r['kind'] in ('integrity', 'source', 'test_project_in_set') or keep_all:
            r['decision'] = 'keep' if r['kind'] != 'unrecorded_negative' else 'record_as_negative'
    d = QT.tmpdir('a07_dec_')
    path = QT._write(rows, d)
    out = os.path.join(QT.tmpdir('a07_rel_'), out_name)
    Q.apply_decisions(path, proj, out)
    return out


def two_releases(prefix, shared_same=True, pa_frames=None, decide=None):
    """A PA project and an MC project (each class 0) sharing one picture name, both released
    from one decisions file; decide(rows) may change the decisions before they are written."""
    Q = QT._qr()
    root = QT.tmpdir(prefix)
    pa = QT.make_project(root, 'run_26-09-18_AT', pa_frames or PA_FRAMES, class_map={'PA': 0})
    mc = QT.make_project(root, 'run_26-11-10_AT', MC_FRAMES, labels=('MC',), class_map={'MC': 0})
    shared = 'TCRMP20141208_clip_CRB_T108.jpeg'
    a, b = os.path.join(pa, 'pictures', shared), os.path.join(mc, 'pictures', shared)
    if shared_same:
        shutil.copyfile(a, b)
    else:
        with open(b, 'wb') as fh:
            fh.write(b'\xff\xd8 another picture under the same name')
    rows = QT.decide_all(QT.listed(root))
    for r in rows:
        r['decision'] = 'record_as_negative' if r['kind'] == 'unrecorded_negative' else 'keep'
    if decide:
        decide(rows)
    d = QT.tmpdir(prefix + 'dec_')
    path = QT._write(rows, d)
    outs = []
    for proj, name in ((pa, 'pa_release'), (mc, 'mc_release')):
        out = os.path.join(QT.tmpdir(prefix + 'rel_'), name)
        Q.apply_decisions(path, proj, out)
        outs.append(out)
    return root, outs


def make(releases, out, **kw):
    F = _tf()
    args = {'classes': ['PA', 'MC'], 'version': 'thesis-v1', 'by': 'AT'}
    args.update(kw)
    return F.make_freeze(releases, out, **args)


def refused(fn, words):
    F = _tf()
    try:
        fn()
    except F.FreezeError as e:
        check(all(w in str(e) for w in words), f"refused, saying {words}: {e}")
        return str(e)
    raise AssertionError(f"must refuse ({words})")


def sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ---------------------------------------------------------------- make
def test_make_freezes_classes_images_splits_exclusions_and_the_decisions_hash():
    root, (pa, mc) = two_releases('a07_make_')
    before = QT.tree(root)
    rel_before = QT.tree(os.path.dirname(pa)), QT.tree(os.path.dirname(mc))
    out = os.path.join(QT.tmpdir('a07_out_'), 'freeze.json')
    summary = make([pa, mc], out)
    with open(out) as fh:
        fz = json.load(fh)
    check([c['code'] for c in fz['classes']] == ['PA', 'MC'] and [c['id'] for c in fz['classes']] == [0, 1],
          f"the class list in the order given: {fz['classes']}")
    names = [i['name'] for i in fz['images']]
    check(names == sorted(names) and len(names) == 6, f"six images, in name order: {names}")
    by = {i['name']: i for i in fz['images']}
    for i in fz['images']:
        src = os.path.join(pa if 'PA' in i['asked'] and i['name'] in PA_FRAMES else mc, 'all_images', i['name'])
        check(i['sha256'] == sha(src), f"the picture hash is the picture's: {i['name']}")
    check(by['TCRMP20141208_clip_CRB_T512.jpeg']['split'] == 'valid'
          and by['TCRMP20141208_clip_CRB_T618.jpeg']['split'] == 'test'
          and by['TCRMP20151003_clip_CST_T201.jpeg']['split'] == 'train'
          and by['TCRMP20201207_clip_GKT_T604.jpeg']['split'] == 'test',
          f"transect 5 validation, transect 6 test, the rest training: {[(n, by[n]['split']) for n in by]}")
    check(fz['decisions_sha256'] and all(r['decisions_sha256'] == fz['decisions_sha256'] for r in fz['releases']),
          "the decisions file's hash, the same for both releases")
    check('generalization' in fz['holdout']['statement'] and 'CRB' in fz['holdout']['sites_in_train_and_holdout'],
          f"the holdout statement names the sites shared with training: {fz['holdout']}")
    check(isinstance(fz.get('exclusions'), list), "the exclusions are listed")
    check(summary['verified'] and summary['images'] == 6, f"a second read verified it: {summary}")
    check(not os.stat(out).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH), "the freeze file is read only")
    check(QT.tree(root) == before and (QT.tree(os.path.dirname(pa)), QT.tree(os.path.dirname(mc))) == rel_before,
          "nothing make reads is changed")


def test_each_projects_class_0_maps_to_its_own_thesis_class_and_a_shared_picture_is_one_image():
    root, (pa, mc) = two_releases('a07_map_')
    out = os.path.join(QT.tmpdir('a07_out_'), 'freeze.json')
    make([pa, mc], out)
    with open(out) as fh:
        fz = json.load(fh)
    maps = {r['scope']: r['class_mapping'] for r in fz['releases']}
    check(maps == {'26-09-18_AT': {'0': 0}, '26-11-10_AT': {'0': 1}},
          f"PA's class 0 is thesis class 0, MC's class 0 is thesis class 1: {maps}")
    shared = [i for i in fz['images'] if i['name'] == 'TCRMP20141208_clip_CRB_T108.jpeg']
    check(len(shared) == 1 and sorted(s['scope'] for s in shared[0]['sources']) == ['26-09-18_AT', '26-11-10_AT']
          and shared[0]['asked'] == ['MC', 'PA'] and shared[0]['counts'] == {'MC': 1, 'PA': 1},
          f"the shared picture is one image with both sources, both asked labels and both outlines: {shared}")
    F = _tf()
    text = F.frozen_label_text(fz, shared[0])
    check(sorted(ln.split()[0] for ln in text.splitlines()) == ['0', '1']
          and hashlib.sha256(text.encode()).hexdigest() == shared[0]['label_sha256'],
          f"its frozen label text carries thesis ids 0 and 1 and matches its hash: {text!r}")


def test_a_split_manifest_pins_win():
    root, (pa, mc) = two_releases('a07_pin_')
    pins = os.path.join(QT.tmpdir('a07_pin_m_'), 'split_manifest.json')
    with open(pins, 'w') as fh:
        json.dump({'schema_version': 3, 'holdout_mode': 'transect',
                   'pinned': {'TCRMP20151003_clip_CST_T201.jpeg': 'test'}}, fh)
    out = os.path.join(QT.tmpdir('a07_out_'), 'freeze.json')
    make([pa, mc], out, split_manifest=pins)
    with open(out) as fh:
        fz = json.load(fh)
    by = {i['name']: i for i in fz['images']}
    check(by['TCRMP20151003_clip_CST_T201.jpeg']['split'] == 'test'
          and by['TCRMP20151003_clip_CST_T201.jpeg']['split_rule'] == 'pinned'
          and by['TCRMP20141208_clip_CRB_T512.jpeg']['split_rule'] == 'transect',
          f"a pin wins and the rest follow the transect rule: {[(n, by[n]['split'], by[n]['split_rule']) for n in by]}")
    check(fz['split']['manifest_sha256'] == sha(pins), "the manifest's hash is recorded")


# ---------------------------------------------------------------- refusals
def test_make_refuses_and_writes_nothing():
    root, (pa, mc) = two_releases('a07_ref_')
    d = QT.tmpdir('a07_ref_out_')
    out = os.path.join(d, 'freeze.json')
    refused(lambda: make([pa, mc], out, classes=['PA']), ['MC', 'thesis class'])
    for bad in ([], ['PA', 'PA'], ['PA', ''], ['P A'], 'PA'):
        refused(lambda bad=bad: make([pa, mc], out, classes=bad), ['class'])
    refused(lambda: make([pa, mc], out, by='A'), ['initials'])
    refused(lambda: make([pa, mc], out, version=''), ['version'])
    refused(lambda: make([], out), ['release'])
    refused(lambda: make([pa, pa], out), ['twice'])
    refused(lambda: make([os.path.join(root, 'run_26-09-18_AT')], out), ['decided release'])
    refused(lambda: make([os.path.join(d, 'nowhere')], out), ['nowhere'])
    check(not os.path.exists(out), "nothing was written")
    with open(out, 'w') as fh:
        fh.write('{}')
    refused(lambda: make([pa, mc], out), ['already'])
    os.unlink(out)
    # a decisions file changed inside a release after it was built
    other = QT.tmpdir('a07_ref_copy_')
    pa2 = os.path.join(other, 'pa_release')
    shutil.copytree(pa, pa2, symlinks=True)
    os.chmod(os.path.join(pa2, 'decisions.csv'), 0o644)
    with open(os.path.join(pa2, 'decisions.csv'), 'a') as fh:
        fh.write('\n')
    refused(lambda: make([pa2, mc], out), ['decisions', 'changed'])
    check(not os.path.exists(out), "nothing was written")


def test_two_decisions_files_and_two_pictures_under_one_name_are_refused():
    root1, (pa1, _mc1) = two_releases('a07_two_a_')
    root2, (_pa2, mc2) = two_releases('a07_two_b_')
    out = os.path.join(QT.tmpdir('a07_two_out_'), 'freeze.json')
    refused(lambda: make([pa1, mc2], out), ['decisions'])
    root3, (pa3, mc3) = two_releases('a07_two_c_', shared_same=False)
    refused(lambda: make([pa3, mc3], out), ['TCRMP20141208_clip_CRB_T108.jpeg', 'different'])
    check(not os.path.exists(out), "nothing was written")


def test_one_picture_under_two_names_is_refused():
    root = QT.tmpdir('a07_dup_')
    frames = dict(PA_FRAMES)
    proj = QT.make_project(root, 'run_26-09-18_AT', frames, class_map={'PA': 0})
    a = os.path.join(proj, 'pictures', 'TCRMP20141208_clip_CRB_T108.jpeg')
    b = os.path.join(proj, 'pictures', 'TCRMP20151003_clip_CST_T201.jpeg')
    shutil.copyfile(a, b)
    rel = release_of(root, proj, 'pa_release')
    out = os.path.join(QT.tmpdir('a07_dup_out_'), 'freeze.json')
    refused(lambda: make([rel], out, classes=['PA']), ['same picture', 'TCRMP20141208_clip_CRB_T108.jpeg',
                                                      'TCRMP20151003_clip_CST_T201.jpeg'])


# ---------------------------------------------------------------- verify
def test_verify_names_what_changed_or_is_gone():
    F = _tf()
    root, (pa, mc) = two_releases('a07_ver_')
    out = os.path.join(QT.tmpdir('a07_ver_out_'), 'freeze.json')
    make([pa, mc], out)
    check(F.verify_freeze(out)['problems'] == [], "an untouched freeze verifies")
    pic = os.path.realpath(os.path.join(pa, 'all_images', 'TCRMP20141208_clip_CRB_T512.jpeg'))
    with open(pic, 'ab') as fh:
        fh.write(b'x')
    probs = F.verify_freeze(out)['problems']
    check(any('TCRMP20141208_clip_CRB_T512.jpeg' in p and 'changed' in p for p in probs), f"a changed picture: {probs}")
    lab = os.path.join(mc, 'all_labels', 'TCRMP20201207_clip_GKT_T413.txt')
    os.chmod(lab, 0o644)
    with open(lab, 'a') as fh:
        fh.write(LINE + '\n')
    probs = F.verify_freeze(out)['problems']
    check(any('TCRMP20201207_clip_GKT_T413' in p for p in probs), f"a changed label file: {probs}")
    os.unlink(os.path.join(mc, 'all_images', 'TCRMP20201207_clip_GKT_T604.jpeg'))
    probs = F.verify_freeze(out)['problems']
    check(any('TCRMP20201207_clip_GKT_T604.jpeg' in p and 'missing' in p for p in probs), f"a gone picture: {probs}")
    with open(os.path.join(pa, 'release.json')) as fh:
        rj = json.load(fh)
    os.chmod(os.path.join(pa, 'release.json'), 0o644)
    rj['note'] = 'edited'
    with open(os.path.join(pa, 'release.json'), 'w') as fh:
        json.dump(rj, fh)
    probs = F.verify_freeze(out)['problems']
    check(any('release.json' in p for p in probs), f"a changed release record: {probs}")
    os.chmod(out, 0o644)
    with open(out) as fh:
        fz = json.load(fh)
    fz['classes'][0]['code'] = 'OFRA'
    with open(out, 'w') as fh:
        json.dump(fz, fh)
    probs = F.verify_freeze(out)['problems']
    check(any('freeze file' in p and 'changed' in p for p in probs), f"an edited freeze file: {probs}")
    for content in ('', '{not json', '[]', json.dumps({'kind': 'something else'})):
        with open(out, 'w') as fh:
            fh.write(content)
        probs = F.verify_freeze(out)['problems']
        check(probs and 'freeze file' in probs[0], f"an unreadable freeze file is named: {probs}")


def test_a_new_version_records_what_it_supersedes():
    root, (pa, mc) = two_releases('a07_sup_')
    d = QT.tmpdir('a07_sup_out_')
    v1 = os.path.join(d, 'freeze_v1.json')
    make([pa, mc], v1)
    v2 = os.path.join(d, 'freeze_v2.json')
    refused(lambda: make([pa, mc], v2, supersedes=v1), ['version', 'thesis-v1'])
    make([pa], v2, classes=['PA'], version='thesis-v2', supersedes=v1)
    with open(v2) as fh:
        fz = json.load(fh)
    s = fz['supersedes']
    check(s['version'] == 'thesis-v1' and s['freeze_sha256'] and s['classes_removed'] == ['MC']
          and len(s['images_removed']) == 2, f"the new version names the old and what changed: {s}")


def test_command_line_end_to_end():
    root, (pa, mc) = two_releases('a07_cli_')
    out = os.path.join(QT.tmpdir('a07_cli_out_'), 'freeze.json')
    r = subprocess.run([PY, '-B', SCRIPT, 'make', '--release', pa, '--release', mc, '--classes', 'PA,MC',
                        '--version', 'thesis-v1', '--by', 'AT', '--out', out], capture_output=True, text=True)
    check(r.returncode == 0 and 'verified' in r.stdout and 'Step' in r.stderr, f"make runs: {r.stdout} {r.stderr[-300:]}")
    r = subprocess.run([PY, '-B', SCRIPT, 'verify', '--freeze', out], capture_output=True, text=True)
    check(r.returncode == 0 and '0 problems' in r.stdout, f"verify passes: {r.stdout}")
    os.unlink(os.path.join(mc, 'all_images', 'TCRMP20201207_clip_GKT_T413.jpeg'))
    r = subprocess.run([PY, '-B', SCRIPT, 'verify', '--freeze', out], capture_output=True, text=True)
    check(r.returncode == 1 and 'TCRMP20201207_clip_GKT_T413.jpeg' in r.stdout, f"verify fails, naming it: {r.stdout}")
    r = subprocess.run([PY, '-B', SCRIPT, 'make', '--release', pa, '--classes', 'PA,MC', '--version', 'x',
                        '--by', 'AT', '--out', out], capture_output=True, text=True)
    check(r.returncode == 2 and 'already' in r.stderr, f"make refuses an existing file with exit 2: {r.stderr[-300:]}")


def _make_cmd(pa, mc, out):
    return [PY, '-B', SCRIPT, 'make', '--release', pa, '--release', mc, '--classes', 'PA,MC',
            '--version', 'thesis-v1', '--by', 'AT', '--out', out]


def test_three_makes_at_once_write_one_freeze():
    """N8: three makes of one version into three file names of one folder. The test
    holds the folder lock first, so a make that skipped the lock would finish while
    it is held; once it is let go, exactly one make writes a freeze."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_race_')
    t0 = time.monotonic()
    solo = subprocess.run(_make_cmd(pa, mc, os.path.join(QT.tmpdir('a07_race_solo_'), 'freeze.json')),
                          capture_output=True, text=True, timeout=300)
    took = time.monotonic() - t0
    check(solo.returncode == 0, f"one make alone succeeds: {solo.stderr[-300:]}")
    d = QT.tmpdir('a07_race_out_')
    lock = F.R.LocalLock(d)
    lock.take()
    try:
        procs = [subprocess.Popen(_make_cmd(pa, mc, os.path.join(d, f'freeze_{n}.json')), stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for n in range(3)]
        deadline = time.monotonic() + max(3 * took, 5.0)
        while time.monotonic() < deadline and all(p.poll() is None for p in procs) and not os.listdir(d):
            time.sleep(0.2)
        while_held = ([p.poll() for p in procs], sorted(os.listdir(d)))
    finally:
        lock.release()
    results = [(p.wait(timeout=300), p.stderr.read()) for p in procs]
    for p in procs:
        p.stdout.close()
        p.stderr.close()
    check(while_held == ([None, None, None], []), f"no make writes while the folder lock is held: {while_held}")
    codes = sorted(c for c, _e in results)
    check(codes == [0, 2, 2] and all('thesis-v1' in e for c, e in results if c), f"one make wins: {codes} {results}")
    written = sorted(n for n in os.listdir(d) if n != 'site_tables')
    kept = sorted(os.listdir(os.path.join(d, 'site_tables')))
    check(len(written) == 1 and kept == ['TCRMP_site_metadata_v0.1.0.reader.py', 'TCRMP_site_metadata_v0.1.0.zip'],
          f"one freeze, its kept site table, and no temporary file beside them: {written} {kept}")
    check(F.verify_freeze(os.path.join(d, written[0]))['problems'] == [], "the one written verifies")


def test_a_freeze_is_replaced_once():
    """N22: two freezes naming the same freeze they replace, one after the other or at the
    same moment: one is made and the other refused, naming the freeze that replaced it."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_fork_')
    d = QT.tmpdir('a07_fork_out_')
    v1 = os.path.join(d, 'freeze_thesis-v1.json')
    make([pa, mc], v1)
    v2 = os.path.join(d, 'freeze_thesis-v2.json')
    make([pa, mc], v2, version='thesis-v2', supersedes=v1)
    v3 = os.path.join(d, 'freeze_thesis-v3.json')
    msg = refused(lambda: make([pa, mc], v3, version='thesis-v3', supersedes=v1),
                  ['freeze_thesis-v1.json', 'already replaced by', 'freeze_thesis-v2.json', 'nothing was frozen'])
    check('--' not in msg and '.py' not in msg and not os.path.exists(v3), f"refused in words, nothing made: {msg}")
    make([pa, mc], v3, version='thesis-v3', supersedes=v2)
    check(F.verify_freeze(v3)['problems'] == [], "the newest freeze can be replaced")
    d2 = QT.tmpdir('a07_fork_race_')
    w1 = os.path.join(d2, 'freeze_thesis-v1.json')
    make([pa, mc], w1)
    lock = F.R.LocalLock(d2)
    lock.take()
    try:
        procs = [subprocess.Popen([PY, '-B', SCRIPT, 'make', '--release', pa, '--release', mc, '--classes', 'PA,MC',
                                   '--version', v, '--by', 'AT', '--out', os.path.join(d2, f'freeze_{v}.json'),
                                   '--supersedes', w1], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for v in ('thesis-v2', 'thesis-v3')]
        time.sleep(1.0)
    finally:
        lock.release()
    results = [(p.wait(timeout=300), p.stderr.read()) for p in procs]
    for p in procs:
        p.stdout.close()
        p.stderr.close()
    codes = sorted(c for c, _e in results)
    check(codes == [0, 2] and any('already replaced by' in e for c, e in results if c),
          f"at the same moment one is made and one refused: {results}")
    made = sorted(n for n in os.listdir(d2) if n.endswith('.json'))
    check(len(made) == 2, f"one replacement only: {made}")


def _load(path):
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- the round of the A07 check
def test_a_class_a_project_never_asked_is_never_frozen_as_absent():
    """F1: an image whose project never asked a thesis class is recorded as not
    asked for it, left out of that class's negatives, and counted in the statement."""
    root, (pa, mc) = two_releases('a07_asked_')
    out = os.path.join(QT.tmpdir('a07_asked_out_'), 'freeze.json')
    summary = make([pa, mc], out)
    fz = _load(out)
    by = {i['name']: i for i in fz['images']}
    check(by['TCRMP20141208_clip_CRB_T512.jpeg']['not_asked'] == ['MC']
          and by['TCRMP20201207_clip_GKT_T413.jpeg']['not_asked'] == ['PA']
          and by['TCRMP20141208_clip_CRB_T108.jpeg']['not_asked'] == [],
          f"each image names the thesis classes its project never asked: {[(n, by[n].get('not_asked')) for n in by]}")
    asked = fz.get('asked') or {}
    check(asked.get('not_asked') == {'MC': 3, 'PA': 2} and asked.get('negatives') == {'MC': 0, 'PA': 1},
          f"the counts per class: {asked}")
    st = asked.get('statement', '')
    check('3 images' in st and 'MC (Montastraea cavernosa)' in st and '2 images' in st
          and 'PA (Porites astreoides)' in st and 'never' in st and 'negative' in st,
          f"the statement says how many images were never asked each class: {st!r}")
    check(summary.get('not_asked') == {'MC': 3, 'PA': 2}, f"make reports the counts: {summary}")


def test_an_image_one_release_excluded_never_returns_through_another():
    """F2: exclusions apply by image identity across every release of the freeze."""
    pending = dict(PA_FRAMES)
    pending['TCRMP20141208_clip_CRB_T108.jpeg'] = (
        {'masks': [QT._mask('PA'), {**QT._mask('PA', status='pending'), 'id': 99}], 'reviewed': True}, LINE + '\n')

    def decide(rows):
        for r in rows:
            if r['kind'] == 'pending_mask' and r['image'] == 'TCRMP20141208_clip_CRB_T108.jpeg':
                r['decision'] = 'exclude'
    root, (pa, mc) = two_releases('a07_excl_', pa_frames=pending, decide=decide)
    out = os.path.join(QT.tmpdir('a07_excl_out_'), 'freeze.json')
    make([pa, mc], out)
    fz = _load(out)
    names = {i['name'] for i in fz['images']}
    ex = [e for e in fz['exclusions'] if e['name'] == 'TCRMP20141208_clip_CRB_T108.jpeg']
    check('TCRMP20141208_clip_CRB_T108.jpeg' not in names,
          "the picture the PA release excluded is not frozen from the MC release")
    check(ex and ex[0]['scope'] == '26-09-18_AT' and '26-11-10_AT' in (ex[0].get('also_left_out_of') or []),
          f"its exclusion says it was also left out of the MC release: {ex}")


def test_a_version_name_is_used_once():
    """F3: a version name already used by a freeze in the folder is refused, and a
    second freeze in a folder must name the one it replaces."""
    root, (pa, mc) = two_releases('a07_ver1_')
    d = QT.tmpdir('a07_ver1_out_')
    v1 = os.path.join(d, 'freeze_a.json')
    make([pa, mc], v1)
    refused(lambda: make([pa], os.path.join(d, 'freeze_b.json'), classes=['PA']), ['thesis-v1', 'already'])
    refused(lambda: make([pa], os.path.join(d, 'freeze_b.json'), classes=['PA'], supersedes=v1),
            ['thesis-v1', 'version name of its own'])
    refused(lambda: make([pa], os.path.join(d, 'freeze_b.json'), classes=['PA'], version='thesis-v2'),
            ['replaces', 'freeze_a.json'])
    make([pa], os.path.join(d, 'freeze_b.json'), classes=['PA'], version='thesis-v2', supersedes=v1)
    check(sorted(os.listdir(d)) == ['freeze_a.json', 'freeze_b.json', 'site_tables']
          and len(os.listdir(os.path.join(d, 'site_tables'))) == 2,
          f"two freezes, two versions, one kept copy of their release: {os.listdir(d)}")
    e = QT.tmpdir('a07_ver1_race_')
    cmds = [[PY, '-B', SCRIPT, 'make', '--release', pa, '--release', mc, '--classes', 'PA,MC', '--version',
             'thesis-v1', '--by', 'AT', '--out', os.path.join(e, f'freeze_{n}.json')] for n in range(3)]
    procs = [subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for c in cmds]
    codes = sorted(p.wait(timeout=300) for p in procs)
    for p in procs:
        p.stdout.close()
        p.stderr.close()
    check(codes == [0, 2, 2] and len([n for n in os.listdir(e) if n.endswith('.json')]) == 1,
          f"three makes of one version at once into three files: one wins: {codes} {os.listdir(e)}")


def test_only_a_split_by_transect_is_frozen():
    """F4: a random-mode or degraded manifest is refused, so is an image pinned
    twice or a pin that splits a transect; pins naming no frozen image are listed."""
    F = _tf()
    extra = dict(PA_FRAMES)
    extra['TCRMP20141208_clip_CRB_T514.jpeg'] = _pos('PA')
    root, (pa, mc) = two_releases('a07_split_', pa_frames=extra)
    d = QT.tmpdir('a07_split_m_')
    out = os.path.join(QT.tmpdir('a07_split_out_'), 'freeze.json')

    def manifest(name, text):
        path = os.path.join(d, name)
        with open(path, 'w') as fh:
            fh.write(text)
        return path
    for mode in ('pinned-random', 'adopted-random', 'transect-degraded', 'staged', 'lab-random'):
        m = manifest(mode + '.json', json.dumps({'holdout_mode': mode, 'pinned': {}}))
        msg = refused(lambda m=m: make([pa, mc], out, split_manifest=m), ['transect', mode, 'thesis freeze'])
        check('holdout_mode' not in msg and 'rebuilding' not in msg, f"N10: the freeze's own words for {mode}: {msg}")
    twice = manifest('twice.json', '{"holdout_mode": "transect", "pinned": {"TCRMP20141208_clip_CRB_T512.jpeg": '
                                   '"valid", "TCRMP20141208_clip_CRB_T512.jpeg": "train"}}')
    refused(lambda: make([pa, mc], out, split_manifest=twice), ['twice', 'TCRMP20141208_clip_CRB_T512.jpeg'])
    split = manifest('split.json', json.dumps({'holdout_mode': 'transect',
                                               'pinned': {'TCRMP20141208_clip_CRB_T512.jpeg': 'train'}}))
    refused(lambda: make([pa, mc], out, split_manifest=split), ['CRB', 'transect 5', 'train', 'valid'])
    check(not os.path.exists(out), "nothing was written")
    strays = {f'TCRMP2099{n:04d}_clip_XXX_T101.jpeg': 'train' for n in range(1200)}
    stray = manifest('stray.json', json.dumps({'holdout_mode': 'transect', 'pinned': strays}))
    make([pa, mc], out, split_manifest=stray)
    fz = _load(out)
    check(fz['split'].get('pins_not_frozen') == sorted(strays)
          and fz['split'].get('mode') == 'transect' and '1,200 pins name no frozen image' in fz['holdout']['statement'],
          f"pins naming no frozen image are listed and counted, N11 one number format: "
          f"{len(fz['split'].get('pins_not_frozen') or [])} {fz['holdout']['statement']!r}")
    with open(stray, 'a') as fh:
        fh.write(' ')
    check(any('split manifest' in p for p in F.verify_freeze(out)['problems']), "verify names a changed manifest")


def test_names_beside_codes_capital_initials_and_a_safe_version():
    """F6 and the notes: codes carry their names, initials are capitals, the
    version is a plain name, the freeze is never written in the projects
    folder, and verify takes the hash the thesis cites."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_names_')
    d = QT.tmpdir('a07_names_out_')
    out = os.path.join(d, 'freeze.json')
    msg = refused(lambda: make([pa, mc], out, classes=['PA']), ['MC (Montastraea cavernosa)', 'PA (Porites astreoides)'])
    check('questionable_records.py' not in msg and '--' not in msg, f"no command in the refusal: {msg}")
    refused(lambda: make([pa, mc], out, by='at'), ['capital'])
    for bad in ('a/b', 'v1\nv2', ' ', '../up'):
        refused(lambda bad=bad: make([pa, mc], out, version=bad), ['version'])
    refused(lambda: make([pa, mc], os.path.join(root, 'freeze.json')), ['projects folder'])
    summary = make([pa, mc], out)
    fz = _load(out)
    check([c.get('name') for c in fz['classes']] == ['Porites astreoides', 'Montastraea cavernosa'],
          f"each class carries its name: {fz['classes']}")
    check('cannot' in fz['holdout']['statement'], "a holdout sharing sites with training says it cannot show generalization")
    check(F.verify_freeze(out, expect=summary['freeze_sha256'])['problems'] == []
          and F.verify_freeze(out, expect='0' * 64)['problems'], "verify checks the hash the thesis cites")


MERI = {'TCRMP20141208_clip_CRB_T108.jpeg': _pos('PA'),  # the picture the MC project shares
        'TCRMP20160301_clip_MRS_T512.jpeg': _pos('PA'),
        'TCRMP20160301_clip_MSR_T601.jpeg': _neg('PA'),
        'TCRMP20160301_clip_MSR_T108.jpeg': _pos('PA')}


def test_one_site_under_two_codes_is_one_site():
    """G1: MSR is the short code of MRS (Meri Shoal) in the TCRMP site table, so
    the holdout counts Meri Shoal once, under MRS, named."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_meri_', pa_frames=MERI)
    out = os.path.join(QT.tmpdir('a07_meri_out_'), 'freeze.json')
    make([pa, mc], out)
    fz = _load(out)
    st = fz['holdout']['statement']
    check('2 of the 2 holdout sites' in st, f"Meri Shoal is one holdout site, not two: {st!r}")
    check('MRS (Meri Shoal)' in st and 'GKT (Grammanik Tiger FSA)' in st and 'MSR' in st,
          f"sites are written with their names, and the code read as another is said: {st!r}")
    check(all('MSR' not in v for v in fz['holdout']['sites'].values()), f"no site under its alias: {fz['holdout']['sites']}")
    by = {i['name']: i.get('site') for i in fz['images']}
    check(by.get('TCRMP20160301_clip_MSR_T601.jpeg') == 'MRS' and by.get('TCRMP20141208_clip_CRB_T108.jpeg') == 'CRB',
          f"each image carries its resolved site: {by}")
    table = fz.get('site_table') or {}
    check(table.get('version') == '0.1.0' and table.get('sha256') == sha(PINNED_SITES)
          and table.get('source') == PINNED_SITES and (table.get('codes_read') or {}).get('MSR') == 'MRS',
          f"the freeze names the site table it read, its version and hash: {table}")
    kept = os.path.join(os.path.dirname(out), (table.get('kept') or {}).get('zip', 'none'))
    check(os.path.isfile(kept) and sha(kept) == sha(PINNED_SITES), f"the freeze keeps its own copy: {table}")
    check(F.verify_freeze(out)['problems'] == [], "the freeze verifies")


def test_one_transect_under_two_codes_sits_in_one_split():
    """G1: a pin that puts Meri Shoal transect 5 in training under MSR while its
    MRS images stay in validation splits one transect, and is refused."""
    frames = dict(PA_FRAMES)
    frames['TCRMP20160301_clip_MRS_T512.jpeg'] = _pos('PA')
    frames['TCRMP20160301_clip_MSR_T507.jpeg'] = _pos('PA')
    root, (pa, mc) = two_releases('a07_meri_t_', pa_frames=frames)
    d = QT.tmpdir('a07_meri_t_m_')
    out = os.path.join(QT.tmpdir('a07_meri_t_out_'), 'freeze.json')
    split = os.path.join(d, 'split.json')
    with open(split, 'w') as fh:
        json.dump({'holdout_mode': 'transect', 'pinned': {'TCRMP20160301_clip_MSR_T507.jpeg': 'train'}}, fh)
    refused(lambda: make([pa, mc], out, split_manifest=split), ['MRS (Meri Shoal)', 'transect 5', 'train', 'valid'])
    check(not os.path.exists(out), "nothing was written")
    whole = os.path.join(d, 'whole.json')
    with open(whole, 'w') as fh:
        json.dump({'holdout_mode': 'transect', 'pinned': {'TCRMP20160301_clip_MSR_T507.jpeg': 'train',
                                                          'TCRMP20160301_clip_MRS_T512.jpeg': 'train'}}, fh)
    make([pa, mc], out, split_manifest=whole)
    check(_tf().verify_freeze(out)['problems'] == [], "a pin of the whole transect is frozen and verifies")


def test_a_site_code_the_site_table_cannot_read_refuses_the_freeze():
    """G1: a site code the table does not hold is never frozen as a bare code."""
    frames = dict(PA_FRAMES)
    frames['TCRMP20141208_clip_ZQX_T108.jpeg'] = _pos('PA')
    root, (pa, mc) = two_releases('a07_nosite_', pa_frames=frames)
    out = os.path.join(QT.tmpdir('a07_nosite_out_'), 'freeze.json')
    msg = refused(lambda: make([pa, mc], out), ['ZQX', 'TCRMP20141208_clip_ZQX_T108.jpeg', 'site table', '0.1.0'])
    check('--' not in msg and '.py' not in msg, f"no command in the refusal: {msg}")
    check(not os.path.exists(out), "nothing was written")


def test_verify_checks_the_site_table_the_freeze_keeps():
    """G1 and G2 (b): the freeze keeps the release zip and the reader beside it; verify
    needs nothing outside the freeze, and names a changed kept copy or an edited site."""
    F = _tf()
    d = QT.tmpdir('a07_sitetab_')
    copy = os.path.join(d, 'TCRMP_site_metadata_v0.1.0.zip')
    shutil.copyfile(PINNED_SITES, copy)
    root, (pa, mc) = two_releases('a07_sitev_', pa_frames=MERI)
    out = os.path.join(QT.tmpdir('a07_sitev_out_'), 'freeze.json')
    make([pa, mc], out, site_table=copy)
    check(_load(out)['site_table']['source'] == copy and F.verify_freeze(out)['problems'] == [], "made from the copy")
    os.unlink(copy)
    check(F.verify_freeze(out)['problems'] == [], "verify needs nothing outside the freeze")
    refused(lambda: make([pa, mc], os.path.join(QT.tmpdir('a07_sitev_gone_'), 'f.json'), site_table=copy),
            ['site table', copy])
    kept = _load(out)['site_table']['kept']
    zp, rp = (os.path.join(os.path.dirname(out), kept[k]) for k in ('zip', 'reader'))
    os.chmod(zp, 0o644)
    with open(zp, 'ab') as fh:
        fh.write(b'\0')
    check(any('site table' in p and 'kept' in p for p in F.verify_freeze(out)['problems']), "a changed kept zip")
    shutil.copyfile(PINNED_SITES, zp)
    check(F.verify_freeze(out)['problems'] == [], "restored, it verifies")
    os.chmod(rp, 0o644)
    with open(rp, 'a') as fh:
        fh.write('\n# one more line\n')
    check(any('reader' in p for p in F.verify_freeze(out)['problems']), "N13: a changed kept reader is named")
    fz = _load(out)
    for i in fz['images']:
        if i['name'] == 'TCRMP20160301_clip_MSR_T601.jpeg':
            i['site'] = 'MSR'
    fz['freeze_sha256'] = F.content_sha(fz)
    edited_dir = QT.tmpdir('a07_sitev_edit_')
    edited = os.path.join(edited_dir, 'freeze.json')
    with open(edited, 'w') as fh:
        json.dump(fz, fh)
    os.makedirs(os.path.join(edited_dir, os.path.dirname(kept['zip'])))
    shutil.copyfile(PINNED_SITES, os.path.join(edited_dir, kept['zip']))
    tagged = subprocess.run(['/usr/bin/git', '-C', _clone_of_record(), 'show', 'v0.1.0:tcrmp_site_metadata/reader.py'],
                            check=True, capture_output=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0')).stdout
    with open(os.path.join(edited_dir, kept['reader']), 'wb') as fh:
        fh.write(tagged)
    check(any('TCRMP20160301_clip_MSR_T601.jpeg' in p and 'site' in p for p in F.verify_freeze(edited)['problems']),
          f"verify names an image whose site was edited: {F.verify_freeze(edited)['problems']}")
    fz['site_table']['codes_read']['MSR'] = 'MSR'
    for i in fz['images']:
        if i['name'] == 'TCRMP20160301_clip_MSR_T601.jpeg':
            i['site'] = 'MSR'
    fz['freeze_sha256'] = F.content_sha(fz)
    os.chmod(edited, 0o644)
    with open(edited, 'w') as fh:
        json.dump(fz, fh)
    check(any('MSR' in p and 'MRS' in p for p in F.verify_freeze(edited)['problems']),
          f"verify reads every code again from the kept table: {F.verify_freeze(edited)['problems']}")


def test_verify_compares_every_code_it_recorded():
    """N19: a freeze whose codes_read and image sites were rewritten together, consistently,
    is caught only by reading each code again from the kept table."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_codes_', pa_frames=MERI)
    out = os.path.join(QT.tmpdir('a07_codes_out_'), 'freeze.json')
    make([pa, mc], out)
    fz = _load(out)
    fz['site_table']['codes_read']['CRB'] = 'MRS'
    for i in fz['images']:
        if F.ST.code_in_name(i['name']) == 'CRB':
            i['site'] = 'MRS'
    fz['freeze_sha256'] = F.content_sha(fz)
    os.chmod(out, 0o644)
    with open(out, 'w') as fh:
        json.dump(fz, fh)
    problems = F.verify_freeze(out)['problems']
    want = "The freeze records CRB as MRS, but the site table it keeps reads CRB as CRB (Coral Bay)."
    check(want in problems, f"the code read again from the kept table: {problems}")


def _clone_of_record():
    root = RSH._read_settings(RSH.settings_file())['paths']['vicarius_root']
    return os.path.join(root, 'modules', 'tcrmp_site_metadata', 'github_repo')


def test_a_package_folder_is_refused_in_the_freezes_own_words():
    """G2 (a): a freeze reads only a release; a folder is refused, naming what to do."""
    import zipfile
    folder = QT.tmpdir('a07_sitev_folder_')
    with zipfile.ZipFile(PINNED_SITES) as z:
        for n in z.namelist():
            if n.count('/') == 1 and not n.endswith('/'):
                with open(os.path.join(folder, n.split('/', 1)[1]), 'wb') as fh:
                    fh.write(z.read(n))
    root, (pa, mc) = two_releases('a07_sitef_')
    out = os.path.join(QT.tmpdir('a07_sitef_out_'), 'freeze.json')
    msg = refused(lambda: make([pa, mc], out, site_table=folder), ['folder', 'release zip', 'Nothing was frozen'])
    check('--' not in msg and '.py' not in msg, f"no command in the refusal: {msg}")
    check(not os.path.exists(out), "nothing was written")


def test_a_freeze_made_by_default_stays_verifiable_when_the_package_moves_on():
    """G2: with nothing named the freeze reads the newest release, built by the package into
    VEGA's data folder, and keeps it; the clone of record moving to a new VERSION, and the
    built release going away, leave the freeze verifiable."""
    import test_site_table as STT
    F = _tf()
    path, clone, home = STT.stand_in_platform('a07_default_')
    saved = {k: os.environ.get(k) for k in (SITE_ENV, RSH.CONFIG_ENV)}
    os.environ.pop(SITE_ENV, None)
    os.environ[RSH.CONFIG_ENV] = path
    try:
        root, (pa, mc) = two_releases('a07_default_r_', pa_frames=MERI)
        out = os.path.join(QT.tmpdir('a07_default_out_'), 'freeze.json')
        make([pa, mc], out)
        t = _load(out)['site_table']
        row = STT.ledger_row(clone, '0.1.1')
        check(t['form'] == 'release zip' and t['version'] == '0.1.1' and t['sha256'] == row['zip_sha256'],
              f"the newest release of the release list: {t}")
        check(F.verify_freeze(out)['problems'] == [], "it verifies")
        with open(os.path.join(clone, 'VERSION'), 'w') as fh:
            fh.write('0.1.2\n')
        STT.git(clone, 'commit', '--quiet', '-am', 'stand-in: the package moves on')
        built = os.path.join(home, 'site_table_releases', row['zip_file'])
        os.chmod(built, 0o644)
        os.unlink(built)
        problems = F.verify_freeze(out)['problems']
        check(problems == [], f"the freeze still verifies after the package moved on: {problems}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_an_older_freeze_made_from_a_folder_says_so_plainly():
    """G2: a schema 3 freeze made from a package folder cannot be re-verified against a
    release; verify says so and never reports the table as changed."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_old_')
    out = os.path.join(QT.tmpdir('a07_old_out_'), 'freeze.json')
    make([pa, mc], out)
    fz = _load(out)
    folder = QT.tmpdir('a07_old_folder_')
    fz['schema_version'] = 3
    fz['site_table'] = {'source': folder, 'form': 'folder', 'version': '0.1.0', 'sha256': '0' * 64,
                        'reader': os.path.join(folder, 'tcrmp_site_metadata', 'reader.py'), 'reader_sha256': '1' * 64,
                        'codes_read': fz['site_table']['codes_read']}
    fz['freeze_sha256'] = F.content_sha(fz)
    old = os.path.join(QT.tmpdir('a07_old_file_'), 'freeze.json')
    with open(old, 'w') as fh:
        json.dump(fz, fh)
    problems = F.verify_freeze(old)['problems']
    check(any('folder' in p and 'cannot be re-verified against a release' in p for p in problems)
          and not any('changed' in p for p in problems), f"said plainly, never a false change: {problems}")


def test_a_freeze_refused_over_a_kept_name_leaves_no_copy_of_its_own():
    """G3: a freeze refused because site_tables/ holds the reader's name with other bytes
    leaves that file as it is and no kept zip of its own, and writes no freeze file."""
    root, (pa, mc) = two_releases('a07_g3_', pa_frames=MERI)
    d = QT.tmpdir('a07_g3_out_')
    kept = os.path.join(d, 'site_tables')
    os.makedirs(kept)
    other = os.path.join(kept, 'TCRMP_site_metadata_v0.1.0.reader.py')
    with open(other, 'w') as fh:
        fh.write('# another reader\n')
    out = os.path.join(d, 'freeze.json')
    msg = refused(lambda: make([pa, mc], out), [other, 'other bytes', 'Nothing was frozen'])
    check('the the' not in msg, f"no doubled word: {msg}")
    check(sorted(os.listdir(d)) == ['site_tables'] and os.listdir(kept) == [os.path.basename(other)],
          f"only the other file is left: {os.listdir(d)} {os.listdir(kept)}")


def _rewritten_with_its_reader(out, marker):
    """Rewrite the freeze's kept reader to write marker when it runs, and recompute both
    hashes, so the freeze holds together; returns the freeze_sha256 it had before."""
    F = _tf()
    fz = _load(out)
    cited = fz['freeze_sha256']
    rp = os.path.join(os.path.dirname(out), fz['site_table']['kept']['reader'])
    os.chmod(rp, 0o644)
    with open(rp, 'a') as fh:
        fh.write(f"\nopen({marker!r}, 'w').write('the rewritten reader ran')\n")
    fz['site_table']['reader_sha256'] = sha(rp)
    fz['freeze_sha256'] = F.content_sha(fz)
    os.chmod(out, 0o644)
    with open(out, 'w') as fh:
        json.dump(fz, fh)
    return cited


def test_a_freeze_that_is_not_the_one_cited_runs_no_byte_of_its_reader():
    """N18: a freeze rewritten with its kept reader and both hashes recomputed is named as not
    the freeze cited, and no byte of that reader runs, in this process or through the
    command line."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_n18_', pa_frames=MERI)
    out = os.path.join(QT.tmpdir('a07_n18_out_'), 'freeze.json')
    make([pa, mc], out)
    marker = os.path.join(QT.tmpdir('a07_n18_marker_'), 'ran')
    cited = _rewritten_with_its_reader(out, marker)
    problems = F.verify_freeze(out, expect=cited)['problems']
    check(not os.path.exists(marker), "the rewritten reader never ran in this process")
    check(any('not the freeze cited' in p for p in problems), f"the mismatch is named: {problems}")
    check(any('not read again' in p for p in problems), f"verify says the codes were not read again: {problems}")
    r = subprocess.run([PY, '-B', SCRIPT, 'verify', '--freeze', out, '--expect', cited], capture_output=True,
                       text=True)
    check(r.returncode == 1 and 'not the freeze cited' in r.stdout, f"the command line names it: {r.stdout}")
    check(not os.path.exists(marker), "the rewritten reader never ran through the command line")


def _with_a_failing_second_read(events, fn):
    """Run fn with the folder lock and the take back recording into events, and every second
    read of a freeze failing; everything is put back afterwards."""
    F = _tf()
    real_lock, real_take_back, real_verify = F.R.LocalLock, F._take_back, F.verify_freeze

    class Lock(real_lock):
        def take(self):
            events.append('take')
            return super().take()

        def release(self):
            events.append('release')
            return super().release()

    def take_back(paths):
        events.append('take back')
        return real_take_back(paths)

    def failing(path, expect=None):
        return {'problems': ['stand-in: the second read failed'], 'images': 0, 'releases': 0}
    F.R.LocalLock, F._take_back, F.verify_freeze = Lock, take_back, failing
    try:
        return fn()
    finally:
        F.R.LocalLock, F._take_back, F.verify_freeze = real_lock, real_take_back, real_verify


def test_a_freeze_that_fails_its_second_read_is_taken_back_inside_the_lock():
    """N20 (and N19, copies taken back): a freeze that fails its second read is taken back,
    with the copies this run kept, before the folder lock is released; copies an earlier
    freeze kept stay, and that freeze still verifies."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_n20_', pa_frames=MERI)
    empty = QT.tmpdir('a07_n20_empty_')
    events = []
    _with_a_failing_second_read(events, lambda: refused(lambda: make([pa, mc], os.path.join(empty, 'freeze.json')),
                                                        ['did not verify on its second read', 'taken back']))
    check(events == ['take', 'take back', 'release'], f"taken back before the lock is released: {events}")
    check(os.listdir(empty) == ['site_tables'] and os.listdir(os.path.join(empty, 'site_tables')) == [],
          f"the freeze file and both copies it kept are gone: {os.listdir(empty)}")
    shared = QT.tmpdir('a07_n20_shared_')
    first = os.path.join(shared, 'freeze_thesis-v1.json')
    make([pa, mc], first)
    kept_before = sorted(os.listdir(os.path.join(shared, 'site_tables')))
    second = os.path.join(shared, 'freeze_thesis-v2.json')
    _with_a_failing_second_read([], lambda: refused(lambda: make([pa, mc], second, version='thesis-v2',
                                                                 supersedes=first), ['taken back']))
    check(not os.path.exists(second) and sorted(os.listdir(os.path.join(shared, 'site_tables'))) == kept_before,
          "the copies an earlier freeze kept stay")
    check(F.verify_freeze(first)['problems'] == [], "the earlier freeze still verifies")


def test_the_freezes_words_name_each_thing_once():
    """D3 and N24 of the panel check: the site table is a release, a freeze is a freeze, and
    one more image is one image."""
    F = _tf()
    root, (pa, mc) = two_releases('a07_words_', pa_frames=MERI)
    out = os.path.join(QT.tmpdir('a07_words_out_'), 'freeze.json')
    make([pa, mc], out)
    statement = _load(out)['holdout']['statement']
    check('site table release 0.1.0' in statement and 'version 0.1.0' not in statement,
          f"the site table is named by its release: {statement}")
    msg = refused(lambda: make([pa, mc], os.path.join(os.path.dirname(out), 'again.json'), supersedes=out),
                  ['thesis-v1', 'already used', 'nothing was frozen'])
    check('definition' not in msg, f"a freeze is called a freeze: {msg}")
    for extra, words in ((['N8.jpg'], 'N8.jpg and 1 more image carry'), (['N8.jpg', 'N7.jpg'], 'and 2 more images')):
        frames = dict(PA_FRAMES)
        for name in ['N9.jpg'] + extra:
            frames[name] = _pos('PA')
        root, (pa2, mc2) = two_releases('a07_words_n_', pa_frames=frames)
        refused(lambda: make([pa2, mc2], os.path.join(QT.tmpdir('a07_words_n_out_'), 'f.json')), [words])


def test_an_image_name_with_no_site_code_refuses_the_freeze():
    """N12: an image whose name carries no site code cannot be shown to sit in one split."""
    frames = dict(PA_FRAMES)
    frames['N9.jpg'] = _pos('PA')
    root, (pa, mc) = two_releases('a07_nocode_', pa_frames=frames)
    out = os.path.join(QT.tmpdir('a07_nocode_out_'), 'freeze.json')
    msg = refused(lambda: make([pa, mc], out), ['N9.jpg', 'no site code', 'nothing was frozen'])
    check('--' not in msg and '.py' not in msg, f"no command in the refusal: {msg}")
    check(not os.path.exists(out), "nothing was written")


def test_the_pins_sentence_writes_every_count_with_separators():
    """N16: the counts of the pins sentence carry their separators."""
    F = _tf()
    table = F.ST.load(PINNED_SITES)
    images = [{'split': 'train', 'site': 'CRB'}, {'split': 'valid', 'site': 'MRS'}]
    split = {'manifest': '/stand/in/split_manifest.json', 'pinned': 1234, 'pins_not_frozen': ['x'] * 1001}
    st = F.holdout(images, split, table, {'CRB': 'CRB', 'MRS': 'MRS'})['statement']
    check('pins 1,234 of the images' in st and '1,001 pins name no frozen image' in st, st)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            run(fn)
    stt = sys.modules.get('test_site_table')
    for t in QT._TMP + (stt._TMP if stt else []):
        for r, dirs, files in os.walk(t):
            for n in dirs + files:
                p = os.path.join(r, n)
                if not os.path.islink(p):
                    os.chmod(p, 0o755 if os.path.isdir(p) else 0o644)
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in QT._TMP + (stt._TMP if stt else []) if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)
