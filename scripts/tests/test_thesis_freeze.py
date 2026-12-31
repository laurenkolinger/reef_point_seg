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
- a new version records what it supersedes; nothing it reads is changed.

Run: env/bin/python scripts/tests/test_thesis_freeze.py   (CUDA_VISIBLE_DEVICES="")
"""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import _isolation  # noqa: E402
_isolation.install()
import test_questionable_records as QT  # noqa: E402

_R = []
SCRIPT = os.path.join(SCRIPTS, 'thesis_freeze.py')
PY = sys.executable
LINE = '0 0.100000 0.100000 0.400000 0.100000 0.400000 0.400000'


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


def two_releases(prefix, shared_same=True):
    """A PA project and an MC project (each class 0) sharing one picture name, both released
    from one decisions file."""
    Q = QT._qr()
    root = QT.tmpdir(prefix)
    pa = QT.make_project(root, 'run_26-09-18_AT', PA_FRAMES, class_map={'PA': 0})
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


def test_three_makes_at_once_write_one_freeze():
    root, (pa, mc) = two_releases('a07_race_')
    d = QT.tmpdir('a07_race_out_')
    out = os.path.join(d, 'freeze.json')
    cmd = [PY, '-B', SCRIPT, 'make', '--release', pa, '--release', mc, '--classes', 'PA,MC',
           '--version', 'thesis-v1', '--by', 'AT', '--out', out]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(3)]
    results = [(p.wait(timeout=300), p.stderr.read()) for p in procs]
    for p in procs:
        p.stdout.close()
        p.stderr.close()
    codes = sorted(c for c, _e in results)
    check(codes == [0, 2, 2] and all('already' in e for c, e in results if c), f"one make wins: {codes} {results}")
    check(_tf().verify_freeze(out)['problems'] == [], "the one written verifies")
    check(os.listdir(d) == ['freeze.json'], f"no temporary file is left beside it: {os.listdir(d)}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            run(fn)
    for t in QT._TMP:
        for r, dirs, files in os.walk(t):
            for n in dirs + files:
                p = os.path.join(r, n)
                if not os.path.islink(p):
                    os.chmod(p, 0o755 if os.path.isdir(p) else 0o644)
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in QT._TMP if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)
