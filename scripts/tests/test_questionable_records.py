"""scripts/questionable_records.py: a documented decision for every questionable record (A06).

Covers, on stand-in projects and a stand-in training set built in a
temporary folder (never the live inprocess folder):
- the list step finds each kind of questionable record (an image that
  trains as a negative nobody recorded, an accepted mask of a label the
  project does not ask for, a Step 5 popup category trained as its own
  class, an outline beside an absent answer, a mask nobody decided on a
  released image, an exported frame edited after its export, a set image
  from a project named as a test, the integrity checker's findings), each
  with evidence, a disposition marked proposed and its reason, and no
  decision filled in;
- the list step reads only: every file and link of the stand-in tree is
  byte for byte the same after it; it never overwrites a decisions file;
  two runs give the same rows; --carry keeps a person's decisions for
  records whose evidence has not changed and drops them where it has;
- the apply step refuses while any record is undecided, on a decision its
  kind does not allow or that is unsigned, on a source changed since it
  was listed, on a malformed decisions file, and on an output inside the
  source's project; it writes nothing when it refuses;
- the apply step builds a NEW release only: excluded images out with their
  reasons, relabelled lines, an excluded label's lines dropped (an image
  left with no outline is excluded, never made a negative), a recorded
  negative empty, the decisions file's hash in release.json, Train's
  reader reads it, and the source is byte for byte unchanged.

Run: env/bin/python scripts/tests/test_questionable_records.py   (CUDA_VISIBLE_DEVICES="")
"""
import csv
import hashlib
import json
import os
import shutil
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
AT = '2026-10-05T20:37:00-04:00'
PA = '0 0.100000 0.100000 0.400000 0.100000 0.400000 0.400000'
OFRA = '1 0.100000 0.100000 0.400000 0.100000 0.400000 0.400000'
SPO = '2 0.100000 0.100000 0.400000 0.100000 0.400000 0.400000'
POLY = [[0.1, 0.1, 0.4, 0.1, 0.4, 0.4]]
SCRIPT = os.path.join(SCRIPTS, 'questionable_records.py')
PY = sys.executable


def _qr():
    import questionable_records as Q
    return Q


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


def tmpdir(prefix):
    d = tempfile.mkdtemp(prefix=prefix)
    _TMP.append(d)
    return d


def _mask(code, status='accepted', poly=None):
    return {'id': len(code) * 10 + len(status), 'status': status, 'species': code, 'reviewer': 'AT',
            'polygon_norm': poly or POLY}


def _absent(code='PA', reviewer='AT'):
    return {code: {'outcome': 'not_found', 'reviewer': reviewer, 'at': AT, 'source': 'step4test'}}


def _picture(d, name):
    p = os.path.join(d, 'pictures', name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as fh:
        fh.write(b'\xff\xd8' + name.encode())
    return p


# The October-style project: one frame of each kind, plus two clean ones.
FRAMES = {
    'N1.jpg': ({'masks': [], 'reviewed': False, 'label_outcomes': _absent()}, ''),
    'N2.jpg': ({'masks': [], 'reviewed': True, 'label_outcomes': _absent()}, ''),
    'U1.jpg': ({'masks': [_mask('PA'), _mask('OFRA')], 'reviewed': True}, PA + '\n' + OFRA + '\n'),
    'S1.jpg': ({'masks': [_mask('SPO')], 'reviewed': True}, SPO + '\n'),
    'C1.jpg': ({'masks': [_mask('PA')], 'reviewed': True, 'label_outcomes': _absent()}, PA + '\n'),
    'D1.jpg': ({'masks': [_mask('PA'), _mask('PA', status='pending')], 'reviewed': True}, PA + '\n'),
    'E1.jpg': ({'masks': [_mask('PA', poly=[[0.6, 0.6, 0.9, 0.6, 0.9, 0.9]])], 'reviewed': True}, PA + '\n'),
    'K1.jpg': ({'masks': [_mask('PA')], 'reviewed': True}, PA + '\n'),
}


def make_project(root, name, frames, labels=('PA',), class_map=None):
    """One run_* folder with an export published through the release module."""
    import _export_release as R
    proj = os.path.join(root, name)
    exp = os.path.join(proj, 'step4test_combinedAnnotate')
    os.makedirs(os.path.join(exp, 'segmentations'))
    with open(os.path.join(proj, 'project.json'), 'w') as fh:
        json.dump({'id': name[4:], 'name': name[4:], 'steps': {'3': {'config': {'target_species': list(labels)}}}}, fh)
    segs = {}
    for fn, (seg, _label) in frames.items():
        rec = dict(seg)
        rec.update({'image_path': fn, 'image_path_abs': _picture(proj, fn), 'exported': True})
        segs[fn] = rec
    with open(os.path.join(exp, 'segmentations', 'segmentations.json'), 'w') as fh:
        json.dump(segs, fh)
    cm = class_map or {'PA': 0, 'OFRA': 1, 'SPO': 2}
    with R.ExportAttempt(exp) as att:
        g = att.gen_dir
        rows = []
        for fn, (_seg, label) in frames.items():
            stem = os.path.splitext(fn)[0]
            os.symlink(segs[fn]['image_path_abs'], os.path.join(g, 'all_images', fn))
            with open(os.path.join(g, 'all_labels', stem + '.txt'), 'w') as fh:
                fh.write(label)
            rows.append({'basename': stem, 'n_masks': str(label.count('\n')), 'label_file': stem + '.txt',
                         'image_file': fn, 'outcome': 'exported_with_masks' if label else 'exported_empty',
                         'preview_file': '', 'batch_name': 'b', 'image_path': segs[fn]['image_path_abs']})
        with open(os.path.join(g, 'export_manifest.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(g, 'class_map.json'), 'w') as fh:
            json.dump(cm, fh)
        with open(os.path.join(g, 'data.yaml'), 'w') as fh:
            fh.write('path: .\ntrain: all_images\nval: all_images\nnc: %d\nnames:\n' % len(cm)
                     + ''.join(f'  {i}: {c}\n' for c, i in sorted(cm.items(), key=lambda kv: kv[1])))
        att.publish()
    with open(os.path.join(exp, 'class_map.json'), 'w') as fh:
        json.dump(cm, fh)
    return proj


def make_set(root, name, members):
    """A training set under _composite/: members is [(image, project id, label text)]."""
    import _export_release as R
    d = os.path.join(root, '_composite', name)
    os.makedirs(os.path.join(d, 'all_images'))
    os.makedirs(os.path.join(d, 'all_labels'))
    names = {}
    rows = []
    for fn, pid, label in members:
        stem = os.path.splitext(fn)[0]
        os.symlink(_picture(root, fn), os.path.join(d, 'all_images', fn))
        with open(os.path.join(d, 'all_labels', stem + '.txt'), 'w') as fh:
            fh.write(label)
        names[fn] = stem + '.txt'
        for line in label.splitlines():
            rows.append({'basename': stem, 'label': 'PA', 'project_id': pid, 'uid': 'u', 'status': 'accepted',
                         'source_type': 'manual', 'reviewer': 'AT', 'chosen_by_preference': '', 'at': AT})
    with open(os.path.join(d, 'composite_manifest.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['basename', 'label', 'project_id', 'uid', 'status', 'source_type',
                                           'reviewer', 'chosen_by_preference', 'at'])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(d, 'composite.json'), 'w') as fh:
        json.dump({'name': name, 'labels': ['PA']}, fh)
    with open(os.path.join(d, 'class_map.json'), 'w') as fh:
        json.dump({'PA': 0}, fh)
    with open(os.path.join(d, 'data.yaml'), 'w') as fh:
        fh.write('path: .\ntrain: all_images\nval: all_images\nnc: 1\nnames:\n  0: PA\n')
    R.write_release(d, names, {'set': name, 'built_at': AT})
    return d


def stand_in(prefix):
    """A stand-in inprocess folder: her October project, another person's project,
    her July test project and one training set holding a July test image."""
    root = tmpdir(prefix)
    oct_ = make_project(root, 'run_26-10-04_AT', FRAMES)
    # E1 was edited after its export: its saved outline differs from the label file.
    make_project(root, 'run_26-09-16_LO', {'L1.jpg': ({'masks': [], 'reviewed': False,
                                                         'label_outcomes': _absent()}, '')})
    make_project(root, 'run_26-07-06_AT_test_6July2026', {'T1.jpg': ({'masks': [_mask('PA')], 'reviewed': True}, PA + '\n')})
    make_set(root, 'composite_26-11-04_1552', [('T1.jpg', '26-07-06_AT_test_6July2026', PA + '\n'),
                                               ('K9.jpg', '26-10-04_AT', PA + '\n')])
    return root, oct_


def tree(path):
    """Every file's bytes and every link's target under path."""
    out = {}
    for r, dirs, files in os.walk(path):
        for n in dirs + files:
            p = os.path.join(r, n)
            if os.path.islink(p):
                out[os.path.relpath(p, path)] = 'link:' + os.readlink(p)
            elif os.path.isfile(p):
                with open(p, 'rb') as fh:
                    out[os.path.relpath(p, path)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def listed(root, **kw):
    Q = _qr()
    return Q.list_records(root, owner='AT', **kw)


def by(rows, kind, scope=None):
    return [r for r in rows if r['kind'] == kind and (scope is None or r['scope'] == scope)]


def decide_all(rows, overrides=None):
    """Fill every row's decision with its proposal (or an override), signed."""
    out = []
    for r in rows:
        r = dict(r)
        action = (overrides or {}).get((r['kind'], r['image'], r['label']), r['proposed'].split(': ', 1)[1])
        r['decision'] = action
        if action == 'relabel':
            r['relabel_to'] = 'PA'
        r['decided_by'], r['decided_at'] = 'AT', '2027-01-01 10:00 AST'
        out.append(r)
    return out


def decide_to_build(rows, overrides=None):
    """decide_all with the source, its integrity findings and its set members kept."""
    out = decide_all(rows, overrides)
    for r in out:
        if r['kind'] in ('integrity', 'source', 'test_project_in_set'):
            r['decision'] = 'keep'
    return out


# ---------------------------------------------------------------- list
def test_list_finds_each_kind_with_evidence_and_a_proposal_only():
    root, _ = stand_in('a06_list_')
    rows = listed(root)
    oct_id = '26-10-04_AT'
    got = {(r['kind'], r['image'], r['label']) for r in rows if r['scope'] == oct_id}
    for want in [('unrecorded_negative', 'N1.jpg', ''), ('unasked_label', 'U1.jpg', 'OFRA'),
                 ('popup_class', 'S1.jpg', 'SPO'), ('conflict', 'C1.jpg', 'PA'), ('pending_mask', 'D1.jpg', ''),
                 ('edited_after_export', 'E1.jpg', '')]:
        check(want in got, f"listed {want}: {sorted(got)}")
    for clean in ('N2.jpg', 'K1.jpg'):
        check(not [r for r in rows if r['image'] == clean and r['kind'] != 'integrity'],
              f"a clean image ({clean}) is not listed")
    check(by(rows, 'test_project_in_set', 'composite_26-11-04_1552')
          and by(rows, 'test_project_in_set', 'composite_26-11-04_1552')[0]['image'] == 'T1.jpg',
          f"the set's image from a project named as a test is listed: {by(rows, 'test_project_in_set')}")
    check(by(rows, 'integrity', oct_id), "the integrity checker's findings on her project are listed")
    check(not [r for r in rows if r['scope'] == '26-09-16_LO'], "another person's project is not listed")
    check({r['scope'] for r in by(rows, 'source')} >= {oct_id, '26-07-06_AT_test_6July2026', 'composite_26-11-04_1552'},
          f"one source row per project and set read: {by(rows, 'source')}")
    for r in rows:
        check(r['proposed'].startswith('proposed: ') and r['reason'] and r['evidence'],
              f"every row has evidence, a proposal marked proposed, and its reason: {r}")
        check(not r['decision'] and not r['decided_by'] and not r['decided_at'], f"no decision is filled in: {r}")
    check(len({r['record_id'] for r in rows}) == len(rows), "record ids are unique")


SPECIES_TABLE = '/mnt/rip/vicarius_drive/vicarius/_METADATA/library/definitions/tcrmp_species_codes.csv'


def _platform_names():
    with open(SPECIES_TABLE, newline='', encoding='utf-8') as fh:
        return {r['code']: r['name'] for r in csv.DictReader(fh)}


def _bare_codes(text, names):
    """Codes of the platform table that stand in text without their name beside them."""
    import re
    return sorted({c for c in names for m in re.finditer(rf'(?<![\w.#-]){re.escape(c)}(?![\w.-])', text)
                   if not text[m.end():].startswith(f' ({names[c]})')})


def test_every_code_a_person_reads_carries_its_name():
    """D6: evidence, reasons, hints and refusals write PA (Porites astreoides),
    from the platform's species table, and a label name column names the label."""
    Q = _qr()
    # AT is a species code and also the stand-in annotator's initials, which
    # every signature carries; initials are never given a species name.
    names = {c: n for c, n in _platform_names().items() if c != 'AT'}
    root, proj = stand_in('a06_names_')
    _eval(root, 'run_a', [{'image_id': 'U1', 'category_id': 1, 'score': 0.9}])
    rows = listed(root)
    bare = {(r['kind'], r['image'], f): _bare_codes(r[f], names) for r in rows
            for f in ('evidence', 'reason', 'model_hint') if _bare_codes(r[f], names)}
    check(not bare, f"no code stands alone where a person reads it: {bare}")
    u1 = [r for r in rows if r['kind'] == 'unasked_label' and r['image'] == 'U1.jpg'][0]
    check(u1['label_name'] == names['OFRA'] and 'OFRA (Orbicella franksii)' in u1['evidence'],
          f"the label name column and the evidence name OFRA: {u1['label_name']!r} {u1['evidence'][:120]!r}")
    rows = decide_to_build(rows, {('unasked_label', 'U1.jpg', 'OFRA'): 'relabel'})
    for r in rows:
        if r['kind'] == 'unasked_label':
            r['relabel_to'] = 'SS'
    d = tmpdir('a06_names_out_')
    try:
        Q.apply_decisions(_write(rows, d), os.path.join(proj, 'step4test_combinedAnnotate'), os.path.join(d, 'r'))
        raise AssertionError("a relabel to a label the source lacks must refuse")
    except Q.DecisionError as e:
        check('SS (Siderastrea siderea)' in str(e) and not _bare_codes(str(e).split(' of /')[0], names),
              f"the refusal names every code: {e}")


def test_list_reads_only_and_never_overwrites():
    Q = _qr()
    root, _ = stand_in('a06_ro_')
    before = tree(root)
    out = os.path.join(tmpdir('a06_ro_out_'), 'decisions.csv')
    code = subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', out],
                          capture_output=True, text=True)
    check(code.returncode == 0 and os.path.isfile(out), f"list writes the decisions file: {code.returncode} {code.stderr[-400:]}")
    check(tree(root) == before, "every file and link of the projects and sets is unchanged")
    with open(out, 'rb') as fh:
        first = fh.read()
    again = subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', out],
                           capture_output=True, text=True)
    check(again.returncode != 0 and 'already' in again.stderr, f"an existing decisions file is never overwritten: {again.stderr[-300:]}")
    with open(out, 'rb') as fh:
        check(fh.read() == first, "and it is unchanged")
    other = out + '.2.csv'
    subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', other], capture_output=True)
    with open(other, 'rb') as fh:
        check(fh.read() == first, "two runs give the same file")
    check(Q.read_decisions(out), "the file reads back")


def test_carry_keeps_decisions_only_where_the_evidence_is_unchanged():
    Q = _qr()
    root, proj = stand_in('a06_carry_')
    # The decisions carried are read from a saved, signed file, as every carry reads them.
    old = Q.read_decisions(_write(decide_all(listed(root)), tmpdir('a06_carry_old_')))
    gen = os.path.realpath(os.path.join(proj, 'step4test_combinedAnnotate', '_export', 'current'))
    with open(os.path.join(gen, 'all_labels', 'U1.txt'), 'a') as fh:
        fh.write(OFRA + '\n')
    new = Q.carry_decisions(listed(root), old)
    u1 = [r for r in new if r['image'] == 'U1.jpg' and r['kind'] == 'unasked_label'][0]
    n1 = [r for r in new if r['image'] == 'N1.jpg' and r['kind'] == 'unrecorded_negative'][0]
    check(not u1['decision'], f"a record whose evidence changed loses its decision: {u1}")
    check(n1['decision'] and n1['decided_by'] == 'AT', f"an unchanged record keeps it: {n1}")


def test_popup_codes_match_step_5():
    import ast
    Q = _qr()
    src = os.path.join(SCRIPTS, 'TCRMPclip_segmentImages', 'src', 'app.py')
    with open(src, encoding='utf-8') as fh:
        tree_ = ast.parse(fh.read())
    codes = [ast.literal_eval(n.value) for n in tree_.body if isinstance(n, ast.Assign)
             and any(getattr(t, 'id', '') == 'POPUP_CATEGORY_CODES' for t in n.targets)]
    check(codes and tuple(codes[0]) == tuple(Q.POPUP_CATEGORY_CODES),
          f"the tool's popup codes are Step 5's: {codes} {Q.POPUP_CATEGORY_CODES}")


def test_a_saved_mask_of_an_unasked_label_is_listed_before_it_trains():
    root = tmpdir('a06_saved_')
    make_project(root, 'run_26-12-01_AT', {'M1.jpg': ({'masks': [_mask('PA'), _mask('MC')], 'reviewed': True}, PA + '\n'),
                                           'M2.jpg': ({'masks': [_mask('SPO')], 'reviewed': True,
                                                       'label_outcomes': _absent()}, '')},
                 class_map={'PA': 0})
    rows = listed(root)
    m1 = [r for r in rows if r['image'] == 'M1.jpg' and r['kind'] == 'unasked_label']
    m2 = [r for r in rows if r['image'] == 'M2.jpg' and r['kind'] == 'popup_class']
    check(m1 and m1[0]['label'] == 'MC' and 'trains 0 outlines' in m1[0]['evidence'],
          f"a saved accepted MC mask the export does not yet train is listed: {m1}")
    check(m2 and m2[0]['label'] == 'SPO', f"a saved popup category is listed: {m2}")


def test_bad_arguments_are_refused():
    Q = _qr()
    root, _ = stand_in('a06_args_')
    for owner in (5, None, 'A', 'ABCDE', 'A T'):
        try:
            Q.list_records(root, owner=owner)
            raise AssertionError(f"owner {owner!r} must be refused")
        except Q.DecisionError as e:
            check('owner' in str(e), f"refused naming the owner: {e}")
    try:
        Q.list_records(os.path.join(root, 'nowhere'), owner='AT')
        raise AssertionError("a missing folder must be refused")
    except Q.DecisionError as e:
        check('nowhere' in str(e), f"refused naming the folder: {e}")


def test_two_lists_at_once_write_one_file():
    root, _ = stand_in('a06_race_')
    out = os.path.join(tmpdir('a06_race_out_'), 'decisions.csv')
    procs = [subprocess.Popen([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', out],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(3)]
    results = [(p.wait(timeout=300), p.stderr.read()) for p in procs]
    for p in procs:
        p.stdout.close()
        p.stderr.close()
    codes = sorted(c for c, _e in results)
    check(codes == [0, 2, 2] and all('already' in e for c, e in results if c),
          f"exactly one writer wins, the others refuse: {codes}")
    _qr().read_decisions(out)
    left = [n for n in os.listdir(os.path.dirname(out)) if n != 'decisions.csv']
    check(not left, f"no temporary file is left beside it: {left}")


def test_command_line_end_to_end():
    import _export_release as R
    root, proj = stand_in('a06_cli_')
    d = tmpdir('a06_cli_out_')
    listed_path = os.path.join(d, 'listed.csv')
    r = subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', listed_path],
                       capture_output=True, text=True)
    check(r.returncode == 0 and 'Step 2 complete' in r.stderr, f"list runs: {r.stderr[-300:]}")
    Q = _qr()
    rows = decide_all(Q.read_decisions(listed_path))
    for row in rows:
        if row['kind'] == 'integrity':
            row['decision'] = 'keep'
    decided = _write(rows, d, 'decided.csv')
    r = subprocess.run([PY, '-B', SCRIPT, 'status', '--decisions', decided], capture_output=True, text=True)
    check(r.returncode == 0 and '0 undecided' in r.stdout, f"status passes a decided file: {r.stdout}")
    out = os.path.join(d, 'thesis')
    r = subprocess.run([PY, '-B', SCRIPT, 'apply', '--decisions', decided, '--source', proj, '--out', out],
                       capture_output=True, text=True)
    check(r.returncode == 0 and 'Step 1 complete' in r.stderr, f"apply runs: {r.stderr[-400:]}")
    check(R.read_release(out)['built_from']['scope'] == '26-10-04_AT', "the release names its source")
    again = os.path.join(d, 'again.csv')
    r = subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', again, '--carry', decided],
                       capture_output=True, text=True)
    carried = Q.read_decisions(again)
    check(r.returncode == 0 and all(x['decision'] for x in carried),
          f"listing again with --carry keeps every unchanged decision: {r.stderr[-300:]}")
    bad = subprocess.run([PY, '-B', SCRIPT, 'apply', '--decisions', listed_path, '--source', proj,
                          '--out', os.path.join(d, 'never')], capture_output=True, text=True)
    check(bad.returncode == 2 and 'undecided' in bad.stderr and not os.path.exists(os.path.join(d, 'never')),
          f"apply of the undecided list refuses with exit 2: {bad.stderr[-300:]}")


def _eval(root, name, detections, names=('PA',), raw=None):
    """A stand-in evaluation folder under _models/_eval with its predictions and metrics."""
    d = os.path.join(root, '_models', '_eval', name, 'val_run')
    os.makedirs(d)
    with open(os.path.join(d, 'predictions.json'), 'w') as fh:
        fh.write(raw if raw is not None else json.dumps(detections))
    with open(os.path.join(os.path.dirname(d), 'metrics.json'), 'w') as fh:
        json.dump({'metrics': {'class_names': {str(i): c for i, c in enumerate(names)}}}, fh)


def test_model_predictions_order_the_review_and_never_decide_it():
    Q = _qr()
    root = tmpdir('a06_pred_')
    unsigned = {'masks': [], 'reviewed': True}
    make_project(root, 'run_26-12-02_AT', {f'{n}.jpg': (dict(unsigned), '') for n in ('A', 'B', 'C')},
                 class_map={'PA': 0})
    plain = listed(root)
    _eval(root, 'eval_one', [{'image_id': 'B', 'category_id': 1, 'score': 0.95},
                             {'image_id': 'C', 'category_id': 1, 'score': 0.40},
                             {'image_id': 'C', 'category_id': 1, 'score': 0.10}])
    _eval(root, 'eval_broken', [], raw='{not json')
    rows = listed(root)
    negs = [r['image'] for r in rows if r['kind'] == 'unrecorded_negative']
    check(negs == ['B.jpg', 'C.jpg', 'A.jpg'], f"the strongest prediction comes first, unpredicted last: {negs}")
    b = [r for r in rows if r['image'] == 'B.jpg'][0]
    check('PA (Porites astreoides) 0.95' in b['model_hint'] and 'eval_one' in b['model_hint'], f"the hint names the score and the model: {b}")
    strip = lambda rs: sorted((r['record_id'], r['evidence'], r['proposed'], r['reason']) for r in rs)  # noqa: E731
    check(strip(rows) == strip(plain), "predictions change neither the evidence nor any proposal")
    hints = Q.read_hints(Q.find_predictions(root))
    check(len(hints.read) == 1 and len(hints.skipped) == 1 and 'eval_broken' in hints.skipped[0][0],
          f"a broken predictions file is left out and named: {hints.read} {hints.skipped}")
    out = os.path.join(tmpdir('a06_pred_out_'), 'd.csv')
    r = subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--owner', 'AT', '--out', out],
                       capture_output=True, text=True)
    check(r.returncode == 0 and 'left out' in r.stderr and 'eval_broken' in r.stderr,
          f"the command line says which prediction file it left out: {r.stderr[-400:]}")


# ---------------------------------------------------------------- apply refusals
def _write(rows, d, name='decisions.csv'):
    Q = _qr()
    path = os.path.join(d, name)
    Q.write_decisions(path, rows)
    return path


def _refused(rows_or_path, source, out, words):
    Q = _qr()
    path = rows_or_path
    try:
        Q.apply_decisions(path, source, out)
    except Q.DecisionError as e:
        check(all(w in str(e) for w in words), f"refused, saying {words}: {e}")
        check(not os.path.exists(out), "and nothing is written")
        return
    raise AssertionError(f"apply must refuse ({words})")


def test_apply_refuses_while_any_record_is_undecided():
    root, proj = stand_in('a06_undecided_')
    d = tmpdir('a06_undecided_out_')
    rows = decide_all(listed(root))
    n1 = [r for r in rows if r['image'] == 'N1.jpg' and r['kind'] == 'unrecorded_negative'][0]
    n1['decision'] = n1['decided_by'] = n1['decided_at'] = ''
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    _refused(_write(rows, d), src, os.path.join(d, 'release'), ['undecided', 'N1.jpg'])
    status = subprocess.run([PY, '-B', SCRIPT, 'status', '--decisions', os.path.join(d, 'decisions.csv')],
                            capture_output=True, text=True)
    check(status.returncode == 1 and '1 undecided' in status.stdout, f"status says so and exits 1: {status.stdout[-300:]}")


def test_apply_refuses_bad_decisions():
    root, proj = stand_in('a06_bad_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    for label, change, words in [
            ('relabel without a new label', {('unasked_label', 'U1.jpg', 'OFRA'): 'relabel'}, ['relabel', 'U1.jpg']),
            ('negative on a label record', {('unasked_label', 'U1.jpg', 'OFRA'): 'record_as_negative'}, ['record_as_negative', 'U1.jpg']),
            ('an unknown action', {('pending_mask', 'D1.jpg', ''): 'maybe'}, ['maybe', 'D1.jpg'])]:
        d = tmpdir('a06_bad_out_')
        rows = decide_all(listed(root), change)
        if 'without' in label:
            for r in rows:
                if r['image'] == 'U1.jpg' and r['kind'] == 'unasked_label':
                    r['relabel_to'] = ''
        _refused(_write(rows, d), src, os.path.join(d, 'release'), words)
    d = tmpdir('a06_bad_out_')
    rows = decide_all(listed(root))
    rows[0]['decided_by'] = ''
    _refused(_write(rows, d), src, os.path.join(d, 'release'), ['signed'])


def test_a_signature_is_a_real_time_and_capital_initials():
    """D5: decided_at is a real calendar date and time in AST or with an offset,
    decided_by two to four capital letters; anything else is refused."""
    Q = _qr()
    root, proj = stand_in('a06_sign_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    for by_, at in [('AT', '9999-99-99 99:99'), ('AT', '2027-02-30 10:00 AST'), ('AT', '2027-01-01 10:00'),
                    ('AT', '2027-01-01 25:00 AST'), ('AT', 'yesterday'), ('lo', '2027-01-01 10:00 AST'),
                    ('A', '2027-01-01 10:00 AST'), ('ABCDE', '2027-01-01 10:00 AST'), ('A1', '2027-01-01 10:00 AST')]:
        d = tmpdir('a06_sign_out_')
        rows = decide_to_build(listed(root))
        rows[3]['decided_by'], rows[3]['decided_at'] = by_, at
        _refused(_write(rows, d), src, os.path.join(d, 'release'), ['signed', rows[3]['record_id']])
    for at in ('2027-01-01 10:00 AST', '2027-01-01 10:00:59 AST', '2027-01-01T10:00:00-04:00', '2027-01-01 10:00 +0000'):
        d = tmpdir('a06_sign_ok_')
        rows = decide_to_build(listed(root))
        rows[3]['decided_at'] = at
        Q.apply_decisions(_write(rows, d), src, os.path.join(d, 'release'))
        check(os.path.isdir(os.path.join(d, 'release')), f"{at} is a real signed time")


def test_apply_refuses_a_source_changed_since_it_was_listed():
    root, proj = stand_in('a06_changed_')
    d = tmpdir('a06_changed_out_')
    path = _write(decide_all(listed(root)), d)
    gen = os.path.realpath(os.path.join(proj, 'step4test_combinedAnnotate', '_export', 'current'))
    with open(os.path.join(gen, 'all_labels', 'K1.txt'), 'a') as fh:
        fh.write(PA + '\n')
    _refused(path, os.path.join(proj, 'step4test_combinedAnnotate'), os.path.join(d, 'release'), ['changed', 'list'])


def _rewrite(path, rows):
    """Write rows back over a decisions file as a spreadsheet would save them."""
    with open(path, encoding='utf-8', newline='') as fh:
        header = next(csv.reader(fh))
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def test_a_decision_is_bound_to_its_image_label_and_kind():
    """D1: a row whose image, label or kind was edited, or a sheet sorted on
    some columns only, is refused naming the row; a whole-row sort builds."""
    Q = _qr()
    import _export_release as R
    root, proj = stand_in('a06_bound_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    for column, match, value in [('image', ('pending_mask', 'D1.jpg', ''), 'K1.jpg'),
                                 ('label', ('unasked_label', 'U1.jpg', 'OFRA'), 'PA'),
                                 ('kind', ('pending_mask', 'D1.jpg', ''), 'edited_after_export')]:
        d = tmpdir('a06_bound_out_')
        path = _write(decide_to_build(listed(root)), d)
        rows = Q.read_decisions(path)
        i = [n for n, r in enumerate(rows) if (r['kind'], r['image'], r['label']) == match][0]
        rows[i][column] = value
        _rewrite(path, rows)
        _refused(path, src, os.path.join(d, 'release'), ['row', str(i + 2), rows[i]['record_id']])
    d = tmpdir('a06_bound_out_')
    path = _write(decide_to_build(listed(root)), d)
    rows = Q.read_decisions(path)
    check('content_key' in rows[0] and all(r['content_key'] for r in rows),
          f"every listed row carries its content key: {sorted(rows[0])}")
    ids = [r['record_id'] for r in rows]
    moved = sorted(rows, key=lambda r: (r['image'], r['kind']), reverse=True)
    _rewrite(path, [{**r, 'record_id': rid} for r, rid in zip(moved, ids)])
    _refused(path, src, os.path.join(d, 'release'), ['row', 'record'])
    whole = os.path.join(d, 'whole.csv')
    shutil.copy(os.path.join(d, 'decisions.csv'), whole)
    _rewrite(whole, sorted(Q.read_decisions(_write(decide_to_build(listed(root)), d, 'again.csv')),
                           key=lambda r: r['image'], reverse=True))
    Q.apply_decisions(whole, src, os.path.join(d, 'sorted_release'))
    Q.apply_decisions(os.path.join(d, 'again.csv'), src, os.path.join(d, 'plain_release'))
    check(R.read_release(os.path.join(d, 'sorted_release'))['images']
          == R.read_release(os.path.join(d, 'plain_release'))['images'],
          "a sheet sorted with every column together builds the same release")


def test_a_decision_moved_apart_from_its_record_is_refused():
    """N12: every row of a decisions file carries a signature over its content key
    and its decision; a sheet whose decision columns alone were sorted, a decision
    edited by hand and a file with no signatures are refused naming the row, and
    a row whose signature fails is never carried into the next file."""
    Q = _qr()
    root, proj = stand_in('a06_sig_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    # Two records whose kinds allow the same decisions, decided differently, so a
    # swap of their decisions alone is valid for each kind and only the signature can tell.
    over = {('pending_mask', 'D1.jpg', ''): 'exclude', ('edited_after_export', 'E1.jpg', ''): 'keep'}
    d = tmpdir('a06_sig_out_')
    path = _write(decide_to_build(listed(root), over), d)
    rows = Q.read_decisions(path)
    check(all(r.get('signature', '').startswith('S-') and r['signature'] == Q.signature(r) for r in rows),
          "every row is written with the signature over its key and its decision")
    i = next(n for n, r in enumerate(rows) if (r['kind'], r['image']) == ('pending_mask', 'D1.jpg'))
    j = next(n for n, r in enumerate(rows) if (r['kind'], r['image']) == ('edited_after_export', 'E1.jpg'))
    moved = [dict(r) for r in rows]
    for f in Q.PERSON_FIELDS:  # the decision columns sorted apart from the rest of the sheet
        moved[i][f], moved[j][f] = rows[j][f], rows[i][f]
    check(moved[i]['decision'] != rows[i]['decision'], "the two rows' decisions differ, so the move is real")
    _rewrite(path, moved)
    _refused(path, src, os.path.join(d, 'release'), ['row', str(min(i, j) + 2), 'saved'])
    edited = tmpdir('a06_sig_edit_')
    path2 = _write(decide_to_build(listed(root)), edited)
    rows2 = Q.read_decisions(path2)
    k = next(n for n, r in enumerate(rows2) if r['kind'] == 'pending_mask')
    rows2[k]['decision'] = 'exclude' if rows2[k]['decision'] != 'exclude' else 'keep'
    _rewrite(path2, rows2)
    _refused(path2, src, os.path.join(edited, 'release'), ['row', str(k + 2), rows2[k]['record_id'], 'saved'])
    carried = Q.carry_decisions(listed(root), Q.read_decisions(path2))
    check(not next(r for r in carried if r['record_id'] == rows2[k]['record_id'])['decision'],
          "a row whose signature fails is not carried")
    check(sum(1 for r in carried if r['decision']) == len(rows2) - 1, "every other decision is carried")
    bare = tmpdir('a06_sig_bare_')
    path3 = _write(decide_to_build(listed(root)), bare)
    rows3 = Q.read_decisions(path3)
    with open(path3, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=[f for f in Q.DECISION_FIELDS if f != 'signature'],
                           lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows3)
    _refused(path3, src, os.path.join(bare, 'release'), ['signature'])


def test_a_code_the_species_table_does_not_name_says_so():
    """N15: GORG and TURF are not in the platform species table, so every sentence
    writes them with "no name in the species table"; named codes keep their names."""
    Q = _qr()
    check(Q.named('GORG') == 'GORG (no name in the species table)', Q.named('GORG'))
    check(Q.named('TURF') == 'TURF (no name in the species table)', Q.named('TURF'))
    check(Q.named('PA') == 'PA (Porites astreoides)' and Q.named('') == '', f"{Q.named('PA')!r} {Q.named('')!r}")
    check(Q.named_list(['PA', 'GORG']) == 'PA (Porites astreoides), GORG (no name in the species table)',
          Q.named_list(['PA', 'GORG']))


SS_POLY = [[0.5, 0.5, 0.8, 0.5, 0.8, 0.8]]
SS = '1 0.500000 0.500000 0.800000 0.500000 0.800000 0.800000'


def _two_label_project(prefix):
    """A project asking PA and SS: three frames with a PA conflict and one clean."""
    def masks(*codes):
        return [{**_mask(c, poly=SS_POLY if c == 'SS' else None), 'id': n + 1} for n, c in enumerate(codes)]
    frames = {
        'C2.jpg': ({'masks': masks('PA'), 'reviewed': True, 'label_outcomes': _absent('PA')}, PA + '\n'),
        'C3.jpg': ({'masks': masks('PA'), 'reviewed': True,
                    'label_outcomes': {**_absent('PA'), **_absent('SS')}}, PA + '\n'),
        'C4.jpg': ({'masks': masks('PA', 'SS'), 'reviewed': True, 'label_outcomes': _absent('PA')},
                   PA + '\n' + SS + '\n'),
        'K2.jpg': ({'masks': masks('PA', 'SS'), 'reviewed': True}, PA + '\n' + SS + '\n'),
    }
    root = tmpdir(prefix)
    proj = make_project(root, 'run_26-12-01_AT', frames, labels=('PA', 'SS'), class_map={'PA': 0, 'SS': 1})
    return root, os.path.join(proj, 'step4test_combinedAnnotate')


def test_a_label_recorded_absent_changes_only_that_label():
    """D2: record_as_negative on one label of a conflict drops only that
    label's outlines; a frame it would leave empty stays a negative only when
    every other asked label is signed absent, and is excluded otherwise."""
    Q = _qr()
    import _export_release as R
    root, src = _two_label_project('a06_two_')
    rows = decide_to_build(Q.list_records(root, owner='AT'),
                           {('conflict', f, 'PA'): 'record_as_negative' for f in ('C2.jpg', 'C3.jpg', 'C4.jpg')})
    check(len(by(rows, 'conflict')) == 3, f"three conflicts are listed: {[r['image'] for r in by(rows, 'conflict')]}")
    d = tmpdir('a06_two_out_')
    out = os.path.join(d, 'release')
    Q.apply_decisions(_write(rows, d), src, out)
    rel = R.read_release(out)
    why = rel.get('excluded', {}).get('C2.jpg', '')
    check('C2.jpg' not in rel['images'] and 'SS' in why and 'absent' in why,
          f"C2 (SS never answered) is excluded, saying SS was not recorded absent: {rel.get('excluded')}")
    with open(os.path.join(out, 'all_labels', 'C3.txt')) as fh:
        check(fh.read() == '', "C3 (SS signed absent) stays as a negative")
    with open(os.path.join(out, 'all_labels', 'C4.txt')) as fh:
        check(fh.read() == SS + '\n', "C4 loses only its PA outline and keeps its SS outline as recorded")
    with open(os.path.join(out, 'all_labels', 'K2.txt')) as fh:
        check(fh.read() == PA + '\n' + SS + '\n', "K2, with no record, is unchanged")


def test_a_release_is_never_written_where_vega_reads_projects_or_sets():
    """D3: a release folder inside any person's project, the training sets
    folder or the projects folder itself is refused; the next list reads no
    release as a source; with no folder named, the release goes under the
    module's folder of the data home."""
    Q = _qr()
    import _export_release as R
    root, proj = stand_in('a06_where_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    d = tmpdir('a06_where_out_')
    path = _write(decide_to_build(listed(root)), d)
    for out in (os.path.join(root, 'run_26-09-16_LO', 'thesis_release'),
                os.path.join(root, '_composite', 'thesis_release'),
                os.path.join(root, 'thesis_release')):
        _refused(path, src, out, ['projects folder', root])
    scopes = sorted({r['scope'] for r in listed(root)})
    Q.apply_decisions(path, src, os.path.join(d, 'release'))
    check(sorted({r['scope'] for r in listed(root)}) == scopes, "the next list reads the same sources, no release")
    home = tmpdir('a06_where_home_')
    settings = os.path.join(home, 'pipeline.yaml')
    with open(settings, 'w') as fh:
        fh.write("version: 1\npaths:\n  vicarius_root: /mnt/rip/vicarius_drive/vicarius\n"
                 "  run_snapshots_dir: ''\nvicarius:\n  module_name: reef_point_seg\n")
    saved = {k: os.environ.get(k) for k in ('VICARIUS_DATA_HOME', 'VICARIUS_MACHINE_FILE', 'TCRMP_CONFIG_PATH')}
    os.environ.update({'VICARIUS_DATA_HOME': os.path.join(home, 'data'), 'TCRMP_CONFIG_PATH': settings,
                       'VICARIUS_MACHINE_FILE': os.path.join(home, 'no_machine.json')})
    try:
        os.mkdir(os.path.join(home, 'data'))
        summary = Q.apply_decisions(path, src, None)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    where = os.path.join(home, 'data', 'reef_point_seg', 'releases')
    check(os.path.dirname(summary['out']) == where and os.path.basename(summary['out']).startswith('26-10-04_AT_release_'),
          f"with no folder named, the release goes under the module's data folder: {summary['out']}")
    check(sorted(R.read_release(summary['out'])['images']) == sorted(R.read_release(os.path.join(d, 'release'))['images']),
          "and holds what the named folder holds")


def _withdraw(export_dir, left_out):
    """Publish a new generation from which an export withdrew left_out
    ({image: reason}) with the exporter's own function, its manifest rows
    marked left out as the annotator writes them."""
    import _export_release as R
    EYM = _qr().EY
    with R.ExportAttempt(export_dir) as att:
        g = att.gen_dir
        n = EYM._withdraw_earlier_exports(left_out, os.path.join(g, 'all_images'), os.path.join(g, 'all_labels'),
                                          export_dir, out_dir=g)
        path = os.path.join(g, 'export_manifest.csv')
        with open(path, newline='') as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            if r['image_file'] in left_out:
                r.update({'label_file': '', 'image_file': '', 'outcome': 'left_out_' + left_out[r['image_file']]})
        os.unlink(path)
        with open(path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        att.publish()
    return n


def test_a_frame_an_export_takes_out_stays_listed_and_its_decision_applies():
    """The order of the two steps: a frame an export takes out of the release
    with an open question stays on the list, with the reason, under a key that
    holds across lists; kept, the release carries its last released label
    file; excluded, the release records why."""
    Q = _qr()
    import _export_release as R
    root, proj = stand_in('a06_left_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    check(_withdraw(src, {'D1.jpg': 'pending', 'N1.jpg': 'unanswered'}) == 2, "the export withdrew two frames")
    check(not {'D1.jpg', 'N1.jpg'} & set(R.read_release(os.path.join(src, '_export', 'current'))['images']),
          "the project's release no longer holds them")
    rows = listed(root)
    left = {r['image']: r for r in by(rows, 'left_release')}
    check(sorted(left) == ['D1.jpg', 'N1.jpg'], f"both frames stay on the list: {sorted(left)}")
    d1 = left['D1.jpg']
    check('_superseded' in d1['evidence'] and 'left the release' in d1['evidence'] and d1['reason']
          and d1['choices'] == 'keep, exclude' and d1['proposed'] == 'proposed: exclude',
          f"its record says where its last label file is and why: {d1}")
    check(not [r for r in rows if r['image'] in ('D1.jpg', 'N1.jpg') and r['kind'] != 'left_release'],
          "no other record names a frame the release no longer holds")
    again = listed(root)
    check({r['content_key'] for r in by(again, 'left_release')} == {r['content_key'] for r in left.values()},
          "the records keep their keys from one list to the next")
    d = tmpdir('a06_left_out_')
    decided = decide_to_build(rows, {('left_release', 'D1.jpg', ''): 'keep'})
    first = _write(decided, d)
    carried = Q.carry_decisions(again, Q.read_decisions(first))
    check(all(r['decision'] for r in carried), "a decision made on the list applies to the next list by its key")
    path = _write(carried, d, 'carried.csv')
    out = os.path.join(d, 'release')
    Q.apply_decisions(path, src, out)
    rel = R.read_release(out)
    with open(os.path.join(out, 'all_labels', 'D1.txt')) as fh:
        check('D1.jpg' in rel['images'] and fh.read() == PA + '\n',
              "kept, D1 is carried with its last released label file")
    check(os.path.realpath(os.path.join(out, 'all_images', 'D1.jpg')) == os.path.join(proj, 'pictures', 'D1.jpg'),
          "and its picture")
    check('N1.jpg' not in rel['images'] and 'left_release' in rel.get('excluded', {}).get('N1.jpg', ''),
          f"excluded, N1 is recorded with its reason: {rel.get('excluded', {}).get('N1.jpg')}")


def test_the_smaller_refusals_and_one_source_listed_alone():
    """Notes of the A06 review: an unrecorded negative offers no keep that
    would train the same file as record_as_negative; a file over the size
    limit and decisions that exclude the source are refused; a file saved
    with semicolons is told to be saved again as comma-separated; one
    source can be listed alone."""
    Q = _qr()
    root, proj = stand_in('a06_small_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    rows = listed(root)
    check(all(r['choices'] == 'exclude, record_as_negative' for r in by(rows, 'unrecorded_negative')),
          f"an unrecorded negative offers exclude or record_as_negative: {[r['choices'] for r in by(rows, 'unrecorded_negative')]}")
    d = tmpdir('a06_small_out_')
    path = _write(decide_to_build(rows), d)
    saved = Q.MAX_DECISIONS_BYTES
    Q.MAX_DECISIONS_BYTES = 1000
    try:
        _refused(path, src, os.path.join(d, 'release'), ['bytes', 'not read'])
    finally:
        Q.MAX_DECISIONS_BYTES = saved
    out_rows = decide_to_build(rows)
    for r in out_rows:
        if r['kind'] == 'source' and r['scope'] == '26-10-04_AT':
            r['decision'] = 'exclude'
    _refused(_write(out_rows, d, 'out.csv'), src, os.path.join(d, 'release'), ['exclude', '26-10-04_AT'])
    with open(path, encoding='utf-8') as fh:
        semi = fh.read().replace(',', ';')
    bad = os.path.join(d, 'semi.csv')
    with open(bad, 'w', encoding='utf-8') as fh:
        fh.write(semi)
    _refused(bad, src, os.path.join(d, 'release'), ['semicolon', 'comma-separated'])
    r = subprocess.run([PY, '-B', SCRIPT, 'list', '--root', root, '--only', '26-10-04_AT',
                        '--out', os.path.join(d, 'one.csv')], capture_output=True, text=True)
    one = Q.read_decisions(os.path.join(d, 'one.csv')) if r.returncode == 0 else []
    check(one and {x['scope'] for x in one} == {'26-10-04_AT'}, f"--only lists one source: {r.stderr[-300:]}")


def test_apply_refuses_hostile_files_and_an_output_inside_the_project():
    root, proj = stand_in('a06_hostile_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    d = tmpdir('a06_hostile_out_')
    for content in (b'', b'not,a,decisions,file\n1,2,3,4\n', b'\xff\xfe\x00garbage', b'record_id\n' + b'x' * 5_000_000):
        bad = os.path.join(d, 'bad.csv')
        with open(bad, 'wb') as fh:
            fh.write(content)
        _refused(bad, src, os.path.join(d, 'release'), ['decisions file'])
    path = _write(decide_all(listed(root)), d, 'good.csv')
    _refused(path, src, os.path.join(proj, 'thesis_release'), ['project'])
    _refused(path, src, os.path.join(src, 'thesis_release'), ['project'])
    _refused(path, os.path.join(root, 'nowhere'), os.path.join(d, 'release'), ['nowhere'])


# ---------------------------------------------------------------- apply
def test_apply_builds_a_new_release_and_leaves_the_source_alone():
    Q = _qr()
    import _export_release as R
    root, proj = stand_in('a06_apply_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    before = tree(root)
    d = tmpdir('a06_apply_out_')
    rows = decide_all(listed(root), {
        ('unrecorded_negative', 'N1.jpg', ''): 'record_as_negative',
        ('unasked_label', 'U1.jpg', 'OFRA'): 'exclude',
        ('popup_class', 'S1.jpg', 'SPO'): 'exclude',
        ('conflict', 'C1.jpg', 'PA'): 'keep',
        ('pending_mask', 'D1.jpg', ''): 'exclude',
        ('edited_after_export', 'E1.jpg', ''): 'keep',
    })
    for r in rows:
        if r['kind'] == 'integrity' or r['kind'] == 'source' or r['kind'] == 'test_project_in_set':
            r['decision'] = 'keep'
    path = _write(rows, d)
    out = os.path.join(d, 'release')
    summary = Q.apply_decisions(path, src, out)
    rel = R.read_release(out)
    check(sorted(rel['images']) == ['C1.jpg', 'E1.jpg', 'K1.jpg', 'N1.jpg', 'N2.jpg', 'U1.jpg'],
          f"the new release holds the kept images: {sorted(rel['images'])}")
    check(set(rel.get('excluded', {})) == {'D1.jpg', 'S1.jpg'} and all(rel['excluded'].values()),
          f"the excluded images are recorded with their reasons: {rel.get('excluded')}")
    with open(os.path.join(out, 'all_labels', 'U1.txt')) as fh:
        check(fh.read() == PA + '\n', "U1 keeps its PA line and loses the excluded OFRA line")
    with open(os.path.join(out, 'all_labels', 'N1.txt')) as fh:
        check(fh.read() == '', "N1, recorded as negative, is an empty label file")
    with open(path, 'rb') as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    check(rel.get('decisions_sha256') == sha and os.path.isfile(os.path.join(out, 'decisions.csv')),
          "release.json carries the decisions file's hash and the file sits beside it")
    v = R.training_view(out)
    check(sorted(v.names) == sorted(rel['images']), "Train's reader reads the new release")
    check(tree(root) == before, "the source projects and sets are byte for byte unchanged")
    check(summary['images'] == 6 and summary['excluded'] == 2, f"the summary counts: {summary}")
    built = tree(out)
    try:
        Q.apply_decisions(path, src, out)
        raise AssertionError("a second apply onto the same release folder must refuse")
    except Q.DecisionError as e:
        check('already' in str(e), f"refused, saying the folder exists: {e}")
    check(tree(out) == built, "and the release already built is unchanged")


def test_relabel_rewrites_the_class_and_an_emptied_image_is_excluded():
    Q = _qr()
    import _export_release as R
    root, proj = stand_in('a06_relabel_')
    src = os.path.join(proj, 'step4test_combinedAnnotate')
    d = tmpdir('a06_relabel_out_')
    rows = decide_all(listed(root), {('unasked_label', 'U1.jpg', 'OFRA'): 'relabel',
                                     ('popup_class', 'S1.jpg', 'SPO'): 'exclude',
                                     ('conflict', 'C1.jpg', 'PA'): 'record_as_negative'})
    for r in rows:
        if r['kind'] in ('integrity', 'source', 'test_project_in_set', 'pending_mask', 'edited_after_export'):
            r['decision'] = 'keep'
    out = os.path.join(d, 'release')
    Q.apply_decisions(_write(rows, d), src, out)
    rel = R.read_release(out)
    with open(os.path.join(out, 'all_labels', 'U1.txt')) as fh:
        lines = fh.read().splitlines()
    check([ln.split()[0] for ln in lines] == ['0', '0'], f"OFRA relabelled to PA's class: {lines}")
    check('S1.jpg' not in rel['images'] and 'S1.jpg' in rel.get('excluded', {})
          and 'only outlines' in rel['excluded']['S1.jpg'],
          f"an image whose only outlines are excluded is excluded, never made a negative: {rel.get('excluded')}")
    with open(os.path.join(out, 'all_labels', 'C1.txt')) as fh:
        check(fh.read() == '', "a conflict recorded as negative drops its PA lines")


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
