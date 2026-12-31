"""The Decide + Release panel of VEGA's main window (release_panel.py).

Covers, through the main window's own test client on stand-in projects in a
temporary folder (never the live inprocess folder or the live data home):
- List questionable records: one row per record with its kind and each
  allowed decision in words, every label code beside its full name from the
  platform species table, and the decisions of the newest saved file
  carried forward by content key;
- Save decisions: a new file every time, named by owner, time and the
  initials of the person saving, who signs only the decisions they changed
  (two to four capital letters, a real AST time); an earlier file is never
  touched; a decision that names a changed record, a decision its kind does
  not allow, a relabel with no target, lower-case initials are refused in
  words; a save that changes nothing writes nothing;
- Build releases: one release per fully decided source, a source with an
  undecided record refused in words, every release under the releases
  folder, never inside the projects folder;
- Make freeze and Verify freeze: a freeze made from releases by name, the
  same version refused, a verify that passes and one that fails on another
  cited hash, a name outside its folder refused;
- every refusal is one plain sentence with no command, file of code or flag;
- the lock gate answers 423 on every route of the panel while VEGA is locked;
- the panel's markup: its sidebar entry, a tooltip on every field, and the
  initials field seeded from the signed-in initials, upper-cased as typed,
  never from a default.

No pytest. subprocess is stubbed at module level, so nothing can be launched.
Run: env/bin/python scripts/pipeline_orchestrator/tests/test_release_panel.py   (CUDA_VISIBLE_DEVICES="")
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
import _isolation  # noqa: E402
_isolation.install()

import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ORCH = os.path.dirname(HERE)
SCRIPTS = os.path.dirname(ORCH)
sys.path.insert(0, ORCH)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SCRIPTS, 'tests'))
sys.dont_write_bytecode = True
os.environ.setdefault('VICARIUS_LOCK_BYPASS', '1')


class _FakeCompleted:
    returncode = 0
    stdout = ''
    stderr = ''


def _blocked_popen(*_a, **_k):
    raise RuntimeError('subprocess.Popen blocked in tests')


_REAL_POPEN = subprocess.Popen


_READER_AT_TAG_RE = re.compile(r'^v\d+\.\d+\.\d+:tcrmp_site_metadata/reader\.py$')
_LIST_AT_COMMIT_RE = re.compile(r'^[0-9a-f]{40}:RELEASES\.csv$')


def _is_reader_read(argv, kwargs):
    """True only for the three read-only git commands site_table runs in the clone of record,
    without git locks: the main line's commit, the release list at that commit, and the
    reader at a release tag."""
    import site_table as ST
    if not (isinstance(argv, list) and len(argv) >= 4 and argv[:2] == [ST.GIT, '-C']
            and argv[2] == str(ST.clone_of_record()) and (kwargs.get('env') or {}).get('GIT_OPTIONAL_LOCKS') == '0'):
        return False
    rest = argv[3:]
    return (rest == ['rev-parse', '--verify', '--quiet', ST.MAIN_LINE + '^{commit}']
            or (len(rest) == 2 and rest[0] == 'show'
                and bool(_READER_AT_TAG_RE.match(rest[1]) or _LIST_AT_COMMIT_RE.match(rest[1]))))


def _run(*a, **k):
    """Every command is stubbed except the read-only git show of the site table's reader."""
    argv = a[0] if a else k.get('args')
    if not _is_reader_read(argv, k):
        return _FakeCompleted()
    with _REAL_POPEN(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                     env=k.get('env')) as p:
        out, err = p.communicate(timeout=k.get('timeout'))
    return subprocess.CompletedProcess(argv, p.returncode, out, err)


subprocess.run = _run
subprocess.Popen = _blocked_popen

import test_questionable_records as QT  # noqa: E402
import test_thesis_freeze as FT  # noqa: E402,F401  (its import reads every site code through the pinned site package)
import app as appmod  # noqa: E402

_R = []
_REFUSALS = []
PREFIX = '/release/api'
SIGNED_AT_RE = re.compile(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2} AST$')
COMMAND_RE = re.compile(r'\.py\b|(^|\s)--[a-z]|\bpython\b|\bgit\b|\bcd \b')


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


class World:
    """A stand-in projects folder and data home behind the main window's test client."""

    def __init__(self, prefix, home_inside=False):
        self.root, self.oct = QT.stand_in(prefix)
        self.home = (os.path.join(self.root, 'thesis_home') if home_inside
                     else os.path.join(QT.tmpdir(prefix + 'home_'), 'reef_point_seg'))
        os.makedirs(self.home, exist_ok=True)
        self._saved = appmod._release_paths
        appmod._release_paths = lambda: {'projects_root': self.root, 'home': self.home}
        self.client = appmod.create_app().test_client()

    def close(self):
        appmod._release_paths = self._saved

    def get(self, path, **params):
        r = self.client.get(PREFIX + path, query_string=params)
        return r.status_code, r.get_json(silent=True) or {}

    def post(self, path, body):
        r = self.client.post(PREFIX + path, data=json.dumps(body), content_type='application/json')
        return r.status_code, r.get_json(silent=True) or {}

    def records(self, owner='AT'):
        code, data = self.get('/records', owner=owner)
        check(code == 200, f"the list answers 200: {code} {data}")
        return data

    def files(self, sub):
        folder = os.path.join(self.home, sub)
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def refusal(code, data, status, words):
    """Check a refusal's status and words, and keep its sentence for the command check."""
    check(code == status, f"answers {status}, got {code}: {data}")
    msg = data.get('error', '')
    _REFUSALS.append(msg)
    check(all(w in msg for w in words), f"the refusal says {words}: {msg!r}")
    return msg


def proposals(records, keep_whole=True):
    """[{key, decision, relabel_to}] taking every proposal, keeping sources, findings and set members."""
    out = []
    for r in records:
        d = r['proposed']
        if keep_whole and r['kind'] in ('source', 'integrity', 'test_project_in_set'):
            d = 'keep'
        out.append({'key': r['key'], 'decision': d, 'relabel_to': 'PA' if d == 'relabel' else '', 'note': ''})
    return out


def _with(world, fn):
    try:
        fn(world)
    finally:
        world.close()


# ---------------------------------------------------------------- list
def test_list_gives_one_row_per_record_with_words_and_names():
    def body(w):
        data = w.records()
        recs = data['records']
        check(recs and all(r['key'].startswith('K-') for r in recs), "every row carries its content key")
        check(len({r['key'] for r in recs}) == len(recs), "one row per record")
        kinds = data['kinds']
        check(set(kinds) >= {r['kind'] for r in recs}, "every kind listed has its words")
        for k, v in kinds.items():
            check(v['words'] and v['choices'] and all(c['words'] for c in v['choices']),
                  f"kind {k} names itself and each choice in words: {v}")
        conflict = [r for r in recs if r['kind'] == 'conflict']
        check(conflict and conflict[0]['label'] == 'PA' and conflict[0]['label_name'] == 'Porites astreoides',
              f"a label code rides beside its full name: {conflict[:1]}")
        unasked = [r for r in recs if r['kind'] == 'unasked_label']
        check(unasked and unasked[0]['label_name'] == 'Orbicella franksii', f"OFRA resolves: {unasked[:1]}")
        check(data['labels'].get('26-10-04_AT') == [{'code': 'PA', 'name': 'Porites astreoides'}],
              f"each source's labels for a relabel: {data['labels']}")
        check(data['carried_from'] is None and data['undecided'] == len(recs), "nothing saved yet, nothing decided")
        scopes = {s['scope']: s for s in data['sources']}
        check('26-10-04_AT' in scopes and 'composite_26-11-04_1552' in scopes and '26-09-16_LO' not in scopes,
              f"her projects and the training sets, never another person's: {sorted(scopes)}")
    _with(World('rp_list_'), body)


def test_the_owner_must_be_initials():
    def body(w):
        refusal(*w.get('/records', owner='at'), 400, ['at', 'two to four capital letters'])
        refusal(*w.get('/records'), 400, ['two to four capital letters'])
    _with(World('rp_owner_'), body)


# ---------------------------------------------------------------- save
def test_save_writes_a_new_file_signed_by_whoever_saved():
    def body(w):
        Q = QT._qr()
        recs = w.records()['records']
        conflict = next(r for r in recs if r['kind'] == 'conflict')
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': [
            {'key': conflict['key'], 'decision': 'record_as_negative', 'note': 'looked again: no colony'}]})
        check(code == 200 and data.get('file'), f"saved: {code} {data}")
        first = data['file']
        check(re.match(r'^AT_decisions_\d{8}-\d{6}(-\d+)?_AT\.csv$', first), f"named by owner, time, saver: {first}")
        path = os.path.join(w.home, 'decisions', first)
        rows = {r['content_key']: r for r in Q.read_decisions(path)}
        row = rows[conflict['key']]
        check(row['decision'] == 'record_as_negative' and row['decided_by'] == 'AT'
              and SIGNED_AT_RE.match(row['decided_at']) and Q.signed_time(row['decided_at'])
              and row['note'] == 'looked again: no colony', f"signed with AT and the time: {row}")
        check(sum(1 for r in rows.values() if r['decision']) == 1, "every other record stays undecided")
        check(all(r.get('signature') == Q.signature(r) for r in rows.values()),
              "N12: the panel writes every row with the signature over its key and its decision")
        with open(path, 'rb') as fh:
            before = fh.read()
        pend = next(r for r in recs if r['kind'] == 'pending_mask')
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'LO', 'decisions': [
            {'key': pend['key'], 'decision': 'exclude'}]})
        check(code == 200 and data['file'] != first and data['file'].endswith('_LO.csv'), f"a second file: {data}")
        rows2 = {r['content_key']: r for r in Q.read_decisions(os.path.join(w.home, 'decisions', data['file']))}
        check(rows2[conflict['key']]['decided_by'] == 'AT' and rows2[pend['key']]['decided_by'] == 'LO',
              "the earlier decision keeps its own signature; the new one carries the saver's")
        with open(path, 'rb') as fh:
            check(fh.read() == before, "the earlier file is never touched")
        again = w.records()
        check(again['carried_from'] == data['file'] and again['undecided'] == len(recs) - 2,
              f"the next list carries the newest file: {again['carried_from']} {again['undecided']}")
        check({r['key']: r['decided_by'] for r in again['records'] if r['decision']}
              == {conflict['key']: 'AT', pend['key']: 'LO'}, "and shows who decided what")
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'LO', 'decisions': [
            {'key': pend['key'], 'decision': 'exclude'}]})
        check(code == 200 and data.get('unchanged') and len(w.files('decisions')) == 2,
              f"a save that changes nothing writes nothing: {data} {w.files('decisions')}")
    _with(World('rp_save_'), body)


def test_save_refuses_in_words():
    def body(w):
        recs = w.records()['records']
        neg = next(r for r in recs if r['kind'] == 'unrecorded_negative')
        unasked = next(r for r in recs if r['kind'] == 'unasked_label')
        ok = {'key': neg['key'], 'decision': 'exclude'}
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'at', 'decisions': [ok]}), 400,
                ['initials', 'two to four capital letters'])
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': [
            {'key': neg['key'], 'decision': 'keep'}]}), 400,
            ['Keep', 'Empty frame', neg['image'], 'Exclude', 'Record as negative'])
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': [
            {'key': unasked['key'], 'decision': 'relabel'}]}), 400, ['Relabel', 'which label'])
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': [
            {'key': unasked['key'], 'decision': 'relabel', 'relabel_to': 'MC'}]}), 400,
            ['MC (Montastraea cavernosa)', 'PA (Porites astreoides)'])
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': [
            {'key': 'K-0000000000000000', 'decision': 'exclude'}]}), 409, ['changed', 'List'])
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': 'all'}), 400, ['decisions'])
        check(w.files('decisions') == [], f"no refusal wrote a file: {w.files('decisions')}")
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': [
            ok, {'key': 'K-0000000000000000', 'decision': 'exclude'}]})
        check(code == 200 and data.get('stale') == 1 and 'changed' in data.get('stale_text', '')
              and len(w.files('decisions')) == 1,
              f"a save holding one changed record saves the rest and says so: {code} {data}")
    _with(World('rp_refuse_'), body)


# ---------------------------------------------------------------- build, freeze, verify
# A project whose frames carry TCRMP names, so each frame's site and transect can be read.
TCRMP_FRAMES = {'TCRMP20141208_clip_CRB_T108.jpeg': FT._pos('PA'), 'TCRMP20141208_clip_CRB_T512.jpeg': FT._pos('PA'),
                'TCRMP20160301_clip_MSR_T601.jpeg': FT._pos('PA'),
                'TCRMP20151003_clip_CST_T201.jpeg': ({'masks': [], 'reviewed': True, 'label_outcomes': QT._absent()},
                                                     '')}


def test_build_freeze_and_verify():
    def body(w):
        recs = w.records()['records']
        oct_ = [r for r in recs if r['scope'] == '26-10-04_AT']
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': proposals(oct_)})
        check(code == 200, f"saved: {data}")
        srcs = {s['scope']: s for s in data['sources']}
        check(srcs['26-10-04_AT']['decided'] == srcs['26-10-04_AT']['records']
              and srcs['composite_26-11-04_1552']['decided'] == 0, f"counts per source: {srcs}")
        refusal(*w.post('/build', {'owner': 'AT', 'scopes': ['26-10-04_AT']}), 400,
                ['undecided', 'composite_26-11-04_1552', 'Save decisions'])
        check(w.files('releases') == [], "a decisions file with an undecided record builds nothing")
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': proposals(recs)})
        check(code == 200 and data['undecided'] == 0, f"every record decided: {data}")
        code, data = w.post('/build', {'owner': 'AT', 'scopes': ['26-10-04_AT', 'composite_26-11-04_1552']})
        check(code == 200 and [b['scope'] for b in data['built']] == ['26-10-04_AT', 'composite_26-11-04_1552']
              and data['refused'] == [], f"both built: {code} {data}")
        built = data['built'][0]
        check(re.match(r'^26-10-04_AT_release_\d{8}-\d{6}$', built['release']) and built['images'] > 0,
              f"the release by name and counts: {built}")
        check(w.files('releases') == sorted(b['release'] for b in data['built']),
              "the releases are under the releases folder")
        refusal(*w.post('/build', {'owner': 'AT', 'scopes': ['26-09-16_LO']}), 400, ['26-09-16_LO', 'AT'])
        refusal(*w.post('/build', {'owner': 'AT', 'scopes': []}), 400, ['Tick'])
        code, data = w.get('/releases')
        check(code == 200 and built['release'] in [r['name'] for r in data['releases']], f"listed: {data}")
        rel = next(r for r in data['releases'] if r['name'] == built['release'])
        check(rel['scope'] == '26-10-04_AT' and {'code': 'PA', 'name': 'Porites astreoides'} in rel['classes'],
              f"a release names its classes in full: {rel}")
        refusal(*w.post('/freeze', {'releases': [built['release']], 'classes': ['PA'], 'version': 'thesis-v1',
                                    'by': 'at'}), 400, ['capital'])
        refusal(*w.post('/freeze', {'releases': [built['release']], 'classes': ['PA'], 'version': 'thesis-v1',
                                    'by': 'AT', 'confirmed': 'thesis-v1'}), 400, ['no site code', 'nothing was frozen'])
        check(w.files('freezes') == [], "N12: frames whose names carry no site code freeze nothing")
        QT.make_project(w.root, 'run_26-12-01_AT', TCRMP_FRAMES)
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': proposals(w.records()['records'])})
        check(code == 200 and data['undecided'] == 0, f"the TCRMP-named project decided: {data}")
        code, data = w.post('/build', {'owner': 'AT', 'scopes': ['26-12-01_AT']})
        check(code == 200 and len(data['built']) == 1, f"its release built: {code} {data}")
        built = data['built'][0]
        code, data = w.post('/freeze', {'releases': [built['release']], 'classes': ['PA'], 'version': 'thesis-v1',
                                        'by': 'AT', 'confirmed': 'thesis-v1'})
        check(code == 200 and data['file'] == 'freeze_thesis-v1.json' and data['images'] == len(TCRMP_FRAMES)
              and len(data['freeze_sha256']) == 64, f"frozen: {code} {data}")
        check(w.files('freezes') == ['freeze_thesis-v1.json', 'site_tables']
              and len(os.listdir(os.path.join(w.home, 'freezes', 'site_tables'))) == 2,
              f"the freeze and its kept site table are under the freezes folder: {w.files('freezes')}")
        refusal(*w.post('/freeze', {'releases': [built['release']], 'classes': ['PA'], 'version': 'thesis-v1',
                                    'by': 'AT', 'confirmed': 'thesis-v1'}), 400, ['thesis-v1'])
        refusal(*w.post('/freeze', {'releases': ['../' + built['release']], 'classes': ['PA'],
                                    'version': 'thesis-v2', 'by': 'AT'}), 404, ['release'])
        code, data = w.get('/releases')
        fz = data['freezes'][0]
        check(fz['name'] == 'freeze_thesis-v1.json' and fz['version'] == 'thesis-v1' and fz['frozen_by'] == 'AT'
              and fz['classes'] == [{'code': 'PA', 'name': 'Porites astreoides'}], f"the freeze is listed: {fz}")
        code, data = w.get('/verify', freeze='freeze_thesis-v1.json')
        check(code == 200 and data['ok'] and data['problems'] == [], f"verify passes: {data}")
        code, data = w.get('/verify', freeze='freeze_thesis-v1.json', expect='0' * 64)
        check(code == 200 and not data['ok'] and 'not the freeze cited' in data['problems'][0],
              f"another cited hash fails: {data}")
        refusal(*w.get('/verify', freeze='freeze_nothing.json'), 404, ['freeze_nothing.json'])
        refusal(*w.get('/verify', expect='abc'), 404, ['freeze'])
    _with(World('rp_build_'), body)


def test_a_trial_freeze_spends_no_version_name():
    """A trial freeze is made, verified and shown, then removed: it writes no freeze file and
    spends no version name. A real freeze spends its name only on a confirmed press."""
    def body(w):
        QT.make_project(w.root, 'run_26-12-01_AT', TCRMP_FRAMES)
        code, data = w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': proposals(w.records()['records'])})
        check(code == 200, f"saved: {data}")
        code, data = w.post('/build', {'owner': 'AT', 'scopes': ['26-12-01_AT']})
        check(code == 200 and len(data['built']) == 1, f"built: {data}")
        rel = data['built'][0]['release']
        ask = {'releases': [rel], 'classes': ['PA'], 'version': 'thesis-v1', 'by': 'AT'}
        code, data = w.post('/freeze', {**ask, 'trial': True})
        check(code == 200 and data.get('trial') is True and data['images'] == len(TCRMP_FRAMES)
              and 'holdout sites' in data.get('holdout', '') and data.get('file') is None,
              f"the trial shows the freeze it would make: {code} {data}")
        check([f for f in w.files('freezes') if f.endswith('.json')] == [], "the trial wrote no freeze file")
        refusal(*w.post('/freeze', ask), 400, ['thesis-v1', 'confirm', 'nothing was frozen'])
        refusal(*w.post('/freeze', {**ask, 'confirmed': 'thesis-v2'}), 400, ['thesis-v1', 'confirm'])
        check([f for f in w.files('freezes') if f.endswith('.json')] == [], "an unconfirmed press spends nothing")
        code, data = w.post('/freeze', {**ask, 'confirmed': 'thesis-v1'})
        check(code == 200 and data['file'] == 'freeze_thesis-v1.json', f"the confirmed press freezes: {data}")
        refusal(*w.post('/freeze', {**ask, 'trial': True}), 400, ['thesis-v1', 'already used'])
    _with(World('rp_trial_'), body)


def test_a_home_inside_the_projects_folder_is_refused():
    def body(w):
        refusal(*w.get('/releases'), 400, ['projects folder'])
        refusal(*w.post('/decisions', {'owner': 'AT', 'by': 'AT', 'decisions': []}), 400, ['projects folder'])
    _with(World('rp_inside_', home_inside=True), body)


def test_no_refusal_names_a_command():
    check(len(_REFUSALS) >= 12, f"the refusals above were collected: {len(_REFUSALS)}")
    bad = [m for m in _REFUSALS if COMMAND_RE.search(m) or not m.strip()]
    check(not bad, f"no command, code file or flag in a refusal: {bad}")


# ---------------------------------------------------------------- markup
def _page():
    w = World('rp_page_')
    try:
        r = w.client.get('/')
        return r.get_data(as_text=True)
    finally:
        w.close()


# Filters whose label and options say everything a tooltip would (the tooltip rule).
LABEL_SAYS_ALL = ('rel-f-kind', 'rel-f-state')


def _static(name):
    with open(os.path.join(ORCH, 'static', name), encoding='utf-8') as fh:
        return fh.read()


def test_each_image_name_shows_whole_and_each_code_its_name():
    """D1 and D2 of the panel check: an image name is never cut to the prefix every row
    shares, and a code in the freeze result carries its full name."""
    css, js = _static('release_panel.css'), _static('release_panel.js')
    for rule in re.findall(r'([^{}]*\.rel-image[^{}]*)\{([^}]*)\}', css):
        check('ellipsis' not in rule[1] and 'nowrap' not in rule[1], f"an image name is never cut: {rule}")
    check('wbr' in js and 'function breakable' in js, "an image name breaks after each underscore, never mid-code")
    check("' never asked about ', named(" in js, "a class never asked about carries its full name")


def test_one_term_per_thing_on_the_panel():
    """D3 of the panel check: a verify that found problems is not a refusal."""
    js = _static('release_panel.js')
    check("kind === 'problems' ? 'Problems'" in js, "the chip of a verify with problems says Problems")
    check(re.search(r"d\.problems\.length > 3[^;]*'problems'\)", js), "a verify with problems uses that chip")


def test_the_panel_is_in_the_main_window_with_a_tooltip_on_every_field():
    html = _page()
    check('data-step="release"' in html and 'id="panel-release"' in html, "a sidebar entry and its panel")
    check(f'/static/release_panel.js?v={appmod.ASSET_VERSION}' in html
          and f'/static/release_panel.css?v={appmod.ASSET_VERSION}' in html, "its script and style, cache-busted")
    start = html.index('id="panel-release"')
    panel = html[start:html.index('class="step-panel"', start + 10)]
    fields = re.findall(r'<(input|select|textarea)\b[^>]*>', panel)
    check(len(fields) >= 7, f"the fields are there: {len(fields)}")
    for tag in re.findall(r'<(?:input|select|textarea)\b[^>]*>', panel):
        ident = re.search(r'id="([^"]+)"', tag)
        check(ident, f"an id on {tag}")
        ident = ident.group(1)
        if ident in LABEL_SAYS_ALL:
            check('title="' not in tag, f"no tooltip on {ident}, whose label and options say everything")
        else:
            check('title="' in tag, f"a tooltip on {tag}")
        check(f'for="{ident}"' in panel, f"a visible label for {ident}")
    for btn in re.findall(r'<button\b[^>]*class="btn[^"]*"[^>]*>', panel):
        check('title="' in btn, f"a tooltip on {btn}")
    for tip in re.findall(r'title="([^"]+)"', panel):
        check(not tip.startswith('You') and not re.search(r'\babove\b|\bthis tab\b|\bthis window\b', tip),
              f"the tooltip rule holds: {tip}")
        check(not COMMAND_RE.search(tip), f"no command in a tooltip: {tip}")


def test_the_initials_start_on_the_signed_in_initials():
    with open(os.path.join(ORCH, 'static', 'release_panel.js'), encoding='utf-8') as fh:
        js = fh.read()
    check(".get('initials')" in js or '.getAll(\'initials\')' in js, "the page reads the initials parameter")
    check('toUpperCase' in js and "addEventListener('input'" in js, "the field is upper-cased as it is typed")
    check(not re.search(r"""['"]LO['"]""", js), "no default initials")
    check('/^[A-Z]{2,4}$/' in js, "an invalid parameter is ignored")


def test_make_freeze_asks_to_confirm_the_version_and_try_freeze_spends_nothing():
    """The page sends a real freeze only after a confirm box that names the version, and its
    Try freeze button sends a trial."""
    with open(os.path.join(ORCH, 'static', 'release_panel.js'), encoding='utf-8') as fh:
        js = fh.read()
    with open(os.path.join(ORCH, 'templates', '_release_panel.html'), encoding='utf-8') as fh:
        html = fh.read()
    check('window.confirm(' in js and 'confirmed: version' in js and 'trial: true' in js,
          "Make freeze confirms the version; Try freeze sends a trial")
    check(re.search(r'id="rel-trial-btn"[^>]*title="[^"]+"', html) and 'Try freeze' in html,
          "a Try freeze button with a tooltip")


def test_a_code_with_no_name_says_so_on_screen():
    """N15: a code the platform species table does not name (GORG, TURF) reads
    "no name in the species table" beside its chip, in the table, the relabel
    choices and the class list."""
    with open(os.path.join(ORCH, 'static', 'release_panel.js'), encoding='utf-8') as fh:
        js = fh.read()
    check("UNNAMED = 'no name in the species table'" in js, "the page names the gap in one phrase")
    check(js.count('UNNAMED') >= 3, "the table chip and the relabel choices both use it")


def test_kind_and_decision_words_cover_every_kind():
    Q = QT._qr()
    check(set(Q.KIND_WORDS) == set(Q.KINDS), f"every kind has its words: {set(Q.KINDS) ^ set(Q.KIND_WORDS)}")
    check(set(Q.ACTION_WORDS) == set(Q.ACTIONS), "every decision has its words")


# ---------------------------------------------------------------- lock
def test_every_route_answers_423_while_vega_is_locked():
    tmp = QT.tmpdir('rp_lock_')
    locked = os.path.join(tmp, 'locked.json')
    with open(locked, 'w') as fh:
        json.dump({'schema_version': 1, 'locks': {'reef_point_seg': {'locked': True, 'by': 'LO',
                                                                       'ts': '2026-12-31 12:00 AST'}}}, fh)
    saved = os.environ.get('VICARIUS_LOCKS_PATH'), os.environ.pop('VICARIUS_LOCK_BYPASS', None)
    os.environ['VICARIUS_LOCKS_PATH'] = locked
    w = World('rp_lockw_')
    try:
        for method, path in (('get', '/records?owner=AT'), ('post', '/decisions'), ('post', '/build'),
                             ('get', '/releases'), ('post', '/freeze'), ('get', '/verify?freeze=x.json')):
            r = getattr(w.client, method)(PREFIX + path, data='{}', content_type='application/json',
                                          headers={'Accept': 'application/json'})
            check(r.status_code == 423, f"{method.upper()} {path} answers 423 while locked: {r.status_code}")
        check(w.files('decisions') == [], "nothing was written while locked")
    finally:
        w.close()
        if saved[0] is None:
            os.environ.pop('VICARIUS_LOCKS_PATH', None)
        else:
            os.environ['VICARIUS_LOCKS_PATH'] = saved[0]
        os.environ['VICARIUS_LOCK_BYPASS'] = saved[1] or '1'


def test_the_process_stub_lets_through_only_the_reader_read():
    """The stub lets through exactly the commands the code runs, nothing looser."""
    import site_table as ST
    clone, env = str(ST.clone_of_record()), {'GIT_OPTIONAL_LOCKS': '0'}
    good = [ST.GIT, '-C', clone, 'show', 'v0.1.0:tcrmp_site_metadata/reader.py']
    check(_is_reader_read(good, {'env': env}), "the reader read at a release tag passes")
    for ok in ([ST.GIT, '-C', clone, 'rev-parse', '--verify', '--quiet', 'refs/heads/main^{commit}'],
               [ST.GIT, '-C', clone, 'show', 'a' * 40 + ':RELEASES.csv']):
        check(_is_reader_read(ok, {'env': env}), f"the release list read passes: {ok}")
    for bad in ([ST.GIT, '-C', clone, 'rev-parse', 'HEAD'], [ST.GIT, '-C', clone, 'show', 'HEAD:RELEASES.csv'],
                [ST.GIT, '-C', clone, 'show', 'a' * 40 + ':RELEASES.csv', '--output=/x'],
                [ST.GIT, '-C', clone, 'checkout', 'main']):
        check(not _is_reader_read(bad, {'env': env}), f"refused: {bad}")
    for bad, kw in ((good, {'env': {}}), (good, {}),
                    ([ST.GIT, '-C', '/elsewhere', 'show', good[4]], {'env': env}),
                    ([ST.GIT, '-C', clone, 'show', 'main:tcrmp_site_metadata/reader.py'], {'env': env}),
                    ([ST.GIT, '-C', clone, 'show', '--output=/x/y:tcrmp_site_metadata/reader.py'], {'env': env}),
                    ([ST.GIT, '-C', clone, 'show', good[4], '--output=/x'], {'env': env}),
                    (['git', '-C', clone, 'show', good[4]], {'env': env}), (' '.join(good), {'env': env})):
        check(not _is_reader_read(bad, kw), f"refused: {bad} {kw}")


if __name__ == "__main__":
    # Every test_ function, in the order written, so a new one can never be left out.
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            run(fn)
    for t in QT._TMP:
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in QT._TMP if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"\n{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)
