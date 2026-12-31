"""release_panel.py: the routes of the Decide + Release panel in VEGA's main window.

Module:  reef_point_seg / pipeline_orchestrator / release_panel
Purpose: Serve the panel where a person rules on every questionable record of
         an annotator's projects and of the training sets, saves the rulings
         as a new decisions file signed with their own initials, builds a
         release from each source of a fully decided file, makes a thesis
         freeze from releases, and verifies a freeze. The records, releases
         and freezes are made by scripts/questionable_records.py and
         scripts/thesis_freeze.py; these routes read the request, call them
         and answer in words.
Inputs:  make_blueprint(paths_provider): paths_provider() returns
         {'projects_root': the inprocess folder, 'home': the folder holding
         decisions/, releases/ and freezes/ (run_snapshots_home.release_home:
         paths.decisions_releases_dir, else VEGA's folder of the VICARIUS
         data home)}; it may raise run_snapshots_home.HomeError.
Outputs: under home, decisions/<OWNER>_decisions_<YYYYMMDD-HHMMSS>_<BY>.csv
         (never overwritten; an earlier file is never changed),
         releases/<scope>_release_<YYYYMMDD-HHMMSS>/ and
         freezes/freeze_<version>.json. Every answer is JSON. A refusal is
         {'error': one sentence with no command in it} with status 400, 404
         for a name that is not in its folder, or 409 when every decision
         sent names a record that changed since it was listed.
"""
import json
import os
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime

from flask import Blueprint, jsonify, request

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import _export_release as R  # noqa: E402
import questionable_records as Q  # noqa: E402
import run_snapshots_home as RSH  # noqa: E402
import thesis_freeze as F  # noqa: E402

DECISIONS_DIR, RELEASES_DIR, FREEZES_DIR = 'decisions', Q.RELEASES_SUBFOLDER, 'freezes'
DECISIONS_NAME = '{owner}_decisions_{stamp}{n}_{by}.csv'
DECISIONS_NAME_RE = re.compile(r'^(?P<owner>[A-Z]{2,4})_decisions_(?P<stamp>\d{8}-\d{6})(?:-(?P<n>\d+))?'
                               r'_(?P<by>[A-Z]{2,4})\.csv$')
FREEZE_NAME = 'freeze_{version}.json'
SIGNED_AT_FORMAT = '%Y-%m-%d %H:%M AST'
STAMP_FORMAT = '%Y%m%d-%H%M%S'
KEY_RE = re.compile(r'^K-[0-9a-f]{16}$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
MAX_NOTE_CHARS = 500
MAX_SAME_SECOND = 50  # numbered names tried when saves share one second
MAX_SUBMITTED = 200000  # decisions in one save; the live list holds about 4,000 records
RECORD_FIELDS = ('record_id', 'scope', 'kind', 'image', 'label', 'label_name', 'evidence', 'model_hint', 'reason',
                 'decision', 'relabel_to', 'decided_by', 'decided_at', 'note')


class PanelRefusal(Exception):
    """A request the panel refuses; the message is the sentence a person reads."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------- places
def panel_paths(provider):
    """(projects folder, home) from the provider.

    Raises:
        PanelRefusal: the home cannot be read, or sits inside the projects
            folder, where VEGA would read what it holds as projects or sets.
    """
    try:
        given = provider()
        root, home = os.path.abspath(str(given['projects_root'])), os.path.abspath(str(given['home']))
    except RSH.HomeError as e:
        raise PanelRefusal(f"VEGA's folder for decisions, releases and freezes cannot be used ({e}), so nothing "
                           "was read or written.") from e
    real_root, real_home = os.path.realpath(root), os.path.realpath(home)
    if real_home == real_root or real_home.startswith(real_root + os.sep):
        raise PanelRefusal(f"VEGA's folder for decisions, releases and freezes, {home}, is inside the projects "
                           f"folder {root}, where VEGA reads every project and training set, so nothing was read "
                           "or written; the folder's setting has to name a place outside it.")
    return root, home


def _folder(home, sub, make=False):
    """home/sub, made when make is true.

    Raises:
        PanelRefusal: the folder cannot be made.
    """
    path = os.path.join(home, sub)
    if make:
        try:
            RSH.ensure_folder(path)
        except RSH.HomeError as e:
            raise PanelRefusal(f"The folder {path} cannot be made ({e}), so nothing was written.") from e
    return path


def _child(folder, name, what):
    """The path of one entry directly inside folder, by its name.

    Raises:
        PanelRefusal (404): the name is not a plain name or is not there.
    """
    if not isinstance(name, str) or not name or name != os.path.basename(name) or name.startswith('.'):
        raise PanelRefusal(f"No {what} is named {name!r} in {folder}.", 404)
    path = os.path.join(folder, name)
    if not os.path.lexists(path):
        raise PanelRefusal(f"No {what} named {name} is in {folder}; list them again.", 404)
    return path


# ---------------------------------------------------------------- checks
def _initials(value, whose, done):
    """Refuse initials that are not two to four capital letters."""
    if not value:
        raise PanelRefusal(f"Type {whose} initials (two to four capital letters), so {done}.")
    if not isinstance(value, str) or not Q.INITIALS_RE.match(value):
        raise PanelRefusal(f"The initials {value!r} are not two to four capital letters, so {done}.")


def _where(row):
    """A record in words: its kind, image or source, label with its name, and source."""
    on = row['image'] or row['scope']
    label = f" for {Q.named(row['label'])}" if row['label'] else ''
    return f"{Q.KIND_WORDS[row['kind']]} on {on}{label} ({row['scope']})"


def _note(value):
    """A note as one line of at most MAX_NOTE_CHARS characters."""
    text = ' '.join(str(value or '').split())
    return text[:MAX_NOTE_CHARS]


# ---------------------------------------------------------------- the list
def newest_decisions(folder, owner):
    """The name of the newest decisions file of one owner in folder, or None."""
    if not os.path.isdir(folder):
        return None
    found = []
    for name in os.listdir(folder):
        m = DECISIONS_NAME_RE.match(name)
        if m and m.group('owner') == owner:
            found.append(((m.group('stamp'), int(m.group('n') or 0)), name))
    return max(found)[1] if found else None


def listing(root, home, owner):
    """The owner's records with the newest saved file's decisions carried by content key.

    Returns:
        (rows, newest file name or None, a sentence when that file cannot be read, sources).

    Raises:
        PanelRefusal: the projects folder cannot be listed.
    """
    try:
        rows = Q.list_records(root, owner=owner)
        sources, _index = Q.gather_sources(root, owner)
    except Q.DecisionError as e:
        raise PanelRefusal(str(e)) from e
    folder = _folder(home, DECISIONS_DIR)
    newest, problem = newest_decisions(folder, owner), ''
    if newest:
        try:
            rows = Q.carry_decisions(rows, Q.read_decisions(os.path.join(folder, newest)))
        except Q.DecisionError as e:
            problem = f"The newest decisions file cannot be read, so its decisions were not carried: {e}"
    return rows, newest, problem, sources


def record_view(row):
    """One record as the panel shows it, its proposal without the 'proposed: ' prefix."""
    out = {f: row.get(f, '') or '' for f in RECORD_FIELDS}
    out['key'] = row['content_key']
    out['proposed'] = row['proposed'][len(Q.PROPOSED_PREFIX):] if row['proposed'].startswith(Q.PROPOSED_PREFIX) \
        else row['proposed']
    return out


def kinds_view():
    """Each kind with its words, what it is about and its decisions in words."""
    return {k: {'words': Q.KIND_WORDS[k], 'about': unit,
                'choices': [{'value': a, 'words': Q.ACTION_WORDS[a]} for a in allowed]}
            for k, (allowed, unit) in Q.KINDS.items()}


def source_counts(rows, sources):
    """Per source in list order: its kind, its records and how many are decided and valid."""
    total, decided = Counter(), Counter()
    for r in rows:
        total[r['scope']] += 1
        decided[r['scope']] += Q.row_problem(r) == ''
    return [{'scope': s.scope, 'kind': s.kind, 'records': total[s.scope], 'decided': decided[s.scope]}
            for s in sources if total[s.scope]]


def list_answer(root, home, owner):
    """The answer of GET /api/records."""
    _initials(owner, "the owner's", 'nothing was listed')
    rows, newest, problem, sources = listing(root, home, owner)
    names = Q.species_names()
    decided = sum(1 for r in rows if Q.row_problem(r) == '')
    return {'owner': owner, 'records': [record_view(r) for r in rows], 'kinds': kinds_view(),
            'labels': {s.scope: [{'code': c, 'name': names.get(c, '')} for c in s.labels] for s in sources},
            'sources': source_counts(rows, sources), 'carried_from': newest, 'carry_problem': problem,
            'decided': decided, 'undecided': len(rows) - decided}


# ---------------------------------------------------------------- save
def _apply_one(row, sub, labels, by, now):
    """Put one submitted decision on its row; True when the row changed.

    Raises:
        PanelRefusal: a decision its kind does not allow, a relabel with no
            label or with a label its source does not ask for.
    """
    decision = str(sub.get('decision') or '').strip()
    target = str(sub.get('relabel_to') or '').strip() if decision == Q.RELABEL else ''
    note = _note(sub.get('note'))
    allowed = Q.KINDS[row['kind']][0]
    if decision and decision not in allowed:
        raise PanelRefusal(f"{Q.ACTION_WORDS.get(decision, repr(decision))} is not a decision for {_where(row)}: it "
                           f"takes {' or '.join(Q.ACTION_WORDS[a] for a in allowed)}, so nothing was saved.")
    if decision == Q.RELABEL and not target:
        raise PanelRefusal(f"Relabel for {_where(row)} needs a label: pick which label its outlines train as, so "
                           "nothing was saved.")
    if target and target not in labels:
        raise PanelRefusal(f"{_where(row)} cannot be relabelled as {Q.named(target)}: its source asks for "
                           f"{Q.named_list(labels)}, so nothing was saved.")
    if (decision, target, note) == (row['decision'], row['relabel_to'], row['note']):
        return False
    row.update({'decision': decision, 'relabel_to': target, 'note': note,
                'decided_by': by if decision else '', 'decided_at': now if decision else ''})
    return True


def _stale_words(n):
    """'N of the decisions sent name records that changed since the list was read'."""
    return (f"{n} of the decisions sent {'names a record that' if n == 1 else 'name records that'} changed since "
            "the list was read")


def _write_new(folder, owner, by, rows):
    """Write rows as a new decisions file named by owner, time and saver; return its name."""
    stamp = datetime.now(R.AST).strftime(STAMP_FORMAT)
    for n in range(MAX_SAME_SECOND):
        name = DECISIONS_NAME.format(owner=owner, stamp=stamp, n=f'-{n + 1}' if n else '', by=by)
        if not os.path.lexists(os.path.join(folder, name)):
            try:
                Q.write_decisions(os.path.join(folder, name), rows)
            except Q.DecisionError as e:
                raise PanelRefusal(str(e)) from e
            return name
    raise PanelRefusal(f"{MAX_SAME_SECOND} decisions files of {owner} were saved in one second, so nothing was "
                       "saved; save again.")


def save_answer(root, home, body):
    """The answer of POST /api/decisions: a new signed decisions file, or why not."""
    owner, by, subs = body.get('owner'), body.get('by'), body.get('decisions')
    _initials(owner, "the owner's", 'nothing was saved')
    _initials(by, 'your', 'nothing was saved')
    if not isinstance(subs, list) or len(subs) > MAX_SUBMITTED or not all(isinstance(s, dict) for s in subs):
        raise PanelRefusal("The request carries no list of decisions, so nothing was saved.")
    folder = _folder(home, DECISIONS_DIR, make=True)
    lock = R.LocalLock(folder)
    lock.take()
    try:
        rows, newest, _problem, sources = listing(root, home, owner)
        labels = {s.scope: s.labels for s in sources}
        by_key = {r['content_key']: r for r in rows}
        now = datetime.now(R.AST).strftime(SIGNED_AT_FORMAT)
        bound = [s for s in subs if isinstance(s.get('key'), str) and KEY_RE.match(s['key']) and s['key'] in by_key]
        stale = len(subs) - len(bound)
        changed = sum(_apply_one(by_key[s['key']], s, labels.get(by_key[s['key']]['scope'], []), by, now)
                      for s in bound)
        if stale and not changed:
            raise PanelRefusal(f"{_stale_words(stale)}, so nothing was saved: List questionable records again "
                               "and decide them.", 409)
        stale_text = (f"{_stale_words(stale)} and {'was' if stale == 1 else 'were'} not saved: List "
                      "questionable records again and decide them.") if stale else ''
        counts = source_counts(rows, sources)
        decided = sum(c['decided'] for c in counts)
        answer = {'owner': owner, 'by': by, 'stale': stale, 'stale_text': stale_text, 'sources': counts,
                  'decided': decided, 'undecided': len(rows) - decided}
        if newest and not changed:
            return {**answer, 'file': newest, 'unchanged': True,
                    'message': f"No decision changed since {newest} was saved, so no new file was written."}
        return {**answer, 'file': _write_new(folder, owner, by, rows), 'signed': changed, 'unchanged': False}
    finally:
        lock.release()


# ---------------------------------------------------------------- build
def build_answer(root, home, body):
    """The answer of POST /api/build: one release per ticked source of the newest decisions file."""
    owner, scopes = body.get('owner'), body.get('scopes')
    _initials(owner, "the owner's", 'no release was built')
    if not isinstance(scopes, list) or not scopes or not all(isinstance(s, str) for s in scopes):
        raise PanelRefusal("Tick at least one source to build a release from, so a release can be built.")
    folder = _folder(home, DECISIONS_DIR)
    newest = newest_decisions(folder, owner)
    if not newest:
        raise PanelRefusal(f"No decisions of {owner}'s records are saved yet, so no release was built: Save "
                           "decisions first.")
    path = os.path.join(folder, newest)
    try:
        rows = Q.read_decisions(path)
        sources, _index = Q.gather_sources(root, owner)
    except Q.DecisionError as e:
        raise PanelRefusal(str(e)) from e
    homes = {s.scope: s.home for s in sources}
    unknown = [s for s in scopes if s not in homes]
    if unknown:
        raise PanelRefusal(f"{', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not a project of {owner} "
                           "or a training set, so no release was built.")
    _decided, undecided, problems = Q.decision_counts(rows)
    if undecided or problems:
        where = Counter(r['scope'] for r in undecided)
        raise PanelRefusal(f"{newest} has {len(undecided)} undecided and {len(problems)} invalid records ("
                           f"{', '.join(f'{n} in {s}' for s, n in sorted(where.items())) or 'none undecided'}), so "
                           "no release was built: decide every record, Save decisions, and build again.")
    _folder(home, RELEASES_DIR, make=True)
    built, refused = [], []
    for scope in scopes:
        try:
            s = Q.apply_decisions(path, homes[scope], out=os.path.join(home, RELEASES_DIR, Q.RELEASE_NAME.format(
                scope=scope, stamp=datetime.now(R.AST).strftime(STAMP_FORMAT))))
        except Q.DecisionError as e:
            refused.append({'scope': scope, 'error': str(e)})
            continue
        built.append({'scope': scope, 'release': os.path.basename(s['out']), 'images': s['images'],
                      'excluded': s['excluded'], 'negatives': s['negatives']})
    if not built:
        raise PanelRefusal(refused[0]['error'])
    return {'file': newest, 'built': built, 'refused': refused}


# ---------------------------------------------------------------- releases and freezes
def _classes(mapping):
    """[{code, name}] in class id order."""
    names = Q.species_names()
    return [{'code': c, 'name': names.get(c, '')} for c, _i in sorted(mapping.items(), key=lambda kv: kv[1])]


def release_view(folder):
    """One release folder as the panel lists it, or None when it is not a decided release."""
    try:
        rel = R.read_release(folder)
        with open(os.path.join(folder, 'class_map.json'), encoding='utf-8') as fh:
            mapping = json.load(fh)
    except (OSError, ValueError, R.ReleaseError):
        return None
    if not isinstance(rel, dict) or not isinstance(rel.get('built_from'), dict) or not isinstance(mapping, dict):
        return None
    return {'name': os.path.basename(folder), 'scope': rel['built_from'].get('scope', ''),
            'kind': rel['built_from'].get('kind', ''), 'published_at': rel.get('published_at', ''),
            'images': rel.get('n_images', 0), 'negatives': rel.get('n_empty', 0),
            'excluded': len(rel.get('excluded') or {}), 'decisions_sha256': rel.get('decisions_sha256', ''),
            'classes': _classes({c: i for c, i in mapping.items() if isinstance(i, int)})}


def freeze_view(path):
    """One freeze file as the panel lists it, or None when it is not a freeze."""
    try:
        fz = F.load_freeze(path)
    except F.FreezeError:
        return None
    names = Q.species_names()
    return {'name': os.path.basename(path), 'version': fz.get('version', ''), 'frozen_by': fz.get('frozen_by', ''),
            'frozen_at': fz.get('frozen_at', ''), 'images': len(fz.get('images') or []),
            'classes': [{'code': c.get('code', ''), 'name': names.get(c.get('code', ''), '')}
                        for c in fz.get('classes') or []],
            'releases': [os.path.basename(r.get('folder', '')) for r in fz.get('releases') or []],
            'supersedes': (fz.get('supersedes') or {}).get('version', '') if isinstance(fz.get('supersedes'), dict)
            else '', 'freeze_sha256': fz.get(F.HASH_FIELD, '')}


def releases_answer(home):
    """The answer of GET /api/releases: every release and freeze, newest first."""
    out = {'releases': [], 'freezes': [], 'home': home}
    rel_dir, fz_dir = _folder(home, RELEASES_DIR), _folder(home, FREEZES_DIR)
    if os.path.isdir(rel_dir):
        views = (release_view(os.path.join(rel_dir, n)) for n in os.listdir(rel_dir) if not n.startswith('.'))
        out['releases'] = sorted((v for v in views if v), key=lambda v: (v['published_at'], v['name']), reverse=True)
    if os.path.isdir(fz_dir):
        views = (freeze_view(os.path.join(fz_dir, n)) for n in os.listdir(fz_dir)
                 if n.endswith('.json') and not n.startswith('.'))
        out['freezes'] = sorted((v for v in views if v), key=lambda v: (v['frozen_at'], v['name']), reverse=True)
    return out


def freeze_answer(home, body):
    """The answer of POST /api/freeze: a freeze made from releases by name.

    With trial true the freeze is made and verified in a throwaway folder outside the freezes
    folder, shown, and removed: no file is kept and no version name is used. Otherwise the
    body must carry confirmed equal to version, the page's confirmed press, because a real
    freeze uses its version name for good.
    """
    names, classes, version = body.get('releases'), body.get('classes'), body.get('version')
    trial = body.get('trial') is True
    by, supersedes, manifest = body.get('by'), body.get('supersedes') or '', body.get('split_manifest') or ''
    _initials(by, 'your', 'nothing was frozen')
    if not isinstance(names, list) or not names:
        raise PanelRefusal("Tick at least one release to freeze, so a freeze can be made.")
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) for c in classes):
        raise PanelRefusal("Tick at least one thesis class, so a freeze can be made.")
    if not isinstance(version, str) or not F.VERSION_RE.match(version):
        raise PanelRefusal(f"The version {version!r} is not a plain version name (letters, digits, dots, dashes and "
                           "underscores, starting with a letter or digit, e.g. thesis-2027-01), so nothing was "
                           "frozen.")
    rel_dir = _folder(home, RELEASES_DIR)
    folders = [_child(rel_dir, n, 'release') for n in names]
    fz_dir = _folder(home, FREEZES_DIR, make=True)
    old = _child(fz_dir, supersedes, 'freeze') if supersedes else None
    if manifest and (not isinstance(manifest, str) or not os.path.isabs(manifest) or not os.path.isfile(manifest)):
        raise PanelRefusal(f"The split manifest {manifest!r} is not a file named by its full path, so nothing was "
                           "frozen.")
    if not trial and body.get('confirmed') != version:
        raise PanelRefusal(f"A freeze uses its version name {version} for good, so Make freeze asks to confirm it "
                           f"first, and nothing was frozen: press Make freeze and confirm {version}, or press Try "
                           "freeze to see the freeze without making it.")
    try:
        if trial:
            F.check_version(fz_dir, version, old)
            with tempfile.TemporaryDirectory(prefix='vega_trial_freeze_') as tmp:
                s = F.make_freeze(folders, os.path.join(tmp, FREEZE_NAME.format(version=version)), classes, version,
                                  by, split_manifest=manifest or None, supersedes=old)
        else:
            s = F.make_freeze(folders, os.path.join(fz_dir, FREEZE_NAME.format(version=version)), classes, version,
                              by, split_manifest=manifest or None, supersedes=old)
    except F.FreezeError as e:
        raise PanelRefusal(str(e)) from e
    return {'trial': trial, 'file': None if trial else os.path.basename(s['out']), 'version': version,
            'images': s['images'], 'splits': s['splits'], 'exclusions': s['exclusions'], 'not_asked': s['not_asked'],
            'holdout': s['holdout'], 'site_table': s['site_table'],
            'freeze_sha256': None if trial else s[F.HASH_FIELD]}


def verify_answer(home, name, expect):
    """The answer of GET /api/verify: whether a freeze still holds everything it names."""
    path = _child(_folder(home, FREEZES_DIR), name, 'freeze')
    if expect and not SHA_RE.match(expect):
        raise PanelRefusal(f"The cited hash {expect!r} is not 64 lower-case hexadecimal characters, so nothing was "
                           "verified.")
    res = F.verify_freeze(path, expect=expect or None)
    return {'freeze': name, 'images': res['images'], 'releases': res['releases'], 'problems': res['problems'],
            'ok': not res['problems']}


# ---------------------------------------------------------------- the blueprint
def make_blueprint(paths_provider):
    """The panel's routes, mounted by the main window under /release.

    Args:
        paths_provider: a callable returning {'projects_root', 'home'} (see
            the module docstring), read on every request.
    """
    bp = Blueprint('release_panel', __name__)

    def answer(fn):
        try:
            return jsonify(fn())
        except PanelRefusal as e:
            return jsonify({'error': str(e)}), e.status

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise PanelRefusal("The request carries no form, so nothing was done.")
        return data

    @bp.route('/api/records')
    def records():
        return answer(lambda: list_answer(*panel_paths(paths_provider), request.args.get('owner')))

    @bp.route('/api/decisions', methods=['POST'])
    def decisions():
        return answer(lambda: save_answer(*panel_paths(paths_provider), body()))

    @bp.route('/api/build', methods=['POST'])
    def build():
        return answer(lambda: build_answer(*panel_paths(paths_provider), body()))

    @bp.route('/api/releases')
    def releases():
        return answer(lambda: releases_answer(panel_paths(paths_provider)[1]))

    @bp.route('/api/freeze', methods=['POST'])
    def freeze():
        return answer(lambda: freeze_answer(panel_paths(paths_provider)[1], body()))

    @bp.route('/api/verify')
    def verify():
        return answer(lambda: verify_answer(panel_paths(paths_provider)[1], request.args.get('freeze'),
                                            request.args.get('expect') or ''))

    return bp
