#!/usr/bin/env python3
"""questionable_records.py: a documented decision for every questionable record.

Module:  reef_point_seg / questionable_records
Purpose: List every record of one annotator's projects and of the training
         sets that a person has to rule on before a release is built from
         them, each with its evidence, a disposition marked proposed and the
         reason for it, as a decisions file; then apply a decided
         decisions file to a NEW release folder, never to a project
         or a training set in place. Nothing scientific is decided here:
         every disposition the list step writes is a proposal, and the apply
         step refuses while any record of its source is undecided.
         Decisions are made in the Decide + Release panel of VEGA's main
         window, which writes each decisions file through write_decisions:
         every row carries a signature over its content key and its
         decision, so a decision edited by hand or moved to another row (a
         sheet whose decision columns alone were sorted) is refused, naming
         the row, and never carried into the next file.
Inputs:  list   --root     the inprocess folder (default: the module's own)
                --owner    the annotator's initials (two to four letters);
                           every training set under <root>/_composite is listed too
                --out      the decisions file to write (never overwritten)
                --carry    an earlier decisions file whose decisions are kept
                           for records whose evidence has not changed
                --predictions  an evaluation's predictions.json (repeatable;
                           default: every one under --root); the strongest
                           prediction of a row's labels orders the review and
                           fills model_hint, never a proposal
         status --decisions  a decisions file
         apply  --decisions  a decisions file saved in the Decide + Release panel
                --source   a project folder (run_*), its export folder, or a
                           training set folder under _composite
                --out      the new release folder (must not exist; never
                           inside the project or training set it is built from)
Outputs: list writes the decisions file (CSV, columns DECISION_FIELDS);
         status prints the counts and exits 1 while any record is undecided;
         apply writes <out>/all_images (links to the source pictures, never
         copies), all_labels, class_map.json, data.yaml, decisions.csv (the
         file applied, byte for byte) and release.json (the images Train
         reads, the excluded images with their reasons, the decisions
         file's hash and the source's hash). Step checkpoints go to stderr.
         Exit 0 on success, 1 when status finds undecided records, 2 when a
         step refuses.

The record kinds and the decisions each allows are in KINDS. A decision is
keep (the record goes into the release as it is), exclude (the image, or
for a label record that label's outlines, is left out), relabel (that
label's outlines train as relabel_to) or record_as_negative (the image
trains with no outline of that label; for an empty label file, a person
states the frame holds none of the asked labels).
"""
import argparse
import csv
import glob
import json
import hashlib
import importlib.util
import io
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import _export_release as R  # noqa: E402
import check_project_integrity as CPI  # noqa: E402
import run_snapshots_home as RSH  # noqa: E402
from _reefreview import negatives as NEG  # noqa: E402
from _superseded import SUPERSEDED_DIR_NAME  # noqa: E402

KEEP, EXCLUDE, RELABEL, NEGATIVE = 'keep', 'exclude', 'relabel', 'record_as_negative'
ACTIONS = (KEEP, EXCLUDE, RELABEL, NEGATIVE)
# Each kind: the decisions it allows, and whether it is about one label of
# an image (its label column names the label) or the whole image or source.
KINDS = {
    'source': ((KEEP, EXCLUDE), 'source'),
    'integrity': ((KEEP, EXCLUDE), 'source'),
    # keep would train the same empty file as record_as_negative, so it is not offered.
    'unrecorded_negative': ((EXCLUDE, NEGATIVE), 'image'),
    'unasked_label': ((KEEP, EXCLUDE, RELABEL), 'label'),
    'popup_class': ((KEEP, EXCLUDE, RELABEL), 'label'),
    'conflict': ((KEEP, EXCLUDE, NEGATIVE), 'label'),
    'pending_mask': ((KEEP, EXCLUDE), 'image'),
    'edited_after_export': ((KEEP, EXCLUDE), 'image'),
    'left_release': ((KEEP, EXCLUDE), 'image'),
    'test_project_in_set': ((KEEP, EXCLUDE), 'image'),
}
KIND_ORDER = list(KINDS)
# The one name of each kind and decision on every screen and in every sentence.
KIND_WORDS = {
    'source': 'Whole source',
    'integrity': 'Integrity finding',
    'unrecorded_negative': 'Empty frame with no recorded answer',
    'unasked_label': 'Label the source never asked for',
    'popup_class': 'Popup category trained as a class',
    'conflict': 'Outline and absent answer for one label',
    'pending_mask': 'Mask nobody accepted or rejected',
    'edited_after_export': 'Edited after its export',
    'left_release': 'Taken out of the release by an export',
    'test_project_in_set': 'Test project outline in a training set',
}
ACTION_WORDS = {KEEP: 'Keep', EXCLUDE: 'Exclude', RELABEL: 'Relabel', NEGATIVE: 'Record as negative'}
DECISION_FIELDS = ['record_id', 'scope', 'kind', 'image', 'label', 'label_name', 'evidence', 'model_hint', 'choices',
                   'proposed', 'reason', 'decision', 'relabel_to', 'decided_by', 'decided_at', 'note',
                   'content_key', 'signature']
# What a decision is about: the content key is a hash over these, written in
# the last column, so a row edited by hand or a sheet sorted on some columns
# only no longer matches its own key and is refused, naming the row.
KEY_FIELDS = ('record_id', 'scope', 'kind', 'image', 'label', 'evidence')
# The columns the list writes and a person never edits: each must equal the
# fresh list's for the same record when a release is built.
LISTED_FIELDS = ('scope', 'kind', 'image', 'label', 'evidence', 'choices', 'proposed', 'reason')
KEY_PREFIX = 'K-'
KEY_HEX = 16
PERSON_FIELDS = ('decision', 'relabel_to', 'decided_by', 'decided_at', 'note')
# The signature binds a row's decision to its record: a hash over the content
# key and the person's columns, written by write_decisions in the last column.
# It catches an edit or a sort that moves a decision; it is a checksum, not a
# proof of who decided, which decided_by and decided_at record.
SIGNED_FIELDS = ('content_key',) + PERSON_FIELDS
SIGNATURE_PREFIX = 'S-'
# What a code the platform species table does not name reads beside it.
UNNAMED = 'no name in the species table'
PROPOSED_PREFIX = 'proposed: '
# The label codes Step 5's category popup offers beside a project's own
# labels (scripts/TCRMPclip_segmentImages/src/app.py, POPUP_CATEGORY_CODES;
# a test holds the two equal).
POPUP_CATEGORY_CODES = ('SPO', 'MACA', 'GORG', 'TURF')
INITIALS_RE = re.compile(r'^[A-Z]{2,4}$')
# A signed time: a date and a time to the minute or second, then AST or an
# offset such as -04:00 or +0000 (2027-01-01 10:00 AST, 2027-01-01T10:00:00-04:00).
DECIDED_AT_RE = re.compile(r'^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(?::\d{2})?)\s*(AST|[+-]\d{2}:?\d{2})$')
MAX_OFFSET_HOURS = 14
TEST_NAME_RE = re.compile(r'test', re.IGNORECASE)
MAX_DECISIONS_BYTES = 50 * 1024 * 1024
COORD_PLACES = 5  # label coordinates are compared to five decimals (exports write six)
DECISIONS_COPY = 'decisions.csv'
# With no folder named, a release goes to <VEGA's data folder>/releases/<scope>_release_<stamp>.
RELEASES_SUBFOLDER = 'releases'
RELEASE_NAME = '{scope}_release_{stamp}'
COMPOSITE_DIRNAME = '_composite'
EXPORT_YOLO = os.path.join(SCRIPTS_DIR, 'TCRMPclip_editMasks', 'src', 'export_yolo.py')
EXIT_UNDECIDED, EXIT_REFUSED = 1, 2
# The platform species table: every code a person reads is written with its
# full name from it, such as PA (Porites astreoides).
SPECIES_TABLE = CPI.DEFAULT_VOCAB
_SPECIES_NAMES = {}
# Where the evaluation step keeps a model's predictions on a held-out split,
# beside the metrics.json that names its classes.
PREDICTION_GLOBS = (os.path.join('run_*', 'step7_evaluateModel', '*', 'val_run', 'predictions.json'),
                    os.path.join('_models', '_eval', '*', 'val_run', 'predictions.json'))
MAX_PREDICTION_BYTES = 512 * 1024 * 1024


class DecisionError(ValueError):
    """A step refused; the message is one sentence saying what and why."""


def _load_export_yolo():
    """export_yolo.py of Edit Masks by its path: the filter and line format
    every export uses, so a saved frame is turned into label lines the same way."""
    spec = importlib.util.spec_from_file_location('vega_export_yolo_for_records', EXPORT_YOLO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EY = _load_export_yolo()


# ---------------------------------------------------------------- names
def species_names():
    """{code: full name} from the platform species table, read once; {} when it cannot be read."""
    if not _SPECIES_NAMES:
        _header, rows, err = CPI.load_csv(SPECIES_TABLE)
        if not err:
            _SPECIES_NAMES.update({r['code'].strip(): r['name'].strip() for r in rows
                                   if (r.get('code') or '').strip() and (r.get('name') or '').strip()})
    return _SPECIES_NAMES


def named(code):
    """'PA (Porites astreoides)' for a code the species table names, 'GORG (no name in
    the species table)' for one it does not, and '' for no code."""
    if not code:
        return ''
    name = species_names().get(code)
    return f"{code} ({name or UNNAMED})"


def named_list(codes, empty='none'):
    """Codes with their names, comma separated, or empty when there are none."""
    return ', '.join(named(c) for c in codes) or empty


# ---------------------------------------------------------------- sources
class Source:
    """One project export or training set as Train reads it, read once.

    Attributes:
        scope: the project id (folder name without run_) or the set's name.
        kind: 'project' or 'set'.
        folder: the export folder or the set folder.
        home: the run folder or the set folder: no release is written inside it.
        labels: the labels the project asks for, or the set was built for.
        view: the release's TrainingView, or None when it cannot be read.
        error: why the source cannot be read, or ''.
        class_map: {code: class id}; segs: {stem: (file name, frame record)}.
    """

    def __init__(self, scope, kind, folder, home, labels, segs=None):
        self.scope, self.kind, self.folder, self.home = scope, kind, folder, home
        self.labels = sorted(set(labels))
        self.segs = segs or {}
        self.error = ''
        self.view = None
        self.class_map = {}
        try:
            self.view = R.training_view(folder)
            self.class_map = _read_class_map(self.view.root, folder)
        except (OSError, ValueError, R.ReleaseError) as e:
            self.error = str(e)
        self.is_test = bool(TEST_NAME_RE.search(scope))

    @property
    def names(self):
        """{image name: label file name} Train reads from this source."""
        if self.view is None:
            return {}
        if self.view.names is not None:
            return dict(self.view.names)
        return R.names_on_disk(self.view.root)

    @property
    def withdrawn(self):
        """{image name: (label file, picture, stamp)} of the frames an export took out of this project's release."""
        if not hasattr(self, '_withdrawn'):
            self._withdrawn = withdrawn_frames(self)
        return self._withdrawn

    def label_path(self, lbl):
        return os.path.join(self.view.label_dir, lbl)

    def image_path(self, name):
        return os.path.join(self.view.image_dir, name)

    def code_of(self, cid):
        """The label code of a class id, or '#<id>' for one the class map lacks."""
        for code, i in self.class_map.items():
            if i == cid:
                return code
        return f'#{cid}'


def withdrawn_frames(src):
    """{image name: (label file, picture, stamp)} of a project's frames an
    export took out of the release: not in the release now, their saved
    record kept and not scrapped, their picture on disk, and their last
    released label file set aside by the export under
    <export folder>/_superseded/<stamp>/all_labels/ (the newest stamp wins)."""
    holding = os.path.join(src.folder, SUPERSEDED_DIR_NAME)
    if src.kind != 'project' or src.view is None or not os.path.isdir(holding):
        return {}
    released = set(src.names)
    waiting = {stem: key for stem, (key, seg) in src.segs.items()
               if os.path.basename(key) not in released and not seg.get('scrapped')}
    out = {}
    for stamp in sorted(os.listdir(holding), reverse=True):
        labels_dir = os.path.join(holding, stamp, 'all_labels')
        if not waiting or not os.path.isdir(labels_dir) or os.path.islink(labels_dir):
            continue
        for stem, key in sorted(waiting.items()):
            label = os.path.join(labels_dir, stem + '.txt')
            if not os.path.isfile(label):
                continue
            name = os.path.basename(key)
            kept_link = os.path.join(holding, stamp, 'all_images', name)
            picture = os.path.realpath(kept_link) if os.path.lexists(kept_link) else \
                src.segs[stem][1].get('image_path_abs') or ''
            if picture and os.path.isfile(picture):
                out[name] = (label, picture, stamp)
            del waiting[stem]
    return out


def _read_class_map(*folders):
    """{code: class id} from the first class_map.json found in folders."""
    for folder in folders:
        path = os.path.join(folder, 'class_map.json')
        if os.path.isfile(path):
            cm, problems = CPI.read_class_map(path)
            if cm is None or problems:
                raise ValueError(f"{path} cannot be read: {'; '.join(problems) or 'not a class map'}")
            return {str(k): int(v) for k, v in cm.items()}
    raise ValueError(f"No class_map.json in {folders[0]}")


def _project_source(run_dir):
    """The Source of one run_* folder, or None for a training project."""
    p = CPI.Project(run_dir)
    if p.training:
        return None
    data, _err = p.segs
    segs = {}
    if isinstance(data, dict):
        segs = {CPI.stem_of(k): (k, v) for k, v in data.items() if isinstance(v, dict)}
    return Source(p.label, 'project', p.exp, p.folder, p.targets(), segs)


def _set_labels(set_dir):
    """The labels a training set was built for: composite.json's, else its class map's."""
    data, _err = CPI.load_json(os.path.join(set_dir, 'composite.json'))
    if isinstance(data, dict) and isinstance(data.get('labels'), list):
        return [str(c) for c in data['labels'] if str(c).strip()]
    try:
        return list(_read_class_map(set_dir))
    except ValueError:
        return []


def owner_matches(scope, owner):
    """True when the project id carries the owner's initials as one of its parts."""
    return bool(re.search(rf'(^|[_\-]){re.escape(owner)}($|[_\-])', scope))


def gather_sources(root, owner=None, only=None):
    """(sources, every project's frames by stem) under root.

    Args:
        root: the inprocess folder.
        owner: initials; the projects listed are those whose id carries them.
        only: one scope to list (an apply re-reading its source), or None.
    """
    projects, sets, index = [], [], {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if name.startswith(CPI.RUN_PREFIX) and os.path.isdir(path):
            src = _project_source(path)
            if src is None:
                continue
            for stem, (_fn, seg) in src.segs.items():
                index.setdefault(stem, []).append((src.scope, seg))
            projects.append(src)
    comp = os.path.join(root, COMPOSITE_DIRNAME)
    if os.path.isdir(comp):
        for name in sorted(os.listdir(comp)):
            path = os.path.join(comp, name)
            if os.path.isdir(path) and not name.startswith('.'):
                sets.append(Source(name, 'set', path, path, _set_labels(path)))
    if only is not None:
        chosen = [s for s in projects + sets if s.scope == only]
    else:
        chosen = [s for s in projects if owner and owner_matches(s.scope, owner)] + sets
    return chosen, index


def source_sha(src):
    """sha256 over what a release built from src reads: the release record,
    the class map, the saved frames and every named label file and picture link."""
    h = hashlib.sha256()

    def feed(tag, data):
        h.update(tag.encode() + b'\0' + (data if isinstance(data, bytes) else data.encode()) + b'\0')

    for tag, path in (('release', os.path.join(src.view.root, R.RELEASE_FILE)),
                      ('manifest', os.path.join(src.view.root, R.EXPORT_MANIFEST)),
                      ('composite', os.path.join(src.view.root, R.COMPOSITE_JSON)),
                      ('class_map', os.path.join(src.view.root, 'class_map.json')),
                      ('segmentations', os.path.join(src.folder, 'segmentations', 'segmentations.json'))):
        if os.path.isfile(path):
            feed(tag, _sha_file(path))
    for name, lbl in sorted(src.names.items()):
        feed('image', name + '\0' + os.path.realpath(src.image_path(name)))
        lp = src.label_path(lbl)
        feed('label', lbl + '\0' + (_sha_file(lp) if os.path.isfile(lp) else 'missing'))
    return h.hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- model predictions
class Hints:
    """The strongest prediction of each label on each image, over the
    evaluation predictions read: it orders the review and never decides it.

    Attributes:
        best: {image stem: {label code: (score, model run name)}}.
        read: the prediction files read; skipped: [(file, why)] for files left out.
    """

    def __init__(self):
        self.best, self.read, self.skipped = {}, [], []

    def add_file(self, path):
        """Read one predictions.json and the class names in ../metrics.json; a file
        that cannot be read is recorded in skipped and nothing of it is used."""
        try:
            names, detections = _read_predictions(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.skipped.append((path, str(e)))
            return
        run = os.path.basename(os.path.dirname(os.path.dirname(path)))
        offset = 1 if max((d['category_id'] for d in detections), default=0) == len(names) else 0
        for d in detections:
            code = names.get(d['category_id'] - offset)
            if code is None:
                continue
            per = self.best.setdefault(str(d['image_id']), {})
            if d['score'] > per.get(code, (-1.0, ''))[0]:
                per[code] = (d['score'], run)
        self.read.append(path)

    def for_row(self, image, codes):
        """(strongest score over codes or -1, the hint in words) for one image."""
        per = self.best.get(os.path.splitext(image)[0], {})
        found = sorted(((per[c][0], c, per[c][1]) for c in codes if c in per), reverse=True)
        if not found:
            return -1.0, ''
        return found[0][0], '; '.join(f"{named(c)} {sc:.2f} ({run})" for sc, c, run in found)


def _read_predictions(path):
    """({class index: code}, [detections]) of an evaluation predictions file.

    Raises:
        ValueError: too large, not a list of detections, or no class names beside it.
    """
    if os.path.getsize(path) > MAX_PREDICTION_BYTES:
        raise ValueError(f"larger than {MAX_PREDICTION_BYTES} bytes")
    metrics = os.path.join(os.path.dirname(os.path.dirname(path)), 'metrics.json')
    with open(metrics, encoding='utf-8') as fh:
        raw = json.load(fh)['metrics']['class_names']
    names = {int(k): str(v) for k, v in (raw.items() if isinstance(raw, dict) else enumerate(raw))}
    with open(path, encoding='utf-8') as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError('not a list of detections')
    out = [d for d in data if isinstance(d, dict) and isinstance(d.get('category_id'), int)
           and isinstance(d.get('score'), (int, float)) and d.get('image_id') is not None]
    if max((d['category_id'] for d in out), default=0) > len(names):
        raise ValueError('a category beyond the class names of its metrics.json')
    return names, out


def find_predictions(root):
    """Every evaluation predictions.json under root, sorted."""
    return sorted(p for pattern in PREDICTION_GLOBS for p in glob.glob(os.path.join(root, pattern)))


def read_hints(paths):
    """Hints over the given prediction files."""
    hints = Hints()
    for path in paths:
        hints.add_file(path)
    return hints


# ---------------------------------------------------------------- label lines
def read_lines(path):
    """[(class id, coordinate tuple)] of one YOLO label file; a line that
    does not parse reads as class -1 so it is never silently dropped."""
    out = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            try:
                out.append((int(parts[0]), tuple(round(float(v), COORD_PLACES) for v in parts[1:])))
            except ValueError:
                out.append((-1, tuple()))
    return out


def lines_now(seg, class_map):
    """The label lines an export would write for a saved frame now, in the
    form read_lines gives, or None when one of its labels has no class:
    accepted, labelled masks not waiting for an expert, one line per mask
    with its parts joined (export_yolo.export_batch's filter and format)."""
    out = []
    for m in seg.get('masks') or []:
        if not isinstance(m, dict) or m.get('status') != NEG.ACCEPTED or m.get('review'):
            continue
        code = m.get('species') or ''
        if not code or code == NEG.REVIEW_SPECIES:
            continue
        if code not in class_map:
            return None
        joined = EY.join_polygons(m.get('polygon_norm', []))
        if len(joined) >= 6:
            out.append((class_map[code], tuple(round(float(v), COORD_PLACES) for v in joined)))
    return out


# ---------------------------------------------------------------- rows
def make_row(src, kind, image, label, evidence, action, reason, key=''):
    """One decisions-file row with a stable id and an empty decision."""
    seed = '\0'.join((src.scope, kind, image, label, key))
    row = {f: '' for f in DECISION_FIELDS}
    row.update({'record_id': 'Q-' + hashlib.sha1(seed.encode()).hexdigest()[:12], 'scope': src.scope,
                'kind': kind, 'image': image, 'label': label, 'label_name': species_names().get(label, ''),
                'evidence': evidence,
                'choices': ', '.join(KINDS[kind][0]), 'proposed': PROPOSED_PREFIX + action, 'reason': reason})
    return row


def content_key(row):
    """The key binding a row's decision to its record id, kind, image, label and evidence."""
    seed = '\0'.join(str(row.get(f) or '') for f in KEY_FIELDS)
    return KEY_PREFIX + hashlib.sha256(seed.encode('utf-8')).hexdigest()[:KEY_HEX]


def signature(row):
    """The signature over a row's content key and its decision, relabel, initials, time and note."""
    seed = '\0'.join(str(row.get(f) or '') for f in SIGNED_FIELDS)
    return SIGNATURE_PREFIX + hashlib.sha256(seed.encode('utf-8')).hexdigest()[:KEY_HEX]


def signature_holds(row):
    """True when a row read from a file carries the signature of its own key and decision."""
    return bool(row.get('signature')) and row.get('signature') == signature(row)


def _plural(n, noun):
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _answers(seg, labels):
    """The saved answer of each label, in words."""
    outcomes = seg.get('label_outcomes') if isinstance(seg.get('label_outcomes'), dict) else {}
    parts = []
    for code in labels:
        rec = outcomes.get(code) if isinstance(outcomes.get(code), dict) else {}
        if not rec:
            parts.append(f"{named(code)} not answered")
        else:
            parts.append(f"{named(code)} {rec.get('outcome') or 'no outcome'} by {rec.get('reviewer') or 'nobody'} "
                         f"at {rec.get('at') or 'no time'}")
    return '; '.join(parts) or 'no labels asked'


def source_row(src, sha):
    """The row that pins the source as it stood when listed."""
    if src.error:
        return make_row(src, 'source', '', '', f"{src.kind} {src.folder} cannot be read: {src.error}",
                        EXCLUDE, 'A release cannot be built from a source that does not read; '
                        'fix it and list again.')
    names = src.names
    empty = sum(1 for lbl in names.values() if os.path.isfile(src.label_path(lbl))
                and os.path.getsize(src.label_path(lbl)) == 0)
    evidence = (f"{src.kind} {src.folder}: {_plural(len(names), 'image')} ({empty} with an empty label file) "
                f"read from its {src.view.source}; labels {named_list(src.labels)}; class map "
                f"{', '.join(f'{named(c)} as class {i}' for c, i in sorted(src.class_map.items(), key=lambda kv: kv[1]))}; "
                f"sha256 {sha}.")
    if src.is_test:
        return make_row(src, 'source', '', '', evidence, EXCLUDE,
                        'Its name marks it as a test: it was made to try the tool, not to annotate for the record.')
    return make_row(src, 'source', '', '', evidence, KEEP,
                    'A release built from it carries its images unless a record below leaves them out.')


def integrity_rows(src, findings):
    """One row per WARN or FAIL the integrity checker reports for the source."""
    want = src.scope if src.kind == 'project' else f'{COMPOSITE_DIRNAME}/{src.scope}'
    rows = []
    for f in findings:
        if f.project != want or f.level not in (CPI.WARN, CPI.FAIL):
            continue
        evidence = f"{f.rule} {f.level}: {f.message} ({f.path})"
        if f.level == CPI.FAIL:
            action, reason = EXCLUDE, ('The integrity checker fails this source, so a release built from it '
                                       'would carry the failure; fix it and list again, or keep it knowingly.')
        else:
            action, reason = KEEP, 'A warning, not a failure: the release can be built with it on record.'
        rows.append(make_row(src, 'integrity', '', '', evidence, action, reason, key=f.rule + f.message))
    return rows


def negative_row(src, name, lbl, frames):
    """The row for an image that trains as a negative nobody recorded, or None.

    Args:
        frames: [(project id, frame record)] holding this image's saved work.
    """
    labels = src.labels
    if any(NEG.export_status(seg, labels) == NEG.CONFIRMED_NEGATIVE for _pid, seg in frames):
        return None
    if not frames:
        return make_row(src, 'unrecorded_negative', name, '',
                        f"The label file {lbl} is empty, so {name} trains as a negative for "
                        f"{named_list(labels, 'every class')}; no project holds a saved record of it.",
                        EXCLUDE, 'Nobody recorded what is on this frame, so it cannot teach that the '
                                 'asked labels are absent.')
    said = '; '.join(f"{pid}: {NEG.export_status(seg, labels)}, reviewed {'yes' if seg.get('reviewed') else 'no'}, "
                     f"{_answers(seg, labels)}" for pid, seg in frames)
    evidence = (f"The label file {lbl} is empty, so {name} trains as a negative for "
                f"{named_list(labels, 'every class')}, but no saved record confirms it ({said}).")
    unflagged = [seg for _pid, seg in frames
                 if NEG.labels_confirmed_absent({**seg, 'reviewed': True}, labels)]
    if unflagged:
        who = ', '.join(sorted({str(((s.get('label_outcomes') or {}).get(c) or {}).get('reviewer'))
                                for s in unflagged for c in labels}))
        return make_row(src, 'unrecorded_negative', name, '', evidence, NEGATIVE,
                        f"{who} recorded every asked label absent with initials and a time, but the frame was "
                        "never marked reviewed; recording it as a negative states a person looked at the whole frame.")
    return make_row(src, 'unrecorded_negative', name, '', evidence, EXCLUDE,
                    'Nobody recorded every asked label absent on this frame with initials and a time, so '
                    'training it as a negative would teach the model that any coral on it is background.')


def _saved_codes(seg):
    """Counter of the accepted, labelled saved masks of a frame by label code."""
    return Counter(m.get('species') for m in (seg or {}).get('masks') or []
                   if isinstance(m, dict) and m.get('status') == NEG.ACCEPTED and not m.get('review')
                   and m.get('species') and m.get('species') != NEG.REVIEW_SPECIES)


def label_rows(src, name, lines, seg):
    """Rows for the outlines of a label the source does not ask for, or of a
    Step 5 popup category, that the image's label file trains or that its
    saved record holds accepted (the next export trains those)."""
    rows = []
    counts = Counter(src.code_of(cid) for cid, _c in lines)
    saved_codes = _saved_codes(seg)
    for code in sorted(set(counts) | set(saved_codes)):
        if code in src.labels:
            continue
        n, saved = counts[code], saved_codes[code]
        cid = src.class_map.get(code, 'none yet')
        where = f"{name}'s label file trains {_plural(n, 'outline')} of {named(code)} (class {cid})"
        if code in POPUP_CATEGORY_CODES:
            rows.append(make_row(src, 'popup_class', name, code,
                                 f"{where}, a category of Step 5's popup, as a class of its own; the saved record "
                                 f"holds {saved} accepted {named(code)} outline(s).", EXCLUDE,
                                 "A popup category marks a region as none of the asked labels; trained as a class it "
                                 "was never looked for on every frame. Excluding drops these lines; an image left "
                                 "with no other outline is excluded whole."))
        else:
            rows.append(make_row(src, 'unasked_label', name, code,
                                 f"{where}, a label this {src.kind} does not ask for (it asks for "
                                 f"{named_list(src.labels)}); the saved record holds {saved} accepted "
                                 f"{named(code)} outline(s).", EXCLUDE,
                                 f"Only {named_list(src.labels, 'the asked labels')} were looked for on every frame, "
                                 f"so {named(code)} on the frames where nobody outlined it would be background. "
                                 "Excluding drops these lines; an image left with no other outline is excluded whole."))
    return rows


def frame_rows(src, name, lines, seg):
    """Rows a project's saved frame raises against its released label file:
    an outline beside an absent answer, a mask nobody decided, an edit made
    after the export."""
    rows = []
    outcomes = seg.get('label_outcomes') if isinstance(seg.get('label_outcomes'), dict) else {}
    for code in sorted({src.code_of(cid) for cid, _c in lines}):
        rec = outcomes.get(code) if isinstance(outcomes.get(code), dict) else {}
        if rec.get('outcome') == NEG.ABSENT_OUTCOME:
            n = sum(1 for cid, _c in lines if src.code_of(cid) == code)
            rows.append(make_row(src, 'conflict', name, code,
                                 f"{name} trains {_plural(n, 'outline')} of {named(code)} and its saved record also "
                                 f"answers {named(code)} absent (by {rec.get('reviewer') or 'nobody'} at "
                                 f"{rec.get('at') or 'no time'}).",
                                 EXCLUDE, f"The record says both that {named(code)} is here and that it is absent; "
                                          "until a person looks again the image teaches neither."))
    masks = [m for m in seg.get('masks') or [] if isinstance(m, dict)]
    open_ = [m for m in masks if m.get('status') not in (NEG.ACCEPTED, NEG.REJECTED) and not m.get('review')]
    expert = [m for m in masks if m.get('review') or m.get('species') == NEG.REVIEW_SPECIES]
    if open_ or expert:
        rows.append(make_row(src, 'pending_mask', name, '',
                             f"{name} is in the training set with {_plural(len(open_), 'mask')} nobody accepted or "
                             f"rejected and {len(expert)} waiting for an expert.", EXCLUDE,
                             'An undecided region trains as background; excluding keeps the release to frames a '
                             'person finished.'))
    now = lines_now(seg, src.class_map)
    if now is None or sorted(now) != sorted(lines):
        rows.append(make_row(src, 'edited_after_export', name, '',
                             f"The saved outlines of {name} give "
                             f"{'a label with no class' if now is None else _plural(len(now), 'line')}, its released "
                             f"label file holds {_plural(len(lines), 'line')} that differ: it was edited after its "
                             "export.", EXCLUDE,
                             'The release no longer matches the saved work: export the frame again from Edit Masks '
                             'and list again, or keep the exported version knowingly.'))
    return rows


def left_release_row(src, name, label, seg):
    """The row for a frame an export took out of the release with its question open."""
    lines = read_lines(label)
    status = NEG.export_status(seg, src.labels)
    held = _plural(len(lines), 'outline') if lines else 'no outline, an empty label file'
    now = NEG.REASON_SHORT.get(status, f"reading {status.replace('_', ' ')}")
    evidence = (f"{name} left the release: an export took it out and set its last released label file aside as "
                f"{os.path.relpath(label, src.folder)} ({held}, sha256 {_sha_file(label)[:16]}); its saved record "
                f"is a frame {now}; {_answers(seg, src.labels)}.")
    return make_row(src, 'left_release', name, '', evidence, EXCLUDE,
                    f"{NEG.REASON_TEXT.get(status, 'Its saved record no longer exports as it was released.')} Settle "
                    "it in Edit Masks and export again, or keep it to carry its last released label file into "
                    "this release knowingly.")


def set_member_rows(src, name, manifest):
    """The row for a set image whose outlines come from a project named as a test, or none."""
    stem = os.path.splitext(name)[0]
    tests = sorted({pid for pid in manifest.get(stem, ()) if TEST_NAME_RE.search(pid)})
    if not tests:
        return []
    n = sum(1 for pid in manifest[stem] if pid in tests)
    return [make_row(src, 'test_project_in_set', name, '',
                     f"{_plural(n, 'outline')} of {name} in this set {'comes' if n == 1 else 'come'} from "
                     f"{', '.join(tests)}, {'a project whose name marks' if len(tests) == 1 else 'projects whose names mark'} "
                     "it as a test.", EXCLUDE,
                     'A test project was made to try the tool, not to annotate for the record.')]


def _set_manifest(src):
    """{stem: [project id per outline]} from the set's composite_manifest.csv."""
    out = {}
    path = os.path.join(src.view.root, R.COMPOSITE_MANIFEST)
    if not os.path.isfile(path):
        return out
    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row.get('basename') or '', []).append(row.get('project_id') or '')
    return out


# ---------------------------------------------------------------- list
def source_records(src, index, findings):
    """Every row of one source: its source row, the checker's findings, then its images."""
    if src.error:
        return [source_row(src, '')]
    rows = [source_row(src, source_sha(src))] + integrity_rows(src, findings)
    manifest = _set_manifest(src) if src.kind == 'set' else {}
    for name, lbl in sorted(src.names.items()):
        path = src.label_path(lbl)
        lines = read_lines(path) if os.path.isfile(path) else []
        stem = os.path.splitext(name)[0]
        if src.kind == 'project':
            seg = (src.segs.get(stem) or (None, None))[1]
            frames = [(src.scope, seg)] if seg is not None else []
        else:
            seg, frames = None, index.get(stem, [])
        if not lines:
            row = negative_row(src, name, lbl, frames)
            rows += [row] if row else []
        rows += label_rows(src, name, lines, seg)
        if seg is not None:
            rows += frame_rows(src, name, lines, seg)
        rows += set_member_rows(src, name, manifest)
    for name, (label, _picture, _stamp) in sorted(src.withdrawn.items()):
        seg = src.segs[os.path.splitext(name)[0]][1]
        rows.append(left_release_row(src, name, label, seg))
        rows += label_rows(src, name, read_lines(label), seg)
    return rows


def run_integrity(root):
    """The integrity checker's findings over root (it reads only)."""
    return CPI.run_checks(CPI.Config(root=root)).findings


def list_records(root, owner=None, only=None, findings=None, hints=None):
    """Every questionable record of the owner's projects and of every training set.

    Args:
        root: the inprocess folder.
        owner: the annotator's initials (two to four letters); ignored with only.
        only: list this one scope (a project id or a set name) and nothing else.
        findings: the integrity checker's findings, or None to run it.
        hints: Hints from model predictions, or None to read every evaluation's
            predictions under root (find_predictions).

    Returns:
        Rows (dicts with DECISION_FIELDS), sorted by scope and kind, then by the
        strongest prediction of the row's labels on its image (highest first, so
        a likely missed colony is looked at first), then image and label. The
        prediction orders the review and fills model_hint; it never changes a
        proposal or the evidence.

    Raises:
        DecisionError: root is not a folder, or owner is not initials.
    """
    if not os.path.isdir(root):
        raise DecisionError(f"The projects folder {root} is not a folder, so nothing was listed.")
    if only is None and not (isinstance(owner, str) and INITIALS_RE.match(owner)):
        raise DecisionError(f"The owner {owner!r} is not two to four capital letters, so nothing was listed.")
    sources, index = gather_sources(root, owner, only)
    findings = run_integrity(root) if findings is None else findings
    hints = read_hints(find_predictions(root)) if hints is None else hints
    rows, seen, order = [], Counter(), {}
    for src in sources:
        for row in source_records(src, index, findings):
            seen[row['record_id']] += 1
            if seen[row['record_id']] > 1:
                row['record_id'] += f"-{seen[row['record_id']]}"
            codes = [row['label']] if row['label'] else src.labels
            score, row['model_hint'] = hints.for_row(row['image'], codes) if row['image'] else (-1.0, '')
            order[row['record_id']] = -score
            row['content_key'] = content_key(row)
            rows.append(row)
    return sorted(rows, key=lambda r: (r['scope'], KIND_ORDER.index(r['kind']), order[r['record_id']],
                                       r['image'], r['label'], r['record_id']))


def carry_decisions(new_rows, old_rows):
    """new_rows with a person's decision copied from old_rows wherever the
    content key (record id, kind, image, label and evidence) is unchanged and
    the old row still matches its own key and signature; a changed record, and
    a row whose decision was edited or moved since it was saved, start undecided."""
    old = {r.get('content_key'): r for r in old_rows
           if r.get('content_key') == content_key(r) and signature_holds(r)}
    out = []
    for row in new_rows:
        row = dict(row)
        prev = old.get(row['content_key'])
        if prev is not None:
            row.update({f: prev.get(f, '') or '' for f in PERSON_FIELDS})
        out.append(row)
    return out


# ---------------------------------------------------------------- the decisions file
def write_decisions(path, rows):
    """Write rows as a new decisions file, each signed (signature); an existing file is never overwritten.

    Raises:
        DecisionError: the file exists or cannot be written.
    """
    path = os.path.abspath(path)
    if os.path.lexists(path):
        raise DecisionError(f"The decisions file {path} already exists, so it was left as it is: "
                            "name a new file and carry its decisions into it.")
    folder = os.path.dirname(path)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=DECISION_FIELDS, lineterminator='\n', extrasaction='ignore')
    w.writeheader()
    w.writerows({**r, 'signature': signature(r)} for r in rows)
    try:
        fd, tmp = tempfile.mkstemp(prefix='.decisions-', suffix='.part', dir=folder)
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as fh:
            fh.write(buf.getvalue())
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        finally:
            os.unlink(tmp)
    except FileExistsError as e:
        raise DecisionError(f"The decisions file {path} already exists, so it was left as it is.") from e
    except OSError as e:
        raise DecisionError(f"The decisions file {path} could not be written ({e}).") from e
    return path


def _read_decisions(path):
    """(rows, the file's bytes) of a decisions file.

    Raises:
        DecisionError: missing, too large, or not a decisions file (parse_decisions).
    """
    try:
        size = os.path.getsize(path)
        if size > MAX_DECISIONS_BYTES:
            raise DecisionError(f"The decisions file {path} is {size} bytes, more than "
                                f"{MAX_DECISIONS_BYTES}, so it was not read.")
        with open(path, 'rb') as fh:
            data = fh.read()
    except DecisionError:
        raise
    except OSError as e:
        raise DecisionError(f"The decisions file {path} cannot be read ({e}).") from e
    return parse_decisions(data, path), data


def parse_decisions(data, path):
    """The rows of a decisions file's bytes (path names it in a refusal).

    Raises:
        DecisionError: not UTF-8 CSV, missing a column, naming no record, or
            naming a record twice.
    """
    try:
        text = data.decode('utf-8-sig')
        if '\0' in text:
            raise ValueError('it holds a NUL byte')
        reader = csv.DictReader(io.StringIO(text, newline=''))
        rows = [dict(r) for r in reader]
        header = reader.fieldnames or []
    except (UnicodeDecodeError, csv.Error, ValueError) as e:
        raise DecisionError(f"The decisions file {path} cannot be read as UTF-8 CSV ({e}).") from e
    missing = [f for f in DECISION_FIELDS if f not in header]
    if missing and any(';' in h for h in header):
        raise DecisionError(f"The decisions file {path} was saved with semicolons between its columns, so it "
                            "cannot be read: save it again as comma-separated CSV (CSV UTF-8) and build again.")
    if missing:
        raise DecisionError(f"The decisions file {path} lacks the column(s) {', '.join(missing)}: "
                            "list the records again to make a complete one.")
    if not rows:
        raise DecisionError(f"The decisions file {path} names no record: list the records again to make one.")
    ids = Counter(r.get('record_id') or '' for r in rows)
    twice = sorted(i for i, n in ids.items() if n > 1 or not i)
    if twice:
        raise DecisionError(f"The decisions file {path} names a record id twice or leaves one blank: "
                            f"{', '.join(twice[:5]) or '(blank)'}.")
    for r in rows:
        for f in DECISION_FIELDS:
            r[f] = (r.get(f) or '').strip()
    return rows


def read_decisions(path):
    """The rows of a decisions file (see _read_decisions)."""
    return _read_decisions(path)[0]


def signed_time(text):
    """The datetime a decided_at cell names, or None when it is not a real
    calendar date and time with AST or an offset."""
    m = DECIDED_AT_RE.match(text or '')
    if not m:
        return None
    day, clock, zone = m.groups()
    try:
        when = datetime.strptime(f"{day} {clock}", '%Y-%m-%d %H:%M:%S' if clock.count(':') == 2 else '%Y-%m-%d %H:%M')
    except ValueError:
        return None
    if zone == 'AST':
        return when.replace(tzinfo=R.AST)
    sign = -1 if zone[0] == '-' else 1
    hours, minutes = int(zone[1:3]), int(zone[-2:])
    if hours > MAX_OFFSET_HOURS or minutes >= 60:
        return None
    return when.replace(tzinfo=timezone(sign * timedelta(hours=hours, minutes=minutes)))


def row_problem(row, known_codes=None):
    """Why one row's decision cannot be applied, '' when it is decided and valid,
    or None when it is undecided."""
    kind, decision = row['kind'], row['decision']
    if not decision:
        return None
    where = f"{row['record_id']} ({row['kind']} {row['image'] or row['scope']} {named(row['label'])})".replace(' )', ')')
    if kind not in KINDS:
        return f"{where} is of an unknown kind"
    allowed = KINDS[kind][0]
    if decision not in allowed:
        return f"{where} reads {decision}, which this kind does not allow (it allows {', '.join(allowed)})"
    if decision == RELABEL:
        target = row['relabel_to']
        if not target:
            return f"{where} reads relabel with no relabel_to"
        if known_codes is not None and target not in known_codes:
            return (f"{where} reads relabel to {named(target)}, which is not one of its source's labels "
                    f"({named_list(sorted(known_codes))})")
    if not INITIALS_RE.match(row['decided_by']) or signed_time(row['decided_at']) is None:
        return (f"{where} is not signed: decided_by takes two to four capital letters and decided_at a real date "
                "and time with its zone, such as 2027-01-01 10:00 AST")
    return ''


def decision_counts(rows):
    """(decided, undecided rows, [problems]) over every row."""
    undecided, problems, decided = [], [], 0
    for i, r in enumerate(rows):
        if r.get('content_key') != content_key(r):
            problems.append(f"{_row_name(r, i + 2)} no longer matches the record it was listed as")
            continue
        if not signature_holds(r):
            problems.append(f"{_row_name(r, i + 2)} carries a decision that was not saved with it")
            continue
        p = row_problem(r)
        if p is None:
            undecided.append(r)
        elif p:
            problems.append(p)
        else:
            decided += 1
    return decided, undecided, problems


# ---------------------------------------------------------------- apply
def resolve_source(path):
    """(inprocess root, Source) of a project folder, its export folder or a training set.

    Raises:
        DecisionError: the path is none of these.
    """
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        raise DecisionError(f"The source {path} is not a folder, so no release was built.")
    base, parent = os.path.basename(path), os.path.dirname(path)
    if base == CPI.EXPORT_DIR_NAME and os.path.basename(parent).startswith(CPI.RUN_PREFIX):
        path, base, parent = parent, os.path.basename(parent), os.path.dirname(parent)
    if base.startswith(CPI.RUN_PREFIX) and os.path.isdir(os.path.join(path, CPI.EXPORT_DIR_NAME)):
        src = _project_source(path)
        if src is None:
            raise DecisionError(f"The source {path} is a training project: apply to the training set it reads.")
        return parent, src
    if os.path.basename(parent) == COMPOSITE_DIRNAME:
        return os.path.dirname(parent), Source(base, 'set', path, path, _set_labels(path))
    raise DecisionError(f"The source {path} is not a project, its export folder, or a training set "
                        f"under {COMPOSITE_DIRNAME}, so no release was built.")


def default_release_folder(scope):
    """<the release home>/releases/<scope>_release_<YYYYMMDD-HHMMSS>, its parent made; the release
    home is paths.decisions_releases_dir, else VEGA's folder of the data home (RSH.release_home).

    Raises:
        DecisionError: the data home cannot be read or the folder cannot be made.
    """
    try:
        parent = RSH.release_home() / RELEASES_SUBFOLDER
        RSH.ensure_folder(parent)
    except RSH.HomeError as e:
        raise DecisionError(f"No release folder was named and the default one cannot be used ({e}), "
                            "so nothing was written.") from e
    stamp = datetime.now(R.AST).strftime('%Y%m%d-%H%M%S')
    return str(parent / RELEASE_NAME.format(scope=scope, stamp=stamp))


def _check_out(out, src, root):
    """Refuse an output folder that exists, has no parent, or sits inside the
    projects folder (any person's project, the training sets folder, or the
    folder itself, where VEGA would read it as a source) or inside the source."""
    real_root = os.path.realpath(root)
    real_out = os.path.realpath(out)
    if real_out == real_root or real_out.startswith(real_root + os.sep):
        raise DecisionError(f"The release folder {out} is inside the projects folder {root}, where VEGA reads "
                            "every project and training set, so nothing was written: name a folder outside it, "
                            "or leave the folder blank to use VEGA's releases folder.")
    if os.path.lexists(out):
        raise DecisionError(f"The release folder {out} already exists, so nothing was written: name a new one.")
    if not os.path.isdir(os.path.dirname(out)):
        raise DecisionError(f"The folder {os.path.dirname(out)} does not exist, so nothing was written.")
    home = os.path.realpath(src.home)
    real = os.path.realpath(out)
    if real == home or real.startswith(home + os.sep):
        raise DecisionError(f"The release folder {out} is inside the project or training set {src.home} it is "
                            "built from, which is never written: name a folder outside it.")


def _check_decided(rows, src, path):
    """Refuse while any record is undecided or any decision cannot be applied."""
    decided, undecided, problems = decision_counts(rows)
    if undecided:
        eg = ', '.join(f"{r['record_id']} ({KIND_WORDS.get(r['kind'], r['kind'])}, {r['image'] or r['scope']})"
                       for r in undecided[:5])
        raise DecisionError(f"{_plural(len(undecided), 'record')} of {path} {'is' if len(undecided) == 1 else 'are'} "
                            f"undecided, so no release was built: {eg}. Decide each in the Decide + Release panel, "
                            "save, and build again.")
    codes = set(src.class_map) | set(src.labels)
    problems += [p for r in rows if r['scope'] == src.scope for p in [row_problem(r, codes)] if p]
    if problems:
        raise DecisionError(f"{_plural(len(problems), 'decision')} of {path} cannot be applied, so no release "
                            f"was built: {'; '.join(sorted(set(problems))[:5])}.")
    if not any(r['scope'] == src.scope and r['kind'] == 'source' for r in rows):
        raise DecisionError(f"{path} does not list {src.scope}, so no release was built: list it first.")


def _row_name(row, number):
    """'row N (record Q-..., kind image label)' as a spreadsheet numbers it."""
    what = ', '.join(p for p in (KIND_WORDS.get(row.get('kind'), row.get('kind')), row.get('image') or row.get('scope'),
                                 named(row.get('label') or '')) if p)
    return f"row {number} (record {row.get('record_id') or 'with no id'}, {what})"


def _check_bound(rows, path):
    """Refuse when a row no longer matches its own content key: its record id,
    kind, image, label or evidence was edited, or the sheet was sorted on
    some columns only, so its decision may belong to another record."""
    for i, r in enumerate(rows):
        if r['content_key'] != content_key(r):
            raise DecisionError(f"In {path}, {_row_name(r, i + 2)} no longer matches the record "
                                "it was listed as: its record id, kind, image, label or evidence was edited, or the sheet "
                                "was sorted on some of its columns only, so no release was built. List the records "
                                "again carrying the earlier file's decisions, or sort every column together.")
        if not signature_holds(r):
            raise DecisionError(f"In {path}, {_row_name(r, i + 2)} carries a decision that was not saved with it: "
                                "its decision, relabel label, initials, time or note was edited, or the decision "
                                "columns were sorted apart from the rest of the sheet, so no release was built. "
                                "Decide it again in the Decide + Release panel, save, and build again.")


def _check_unchanged(rows, src, root):
    """Refuse when the source's records today differ from those the file decided."""
    now = {r['record_id']: r for r in list_records(root, only=src.scope, hints=Hints())}
    numbers = {r['record_id']: i + 2 for i, r in enumerate(rows)}
    then = {r['record_id']: r for r in rows if r['scope'] == src.scope}
    new = sorted(set(now) - set(then))
    gone = sorted(set(then) - set(now))
    changed = sorted(i for i in set(now) & set(then) if any(now[i][f] != then[i][f] for f in LISTED_FIELDS))
    if new or gone or changed:
        named = [_row_name(then[i], numbers[i]) for i in changed + gone] + [f"record {i} (new)" for i in new]
        raise DecisionError(f"The {src.kind} {src.scope} changed since the list was made ({len(new)} records new, "
                            f"{len(changed)} changed, {len(gone)} gone: {'; '.join(named[:5])}), so no release was "
                            "built: list it again carrying this file's decisions, decide the rest and build again.")


def _check_not_excluded(rows, src):
    """Refuse when the decisions leave the whole source out."""
    out = [r for r in rows if r['scope'] == src.scope and r['kind'] in ('source', 'integrity')
           and r['decision'] == EXCLUDE]
    if out:
        raise DecisionError(f"The decisions exclude the {src.kind} {src.scope} itself ({out[0]['kind']}: "
                            f"{out[0]['evidence'][:160]}), so no release was built from it.")


def _decisions_by_image(rows, scope):
    """({image: [image rows]}, {(image, label): [label rows]}) of one scope."""
    images, labels = {}, {}
    for r in rows:
        if r['scope'] != scope or KINDS[r['kind']][1] == 'source':
            continue
        if KINDS[r['kind']][1] == 'label':
            labels.setdefault((r['image'], r['label']), []).append(r)
        else:
            images.setdefault(r['image'], []).append(r)
    return images, labels


def _why(r):
    return (f"{r['kind']}{' ' + named(r['label']) if r['label'] else ''}: {r['decision']} by {r['decided_by']} at "
            f"{r['decided_at']}{' (' + r['note'] + ')' if r['note'] else ''}")


def decide_image(src, name, lines, image_rows, label_rows_, class_map):
    """(new lines, reason the image is excluded or '') for one image under its decisions."""
    for r in image_rows:
        if r['decision'] == EXCLUDE:
            return None, _why(r)
    for rs in (rs for (image, _code), rs in label_rows_.items() if image == name):
        for r in rs:
            if r['kind'] == 'conflict' and r['decision'] == EXCLUDE:
                return None, _why(r)
    image_negative = any(r['decision'] == NEGATIVE for r in image_rows)
    out, dropped, absent = [], [], set()
    for cid, coords in lines:
        acting = [r for r in label_rows_.get((name, src.code_of(cid)), []) if r['decision'] != KEEP]
        drop = [r for r in acting if r['decision'] in (EXCLUDE, NEGATIVE)]
        relabel = [r for r in acting if r['decision'] == RELABEL]
        if drop:
            absent |= {r['label'] for r in drop if r['decision'] == NEGATIVE}
            dropped += drop
        elif relabel:
            out.append((class_map[relabel[0]['relabel_to']], coords))
        else:
            out.append((cid, coords))
    if not lines or out or image_negative:
        return out, ''
    if not absent:
        return None, 'its only outlines were excluded: ' + '; '.join(sorted({_why(r) for r in dropped}))
    return _emptied_by_absent_labels(src, name, sorted(absent), dropped)


def _emptied_by_absent_labels(src, name, absent, dropped):
    """([], '') when a frame the decisions leave with no outline may train as a
    negative: every other label its source asks is signed absent on its saved
    record. Otherwise (None, why): an empty file would teach those labels
    absent where nobody recorded it, so the frame is excluded."""
    others = [c for c in src.labels if c not in absent]
    seg = (src.segs.get(os.path.splitext(name)[0]) or (None, None))[1]
    if not others or NEG.labels_confirmed_absent(seg, others):
        return [], ''
    unsigned = [c for c in others if not NEG.labels_confirmed_absent(seg, [c])]
    return None, (f"recording {named_list(absent)} absent leaves it with no outline, and "
                  f"{named_list(unsigned)} {'is' if len(unsigned) == 1 else 'are'} not recorded absent on it, so an "
                  f"empty label file would teach {named_list(unsigned)} absent: "
                  + '; '.join(sorted({_why(r) for r in dropped})))


def _write_label(path, lines):
    text = ''.join(f"{cid} {' '.join(f'{v:.6f}' for v in coords)}\n" for cid, coords in lines)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text)


def _write_data_yaml(folder, class_map, final):
    names = sorted(class_map.items(), key=lambda kv: kv[1])
    lines = [f"path: {final}", "train: all_images", "val: all_images", f"nc: {len(names)}", "names:"]
    lines += [f"  {cid}: {code}" for code, cid in names]
    with open(os.path.join(folder, 'data.yaml'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


def _frames_to_build(src, image_rows, excluded):
    """[(image, label file name, label path, picture)] a release reads: every
    released image, then each frame an export took out that a decision keeps
    (its last released label file); one excluded is recorded in excluded."""
    frames = [(name, lbl, src.label_path(lbl), os.path.realpath(src.image_path(name)))
              for name, lbl in sorted(src.names.items())]
    for name, (label, picture, _stamp) in sorted(src.withdrawn.items()):
        decided = [r for r in image_rows.get(name, []) if r['kind'] == 'left_release']
        if decided and decided[0]['decision'] == KEEP:
            frames.append((name, os.path.splitext(name)[0] + '.txt', label, picture))
        elif decided:
            excluded[name] = _why(decided[0])
    return frames


def build_release(src, rows, data, out):
    """Write the new release into a temporary folder beside out, then rename it to out.

    Returns:
        The summary dict (counts, the decisions file's hash).
    """
    class_map = dict(src.class_map)
    for r in rows:
        if r['scope'] == src.scope and r['decision'] == RELABEL and r['relabel_to'] not in class_map:
            class_map[r['relabel_to']] = max(class_map.values(), default=-1) + 1
    image_rows, label_rows_ = _decisions_by_image(rows, src.scope)
    tmp = tempfile.mkdtemp(prefix=f'.{os.path.basename(out)}.part-', dir=os.path.dirname(out))
    try:
        os.mkdir(os.path.join(tmp, 'all_images'))
        os.mkdir(os.path.join(tmp, 'all_labels'))
        names, excluded, counts = {}, {}, Counter()
        for name, lbl, path, picture in _frames_to_build(src, image_rows, excluded):
            lines = read_lines(path) if os.path.isfile(path) else []
            new, why = decide_image(src, name, lines, image_rows.get(name, []), label_rows_, class_map)
            if why:
                excluded[name] = why
                continue
            counts['lines_dropped'] += len(lines) - len(new)
            counts['lines_relabelled'] += sum(1 for a, b in zip(lines, new) if a[0] != b[0])
            os.symlink(picture, os.path.join(tmp, 'all_images', name))
            _write_label(os.path.join(tmp, 'all_labels', lbl), new)
            names[name] = lbl
        sha = hashlib.sha256(data).hexdigest()
        with open(os.path.join(tmp, DECISIONS_COPY), 'wb') as fh:
            fh.write(data)
        R.write_json_atomic(os.path.join(tmp, 'class_map.json'), class_map)
        _write_data_yaml(tmp, class_map, out)
        applied = Counter(f"{r['kind']} {r['decision']}" for r in rows if r['scope'] == src.scope)
        R.write_release(tmp, names, {
            'built_from': {'kind': src.kind, 'scope': src.scope, 'folder': src.folder, 'sha256': source_sha(src)},
            'decisions_file': DECISIONS_COPY, 'decisions_sha256': sha, 'excluded': dict(sorted(excluded.items())),
            'decisions_applied': dict(sorted(applied.items())), 'labels': src.labels,
            'lines_dropped': counts['lines_dropped'], 'lines_relabelled': counts['lines_relabelled']})
        if os.path.lexists(out):
            raise DecisionError(f"The release folder {out} appeared while the release was built, so it was left "
                                "as it is and nothing was written.")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # this run's own folder: links and label files only
        raise
    n_empty = sum(1 for lbl in names.values() if os.path.getsize(os.path.join(out, 'all_labels', lbl)) == 0)
    return {'out': out, 'images': len(names), 'excluded': len(excluded), 'negatives': n_empty,
            'lines_dropped': counts['lines_dropped'], 'lines_relabelled': counts['lines_relabelled'],
            'decisions_sha256': sha}


def apply_decisions(decisions_path, source, out=None):
    """Apply a decided decisions file to a NEW release built from one source.

    Args:
        decisions_path: the decisions file (every record decided and signed).
        source: a project folder, its export folder, or a training set folder.
        out: the new release folder; it must not exist and must not be inside
            the projects folder. None names a new folder under VEGA's
            releases folder of the data home (default_release_folder).

    Returns:
        The summary dict of build_release.

    Raises:
        DecisionError: any refusal; nothing is written then.
    """
    rows, data = _read_decisions(decisions_path)
    root, src = resolve_source(source)
    out = os.path.abspath(out) if out else default_release_folder(src.scope)
    _check_out(out, src, root)
    if src.error:
        raise DecisionError(f"The {src.kind} {src.folder} cannot be read ({src.error}), so no release was built.")
    _check_bound(rows, decisions_path)
    _check_decided(rows, src, decisions_path)
    _check_unchanged(rows, src, root)
    _check_not_excluded(rows, src)
    return build_release(src, rows, data, out)


# ---------------------------------------------------------------- command line
def _step(n, text):
    print(f"Step {n} complete: {text}", file=sys.stderr)


def cmd_list(args):
    hints = read_hints(args.predictions if args.predictions else find_predictions(args.root))
    _step(1, f"{_plural(len(hints.read), 'prediction file')} read to order the review"
             + ''.join(f"; left out {path}: {why}" for path, why in hints.skipped))
    rows = list_records(args.root, owner=(args.owner or '').upper(), only=args.only, hints=hints)
    _step(2, f"{_plural(len({r['scope'] for r in rows}), 'source')} read under {args.root}")
    if args.carry:
        rows = carry_decisions(rows, read_decisions(args.carry))
    path = write_decisions(args.out, rows)
    by_kind = Counter(r['kind'] for r in rows)
    _step(3, f"{_plural(len(rows), 'record')} listed: "
             + ', '.join(f"{k} {by_kind[k]}" for k in KIND_ORDER if by_kind[k]))
    decided = sum(1 for r in rows if r['decision'])
    print(f"{path}: {_plural(len(rows), 'record')}, {decided} carried with a decision, "
          f"{len(rows) - decided} to decide.")
    return 0


def cmd_status(args):
    rows = read_decisions(args.decisions)
    decided, undecided, problems = decision_counts(rows)
    print(f"{args.decisions}: {_plural(len(rows), 'record')}, {decided} decided, {len(undecided)} undecided, "
          f"{len(problems)} not valid.")
    for p in problems[:20]:
        print(f"  not valid: {p}")
    return EXIT_UNDECIDED if undecided or problems else 0


def cmd_apply(args):
    s = apply_decisions(args.decisions, args.source, args.out)
    listed = len(os.listdir(os.path.join(s['out'], 'all_images')))
    _step(1, f"release written to {s['out']}: {listed} images listed on disk, {s['images']} named")
    print(f"{s['out']}: {s['images']} images ({s['negatives']} negatives), {s['excluded']} excluded, "
          f"{s['lines_dropped']} lines dropped, {s['lines_relabelled']} relabelled; decisions sha256 "
          f"{s['decisions_sha256']}.")
    return 0 if listed == s['images'] else EXIT_REFUSED


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list', help='List every questionable record into a new decisions file.')
    p.add_argument('--root', default=CPI.DEFAULT_ROOT)
    p.add_argument('--owner', help='The annotator whose projects are listed, beside every training set.')
    p.add_argument('--only', help='List this one project id or training set name and nothing else.')
    p.add_argument('--out', required=True)
    p.add_argument('--carry')
    p.add_argument('--predictions', action='append',
                   help='An evaluation predictions.json to order the review by (default: every one under --root).')
    p = sub.add_parser('status', help='Count the decided and undecided records of a decisions file.')
    p.add_argument('--decisions', required=True)
    p = sub.add_parser('apply', help='Apply a decisions file to a new release folder.')
    p.add_argument('--decisions', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--out', help="The new release folder (default: a new folder under VEGA's releases folder).")
    args = ap.parse_args(argv)
    try:
        return {'list': cmd_list, 'status': cmd_status, 'apply': cmd_apply}[args.cmd](args)
    except DecisionError as e:
        print(str(e), file=sys.stderr)
        return EXIT_REFUSED


if __name__ == '__main__':
    sys.exit(main())
