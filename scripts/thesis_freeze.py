#!/usr/bin/env python3
"""thesis_freeze.py: thesis classes, images, splits and exclusions frozen in one file.

Module:  reef_point_seg / thesis_freeze
Purpose: Freeze what a thesis dataset is, from one or more releases built by
         the decisions step (scripts/questionable_records.py apply), into one
         freeze file: the class list in a fixed order, every image with the
         sha256 of its picture and of its frozen label text, its split, the
         labels its source asked for, the exclusions with their reasons, the
         decisions file's hash and the holdout statement. A second read
         verifies the file before make reports success, and verify checks it
         again at any later time. Nothing it reads is written.
Inputs:  make    --release   a release folder from the decisions step (repeatable;
                             all from one decisions file)
                 --classes   the thesis classes in their fixed order, e.g. PA,MC
                 --version   the freeze's version name, e.g. thesis-2027-01
                 --by        the initials of the person freezing (two to four letters)
                 --out       the freeze file to write (never overwritten)
                 --split-manifest  a split_manifest.json whose pins win (optional)
                 --supersedes      the freeze this one replaces (optional)
                 --site-table      a release zip of the TCRMP site package to
                                   read site codes through (optional; the
                                   newest release otherwise, as
                                   scripts/site_table.py finds it)
         verify  --freeze    a freeze file
Outputs: make writes the freeze file (JSON, read only) and, beside it in
         site_tables/, read-only copies of the site table release and its
         reader (shared by freezes of the same release), and prints its counts;
         verify prints one line per problem and the count. Exit 0 when made or
         verified, 1 when verify finds a problem, 2 when make refuses.

Splits follow the training step's frozen holdout (pinned_split.py): transect 5
is validation, transect 6 is test, every other image is training, unless a
split manifest by transect pins it; a manifest in another mode, an image
pinned twice and a split that puts one transect in two splits are refused.
The holdout statement records which sites are in both training and a holdout
split, because such a split cannot show generalization to reef sites the
model has not seen.

Every site code an image name carries is read through the TCRMP site table
(scripts/site_table.py), its aliases first, so one site under two codes is
one site: MSR and MRS are both Meri Shoal. The site counts and the rule
against a transect in two splits go by the site read, each site is written
with its name, and a code the table cannot read, or an image name with no
site code, refuses the freeze. The table is read only from a release (a zip
the package's release list holds); the freeze keeps the release zip and the
reader of its tag beside it and records their hashes, and verify checks both
and reads every site from them, so a freeze stays verifiable after the
package moves on.

An image whose project never asked a thesis class is recorded as not asked
for it and is never one of its negatives; an image any release excluded is
frozen from none. A version name is used once in a folder, and a second
freeze in a folder names the one it replaces.
"""
import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from collections import Counter, defaultdict

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
_TRAIN_SRC = os.path.join(SCRIPTS_DIR, 'TCRMPtrain_oceankindCV', 'src')
if _TRAIN_SRC not in sys.path:
    sys.path.insert(0, _TRAIN_SRC)

import _export_release as R  # noqa: E402
import pinned_split as PS  # noqa: E402
import questionable_records as Q  # noqa: E402
import site_table as ST  # noqa: E402

FREEZE_KIND = 'vega_thesis_freeze'
# 2 (2026-12-31): images carry not_asked, the freeze carries asked, the split
# its mode, pinned count and pins naming no frozen image, and each exclusion the
# releases it was also left out of.
# 3 (2026-12-31): every image carries its site, read through the TCRMP site
# table, and the freeze carries site_table (source, form, version, sha256,
# reader and the codes read); the holdout names each site.
# 4 (2026-12-31): the site table is read only from a release zip the
# package's release list holds; site_table records zip_file, release_list and
# kept (the zip and the reader of its tag, copied into site_tables/ beside the
# freeze file), and verify reads every site from the kept copies; an image name
# with no site code refuses the freeze, so holdout.images_without_site is gone.
# The release list is read as committed on the package's main line, and
# site_table.release_list_commit names that commit (an added field, still 4).
# Older freezes: a schema 3 freeze made from a release zip is checked against
# that zip where it was; one made from a package folder is reported as not
# re-verifiable against a release, never as changed.
SCHEMA_VERSION = 4
VALID_TRANSECTS, TEST_TRANSECTS = {5}, {6}
CODE_RE = re.compile(r'^[A-Za-z0-9_]{1,16}$')
VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
# A site and a three-digit T number: its first digit is the transect (pinned_split.parse_transect).
TRANSECT_RE = re.compile(r'_([A-Za-z0-9]{2,5})_T(\d{3})$')
# The one holdout mode a thesis freeze takes: a split by transect.
TRANSECT_MODE = 'transect'
ASKED_RULE = ("An image is a negative for a class only where its project asked that class; an image whose project "
              "never asked a class is recorded as not asked for it and is never one of its negatives.")
HASH_FIELD = 'freeze_sha256'
READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
EXIT_PROBLEMS, EXIT_REFUSED = 1, 2


class FreezeError(ValueError):
    """make refused; the message is one sentence saying what and why."""


# ---------------------------------------------------------------- hashing
def sha_file(path):
    """sha256 of a file's bytes, following a link to the picture."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def content_sha(freeze):
    """sha256 of the freeze's canonical JSON without its own hash field."""
    body = {k: v for k, v in freeze.items() if k != HASH_FIELD}
    return sha_text(json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False))


# ---------------------------------------------------------------- inputs
def validate_args(classes, version, by):
    """Refuse a class list, version or initials that cannot define a thesis."""
    if not isinstance(classes, (list, tuple)) or not classes:
        raise FreezeError("The thesis classes must be a list of label codes in their fixed order, e.g. PA,MC.")
    bad = [c for c in classes if not isinstance(c, str) or not CODE_RE.match(c)]
    if bad:
        raise FreezeError(f"The thesis class list holds {bad[0]!r}, which is not a label code.")
    twice = sorted(c for c, n in Counter(classes).items() if n > 1)
    if twice:
        raise FreezeError(f"The thesis class list names {', '.join(twice)} twice; each class is named once.")
    if not isinstance(version, str) or not VERSION_RE.match(version):
        raise FreezeError(f"The version {version!r} is not a plain version name (letters, digits, dots, dashes and "
                          "underscores, starting with a letter or digit, e.g. thesis-2027-01), so nothing was frozen.")
    if not isinstance(by, str) or not Q.INITIALS_RE.match(by):
        raise FreezeError(f"The initials {by!r} are not two to four capital letters, so nothing was frozen.")


def read_release_folder(folder):
    """(release.json dict, its sha256, the decisions file's bytes) of a decided release.

    Raises:
        FreezeError: not a folder, not a release built by the decisions step,
            or its decisions file changed since the release was built.
    """
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise FreezeError(f"The release {folder} is not a folder, so nothing was frozen.")
    try:
        rel = R.read_release(folder)
    except R.ReleaseError as e:
        raise FreezeError(f"{folder} is not a decided release ({e}); build a release from a decisions file "
                          "first.") from e
    if not isinstance(rel.get('built_from'), dict) or not rel.get('decisions_sha256'):
        raise FreezeError(f"{folder} is not a decided release (its release.json names no decisions file); "
                          "build a release from a decisions file first.")
    path = os.path.join(folder, rel.get('decisions_file') or Q.DECISIONS_COPY)
    try:
        with open(path, 'rb') as fh:
            data = fh.read()
    except OSError as e:
        raise FreezeError(f"The decisions file {path} of the release cannot be read ({e}).") from e
    if hashlib.sha256(data).hexdigest() != rel['decisions_sha256']:
        raise FreezeError(f"The decisions file {path} changed after its release was built (its sha256 is not "
                          "the one release.json records), so nothing was frozen.")
    return rel, sha_file(os.path.join(folder, R.RELEASE_FILE)), data


def check_decided(path, data):
    """Refuse a decisions file with any record undecided or not valid."""
    try:
        rows = Q.parse_decisions(data, path)
    except Q.DecisionError as e:
        raise FreezeError(str(e)) from e
    _decided, undecided, problems = Q.decision_counts(rows)
    if undecided or problems:
        raise FreezeError(f"The decisions file {path} has {len(undecided)} undecided and {len(problems)} invalid "
                          "records, so nothing was frozen.")
    return rows


def read_label_lines(path):
    """The non-blank lines of a label file as (class id, rest of the line).

    Raises:
        FreezeError: a line whose first field is not a class id.
    """
    out = []
    with open(path, encoding='utf-8') as fh:
        for n, line in enumerate(fh, 1):
            parts = line.strip().split(None, 1)
            if not parts:
                continue
            if not parts[0].lstrip('-').isdigit():
                raise FreezeError(f"Line {n} of {path} does not start with a class id, so nothing was frozen.")
            out.append((int(parts[0]), parts[1] if len(parts) > 1 else ''))
    return out


# ---------------------------------------------------------------- what is frozen
def class_mapping(folder, classes, lines_by_name):
    """{release class id as text: thesis class id} for every class the release trains.

    Raises:
        FreezeError: the release trains a label that is not a thesis class.
    """
    try:
        cm = Q._read_class_map(folder)
    except ValueError as e:
        raise FreezeError(f"The class map of {folder} cannot be read ({e}).") from e
    by_id = {i: code for code, i in cm.items()}
    used = sorted({cid for lines in lines_by_name.values() for cid, _rest in lines})
    outside = [f"{Q.named(by_id[cid])} as class {cid}" if cid in by_id else f"class {cid}, which its class map "
               "does not name" for cid in used if by_id.get(cid) not in classes]
    if outside:
        raise FreezeError(f"{folder} trains {', '.join(outside)}, which {'is' if len(outside) == 1 else 'are'} not "
                          f"a thesis class (thesis classes: {Q.named_list(classes)}); relabel or exclude it among the "
                          "decisions and build the release again, or name it in the thesis classes.")
    return {str(i): classes.index(code) for code, i in sorted(cm.items(), key=lambda kv: kv[1]) if code in classes}


def read_sources(folders, classes):
    """The releases as read once: [(folder, release, its sha, decisions bytes, names, lines)].

    Raises:
        FreezeError: none given, one given twice, or any of read_release_folder's faults.
    """
    if not folders:
        raise FreezeError("No release was named, so nothing was frozen.")
    real = [os.path.realpath(f) for f in folders]
    twice = sorted({f for f in real if real.count(f) > 1})
    if twice:
        raise FreezeError(f"The release {twice[0]} is named twice, so nothing was frozen.")
    out = []
    for folder in (os.path.abspath(f) for f in folders):
        rel, rel_sha, data = read_release_folder(folder)
        try:
            names = R.training_view(folder).names
        except (OSError, R.ReleaseError) as e:
            raise FreezeError(f"The release {folder} does not read whole ({e}), so nothing was frozen.") from e
        lines = {n: read_label_lines(os.path.join(folder, 'all_labels', lbl)) for n, lbl in names.items()}
        out.append((folder, rel, rel_sha, data, names, lines, class_mapping(folder, classes, lines)))
    hashes = {rel['decisions_sha256'] for _f, rel, *_rest in out}
    if len(hashes) > 1:
        raise FreezeError("The releases were built from different decisions files, so nothing was frozen: "
                          "build every release of a thesis from one decisions file.")
    return out


def excluded_names(sources):
    """{image name: [(scope, reason)]} of every image any release excluded."""
    out = defaultdict(list)
    for _f, rel, *_rest in sources:
        for name, why in sorted((rel.get('excluded') or {}).items()):
            out[name].append((rel['built_from'].get('scope', ''), why))
    return out


def frozen_images(sources, classes, excluded=None):
    """([image record] by name, {excluded name: [scopes whose release holds it]}):
    one record per picture, with every source that holds it; an image any
    release excluded is frozen from none (exclusions apply by image identity
    across every release).

    Raises:
        FreezeError: two pictures under one name, or one picture under two names.
    """
    excluded = excluded or {}
    images, by_sha, held = {}, {}, defaultdict(list)
    for idx, (folder, rel, _sha, _data, names, lines, mapping) in enumerate(sources):
        scope = rel['built_from'].get('scope', '')
        for name, lbl in sorted(names.items()):
            if name in excluded:
                held[name].append(scope)
                continue
            pic = os.path.join(folder, 'all_images', name)
            digest = sha_file(pic)
            other = by_sha.get(digest)
            if other is not None and other != name:
                raise FreezeError(f"The same picture is named {other} and {name}, so nothing was frozen: exclude "
                                  "one of them in the decisions file.")
            by_sha[digest] = name
            rec = images.get(name)
            if rec is None:
                rec = images[name] = {'name': name, 'sha256': digest, 'bytes': os.path.getsize(pic),
                                      'asked': set(), 'sources': [], 'counts': Counter()}
            elif rec['sha256'] != digest:
                raise FreezeError(f"Two different pictures are named {name} (in {rec['sources'][0]['scope']} and "
                                  f"{scope}), so nothing was frozen: exclude one of them in the decisions file.")
            rec['asked'].update(rel.get('labels') or [])
            rec['sources'].append({'release': idx, 'scope': scope, 'label_file': lbl,
                                   'label_sha256': sha_file(os.path.join(folder, 'all_labels', lbl))})
            rec['counts'].update(classes[mapping[str(cid)]] for cid, _rest in lines[name])
    return [images[n] for n in sorted(images)], dict(held)


def exclusions_of(excluded, held):
    """The freeze's exclusions: each with the releases it was also left out of."""
    return [{'name': name, 'scope': scope, 'reason': why,
             'also_left_out_of': sorted(set(held.get(name, [])) - {scope})}
            for name, entries in sorted(excluded.items()) for scope, why in entries]


def asked_record(images, classes):
    """What each thesis class was asked of: per class the images never asked
    it and the images asked it with no outline of it (its negatives), and the
    statement in words."""
    not_asked = {c: sum(1 for i in images if c not in i['asked']) for c in classes}
    negatives = {c: sum(1 for i in images if c in i['asked'] and not i['counts'].get(c)) for c in classes}
    parts = [f"{n:,} {'image was' if n == 1 else 'images were'} never asked about {Q.named(c)}"
             for c, n in not_asked.items() if n]
    if parts:
        statement = (f"{'; '.join(parts)}: each is recorded as not asked for that class and is never one of its "
                     f"negatives. ")
    else:
        statement = "Every image was asked every thesis class. "
    statement += "Negatives per class: " + ', '.join(f"{Q.named(c)} {n:,}" for c, n in negatives.items()) + "."
    return {'rule': ASKED_RULE, 'not_asked': {c: n for c, n in not_asked.items() if n},
            'negatives': negatives, 'statement': statement}


def frozen_label_text(freeze, image):
    """The label text a thesis release writes for one frozen image: every
    source's lines in release order, each class id mapped to its thesis id."""
    out = []
    for src in image['sources']:
        rel = freeze['releases'][src['release']]
        path = os.path.join(rel['folder'], 'all_labels', src['label_file'])
        for cid, rest in read_label_lines(path):
            out.append(f"{rel['class_mapping'][str(cid)]} {rest}".rstrip())
    return ''.join(line + '\n' for line in out)


def _no_repeated_keys(pairs):
    """A JSON object hook that refuses a key written twice in one object."""
    seen = Counter(k for k, _v in pairs)
    twice = sorted(k for k, n in seen.items() if n > 1)
    if twice:
        raise FreezeError(f"names {twice[0]} twice")
    return dict(pairs)


def read_split_manifest(path):
    """(pins, sha256) of a split manifest by transect.

    Raises:
        FreezeError: unreadable, a key written twice (an image pinned twice),
            or a holdout mode other than transect.
    """
    try:
        with open(path, encoding='utf-8') as fh:
            raw = json.load(fh, object_pairs_hook=_no_repeated_keys)
    except FreezeError as e:
        raise FreezeError(f"The split manifest {path} {e} (an image pinned twice is two answers for one "
                          "image), so nothing was frozen.") from e
    except (OSError, ValueError) as e:
        raise FreezeError(f"The split manifest {path} cannot be read as a split manifest ({e}), so nothing "
                          "was frozen.") from e
    if not isinstance(raw, dict):
        raise FreezeError(f"The split manifest {path} holds no table of pins, so nothing was frozen.")
    mode = raw.get('holdout_mode') or TRANSECT_MODE
    if mode != TRANSECT_MODE:
        raise FreezeError(f"The split manifest {path} is in {mode} mode; a thesis freeze takes only a split by "
                          f"transect ({TRANSECT_MODE} mode), so nothing was frozen.")
    pins = raw.get('pinned') or {}
    bad = sorted(n for n, split in pins.items() if split not in PS.SPLIT_NAMES) if isinstance(pins, dict) else ['']
    if bad:
        raise FreezeError(f"The split manifest {path} pins {bad[0] or 'its images'} to something other than "
                          f"{', '.join(PS.SPLIT_NAMES)}, so nothing was frozen.")
    return pins, sha_file(path)


def read_sites(images, table):
    """Set each image's 'site' to the site its name's code means in the site table.

    Args:
        images: the frozen images (dicts with 'name'); 'site' is set on each.
        table: a site_table.SiteTable.

    Returns:
        {code as written: site}, sorted, for every code read.

    Raises:
        FreezeError: a code the table cannot read, named with an image that
            carries it, or an image name with no site code; nothing is frozen
            then.
    """
    read, unread, no_code = {}, defaultdict(list), []
    for i in images:
        code = ST.code_in_name(i['name'])
        i['site'] = None
        if code is None:
            no_code.append(i['name'])
            continue
        if code not in read and code not in unread:
            try:
                read[code] = table.resolve(code)
            except ST.SiteTableError:
                pass
        if code in read:
            i['site'] = read[code]
        else:
            unread[code].append(i['name'])
    if unread:
        code, names = sorted(unread.items())[0]
        more = _and_more(len(names) - 1)
        others = (f"; {len(unread) - 1:,} more codes are not in it either ({', '.join(sorted(unread)[1:6])})"
                  if len(unread) > 1 else '')
        raise FreezeError(f"The site code {code} in {names[0]}{more} is not in the TCRMP site table release "
                          f"{table.version} ({table.source}){others}, so nothing was frozen: add the code to the "
                          "site table, or leave those images out of the releases, and make the freeze again.")
    if no_code:
        more = _and_more(len(no_code) - 1)
        raise FreezeError(f"{no_code[0]}{more} {'carry' if more else 'carries'} no site code in the name, so the "
                          "freeze cannot show which transect of which site it belongs to, and nothing was frozen: "
                          "leave such images out of the releases, and make the freeze again.")
    return dict(sorted(read.items()))


def split_of(images, manifest_path, table):
    """({name: (split, rule)}, the split record) by pins first, then transect.

    Args:
        images: the frozen images, each with its 'site' (read_sites).
        manifest_path: a split manifest by transect, or None.
        table: the site table, for the names in a refusal.

    Raises:
        FreezeError: the manifest is refused (read_split_manifest), or the
            splits put one transect of a site in two splits, whatever codes
            its images carry.
    """
    pins, digest = read_split_manifest(manifest_path) if manifest_path else ({}, None)
    names = [i['name'] for i in images]
    by_transect = PS.assign_fresh_transect(names, VALID_TRANSECTS, TEST_TRANSECTS)
    splits = {n: ((pins[n], 'pinned') if n in pins else (by_transect[n], 'transect')) for n in by_transect}
    groups, written = defaultdict(set), defaultdict(set)
    for i in images:
        m = TRANSECT_RE.search(os.path.splitext(i['name'])[0])
        if m and i.get('site'):
            groups[(i['site'], m.group(2)[0])].add(splits[i['name']][0])
            written[(i['site'], m.group(2)[0])].add(m.group(1))
    split_up = sorted((key, sorted(s)) for key, s in groups.items() if len(s) > 1)
    if split_up:
        (site, t), where = split_up[0]
        codes = sorted(written[(site, t)])
        carry = f" (its images carry {' and '.join(codes)})" if len(codes) > 1 else ''
        more = f" (and {len(split_up) - 1:,} more transects in two splits)" if len(split_up) > 1 else ''
        raise FreezeError(f"The split puts {table.named(site)} transect {t}{carry} in {' and '.join(where)}{more}, "
                          "so a model could train on part of a transect it is tested on; nothing was frozen: pin "
                          "every image of a transect to one split.")
    record = {'rule': 'transect 5 valid, transect 6 test, the rest train; split manifest pins first',
              'mode': TRANSECT_MODE, 'manifest': os.path.abspath(manifest_path) if manifest_path else None,
              'manifest_sha256': digest, 'pinned': sum(1 for n in names if n in pins),
              'pins_not_frozen': sorted(set(pins) - set(names))}
    return splits, record


def holdout(images, split, table, codes_read):
    """The sites of each split, by the site read, and the statement of what the holdout can show.

    Args:
        images: the frozen images, each with its 'split' and 'site'.
        split: the freeze's split record.
        table: the site table the sites were read through.
        codes_read: {code as written: site} (read_sites).
    """
    sites = defaultdict(set)
    for i in images:
        sites[i['split']].add(i['site'])
    held = sites['valid'] | sites['test']
    shared = sorted(held & sites['train'])
    pins = ''
    if split.get('manifest'):
        stray = len(split.get('pins_not_frozen') or [])
        pins = (f", as a split manifest by transect pins {split.get('pinned', 0):,} of the images"
                + (f" ({stray:,} {'pin names' if stray == 1 else 'pins name'} no frozen image)" if stray else ''))
    read_as = '; '.join(f"{c} in image names is read as {table.named(s)}" for c, s in codes_read.items() if c != s)
    statement = (f"Validation is transect 5 and test is transect 6{pins}, and no transect of a site sits in two "
                 f"splits; {len(shared):,} of the {len(held):,} holdout sites also appear in training"
                 f"{' (' + ', '.join(table.named(c) for c in shared) + ')' if shared else ''}, so results on these "
                 f"splits {'cannot' if shared else 'alone do not'} establish generalization to reef sites the model "
                 f"has not seen. Sites are read through the TCRMP site table release {table.version}"
                 f"{': ' + read_as if read_as else ''}.")
    every = sorted(set().union(*sites.values())) if sites else []
    return {'statement': statement, 'sites': {k: sorted(v) for k, v in sorted(sites.items())},
            'site_names': {c: table.name(c) for c in every}, 'sites_in_train_and_holdout': shared}


def load_freeze(path):
    """The freeze file as a dict, after its kind and content hash are checked.

    Raises:
        FreezeError: unreadable, not a freeze file, or changed after it was written.
    """
    try:
        with open(path, encoding='utf-8') as fh:
            freeze = json.load(fh)
    except (OSError, ValueError) as e:
        raise FreezeError(f"The freeze file {path} cannot be read ({e}).") from e
    if not isinstance(freeze, dict) or freeze.get('kind') != FREEZE_KIND:
        raise FreezeError(f"The freeze file {path} is not a thesis freeze (its kind is not {FREEZE_KIND}).")
    if freeze.get(HASH_FIELD) != content_sha(freeze):
        raise FreezeError(f"The freeze file {path} changed after it was written: its content no longer gives "
                          f"the {HASH_FIELD} it records.")
    return freeze


def _and_more(k):
    """' and 1 more image' or ' and 2 more images' after the first name, '' for none."""
    return f" and {k:,} more image{'' if k == 1 else 's'}" if k > 0 else ''


def supersedes_record(path, version, classes, names):
    """What a new version replaces: the old freeze's hash and the differences."""
    old = load_freeze(path)
    if old.get('version') == version:
        raise FreezeError(f"The version {version} is already used by the freeze this one replaces ({path}); "
                          "each freeze takes a version name of its own, so nothing was frozen.")
    old_classes = [c['code'] for c in old['classes']]
    old_names = {i['name'] for i in old['images']}
    return {'path': os.path.abspath(path), 'version': old.get('version'), HASH_FIELD: old[HASH_FIELD],
            'classes_added': [c for c in classes if c not in old_classes],
            'classes_removed': [c for c in old_classes if c not in classes],
            'images_added': sorted(set(names) - old_names), 'images_removed': sorted(old_names - set(names))}


def _freeze_files(folder):
    """{real path: freeze dict} of every freeze file directly in folder."""
    out = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.startswith('.') or not name.endswith('.json') or not os.path.isfile(path):
            continue
        try:
            with open(path, encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get('kind') == FREEZE_KIND:
            out[os.path.realpath(path)] = data
    return out


def freezes_in(folder):
    """{path: version} of every freeze file directly in folder."""
    return {p: d.get('version') for p, d in _freeze_files(folder).items()}


def _replaced_by(held, path):
    """The freeze in held that already replaces the freeze at path, or None."""
    real = os.path.realpath(path)
    for p, data in held.items():
        named = (data.get('supersedes') or {}).get('path') if isinstance(data.get('supersedes'), dict) else None
        if named and os.path.realpath(named) == real:
            return p
    return None


def check_version(folder, version, supersedes):
    """Refuse a version already used by a freeze in folder, a second freeze in a
    folder that does not name the one it replaces, and a freeze naming one that
    another freeze already replaces (a freeze is replaced once). The caller holds
    the folder lock, so two freezes at the same moment are checked one after the other."""
    files = _freeze_files(folder)
    held = {p: d.get('version') for p, d in files.items()}
    used = sorted(p for p, v in held.items() if v == version)
    if used:
        raise FreezeError(f"The version {version} is already used by {used[0]}; each freeze takes a version "
                          "name of its own, so nothing was frozen.")
    if held and (not supersedes or os.path.realpath(supersedes) not in held):
        raise FreezeError(f"The folder {folder} already holds {', '.join(os.path.basename(p) for p in held)}: name "
                          "the freeze this one replaces, so nothing was frozen.")
    newer = _replaced_by(files, supersedes) if supersedes else None
    if newer:
        raise FreezeError(f"The freeze {os.path.basename(supersedes)} was already replaced by "
                          f"{os.path.basename(newer)}, and a freeze is replaced once, so nothing was frozen: name "
                          f"{os.path.basename(newer)} as the freeze this one replaces.")


def _check_out_folder(out, sources):
    """Refuse a freeze file inside the projects folder a release was built from, or inside a release."""
    real = os.path.realpath(out)
    for folder, rel, *_rest in sources:
        root = os.path.dirname(os.path.dirname(os.path.realpath(rel['built_from'].get('folder') or folder)))
        for inside in (root, os.path.realpath(folder)):
            if real.startswith(inside + os.sep):
                raise FreezeError(f"The freeze file {out} is inside {inside}, the projects folder or a release it "
                                  "reads, which a freeze never writes in, so nothing was frozen: name a folder "
                                  "outside it.")


def _write_read_only(path, freeze):
    """Write the freeze file read only; an existing file is never overwritten."""
    folder = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix='.freeze-', suffix='.part', dir=folder)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(freeze, fh, indent=1, sort_keys=True, ensure_ascii=False)
            fh.write('\n')
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, READ_ONLY)
        os.link(tmp, path)
    except FileExistsError as e:
        raise FreezeError(f"The freeze file {path} already exists, so it was left as it is.") from e
    finally:
        os.unlink(tmp)


def _take_back(paths):
    """Remove files this run wrote (read only as written), when its freeze is refused."""
    for p in paths:
        os.chmod(p, READ_ONLY | stat.S_IWUSR)
        os.unlink(p)


def make_freeze(releases, out, classes, version, by, split_manifest=None, supersedes=None, site_table=None):
    """Freeze a thesis dataset from decided releases into a new freeze file.

    Args:
        releases: release folders built by questionable_records.py apply, from one decisions file.
        out: the freeze file to write; it must not exist.
        classes: the thesis label codes in their fixed order (class ids 0, 1, ...).
        version: the freeze's version name.
        by: the initials of the person freezing.
        split_manifest: a split_manifest.json whose pins win, or None.
        supersedes: the freeze file this one replaces, or None.
        site_table: a release zip of the TCRMP site package, or None for
            the one scripts/site_table.py finds (the newest release).

    Returns:
        {'out', 'images', 'splits', 'holdout' (the statement), 'site_table'
        (its version), 'exclusions', 'not_asked', 'verified', HASH_FIELD}.

    Raises:
        FreezeError: any refusal; nothing is written then.
    """
    validate_args(classes, version, by)
    out = os.path.abspath(out)
    if os.path.lexists(out):
        raise FreezeError(f"The freeze file {out} already exists, so it was left as it is.")
    if not os.path.isdir(os.path.dirname(out)):
        raise FreezeError(f"The folder {os.path.dirname(out)} does not exist, so nothing was frozen.")
    try:
        table = ST.load(site_table)
    except ST.SiteTableError as e:
        raise FreezeError(f"{e} Nothing was frozen.") from e
    sources = read_sources(releases, list(classes))
    _check_out_folder(out, sources)
    _print_step(1, f"{len(sources):,} releases read")
    check_decided(os.path.join(sources[0][0], Q.DECISIONS_COPY), sources[0][3])
    excluded = excluded_names(sources)
    images, held = frozen_images(sources, list(classes), excluded)
    codes_read = read_sites(images, table)
    splits, split_record = split_of(images, split_manifest, table)
    for i in images:
        i['split'], i['split_rule'] = splits[i['name']]
        i['not_asked'] = [c for c in classes if c not in i['asked']]
    _print_step(2, f"{len(images):,} images hashed and split")
    freeze = {'kind': FREEZE_KIND, 'schema_version': SCHEMA_VERSION, 'version': version, 'frozen_by': by,
              'frozen_at': R.ast_iso(),
              'classes': [{'id': n, 'code': c, 'name': Q.species_names().get(c, '')} for n, c in enumerate(classes)],
              'decisions_sha256': sources[0][1]['decisions_sha256'],
              'releases': [{'folder': f, 'scope': rel['built_from'].get('scope', ''),
                            'source_kind': rel['built_from'].get('kind', ''),
                            'source_sha256': rel['built_from'].get('sha256', ''), 'release_sha256': rsha,
                            'decisions_sha256': rel['decisions_sha256'], 'labels': rel.get('labels') or [],
                            'class_mapping': mapping, 'n_images': len(names)}
                           for f, rel, rsha, _d, names, _l, mapping in sources],
              'split': {**split_record, 'counts': dict(sorted(Counter(i['split'] for i in images).items()))},
              'exclusions': exclusions_of(excluded, held),
              'asked': asked_record(images, list(classes)),
              'site_table': {**table.record(), 'kept': ST.kept_names(table), 'codes_read': codes_read},
              'supersedes': None}
    freeze['images'] = []
    for i in images:
        rec = {**i, 'asked': sorted(i['asked']), 'counts': dict(sorted(i['counts'].items()))}
        rec['label_sha256'] = sha_text(frozen_label_text(freeze, rec))
        freeze['images'].append(rec)
    freeze['holdout'] = holdout(freeze['images'], freeze['split'], table, codes_read)
    if supersedes:
        freeze['supersedes'] = supersedes_record(supersedes, version, list(classes), [i['name'] for i in images])
    lock = R.LocalLock(os.path.dirname(out))
    lock.take()
    made = []
    try:
        check_version(os.path.dirname(out), version, supersedes)
        try:
            _kept, made = ST.keep(table, os.path.dirname(out))
        except ST.SiteTableError as e:
            raise FreezeError(f"{e} Nothing was frozen.") from e
        freeze[HASH_FIELD] = content_sha(freeze)
        try:
            _write_read_only(out, freeze)
        except FreezeError:
            _take_back(made)
            raise
        # The second read and its take back stay inside the lock, so no other freeze in this
        # folder can reuse a kept copy that is about to be taken back.
        result = verify_freeze(out)
        if result['problems']:
            _take_back([out] + made)  # this run's own files: the freeze did not read back
            raise FreezeError(f"The freeze file {out} did not verify on its second read, so it was taken back: "
                              + '; '.join(result['problems'][:5]))
    finally:
        lock.release()
    _print_step(3, f"freeze file written to {out} and verified by a second read")
    return {'out': out, 'images': len(images), 'splits': freeze['split']['counts'],
            'holdout': freeze['holdout']['statement'], 'site_table': table.version,
            'exclusions': len(freeze['exclusions']), 'not_asked': freeze['asked']['not_asked'],
            'verified': True, HASH_FIELD: freeze[HASH_FIELD]}


def _print_step(n, text):
    print(f"Step {n} complete: {text}", file=sys.stderr)


# ---------------------------------------------------------------- verify
def _verify_release(rel, problems):
    """Check one frozen release's record and decisions file are as frozen."""
    folder = rel['folder']
    path = os.path.join(folder, R.RELEASE_FILE)
    if not os.path.isfile(path):
        problems.append(f"The release record {path} is missing.")
        return
    if sha_file(path) != rel['release_sha256']:
        problems.append(f"The release record {path} changed since the freeze (release.json sha256 differs).")
    dec = os.path.join(folder, Q.DECISIONS_COPY)
    if not os.path.isfile(dec) or sha_file(dec) != rel['decisions_sha256']:
        problems.append(f"The decisions file {dec} is missing or changed since the freeze.")


def _verify_image(freeze, image, problems):
    """Check one frozen image's pictures and label files are as frozen."""
    for src in image['sources']:
        folder = freeze['releases'][src['release']]['folder']
        pic = os.path.join(folder, 'all_images', image['name'])
        if not R.is_there(pic):
            problems.append(f"The picture {image['name']} is missing from {folder}.")
            return
        if sha_file(pic) != image['sha256']:
            problems.append(f"The picture {image['name']} in {folder} changed since the freeze (sha256 differs).")
        lab = os.path.join(folder, 'all_labels', src['label_file'])
        if not os.path.isfile(lab):
            problems.append(f"The label file {src['label_file']} of {image['name']} is missing from {folder}.")
            return
        if sha_file(lab) != src['label_sha256']:
            problems.append(f"The label file {src['label_file']} of {image['name']} in {folder} changed since "
                            "the freeze.")
    code = ST.code_in_name(image['name'])
    site = (freeze.get('site_table') or {}).get('codes_read', {}).get(code) if code else None
    if image.get('site') != site:
        problems.append(f"The site of {image['name']} is recorded as {image.get('site')}, but the site table the "
                        f"freeze names reads {code} as {site}.")
    try:
        if sha_text(frozen_label_text(freeze, image)) != image['label_sha256']:
            problems.append(f"The frozen label text of {image['name']} no longer matches its hash.")
    except (OSError, KeyError, FreezeError) as e:
        problems.append(f"The frozen label text of {image['name']} cannot be made ({e}).")


def _verify_site_table(freeze, folder, problems, run_reader=True):
    """Check the site table the freeze keeps, and read every code it recorded again from it.

    With run_reader False (a freeze that is not the one cited) only the kept copies' hashes
    are checked: no byte of the kept reader runs, and verify says the codes were not read again.
    """
    record = freeze.get('site_table') or {}
    found, table = ST.verify_record(record, folder, run_reader)
    problems.extend(found)
    if not run_reader:
        problems.append("The site codes were not read again from the site table the freeze keeps, because the "
                        "freeze is not the one cited and its reader is not run.")
        return
    if table is None:
        return
    for code, site in (record.get('codes_read') or {}).items():
        try:
            now = table.resolve(code)
        except ST.SiteTableError as e:
            problems.append(f"The site table the freeze keeps cannot read {code}, which the freeze records as "
                            f"{site} ({e}).")
            continue
        if now != site:
            problems.append(f"The freeze records {code} as {site}, but the site table it keeps reads {code} as "
                            f"{table.named(now)}.")


def verify_freeze(path, expect=None):
    """Read a freeze file again and check everything it names.

    Args:
        path: the freeze file.
        expect: the freeze_sha256 a thesis cites, or None; a freeze whose own
            hash differs is a different freeze, even when it is self-consistent,
            and its kept reader never runs. Without a cited hash the freeze is
            checked to hold together: its kept reader runs only once both kept
            hashes equal the freeze's record.

    Returns:
        {'problems': [one sentence each], 'images': n, 'releases': n}.
    """
    try:
        freeze = load_freeze(path)
    except FreezeError as e:
        return {'problems': [str(e)], 'images': 0, 'releases': 0}
    problems = []
    cited = not expect or freeze.get(HASH_FIELD) == expect
    if not cited:
        problems.append(f"The freeze file {path} is not the freeze cited: its {HASH_FIELD} is "
                        f"{freeze.get(HASH_FIELD)}, not {expect}.")
    try:
        for rel in freeze['releases']:
            _verify_release(rel, problems)
        for image in freeze['images']:
            _verify_image(freeze, image, problems)
        _verify_site_table(freeze, os.path.dirname(os.path.abspath(path)), problems, run_reader=cited)
        manifest = (freeze.get('split') or {}).get('manifest')
        if manifest and (not os.path.isfile(manifest) or sha_file(manifest) != freeze['split']['manifest_sha256']):
            problems.append(f"The split manifest {manifest} is missing or changed since the freeze.")
    except (KeyError, TypeError, IndexError) as e:
        problems.append(f"The freeze file {path} lacks a part it needs ({e}).")
    return {'problems': problems, 'images': len(freeze.get('images') or []),
            'releases': len(freeze.get('releases') or [])}


# ---------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('make', help='Freeze decided releases into a new freeze file.')
    p.add_argument('--release', action='append', required=True)
    p.add_argument('--classes', required=True, help='The thesis classes in their fixed order, e.g. PA,MC.')
    p.add_argument('--version', required=True)
    p.add_argument('--by', required=True, help='The initials of the person freezing (upper-cased as typed).')
    p.add_argument('--out', required=True)
    p.add_argument('--split-manifest')
    p.add_argument('--supersedes')
    p.add_argument('--site-table', help='A release zip of the TCRMP site package (optional; the newest release '
                                        'otherwise).')
    p = sub.add_parser('verify', help='Check a freeze file and everything it names.')
    p.add_argument('--freeze', required=True)
    p.add_argument('--expect', help='The freeze_sha256 a thesis cites; verify fails when the file holds another.')
    args = ap.parse_args(argv)
    if args.cmd == 'verify':
        res = verify_freeze(args.freeze, expect=args.expect)
        for problem in res['problems']:
            print(f"  {problem}")
        print(f"{args.freeze}: {res['images']:,} images in {res['releases']:,} releases, "
              f"{len(res['problems']):,} problems.")
        return EXIT_PROBLEMS if res['problems'] else 0
    try:
        s = make_freeze(args.release, args.out, [c.strip() for c in args.classes.split(',')], args.version,
                        args.by.upper(), split_manifest=args.split_manifest, supersedes=args.supersedes,
                        site_table=args.site_table)
    except FreezeError as e:
        print(str(e), file=sys.stderr)
        return EXIT_REFUSED
    print(f"{s['out']}: verified, {s['images']:,} images "
          f"({', '.join(f'{k} {v:,}' for k, v in s['splits'].items())}), {s['exclusions']:,} exclusions; "
          f"{HASH_FIELD} {s[HASH_FIELD]}.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
