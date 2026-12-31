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
         verify  --freeze    a freeze file
Outputs: make writes the freeze file (JSON, read only) and prints its counts;
         verify prints one line per problem and the count. Exit 0 when made or
         verified, 1 when verify finds a problem, 2 when make refuses.

Splits follow the training step's frozen holdout (pinned_split.py): transect 5
is validation, transect 6 is test, every other image is training, unless a
split manifest pins it. The holdout statement records which sites are in both
training and a holdout split, because such a split cannot show generalization
to reef sites the model has not seen.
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

FREEZE_KIND = 'vega_thesis_freeze'
SCHEMA_VERSION = 1
VALID_TRANSECTS, TEST_TRANSECTS = {5}, {6}
CODE_RE = re.compile(r'^[A-Za-z0-9_]{1,16}$')
SITE_RE = re.compile(r'_([A-Za-z0-9]{2,5})_T\d+$')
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
    if not isinstance(version, str) or not version.strip():
        raise FreezeError("The freeze needs a version name, e.g. thesis-2027-01.")
    if not isinstance(by, str) or not Q.INITIALS_RE.match(by):
        raise FreezeError(f"The initials {by!r} are not two to four letters, so nothing was frozen.")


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
        raise FreezeError(f"{folder} is not a decided release ({e}); build one with questionable_records.py apply.") from e
    if not isinstance(rel.get('built_from'), dict) or not rel.get('decisions_sha256'):
        raise FreezeError(f"{folder} is not a decided release (its release.json names no decisions file); "
                          "build one with questionable_records.py apply.")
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
    outside = [f"{by_id.get(cid, '#' + str(cid))} (class {cid})" for cid in used
               if by_id.get(cid) not in classes]
    if outside:
        raise FreezeError(f"{folder} trains {', '.join(outside)}, which {'is' if len(outside) == 1 else 'are'} not "
                          f"a thesis class (thesis classes: {', '.join(classes)}); relabel or exclude it in the "
                          "decisions file, or name it in the thesis classes.")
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


def frozen_images(sources, classes):
    """[image record] by name: one record per picture, with every source that holds it.

    Raises:
        FreezeError: two pictures under one name, or one picture under two names.
    """
    images, by_sha = {}, {}
    for idx, (folder, rel, _sha, _data, names, lines, mapping) in enumerate(sources):
        scope = rel['built_from'].get('scope', '')
        for name, lbl in sorted(names.items()):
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
    return [images[n] for n in sorted(images)]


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


def split_of(images, manifest_path):
    """({name: (split, rule)}, manifest sha256 or None) by pins first, then transect."""
    pins = {}
    digest = None
    if manifest_path:
        try:
            manifest = PS.load_manifest(manifest_path) or {}
        except (OSError, ValueError) as e:
            raise FreezeError(f"The split manifest {manifest_path} cannot be read ({e}).") from e
        pins = manifest.get('pinned') or {}
        digest = sha_file(manifest_path)
    by_transect = PS.assign_fresh_transect([i['name'] for i in images], VALID_TRANSECTS, TEST_TRANSECTS)
    return {n: ((pins[n], 'pinned') if n in pins else (by_transect[n], 'transect')) for n in by_transect}, digest


def holdout(images):
    """The sites of each split and the statement of what the holdout can show."""
    sites = defaultdict(set)
    for i in images:
        m = SITE_RE.search(os.path.splitext(i['name'])[0])
        sites[i['split']].add(m.group(1) if m else '(no site code)')
    held = sites['valid'] | sites['test']
    shared = sorted(held & sites['train'])
    statement = (f"Validation is transect 5 and test is transect 6 unless a split manifest pins an image; "
                 f"{len(shared)} of the {len(held)} holdout sites also appear in training"
                 f"{' (' + ', '.join(shared) + ')' if shared else ''}, so results on these splits "
                 f"{'cannot' if shared else 'alone do not'} establish generalization to reef sites the model "
                 "has not seen.")
    return {'statement': statement, 'sites': {k: sorted(v) for k, v in sorted(sites.items())},
            'sites_in_train_and_holdout': shared}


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


def supersedes_record(path, version, classes, names):
    """What a new version replaces: the old freeze's hash and the differences."""
    old = load_freeze(path)
    if old.get('version') == version:
        raise FreezeError(f"The version {version} is the version of the freeze it supersedes ({path}); "
                          "a new definition takes a new version name.")
    old_classes = [c['code'] for c in old['classes']]
    old_names = {i['name'] for i in old['images']}
    return {'path': os.path.abspath(path), 'version': old.get('version'), HASH_FIELD: old[HASH_FIELD],
            'classes_added': [c for c in classes if c not in old_classes],
            'classes_removed': [c for c in old_classes if c not in classes],
            'images_added': sorted(set(names) - old_names), 'images_removed': sorted(old_names - set(names))}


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


def make_freeze(releases, out, classes, version, by, split_manifest=None, supersedes=None):
    """Freeze a thesis dataset from decided releases into a new freeze file.

    Args:
        releases: release folders built by questionable_records.py apply, from one decisions file.
        out: the freeze file to write; it must not exist.
        classes: the thesis label codes in their fixed order (class ids 0, 1, ...).
        version: the freeze's version name.
        by: the initials of the person freezing.
        split_manifest: a split_manifest.json whose pins win, or None.
        supersedes: the freeze file this one replaces, or None.

    Returns:
        {'out', 'images', 'splits', 'exclusions', 'verified', HASH_FIELD}.

    Raises:
        FreezeError: any refusal; nothing is written then.
    """
    validate_args(classes, version, by)
    out = os.path.abspath(out)
    if os.path.lexists(out):
        raise FreezeError(f"The freeze file {out} already exists, so it was left as it is.")
    if not os.path.isdir(os.path.dirname(out)):
        raise FreezeError(f"The folder {os.path.dirname(out)} does not exist, so nothing was frozen.")
    sources = read_sources(releases, list(classes))
    _print_step(1, f"{len(sources)} releases read")
    check_decided(os.path.join(sources[0][0], Q.DECISIONS_COPY), sources[0][3])
    images = frozen_images(sources, list(classes))
    splits, manifest_sha = split_of(images, split_manifest)
    for i in images:
        i['split'], i['split_rule'] = splits[i['name']]
    _print_step(2, f"{len(images)} images hashed and split")
    freeze = {'kind': FREEZE_KIND, 'schema_version': SCHEMA_VERSION, 'version': version, 'frozen_by': by,
              'frozen_at': R.ast_iso(), 'classes': [{'id': n, 'code': c} for n, c in enumerate(classes)],
              'decisions_sha256': sources[0][1]['decisions_sha256'],
              'releases': [{'folder': f, 'scope': rel['built_from'].get('scope', ''),
                            'source_kind': rel['built_from'].get('kind', ''),
                            'source_sha256': rel['built_from'].get('sha256', ''), 'release_sha256': rsha,
                            'decisions_sha256': rel['decisions_sha256'], 'labels': rel.get('labels') or [],
                            'class_mapping': mapping, 'n_images': len(names)}
                           for f, rel, rsha, _d, names, _l, mapping in sources],
              'split': {'rule': 'transect 5 valid, transect 6 test, the rest train; split manifest pins first',
                        'manifest': os.path.abspath(split_manifest) if split_manifest else None,
                        'manifest_sha256': manifest_sha,
                        'counts': dict(sorted(Counter(i['split'] for i in images).items()))},
              'exclusions': sorted(({'name': n, 'scope': rel['built_from'].get('scope', ''), 'reason': why}
                                    for _f, rel, *_r in sources for n, why in (rel.get('excluded') or {}).items()),
                                   key=lambda e: (e['name'], e['scope'])),
              'supersedes': None}
    freeze['images'] = []
    for i in images:
        rec = {**i, 'asked': sorted(i['asked']), 'counts': dict(sorted(i['counts'].items()))}
        rec['label_sha256'] = sha_text(frozen_label_text(freeze, rec))
        freeze['images'].append(rec)
    freeze['holdout'] = holdout(freeze['images'])
    if supersedes:
        freeze['supersedes'] = supersedes_record(supersedes, version, list(classes), [i['name'] for i in images])
    freeze[HASH_FIELD] = content_sha(freeze)
    _write_read_only(out, freeze)
    result = verify_freeze(out)
    if result['problems']:
        os.chmod(out, READ_ONLY | stat.S_IWUSR)
        os.unlink(out)  # this run's own file: it did not read back
        raise FreezeError(f"The freeze file {out} did not verify on its second read, so it was taken back: "
                          + '; '.join(result['problems'][:5]))
    _print_step(3, f"freeze file written to {out} and verified by a second read")
    return {'out': out, 'images': len(images), 'splits': freeze['split']['counts'],
            'exclusions': len(freeze['exclusions']), 'verified': True, HASH_FIELD: freeze[HASH_FIELD]}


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
    try:
        if sha_text(frozen_label_text(freeze, image)) != image['label_sha256']:
            problems.append(f"The frozen label text of {image['name']} no longer matches its hash.")
    except (OSError, KeyError, FreezeError) as e:
        problems.append(f"The frozen label text of {image['name']} cannot be made ({e}).")


def verify_freeze(path):
    """Read a freeze file again and check everything it names.

    Returns:
        {'problems': [one sentence each], 'images': n, 'releases': n}.
    """
    try:
        freeze = load_freeze(path)
    except FreezeError as e:
        return {'problems': [str(e)], 'images': 0, 'releases': 0}
    problems = []
    try:
        for rel in freeze['releases']:
            _verify_release(rel, problems)
        for image in freeze['images']:
            _verify_image(freeze, image, problems)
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
    p.add_argument('--by', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split-manifest')
    p.add_argument('--supersedes')
    p = sub.add_parser('verify', help='Check a freeze file and everything it names.')
    p.add_argument('--freeze', required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'verify':
        res = verify_freeze(args.freeze)
        for problem in res['problems']:
            print(f"  {problem}")
        print(f"{args.freeze}: {res['images']} images in {res['releases']} releases, "
              f"{len(res['problems'])} problems.")
        return EXIT_PROBLEMS if res['problems'] else 0
    try:
        s = make_freeze(args.release, args.out, [c.strip() for c in args.classes.split(',')], args.version,
                        args.by, split_manifest=args.split_manifest, supersedes=args.supersedes)
    except FreezeError as e:
        print(str(e), file=sys.stderr)
        return EXIT_REFUSED
    print(f"{s['out']}: verified, {s['images']} images "
          f"({', '.join(f'{k} {v}' for k, v in s['splits'].items())}), {s['exclusions']} exclusions; "
          f"{HASH_FIELD} {s[HASH_FIELD]}.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
