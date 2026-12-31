"""Module: _export_release
Purpose: Publish a training export so that a cut at any point (the process
    killed, the disk full, an exception part way through) leaves the last
    complete export exactly as it was, and give Train a view that reads only
    the images and label files a release names.
Inputs: an annotator's export folder (step4test_combinedAnnotate, or an
    Annotate Images session folder); a training source folder for Train.
Outputs: <export>/_export/g-<NNNN>-<YYYYMMDD-HHMMSS>/ generation folders, the
    pointer link <export>/_export/current, fixed relative links at the top of
    the export (all_images, all_labels, data.yaml, export_manifest.csv,
    export_log.txt, eml.xml), release.json in every finished generation, and
    <export>/_superseded/<stamp>/ for every piece set aside. Nothing is
    deleted: a cut attempt's pieces and old generations are moved aside.

How a publish works:
  1. ExportAttempt takes an exclusive lock kept on this machine's own disk
     (~/.local/state/vicarius/reef_point_seg/export_locks/), records the
     attempt in it, and moves aside every generation a cut attempt left.
  2. An export written before generations existed (real folders at the top)
     is moved into a first generation by hard links, each top-level name
     swapped for its link by one atomic exchange, the real folders then
     moved aside.
  3. A new generation is seeded from the current one with links only (hard
     links to label files and copied images, new symbolic links for linked
     images), so no image is copied; the caller writes the batch into it,
     replacing every file it changes by rename.
  4. publish() writes release.json last, then switches the pointer with one
     rename. A generation without release.json, or one never switched to, is
     the pieces of a cut attempt.

Example:
    with ExportAttempt(export_dir, log=print) as attempt:
        export_batch(segs, export_dir, class_map, write_dir=attempt.gen_dir)
        attempt.publish()
    attempt.notice   # one sentence when the attempt before was cut, else ''
"""

import csv
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta, timezone

from _superseded import stamp_now, supersede

# Atlantic Standard Time, fixed UTC-4.
AST = timezone(timedelta(hours=-4))

RELEASE_DIR = '_export'
CURRENT = 'current'
RELEASE_FILE = 'release.json'
GENERATION_PREFIX = 'g-'
HOLDING_DIR = '_superseded'
RELEASE_SCHEMA_VERSION = 1

# The export names a reader opens at the top of the export folder. Each one
# becomes a fixed relative link into _export/current/.
PUBLISHED_NAMES = ('all_images', 'all_labels', 'data.yaml', 'export_manifest.csv',
                   'export_log.txt', 'eml.xml')
# Small files a new generation starts from as copies (they are rewritten or
# appended to, so a hard link would write through into the release).
COPIED_FILES = ('data.yaml', 'export_manifest.csv', 'export_log.txt', 'eml.xml', 'class_map.json')
EXPORTED_OUTCOMES = ('exported_with_masks', 'exported_empty')
COMPOSITE_MANIFEST = 'composite_manifest.csv'
COMPOSITE_JSON = 'composite.json'
EXPORT_MANIFEST = 'export_manifest.csv'
# The reason release.json gives for an image it leaves out because the file
# an earlier export linked has gone, in the form of the export manifest's
# left_out_<reason> outcomes.
LEFT_OUT_FILE_GONE = 'left_out_file_gone'
# The outcome an export manifest row takes once its image file is gone.
IMAGE_MISSING = 'image_missing'

LOCK_HOME = os.path.join('~', '.local', 'state', 'vicarius', 'reef_point_seg', 'export_locks')

# Linux renameat2() flag that swaps two names in one step.
_RENAME_EXCHANGE = 2
_AT_FDCWD = -100

# Tests set this to a callable taking a step name, to kill or fail the
# process at that step. It is None in every real run.
FAULT_HOOK = None


class ReleaseError(ValueError):
    """A release cannot be read or written safely; the message says what to do."""


class HardLinkRefused(ReleaseError):
    """The disk holding an export refuses the hard links every export uses."""


class ImageFolderGone(ReleaseError):
    """Every image an export would publish is a link to a file that has gone,
    where the last release held images; the message names the folder to put back."""


# Errors link() gives on a disk, or across disks, that cannot hold a hard link.
_NO_HARD_LINK_ERRNOS = frozenset({errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP})


def failure_sentence(e):
    """The sentence an annotator answers a stopped export with.

    Parameters:
        e: the exception that stopped the export.
    Returns:
        HardLinkRefused's own plain sentence, or for any other error the
        sentence that the last complete export is unchanged, then the error.
    """
    if isinstance(e, (HardLinkRefused, ImageFolderGone)):
        return str(e)
    return ("The export stopped before it was published, so the last complete export is unchanged "
            f"and no frame was marked exported: {e}")


def _step(name):
    """Mark one step of a publish; a test hook may stop the process here."""
    if FAULT_HOOK is not None:
        FAULT_HOOK(name)


def ast_iso():
    """Now in AST as an ISO time with its offset."""
    return datetime.now(AST).isoformat(timespec='seconds')


def _fsync_dir(path):
    """Flush a folder's entries so a finished rename survives a power cut."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json_atomic(path, data):
    """Write data as JSON to path: a temporary file in the same folder,
    flushed, then renamed over path, then the folder flushed.

    Raises:
        OSError: the write failed; path is left as it was.
    """
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)
    _fsync_dir(os.path.dirname(os.path.abspath(path)))


def exchange(a, b):
    """Swap two existing names in one atomic step (Linux renameat2).

    Returns:
        True when swapped; False when this system or file system cannot
        swap, so the caller falls back to two renames.

    Raises:
        OSError: any other failure; both names are left as they were.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, 'renameat2', None)
    if fn is None:
        return False
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if fn(_AT_FDCWD, os.fsencode(a), _AT_FDCWD, os.fsencode(b), _RENAME_EXCHANGE) == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
        return False
    raise OSError(err, f"could not swap {a} and {b}: {os.strerror(err)}", a)


def lock_path(export_dir):
    """The lock file for one export folder, on this machine's own disk."""
    key = hashlib.sha1(os.path.realpath(export_dir).encode('utf-8')).hexdigest()[:16]
    return os.path.join(os.path.expanduser(LOCK_HOME), key + '.lock')


class LocalLock:
    """An exclusive lock for one export or set, kept on this machine's own
    disk (never on the synced drive), that also records the attempt holding
    it, so the next holder can tell that an attempt was cut.

    take() blocks until the lock is free and returns the record the last
    holder left (None when it finished cleanly); write() replaces the
    record; finish() clears it; release() lets the lock go.
    """

    def __init__(self, key_path):
        self.path = lock_path(key_path)
        self._fh = None

    def take(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, 'a+', encoding='utf-8')
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        self._fh = fh
        fh.seek(0)
        text = fh.read().strip()
        try:
            earlier = json.loads(text) if text else None
        except ValueError:
            earlier = {'generation': ''}
        return earlier if isinstance(earlier, dict) else None

    def write(self, record):
        fh = self._fh
        fh.seek(0)
        fh.truncate()
        if record:
            fh.write(json.dumps(record))
        fh.flush()
        os.fsync(fh.fileno())

    def finish(self):
        if self._fh is not None:
            self.write(None)

    def release(self):
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def _seq(name):
    """Sequence number of a generation folder name, or -1 for any other name."""
    if not name.startswith(GENERATION_PREFIX):
        return -1
    part = name[len(GENERATION_PREFIX):].split('-', 1)[0]
    return int(part) if part.isdigit() else -1


def _count_entries(path):
    """Files and links under path (a folder or one file)."""
    if not os.path.isdir(path) or os.path.islink(path):
        return 1
    n = 0
    for root, dirs, files in os.walk(path):
        n += len(files) + sum(1 for d in dirs if os.path.islink(os.path.join(root, d)))
    return n


def _record_advice(folder):
    """The step that writes a new record for folder: a set is rebuilt on the
    coverage matrix, an export is written again from its annotator."""
    if os.path.isfile(os.path.join(folder, COMPOSITE_JSON)):
        return "rebuild the set on the coverage matrix"
    return "export again from the annotator"


def _unreadable(what, path, folder, error):
    """ReleaseError with one sentence: what cannot be read, why, and the step
    that writes a new one.

    Parameters:
        what: the record's name in the sentence ("The release", "The export manifest").
        path: the file.
        folder: the folder the record describes, for the advice.
        error: the OSError, UnicodeDecodeError, ValueError or csv.Error raised.
    """
    if isinstance(error, UnicodeDecodeError):
        why = "it is not UTF-8 text"
    elif isinstance(error, OSError):
        why = error.strerror or type(error).__name__
    elif isinstance(error, csv.Error):
        why = f"it is not readable CSV: {error}"
    elif isinstance(error, ValueError):
        why = "it is not valid JSON"
    else:
        why = str(error)
    return ReleaseError(f"{what} {path} cannot be read ({why}); {_record_advice(folder)}.")


def read_release(folder):
    """release.json of a generation or set folder as a dict.

    Raises:
        ReleaseError: missing, unreadable, or without its images table; the
            message is one sentence that names the file and the step that
            writes a new one.
    """
    path = os.path.join(folder, RELEASE_FILE)
    try:
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        raise _unreadable("The release", path, folder, e) from e
    if not isinstance(data, dict) or not isinstance(data.get('images'), dict):
        raise ReleaseError(f"The release {path} names no images; {_record_advice(folder)}.")
    return data


def current_generation(export_dir):
    """The current generation folder of an export, or None when it has none.

    Raises:
        ReleaseError: _export/current is not a link to a finished generation
            directly inside _export.
    """
    root = os.path.join(export_dir, RELEASE_DIR)
    link = os.path.join(root, CURRENT)
    if not os.path.lexists(link):
        return None
    target = os.readlink(link) if os.path.islink(link) else ''
    gen = os.path.join(root, target)
    if (not target or os.sep in target or _seq(target) < 0 or not os.path.isdir(gen)
            or os.path.islink(gen)
            or os.path.dirname(os.path.realpath(gen)) != os.path.realpath(root)):
        raise ReleaseError(f"{link} does not name a generation inside {root} "
                           f"(it reads {target or 'nothing'}); export again from the annotator")
    if not os.path.isfile(os.path.join(gen, RELEASE_FILE)):
        raise ReleaseError(f"{link} names {target}, which holds no {RELEASE_FILE}; export again")
    return gen


def is_there(path):
    """True when path can be read: a symbolic link counts only when the file
    it points at is there (os.path.exists follows the link). Exports store
    their images as links, so a link whose file has gone is a missing file."""
    return os.path.exists(path)


def present_names(folder, names):
    """Split {image name: label file name} into (the entries whose image and
    label file are both there in folder/all_images and folder/all_labels,
    sorted names of the entries whose image or label file is not)."""
    images = os.path.join(folder, 'all_images')
    labels = os.path.join(folder, 'all_labels')
    kept, gone = {}, []
    for name, label in names.items():
        if is_there(os.path.join(images, name)) and is_there(os.path.join(labels, label)):
            kept[name] = label
        else:
            gone.append(name)
    return kept, sorted(gone)


def gone_links(folder, names):
    """Sorted names of the entries of {image name: label file name} whose image
    or label file in folder is a symbolic link to a file that has gone. An
    entry with no file at all is not among them: that is the exporter's own
    fault, and write_release refuses it."""
    gone = []
    for name, label in names.items():
        for path in (os.path.join(folder, 'all_images', name), os.path.join(folder, 'all_labels', label)):
            if os.path.islink(path) and not is_there(path):
                gone.append(name)
                break
    return sorted(gone)


def gone_images(folder):
    """Sorted names in folder/all_images that are symbolic links to a file that
    has gone (an earlier export's image whose file was moved or removed)."""
    images = os.path.join(folder, 'all_images')
    if not os.path.isdir(images):
        return []
    return sorted(n for n in os.listdir(images)
                  if os.path.islink(os.path.join(images, n)) and not is_there(os.path.join(images, n)))


def link_target(path):
    """The absolute path a symbolic link at path points at, or path itself
    when it is not a link."""
    if not os.path.islink(path):
        return path
    return os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))


def _gone_file(folder, name, labels=None):
    """Where the gone file of one left-out image was, and what it is.

    Parameters:
        folder: the generation folder.
        name: the image file name in folder/all_images.
        labels: {image name: label file name}, or None.

    Returns:
        (path, 'file') when the image link's file has gone, else
        (path, 'label file') for its label link, the image being there.
    """
    image = os.path.join(folder, 'all_images', name)
    if labels and name in labels and is_there(image):
        return link_target(os.path.join(folder, 'all_labels', labels[name])), 'label file'
    return link_target(image), 'file'


def files_gone_sentence(folder, gone, labels=None):
    """The one sentence an annotator page shows for images an export left out
    because their files are gone: the count, the first name, where its file
    (or, its image being there, its label file) was, and what to do."""
    first = gone[0]
    where, what = _gone_file(folder, first, labels)
    if len(gone) == 1 and what == 'label file':
        return (f"1 image is left out of this export because its label file is gone: {first}, whose label "
                f"file was at {where}; the image is back in the review queue, and exporting it again writes "
                f"a new label file.")
    if len(gone) == 1:
        return (f"1 image is left out of this export because its file is gone: {first}, which was at "
                f"{where}; put the file back there and it returns to the review queue for the next export.")
    return (f"{len(gone)} images are left out of this export because their files are gone, the first "
            f"{first}, whose {what} was at {where}; put the files back where they were and they return to "
            f"the review queue for the next export.")


def _folder_gone_sentence(folder, gone, labels=None):
    """The refusal when every image an export would publish has lost its file."""
    where, what = _gone_file(folder, gone[0], labels)
    if what == 'label file':
        return (f"The export stopped because every image it would publish has lost its label file "
                f"({_count(len(gone), 'image')}, the first {gone[0]}, whose label file was at {where}), so "
                f"nothing changed: the last complete export is unchanged and no image was marked exported; "
                f"put the label files back in {os.path.dirname(where)} and export again.")
    return (f"The export stopped because the image folder cannot be found: every image it would publish "
            f"is a link to a file that is gone ({_count(len(gone), 'image')}, the first {gone[0]}, which was "
            f"at {where}), so nothing changed: the last complete export is unchanged and no image was "
            f"marked exported; put the image folder back at {os.path.dirname(where)} and export again.")


def mark_manifest_missing(folder, gone):
    """Rewrite folder/export_manifest.csv so each exported row whose image is
    in gone reads image_missing, with no image or label file; written by
    rename, so a reader sees the old file or the new one, never half of it.

    Raises:
        OSError: the manifest cannot be read or written, with the path.
    """
    path = os.path.join(folder, EXPORT_MANIFEST)
    if not gone or not os.path.isfile(path):
        return
    stems = {os.path.splitext(n)[0] for n in gone}
    try:
        with open(path, newline='', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        for row in rows:
            if row.get('outcome') in EXPORTED_OUTCOMES and (row.get('image_file') in gone
                                                             or row.get('basename') in stems):
                row.update({'outcome': IMAGE_MISSING, 'image_file': '', 'label_file': '', 'preview_file': ''})
        tmp = f"{path}.tmp-{os.getpid()}"
        with open(tmp, 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as e:
        raise OSError(e.errno, f"VICARIUS could not rewrite the export manifest {path} ({e.strerror})") from e


def names_on_disk(folder):
    """{image name: label file name} for every image under folder/all_images
    that is there (a link whose file has gone is not) and whose label file is
    under folder/all_labels."""
    images = os.path.join(folder, 'all_images')
    labels = os.path.join(folder, 'all_labels')
    out = {}
    if not os.path.isdir(images):
        return out
    for name in sorted(os.listdir(images)):
        label = os.path.splitext(name)[0] + '.txt'
        if is_there(os.path.join(images, name)) and os.path.isfile(os.path.join(labels, label)):
            out[name] = label
    return out


def names_from_export_manifest(folder):
    """{image name: label file name} for every row export_manifest.csv marks
    exported, or None when the folder has no manifest."""
    path = os.path.join(folder, EXPORT_MANIFEST)
    if not os.path.isfile(path):
        return None
    out = {}
    try:
        with open(path, newline='', encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                if row.get('outcome') in EXPORTED_OUTCOMES and row.get('image_file') and row.get('label_file'):
                    out[os.path.basename(row['image_file'])] = os.path.basename(row['label_file'])
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise _unreadable("The export manifest", path, folder, e) from e
    return out


def manifest_outcomes(folder):
    """{basename: outcome} of every row of folder/export_manifest.csv; {} when
    it has none or cannot be read (the publish then carries nothing forward)."""
    path = os.path.join(folder, EXPORT_MANIFEST)
    try:
        with open(path, newline='', encoding='utf-8') as fh:
            return {row.get('basename', ''): row.get('outcome', '') for row in csv.DictReader(fh)}
    except (OSError, UnicodeDecodeError, csv.Error):
        return {}


def names_from_composite(folder):
    """{image name: label file name} for a set built before release.json:
    its composite.json negatives and every image composite_manifest.csv
    gives a mask. None when the folder has no composite.json."""
    read = _read_composite(folder)
    return None if read is None else read[0]


def _composite_stems(folder):
    """The image stems a set built before release.json names (its
    composite.json negatives and every composite_manifest.csv row), or None
    when the folder has no composite.json.

    Raises:
        ReleaseError: composite.json or composite_manifest.csv cannot be read,
            or composite.json is not a JSON object.
    """
    path = os.path.join(folder, COMPOSITE_JSON)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as fh:
            meta = json.load(fh)
    except (OSError, ValueError) as e:
        raise _unreadable("The set's", path, folder, e) from e
    if not isinstance(meta, dict):
        raise ReleaseError(f"The set's {path} cannot be read (it is not a JSON object); "
                           f"{_record_advice(folder)}.")
    stems = set()
    for entry in (meta.get('negatives') or []):
        name = entry.get('basename') if isinstance(entry, dict) else entry
        if name:
            stems.add(os.path.splitext(os.path.basename(str(name)))[0])
    mpath = os.path.join(folder, COMPOSITE_MANIFEST)
    if os.path.isfile(mpath):
        try:
            with open(mpath, newline='', encoding='utf-8') as fh:
                for row in csv.DictReader(fh):
                    if row.get('basename'):
                        stems.add(os.path.splitext(os.path.basename(row['basename']))[0])
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            raise _unreadable("The set's", mpath, folder, e) from e
    return stems


def _read_composite(folder):
    """({image name: label file name}, sorted stems named but with no image in
    all_images) for a set built before release.json, or None when the folder
    has no composite.json. Raises ReleaseError as _composite_stems does."""
    stems = _composite_stems(folder)
    if stems is None:
        return None
    images = os.path.join(folder, 'all_images')
    present = sorted(os.listdir(images)) if os.path.isdir(images) else []
    names = {n: os.path.splitext(n)[0] + '.txt' for n in present if os.path.splitext(n)[0] in stems}
    found = {os.path.splitext(n)[0] for n in names}
    return names, sorted(stems - found)


def recorded_stems(folder):
    """Stems of the images folder's record lists, with no test that each file
    is still there: its release.json, else its export manifest's exported
    rows, else its composite.json; with no record that can be read, every
    entry of all_images, a link whose file has gone included."""
    try:
        if os.path.isfile(os.path.join(folder, RELEASE_FILE)):
            return {os.path.splitext(n)[0] for n in read_release(folder)['images']}
        names = names_from_export_manifest(folder)
        if names is not None:
            return {os.path.splitext(n)[0] for n in names}
        stems = _composite_stems(folder)
        if stems is not None:
            return set(stems)
    except (OSError, ValueError):
        pass
    images = os.path.join(folder, 'all_images')
    return {os.path.splitext(n)[0] for n in os.listdir(images)} if os.path.isdir(images) else set()


class TrainingView:
    """What Train reads from one training source.

    Attributes:
        root: the folder the release lives in (a generation, or the source).
        image_dir, label_dir: its all_images and all_labels folders.
        names: {image name: label file name} Train reads, or None when the
            source names nothing (every image is read, as before).
        source: 'release', 'export_manifest', 'composite' or 'none'.
        unnamed_images, unnamed_labels: files on disk no release names.
        missing: named images of an old export or set that Train skips,
            because the image or its label file is not on disk.
        missing_images, missing_labels: what an old record names that is not
            on disk, for the lines (a set's missing images are named by stem).
    """

    def __init__(self, root, names, source):
        self.root = root
        self.image_dir = os.path.join(root, 'all_images')
        self.label_dir = os.path.join(root, 'all_labels')
        self.names = names
        self.source = source
        self.unnamed_images = []
        self.unnamed_labels = []
        self.missing = []
        self.missing_images = []
        self.missing_labels = []

    def warning_lines(self):
        """One plain sentence per kind of file Train leaves out, or none; the
        training log prints each after "WARNING: ", the Train panel as it is."""
        lines = []
        where = _SOURCE_WORDS.get(self.source, self.source)
        if self.unnamed_images:
            lines.append(_left_out_sentence(len(self.unnamed_images), "image", self.image_dir, where))
        if self.unnamed_labels:
            lines.append(_left_out_sentence(len(self.unnamed_labels), "label file", self.label_dir, where))
        if self.missing_images:
            lines.append(_skipped_sentence(where, self.missing_images, "image", self.image_dir,
                                           ("it", "them")))
        if self.missing_labels:
            lines.append(_skipped_sentence(where, self.missing_labels, "label file", self.label_dir,
                                           ("its image", "their images")))
        return lines


def _count(n, noun, plural=None):
    """'1 image', '2 images': a count with its noun in the right number."""
    return f"{n} {noun}" if n == 1 else f"{n} {plural or noun + 's'}"


# How a left-out line names the record a source's files are checked against.
_SOURCE_WORDS = {
    'release': "the source's release",
    'export_manifest': "the source's export manifest",
    'composite': "the set's composite.json",
}


def _skipped_sentence(where, names, noun, folder, skipped):
    """'The source's export manifest names the image a.jpg, which is not in
    <folder>, so Train skips it.', or for more than one: 'names 2 images that
    are not in <folder>, the first a.jpg, so Train skips them.'"""
    lead = where[0].upper() + where[1:]
    if len(names) == 1:
        return f"{lead} names the {noun} {names[0]}, which is not in {folder}, so Train skips {skipped[0]}."
    return (f"{lead} names {len(names)} {noun}s that are not in {folder}, the first {names[0]}, "
            f"so Train skips {skipped[1]}.")


def _missing_sentence(view, missing_images, missing_labels):
    """The refusal for a release that lists files that are not there: how
    many, of which kind, and the first one, in one sentence."""
    n = len(missing_images) + len(missing_labels)
    advice = _record_advice(view.root)
    if n == 1:
        kind, name = ("image", missing_images[0]) if missing_images else ("label file", missing_labels[0])
        return f"The release in {view.root} lists 1 file that is missing, the {kind} {name}; {advice}."
    parts = " and ".join(p for p in (_count(len(missing_images), 'image') if missing_images else '',
                                      _count(len(missing_labels), 'label file') if missing_labels else '') if p)
    first = (missing_images or missing_labels)[0]
    return f"The release in {view.root} lists {n} files that are missing ({parts}), the first {first}; {advice}."


def _left_out_sentence(n, noun, folder, where):
    """'1 image in <folder> is not named by <where>, so Train does not read it.'
    with the plural for any other count."""
    if n == 1:
        return f"1 {noun} in {folder} is not named by {where}, so Train does not read it."
    return f"{n} {noun}s in {folder} are not named by {where}, so Train does not read them."


def training_view(src_dir):
    """Resolve a training source once into the files Train may read.

    A source with _export/current reads its current generation's
    release.json; a cross-project set reads its own release.json; an export
    made before releases reads the rows export_manifest.csv marks exported,
    and a set made before releases reads composite.json and
    composite_manifest.csv. A source with none of these names nothing.

    Raises:
        FileNotFoundError: all_images or all_labels is missing.
        ReleaseError: the pointer or release.json is broken, or a release
            names an image or label file that is not there.
    """
    src = os.path.abspath(src_dir)
    gen = current_generation(src)
    if gen is not None:
        view = TrainingView(gen, read_release(gen)['images'], 'release')
    elif os.path.isfile(os.path.join(src, RELEASE_FILE)):
        view = TrainingView(src, read_release(src)['images'], 'release')
    else:
        names = names_from_export_manifest(src)
        source, composite_gone = 'export_manifest', []
        if names is None:
            read = _read_composite(src)
            source = 'composite'
            names, composite_gone = (None, []) if read is None else read
        if names is None:
            source = 'none'
        view = TrainingView(src, names, source)
        view.missing_images = list(composite_gone)
    for folder in (view.image_dir, view.label_dir):
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Source directory {folder} does not exist")
    if view.names is None:
        return view
    on_disk = set(os.listdir(view.image_dir))
    labels = set(os.listdir(view.label_dir))
    # Presence follows links: an image or label file stored as a link to a
    # file that has gone is missing, though the folder still lists the link.
    missing_images = sorted(n for n in view.names if not is_there(os.path.join(view.image_dir, n)))
    missing_labels = sorted(lbl for n, lbl in view.names.items()
                            if n not in missing_images and not is_there(os.path.join(view.label_dir, lbl)))
    if view.source == 'release' and (missing_images or missing_labels):
        raise ReleaseError(_missing_sentence(view, missing_images, missing_labels))
    # A file the record names is never also called unnamed, even when Train
    # skips it because its image or label file is gone.
    view.unnamed_images = sorted(on_disk - set(view.names))
    view.unnamed_labels = sorted(labels - set(view.names.values()))
    if missing_images or missing_labels:
        gone = set(missing_images) | {n for n, lbl in view.names.items() if lbl in missing_labels}
        view.missing = sorted(gone)
        view.missing_images = sorted(view.missing_images + missing_images)
        view.missing_labels = missing_labels
        view.names = {n: lbl for n, lbl in view.names.items() if n not in gone}
    return view


def write_release(folder, names, extra=None):
    """Write folder/release.json naming exactly these images and labels.

    Raises:
        ReleaseError: a named image or label file is not in folder.
    """
    images = os.path.join(folder, 'all_images')
    labels = os.path.join(folder, 'all_labels')
    missing = [n for n, lbl in names.items()
               if not is_there(os.path.join(images, n)) or not os.path.isfile(os.path.join(labels, lbl))]
    if missing:
        raise ReleaseError(f"{_count(len(missing), 'named image or label file', 'named images or label files')} "
                           f"{'is' if len(missing) == 1 else 'are'} not in {folder}, "
                           f"so it is not published: {', '.join(missing[:5])}")
    data = {'schema_version': RELEASE_SCHEMA_VERSION, 'published_at': ast_iso(),
            'n_images': len(names), 'n_empty': sum(1 for lbl in names.values()
                                                    if os.path.getsize(os.path.join(labels, lbl)) == 0),
            'images': dict(sorted(names.items()))}
    data.update(extra or {})
    write_json_atomic(os.path.join(folder, RELEASE_FILE), data)
    return data


def _seed_entry(src, dst, retarget_from=None):
    """Place one export entry in a new generation without copying an image:
    a symbolic link is made again (a relative one re-aimed when retarget_from
    names the folder it was relative to), a regular file is hard linked."""
    if os.path.islink(src):
        target = os.readlink(src)
        if retarget_from and not os.path.isabs(target):
            real = os.path.normpath(os.path.join(retarget_from, target))
            target = os.path.relpath(real, os.path.dirname(dst))
        os.symlink(target, dst)
    elif os.path.isfile(src):
        try:
            os.link(src, dst)
        except OSError as e:
            if e.errno not in _NO_HARD_LINK_ERRNOS:
                raise
            raise HardLinkRefused(
                f"The export stopped because the disk holding {os.path.dirname(dst)} does not allow hard "
                f"links, which every export uses to carry the last export's files forward without copying "
                f"them, so nothing changed: the last complete export is unchanged and no frame was marked "
                f"exported.") from e


def _seed_folder(src_dir, dst_dir, retarget=False):
    """Fill dst_dir with every entry of src_dir by _seed_entry."""
    os.makedirs(dst_dir, exist_ok=True)
    if not os.path.isdir(src_dir):
        return
    for name in sorted(os.listdir(src_dir)):
        _seed_entry(os.path.join(src_dir, name), os.path.join(dst_dir, name),
                    retarget_from=src_dir if retarget else None)


def _seed_generation(src_root, gen, retarget=False):
    """Seed a generation from src_root (a generation, or the export's own top)."""
    for sub in ('all_images', 'all_labels'):
        _seed_folder(os.path.join(src_root, sub), os.path.join(gen, sub), retarget=retarget)
    for name in COPIED_FILES:
        src = os.path.join(src_root, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(gen, name))


class ExportAttempt:
    """One export of one export folder, published only when complete.

    Attributes:
        export_dir: the export folder.
        gen_dir: the new generation the caller writes the batch into.
        notice: one sentence when the attempt before this one was cut, else ''.
        published: True once the pointer names gen_dir.
    """

    def __init__(self, export_dir, log=None):
        if not export_dir or not os.path.isdir(export_dir):
            raise ReleaseError(f"export folder {export_dir!r} does not exist")
        self.export_dir = os.path.abspath(export_dir)
        self.root = os.path.join(self.export_dir, RELEASE_DIR)
        self.log = log or (lambda _m: None)
        self.gen_dir = None
        self.notice = ''
        self.published = False
        # Images publish() left out because the file an earlier export linked
        # has gone, and the sentence the annotator page shows for them.
        self.files_gone = []
        self.files_gone_sentence = None
        # The entries publish() took out of the new generation for those
        # images: [(path, 'unlinked' | 'set aside')].
        self.taken_out = []
        self.stamp = stamp_now()
        self._lock = LocalLock(self.export_dir)
        self._current = None
        # The one folder _take_out may change: the generation __enter__ made.
        self._made_gen = None

    # -- lock and the record of the attempt in it ---------------------------
    def _take_lock(self):
        earlier = self._lock.take()
        self._lock.write({'pid': os.getpid(), 'export_dir': self.export_dir, 'started_at': ast_iso(),
                          'generation': ''})
        return earlier

    def _write_record(self, record):
        self._lock.write(record)

    def _release_lock(self):
        self._lock.release()

    # -- setting aside what a cut left --------------------------------------
    def _set_aside(self, path, rel_name=None):
        """Move one leftover into <export>/_superseded/<stamp>/; returns its entry count."""
        n = _count_entries(path)
        supersede(path, base_dir=self.export_dir, stamp=self.stamp, log=self.log, rel_name=rel_name)
        return n

    def _recover(self, earlier):
        """Move aside every piece a cut attempt left and every generation older
        than the one before the current one; set self.notice when a cut is found."""
        self._current = current_generation(self.export_dir)
        cur_name = os.path.basename(self._current) if self._current else None
        previous = read_release(self._current).get('previous') if self._current else None
        pieces = folders = 0
        if os.path.isdir(self.root):
            for name in sorted(os.listdir(self.root)):
                path = os.path.join(self.root, name)
                if name.startswith('.current-'):
                    if os.path.islink(path):
                        os.unlink(path)
                    continue
                if _seq(name) < 0 or name in (cur_name, previous) or os.path.islink(path):
                    continue
                finished = os.path.isfile(os.path.join(path, RELEASE_FILE))
                if not finished or not cur_name or _seq(name) > _seq(cur_name):
                    pieces += self._set_aside(path)
                    folders += 1
                else:
                    self._set_aside(path)
        cut_by_record = bool(earlier) and earlier.get('generation') != cur_name
        if folders or cut_by_record:
            if folders:
                self.notice = (f"The export before this one was cut before it was published, so VICARIUS moved "
                               f"its pieces ({pieces} files in {folders} folder(s)) to "
                               f"{HOLDING_DIR}/{self.stamp} and left the last complete export as it was.")
            else:
                self.notice = ("The export before this one was cut before it wrote anything, so there was "
                               "nothing to move and the last complete export is as it was.")
            self.log(f"[export] {self.notice}")
        _step('recovered')

    # -- the top-level links -------------------------------------------------
    def _link_name(self, name):
        """Make <export>/<name> the fixed link into _export/current/<name>,
        swapping out a real file or folder in one step and moving it aside.
        Returns True when a real file or folder was moved aside."""
        top = os.path.join(self.export_dir, name)
        want = os.path.join(RELEASE_DIR, CURRENT, name)
        if os.path.islink(top) and os.readlink(top) == want:
            return False
        tmp = os.path.join(self.export_dir, f'.{name}.release-link')
        if os.path.lexists(tmp):
            if os.path.islink(tmp):
                os.unlink(tmp)
            else:
                self._set_aside(tmp, rel_name=name)
        os.symlink(want, tmp)
        if not os.path.lexists(top):
            os.rename(tmp, top)
            return False
        if os.path.islink(top):
            os.replace(tmp, top)
            return False
        if exchange(tmp, top):
            self._set_aside(tmp, rel_name=name)
        else:
            self._set_aside(top, rel_name=name)
            os.rename(tmp, top)
        return True

    def _link_top(self, prefix=''):
        """Link every published name of the current generation at the top;
        returns the names whose real file or folder was moved aside."""
        gen = current_generation(self.export_dir)
        moved = []
        for name in PUBLISHED_NAMES:
            if gen and os.path.lexists(os.path.join(gen, name)):
                if self._link_name(name):
                    moved.append(name)
                if prefix:
                    _step(f'{prefix}{name}')
        return moved

    # -- generations ---------------------------------------------------------
    def _new_generation_name(self):
        seqs = [_seq(n) for n in os.listdir(self.root)] if os.path.isdir(self.root) else []
        return f"{GENERATION_PREFIX}{max(seqs + [0]) + 1:04d}-{self.stamp}"

    def _switch_to(self, gen):
        tmp = os.path.join(self.root, f'.current-{os.getpid()}')
        if os.path.lexists(tmp):
            os.unlink(tmp)
        os.symlink(os.path.basename(gen), tmp)
        os.replace(tmp, os.path.join(self.root, CURRENT))
        _fsync_dir(self.root)

    def _needs_move_in(self):
        if self._current is not None:
            return False
        return any(os.path.lexists(os.path.join(self.export_dir, n))
                   and not os.path.islink(os.path.join(self.export_dir, n)) for n in PUBLISHED_NAMES)

    def _move_in_old_export(self):
        """Put an export made before generations into its first generation,
        with the old export readable at its own names at every instant."""
        os.makedirs(self.root, exist_ok=True)
        gen = os.path.join(self.root, self._new_generation_name())
        os.makedirs(gen)
        _seed_generation(self.export_dir, gen, retarget=True)
        names = names_from_export_manifest(gen)
        if names is None:
            names = names_on_disk(gen)
        names, _gone = present_names(gen, names)
        write_release(gen, names, {'generation': os.path.basename(gen), 'previous': None,
                                   'moved_in_from': 'the export folder itself, written before generations'})
        _step('migrate_seeded')
        self._switch_to(gen)
        self._current = gen
        _step('migrate_switched')
        self._link_top(prefix='migrate_linked_')
        self.log(f"[export] moved the existing export into {RELEASE_DIR}/{os.path.basename(gen)}")
        _step('migrate_done')

    def __enter__(self):
        earlier = self._take_lock()
        try:
            _step('locked')
            self._recover(earlier)
            if self._needs_move_in():
                self._move_in_old_export()
            elif self._current is not None and self._link_top():
                # A first export cut after its switch left the old flat
                # files at the top; linking them just now moved them aside.
                self.notice = (f"The export before this one was cut while it moved the old export in, so "
                               f"VICARIUS finished moving the old export in; its flat files are in "
                               f"{HOLDING_DIR}/{self.stamp} and the last complete export is as it was.")
                self.log(f"[export] {self.notice}")
            os.makedirs(self.root, exist_ok=True)
            self.gen_dir = os.path.join(self.root, self._new_generation_name())
            os.makedirs(self.gen_dir)
            self._made_gen = self.gen_dir
            rec = {'pid': os.getpid(), 'export_dir': self.export_dir, 'started_at': ast_iso(),
                   'generation': os.path.basename(self.gen_dir)}
            self._write_record(rec)
            if self._current is not None:
                _seed_generation(self._current, self.gen_dir)
            else:
                for sub in ('all_images', 'all_labels'):
                    os.makedirs(os.path.join(self.gen_dir, sub), exist_ok=True)
            if self.notice:
                with open(os.path.join(self.gen_dir, 'export_log.txt'), 'a', encoding='utf-8') as fh:
                    fh.write(f"{ast_iso()} - {self.notice}\n")
            _step('seeded')
        except BaseException:
            self._release_lock()
            raise
        return self

    def _last_release_size(self):
        """How many images the release this export replaces names; 0 when
        there is none or it cannot be read."""
        if self._current is None:
            return 0
        try:
            return len(read_release(self._current)['images'])
        except (OSError, ValueError):
            return 0

    def _log_left_out(self, line):
        """Write line, the sentence the page shows for images the release
        leaves out because their files are gone, in the generation's export log.

        Raises:
            OSError: the log cannot be written, with the folder.
        """
        try:
            with open(os.path.join(self.gen_dir, 'export_log.txt'), 'a', encoding='utf-8') as fh:
                fh.write(f"{ast_iso()} - {line}\n")
        except OSError as e:
            raise OSError(e.errno, f"VICARIUS could not write the export log in {self.gen_dir} "
                                   f"({e.strerror})") from e

    def _left_out_plan(self):
        """(labels, names, gone): every image the generation names with its
        label file, those it will publish, and those it leaves out because
        the file an earlier export linked has gone.

        Raises:
            ImageFolderGone: every image would be left out and the last
                release held some; nothing is changed.
        """
        labels = names_from_export_manifest(self.gen_dir)
        if labels is None:
            labels = names_on_disk(self.gen_dir)
        gone = sorted(set(gone_links(self.gen_dir, labels)) | set(gone_images(self.gen_dir)))
        names = {n: lbl for n, lbl in labels.items() if n not in gone}
        if gone and not names and self._last_release_size() > 0:
            raise ImageFolderGone(_folder_gone_sentence(self.gen_dir, gone, labels))
        return labels, names, gone

    def files_to_leave_out(self):
        """The images publish() will leave out because the file an earlier
        export linked has gone, sorted. Each annotator clears and saves its
        exported mark for these before it calls publish(), so a cut after
        the switch still leaves them in its queue.

        Raises:
            ImageFolderGone: as publish() would, before anything changes.
        """
        return self._left_out_plan()[2]

    def _take_out(self, gone, labels):
        """Take each left-out image's entries out of this new, unpublished
        generation, so a file put back later never brings back a link the
        manifest no longer counts.

        Only gen_dir/all_images/<image> and gen_dir/all_labels/<label> are
        touched, and only while gen_dir is the generation this attempt made
        and holds no release.json; any other folder is refused (ReleaseError). A symbolic link is unlinked (no file content goes with it);
        a label file another generation also names (a hard link) is
        unlinked, its content staying there; a file whose only name is here
        is moved to <export>/_superseded/<stamp>/, never deleted. The
        published and superseded generations are not touched.

        Returns:
            [(path, 'unlinked' | 'set aside')].
        """
        own = self._made_gen
        if (self.published or not self.gen_dir or not own
                or os.path.realpath(self.gen_dir) != os.path.realpath(own)
                or os.path.lexists(os.path.join(self.gen_dir, RELEASE_FILE))):
            raise ReleaseError(f"VICARIUS takes entries out of the attempt's own new generation only, before "
                               f"its release is written, so it leaves {self.gen_dir} as it is")
        done = []
        for name in gone:
            label = labels.get(name) or os.path.splitext(name)[0] + '.txt'
            for path in (os.path.join(self.gen_dir, 'all_images', os.path.basename(name)),
                         os.path.join(self.gen_dir, 'all_labels', os.path.basename(label))):
                if not os.path.lexists(path):
                    continue
                if os.path.islink(path) or os.stat(path).st_nlink > 1:
                    os.unlink(path)
                    done.append((path, 'unlinked'))
                else:
                    self._set_aside(path, rel_name=os.path.join(os.path.basename(self.gen_dir),
                                                                os.path.relpath(path, self.gen_dir)))
                    done.append((path, 'set aside'))
        return done

    def _carried_left_out(self, names, gone):
        """The last release's left-out images still left out: not published
        now, not newly gone, and their manifest row still image_missing, so
        the record stays until the image is exported again."""
        if not self._current:
            return {}
        try:
            earlier = read_release(self._current).get('left_out') or {}
        except (OSError, ValueError):
            return {}
        outcomes = manifest_outcomes(self.gen_dir)
        return {n: why for n, why in earlier.items()
                if n not in names and n not in gone and outcomes.get(os.path.splitext(n)[0]) == IMAGE_MISSING}

    def publish(self):
        """Name the finished generation's images in release.json and switch
        the pointer to it; then link the top names and move old generations aside.

        Returns:
            The release.json contents.

        An image an earlier export linked whose file has since gone is left
        out of the release, recorded in it as left out with reason
        left_out_file_gone, its manifest row set to image_missing and named in
        the generation's export log and in files_gone_sentence for the page,
        so one moved file never stops every later export. Its link and label
        entry are taken out of this new generation only (_take_out), so a
        file put back later never brings back a link the manifest does not
        count; the record stays in each later release while its manifest row
        reads image_missing. When every image would be left out so and the
        last release held some, the publish is refused (ImageFolderGone) and
        nothing changes.

        Raises:
            ReleaseError: the generation names a file it does not hold at
                all; it is left unpublished, and the next export moves it aside.
            ImageFolderGone: every image is a link to a file that has gone,
                where the last release held images; left unpublished likewise.
        """
        _step('publish_started')
        labels, names, gone = self._left_out_plan()
        extra = {'generation': os.path.basename(self.gen_dir),
                 'previous': os.path.basename(self._current) if self._current else None}
        if gone:
            mark_manifest_missing(self.gen_dir, gone)
            self.files_gone = gone
            self.files_gone_sentence = files_gone_sentence(self.gen_dir, gone, labels)
            self._log_left_out(self.files_gone_sentence)
            self.taken_out = self._take_out(gone, labels)
            self._log_left_out("Taken out of the new generation " + os.path.basename(self.gen_dir) + ": "
                               + "; ".join(f"{os.path.relpath(path, self.gen_dir)} ({how})"
                                           for path, how in self.taken_out) + ".")
        left_out = {**self._carried_left_out(names, gone), **{n: LEFT_OUT_FILE_GONE for n in gone}}
        if left_out:
            extra['left_out'] = dict(sorted(left_out.items()))
        previous = extra['previous']
        release = write_release(self.gen_dir, names, extra)
        _step('release_written')
        self._switch_to(self.gen_dir)
        self.published = True
        _step('switched')
        self._link_top()
        _step('linked')
        keep = {os.path.basename(self.gen_dir), previous}
        for name in sorted(os.listdir(self.root)):
            path = os.path.join(self.root, name)
            if _seq(name) >= 0 and name not in keep and not os.path.islink(path):
                self._set_aside(path)
        _step('rotated')
        return release

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.published:
                self._lock.finish()
        finally:
            self._release_lock()
        return False
