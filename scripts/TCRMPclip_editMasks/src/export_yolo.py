"""
YOLO Segmentation format export.

Produces:
  all_images/   — symlinks (or copies) of raw images
  all_labels/   — one .txt per image with normalized polygon coords
  data.yaml     — YOLO dataset config
  class_map.json — persistent species -> class_id mapping
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# scripts/ holds the shared _reefreview package; this file sits at
# scripts/<app>/src/export_yolo.py in every app that copies it.
_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _reefreview import negatives as NEG  # noqa: E402
from _superseded import stamp_now, supersede  # noqa: E402

log = logging.getLogger(__name__)


def load_class_map(export_dir):
    """Load persistent class_map.json, or return empty dict."""
    path = os.path.join(export_dir, 'class_map.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_class_map(export_dir, class_map):
    """Save class_map.json, replacing the file by rename."""
    path = os.path.join(export_dir, 'class_map.json')
    _write_text_replacing(path, json.dumps(class_map, indent=2))


def get_or_create_class_id(class_map, species_code):
    """Get class_id for a species, creating a new one if needed."""
    if species_code in class_map:
        return class_map[species_code]
    new_id = len(class_map)
    class_map[species_code] = new_id
    return new_id


def join_polygons(polygons):
    """Join several flat polygons [x1,y1,...] into ONE flat polygon by bridging
    each next polygon at its nearest vertex pair to the running polygon (the
    ultralytics merge_multi_segment idea). YOLO-seg holds one polygon per
    instance, so a multi-part mask (a merge) must export as one line, not N."""
    polys = [list(p) for p in polygons if p and len(p) >= 6]
    if not polys:
        return []
    if len(polys) == 1:
        return polys[0]
    polys.sort(key=len, reverse=True)
    merged = polys[0]
    for poly in polys[1:]:
        mx, my = merged[0::2], merged[1::2]
        px, py = poly[0::2], poly[1::2]
        best = None
        for i in range(len(mx)):
            for j in range(len(px)):
                d = (mx[i] - px[j]) ** 2 + (my[i] - py[j]) ** 2
                if best is None or d < best[0]:
                    best = (d, i, j)
        _, i, j = best
        rotated = poly[2 * j:] + poly[:2 * j]          # start poly at vertex j
        bridge = rotated + rotated[:2]                  # come back to its start
        merged = merged[:2 * i + 2] + bridge + merged[2 * i:]  # insert after vertex i, return to it
    return merged


def mask_to_yolo_line(polygon_norm, class_id):
    """Convert one normalized polygon to a YOLO segmentation label line.

    Args:
        polygon_norm: flat list [x1, y1, x2, y2, ...] normalized 0-1
        class_id: integer class ID

    Returns:
        string line for .txt label file
    """
    coords = ' '.join(f'{v:.6f}' for v in polygon_norm)
    return f'{class_id} {coords}'


def _project_id_from_dir(export_dir):
    """Nearest run_* path segment of export_dir (with the run_ prefix
    stripped so it matches project.json's unprefixed 'id' field, which is
    what the label-coverage matrix keys registry rows by), else its parent
    folder name. Mirrors app.py's _derive_project_id (kept local here since
    export_yolo must not import the Flask app module)."""
    parts = os.path.abspath(export_dir).split(os.sep)
    for p in reversed(parts):
        if p.startswith('run_'):
            return p[len('run_'):]
    return os.path.basename(os.path.dirname(os.path.abspath(export_dir))) or 'project'


def _upsert_registry_for_frame(filename, seg, export_dir, reviewer=''):
    """Upsert every mask of this frame (accepted AND rejected) into the
    permanent cross-project mask registry, keyed by canonical uid, then
    remove the frame's rows whose mask is no longer on it: a uid hashes the
    mask's footprint, so a redrawn, merged or deleted mask leaves its old
    row behind. The prune runs only when every mask of the frame was
    recorded, and only for a run project (TCRMP_PROJECT_ID set, or a run_*
    folder in export_dir): every Annotate Images session records under the
    one project id _standalone, where a frame name can belong to another
    session. Never raises: a registry hiccup must never break the export.
    """
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        scripts_dir = os.path.dirname(os.path.dirname(here))
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from _reefreview.mask_registry import MaskRegistry, build_registry_record

        reg = MaskRegistry()
        # The orchestrator stamps TCRMP_PROJECT_ID (project.json's unprefixed
        # 'id') into os.environ for the annotator apps; the label-coverage
        # matrix (_matrix/builder.py) groups/looks up registry rows by that
        # SAME unprefixed id. Prefer it so registry writes and matrix reads
        # agree on the key; fall back to the (also unprefixed) dir-derived id
        # for a standalone launch with no orchestrator env.
        env_project_id = os.environ.get('TCRMP_PROJECT_ID')
        project_id = env_project_id or _project_id_from_dir(export_dir)
        project_name = project_id

        keep_uids, recorded_all = set(), True
        for mask in seg.get('masks', []):
            try:
                # Identity: the mask's own reviewer wins, else the export-time
                # session reviewer the caller passed; blank stays blank.
                rec = build_registry_record(
                    filename, mask, project_id, project_name,
                    reviewer=(mask.get('reviewer') or reviewer))
                if rec is None:
                    recorded_all = False
                    continue
                keep_uids.add(rec['uid'])
                reg.upsert(rec)
            except Exception as e:
                recorded_all = False
                log.warning("Registry upsert failed for a mask in %s (non-fatal): %s",
                            filename, e)
        in_run_project = bool(env_project_id) or any(
            part.startswith('run_') for part in os.path.abspath(export_dir).split(os.sep))
        if recorded_all and in_run_project:
            removed = reg.prune_frame(project_id, os.path.basename(filename), keep_uids)
            if removed:
                log.info("Registry: removed %d row(s) of %s whose mask is no longer on the frame",
                         removed, filename)
    except Exception as e:
        log.warning("Registry upsert failed for %s (non-fatal): %s", filename, e)


def _write_export_eml(export_dir, stats, name_dir=None):
    """Emit eml.xml beside this export (spec Task 12). Never raises: an
    EML failure must never break the export. name_dir is the folder the
    dataset is named from (default export_dir), the export folder when the
    file is written into one of its generations.

    The try/except below deliberately covers the sys.path setup and the
    import too, not just the write_eml() call: it mirrors
    _upsert_registry_for_frame's broad wrap above, on the same reasoning
    (an export must complete even if _reefreview cannot be reached at all,
    not only if write_eml itself raises).
    """
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        scripts_dir = os.path.dirname(os.path.dirname(here))
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from _reefreview.eml_writer import write_eml

        dataset_name = _project_id_from_dir(name_dir or export_dir)
        description = (
            "YOLO-seg export for %s: %d images, %d masks, %d negatives, "
            "%d classes." % (
                dataset_name, stats.get('exported_images', 0),
                stats.get('exported_masks', 0), stats.get('exported_empty', 0),
                stats.get('total_classes', 0),
            )
        )
        if stats.get('left_out_text'):
            description += ' ' + stats['left_out_text']
        write_eml(export_dir, dataset_name, description)
    except Exception as e:
        log.warning("EML write failed for %s (non-fatal): %s", export_dir, e)


def _write_text_replacing(path, text):
    """Write text to path through a temporary file renamed over it, so the
    file a reader (or an earlier export generation sharing it by hard link)
    holds is never truncated part way."""
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def update_data_yaml(export_dir, class_map, path_dir=None):
    """Write/overwrite data.yaml with current class mapping.

    path_dir: the folder the file's `path:` line names (default export_dir);
    an export written into a generation names the export folder, whose
    all_images link reads the current generation."""
    # Sort by class_id for deterministic output
    sorted_names = sorted(class_map.items(), key=lambda x: x[1])

    lines = [
        f'path: {os.path.abspath(path_dir or export_dir)}',
        'train: all_images',
        'val: all_images',
        f'nc: {len(sorted_names)}',
        'names:',
    ]
    for species, cid in sorted_names:
        lines.append(f'  {cid}: {species}')

    path = os.path.join(export_dir, 'data.yaml')
    _write_text_replacing(path, '\n'.join(lines) + '\n')
    log.info("Updated data.yaml with %d classes", len(sorted_names))


def _export_labels(segmentations, class_map, labels):
    """The label set the negative rule runs over.

    When the session names its labels (the labels the person is asked about),
    those alone: an accepted mask or a class-map class of another label never
    makes the project's signed negatives unanswered, because nobody is asked
    to answer it absent. With no labels given (a direct call outside a
    session), the class map's classes and the labels of this batch's accepted
    masks stand in, so an empty label file still needs an absent answer for
    every class it trains.
    """
    if labels is not None:
        return sorted({str(c).strip() for c in labels if str(c).strip()})
    codes = {str(c).strip() for c in (class_map or {}) if str(c).strip()}
    for seg in segmentations.values():
        masks = seg.get('masks') if isinstance(seg, dict) else None
        if not isinstance(masks, list):
            continue
        for m in masks:
            if (isinstance(m, dict) and m.get('status') == 'accepted' and not m.get('review')
                    and isinstance(m.get('species'), str) and m['species'].strip()
                    and m['species'] != 'REVIEW'):
                codes.add(m['species'].strip())
    return sorted(codes)


def _withdraw_earlier_exports(left_out, images_dir, labels_dir, export_dir, out_dir=None):
    """Move the earlier training files of every left-out frame aside.

    A frame exported before and left out now (sent back for review and still
    undecided, say) must leave the training set: its old label file, which
    trains as a negative when empty, and its image entry move unchanged into
    <export_dir>/_superseded/<YYYYMMDD-HHMMSS>/, since images and annotation
    files are never deleted. A frame never exported before moves nothing.

    Args:
        left_out: {filename: reason} of this export.
        images_dir: the export's all_images folder.
        labels_dir: the export's all_labels folder.
        export_dir: the folder the holding folder hangs from.
        out_dir: the folder images_dir and labels_dir sit in (default
            export_dir); each file keeps its path relative to it under the
            stamp folder, so a generation's files are held as all_labels/...

    Returns:
        How many frames had earlier files to move.

    Raises:
        OSError: a move failed; that file stays where it was.
    """
    stamp = None
    withdrawn = 0
    for filename in sorted(left_out):
        if not isinstance(filename, str) or os.path.basename(filename) != filename:
            log.warning("Not withdrawing %r: not a plain file name", filename)
            continue
        paths = (os.path.join(labels_dir, Path(filename).stem + '.txt'), os.path.join(images_dir, filename))
        present = [p for p in paths if os.path.lexists(p)]
        if not present:
            continue
        stamp = stamp or stamp_now()
        for path in present:
            supersede(path, base_dir=export_dir, stamp=stamp, log=log.info,
                      rel_name=os.path.relpath(path, out_dir or export_dir))
        withdrawn += 1
    return withdrawn


def withdrawn_sentence(n):
    """One line saying how many frames the last release held leave it with an
    open question, or '' when none did.

    Example: withdrawn_sentence(3) is "3 frames the last release held leave
    it, each with an open question; they return when it is settled, and the
    questionable records list keeps them."
    """
    if not n:
        return ''
    noun, verb, each = ('frame', 'leaves', 'with an open question; it returns') if n == 1 else (
        'frames', 'leave', 'each with an open question; they return')
    return (f"{n} {noun} the last release held {verb} it, {each} when it is settled, and the questionable "
            f"records list keeps {'it' if n == 1 else 'them'}.")


def export_batch(segmentations, export_dir, class_map, symlink=True, reviewer='', labels=None,
                 write_dir=None):
    """Export a batch of segmented images to YOLO format.

    Args:
        segmentations: dict of {filename: segmentation_dict} where each has
                       'image_path' (absolute), 'masks' list, 'image_width', 'image_height'
        export_dir: root output directory
        class_map: species -> class_id dict (will be extended)
        symlink: if True, symlink images instead of copying
        reviewer: initials of the session reviewer; stamped onto every
                  accepted mask that has no 'reviewer' yet and carried into
                  the registry rows (blank leaves masks untouched)
        labels: the session's target label codes, the export's label set
                (_export_labels); None falls back to the class map and the
                labels of this batch's accepted masks
        write_dir: the folder the export files are written into (default
                export_dir): the new generation an ExportAttempt
                (scripts/_export_release.py) publishes only once complete.
                The project, the registry and the _superseded folder still
                hang from export_dir. Every label file is replaced by
                rename, never rewritten in place.

    A frame with no mask to export is written as a negative (picture plus an
    empty label file) only when _reefreview.negatives.export_status calls it
    a confirmed negative: a person reviewed it and recorded every label of
    the export's label set absent with initials and a time. A frame with an
    outline is left out while a mask nobody decided is, or could be, one of
    those labels, or a mask waits for an expert ID. Every other frame without
    a mask to export is left out and counted by reason; its record is never
    rewritten here, and the label file and image an earlier export wrote for
    it move into the export's _superseded folder (_withdraw_earlier_exports).

    Returns:
        dict with export stats; 'left_out' is {reason: count} in the fixed
        reason order, 'left_out_total' their sum and 'left_out_text' one
        plain sentence ('' when nothing was left out), 'left_out_heading'
        and 'left_out_lines' the same split for the summary on screen;
        'left_out_frames' is {filename: reason} for the caller's own
        bookkeeping, and 'withdrawn' the count of left-out frames whose
        earlier files were moved aside.
    """
    reviewer = str(reviewer or '').strip().upper()[:8]
    out_dir = write_dir or export_dir
    images_dir = os.path.join(out_dir, 'all_images')
    labels_dir = os.path.join(out_dir, 'all_labels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    exported_images = 0
    exported_masks = 0
    exported_empty = 0
    review_only_skipped = 0
    blocked_unlabeled = 0
    new_classes = 0
    left_out = {}
    export_labels = _export_labels(segmentations, class_map, labels)

    for filename, seg in segmentations.items():
        # A record that cannot be read is never exported and never reaches
        # the registry: counted, and the export carries on.
        status = NEG.export_status(seg, export_labels) if isinstance(seg, dict) else NEG.UNREADABLE
        if status == NEG.UNREADABLE:
            log.warning("Leaving out %s: its record cannot be read", filename)
            left_out[filename] = status
            continue
        # Feed the cross-project canonical mask registry: every mask of this
        # frame (accepted AND rejected) gets a census row, keyed on its
        # content-stable uid. Runs before any skip guard below (scrapped,
        # image-not-found, review-only, not-accepted) so a frame whose masks
        # are all rejected/review/scrapped still reaches the registry.
        # Never fatal to the export.
        # Identity (D2): an accepted mask that reached export without a
        # reviewer gets the session reviewer now, so the exported record
        # and the registry row both say who signed it off.
        if reviewer:
            for m in seg.get('masks', []):
                if m.get('status') == 'accepted' and not m.get('reviewer'):
                    m['reviewer'] = reviewer
        _upsert_registry_for_frame(filename, seg, export_dir, reviewer=reviewer)

        # Belt-and-suspenders: a scrapped frame must never reach the training
        # export, even if it somehow ends up in to_export. do_export already
        # records it as 'scrapped' in the manifest and excludes it from disk.
        if seg.get('scrapped'):
            continue

        image_path = seg.get('image_path_abs')
        if not image_path or not os.path.exists(image_path):
            log.warning("Skipping %s: image not found at %s", filename, image_path)
            continue

        # Filter to accepted masks only. REVIEW-flagged masks are NEVER trained —
        # they go to the expert-review export instead, so exclude them here even
        # if a user accepted one.
        all_masks = seg.get('masks', [])
        accepted = [m for m in all_masks
                    if m.get('status') == 'accepted'
                    and not m.get('review') and m.get('species') != 'REVIEW']

        # Backstop: an accepted mask with no species assigned must never reach
        # the training set (it would silently become a dropped/uncounted
        # label). The server-side accept guard should prevent this, but a
        # mask could still reach here via another path (e.g. a direct
        # commit). Hard-skip it here and count it so nothing vanishes
        # unreported.
        unlabeled = [m for m in accepted if (m.get('species', '') or '') == '']
        if unlabeled:
            blocked_unlabeled += len(unlabeled)
            accepted = [m for m in accepted if (m.get('species', '') or '') != '']

        # An outline beside a mask nobody decided, of an export label or of
        # none yet, or beside a mask waiting for an expert ID: writing the
        # outline alone would make the open region background for that
        # label, so the frame waits in the queue.
        if accepted and status in (NEG.PENDING, NEG.EXPERT_BESIDE_OUTLINE):
            left_out[filename] = status
            continue

        if not accepted:
            # Review-only frame: coral is present but flagged for expert review,
            # so it must NOT enter training as a (false) negative. It ships to
            # the expert repo via _export_review_bundle. Skip the training set.
            has_review = any(m.get('review') or m.get('species') == 'REVIEW'
                             for m in all_masks)
            if has_review:
                review_only_skipped += 1
                left_out[filename] = NEG.AWAITING_EXPERT
                continue
            # A negative only when a person recorded it absent; a pending,
            # unanswered, unsigned or conflicting frame stays out.
            if status != NEG.CONFIRMED_NEGATIVE:
                left_out[filename] = status
                continue

        # Label lines first: a frame whose accepted masks give no outline
        # must not reach the training set as an empty label file.
        label_lines = []
        for mask in accepted:
            species = mask.get('species', 'UNK')
            prev_count = len(class_map)
            cid = get_or_create_class_id(class_map, species)
            if len(class_map) > prev_count:
                new_classes += 1

            # One YOLO line per mask; multi-part masks are joined.
            polygons_norm = mask.get('polygon_norm', [])
            joined = join_polygons(polygons_norm)
            if len(joined) >= 6:  # at least 3 points
                label_lines.append(mask_to_yolo_line(joined, cid))
                exported_masks += 1
        if accepted and not label_lines:
            log.warning("Leaving out %s: its accepted masks give no outline", filename)
            left_out[filename] = NEG.UNREADABLE
            continue

        # Image file (symlink or copy)
        stem = Path(filename).stem
        img_dest = os.path.join(images_dir, filename)
        if not os.path.exists(img_dest):
            if symlink:
                os.symlink(os.path.abspath(image_path), img_dest)
            else:
                import shutil
                shutil.copy2(image_path, img_dest)

        label_path = os.path.join(labels_dir, stem + '.txt')
        _write_text_replacing(label_path, '\n'.join(label_lines) + '\n' if label_lines else '')

        if accepted:
            exported_images += 1
        else:
            exported_empty += 1
            exported_images += 1  # negatives count as exported frames

    withdrawn = _withdraw_earlier_exports(left_out, images_dir, labels_dir, export_dir, out_dir=out_dir)

    # Save updated class map and data.yaml
    save_class_map(out_dir, class_map)
    update_data_yaml(out_dir, class_map, path_dir=export_dir)

    left_counts = NEG.count_left_out(left_out.values())
    left_total = sum(left_counts.values())
    left_detail = ', '.join(f'{r} {n}' for r, n in left_counts.items())

    # Log export
    log_path = os.path.join(out_dir, 'export_log.txt')
    with open(log_path, 'a') as f:
        f.write(f'{datetime.now().isoformat()} — exported {exported_images} images, '
                f'{exported_masks} masks, {exported_empty} negatives, '
                f'{blocked_unlabeled} blocked-unlabeled, '
                f'{new_classes} new classes, '
                f'{left_total} left out' + (f' ({left_detail})' if left_detail else '')
                + (f', {withdrawn} withdrawn to _superseded' if withdrawn else '') + '\n')

    stats = {
        'exported_images': exported_images,
        'exported_masks': exported_masks,
        'exported_empty': exported_empty,
        'review_only_skipped': review_only_skipped,
        'blocked_unlabeled': blocked_unlabeled,
        'new_classes': new_classes,
        'total_classes': len(class_map),
        'left_out': left_counts,
        'left_out_total': left_total,
        'left_out_text': NEG.left_out_sentence(left_counts),
        'left_out_heading': NEG.left_out_heading(left_counts),
        'left_out_lines': NEG.left_out_lines(left_counts),
        'left_out_frames': left_out,
        'withdrawn': withdrawn,
        'withdrawn_text': withdrawn_sentence(withdrawn),
    }
    log.info("Export complete: %s", stats)
    _write_export_eml(out_dir, stats, name_dir=export_dir)
    return stats
