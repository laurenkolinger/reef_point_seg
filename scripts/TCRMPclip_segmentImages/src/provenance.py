"""Per-(image, label) provenance for the TCRMP segmentation pipeline.

Two artifacts:
  1. seg_dict['label_outcomes']  - an in-JSON block per image.
  2. label_provenance.csv        - a flat per-project ledger, one row per
                                    (basename, label), upserted in place.

Outcome rules (computed from a finished image's masks):
  found_expert   : an ACCEPTED non-review mask of that species carries an
                   accepted expert ID (expert_id.mode == 'EXPERT').
  found_manual   : an ACCEPTED non-review mask of that species has
                   source_type in MANUAL_SOURCE_TYPES (manual_box,
                   manual_click, merged; the one list in
                   _reefreview/manual_sources.py).
  found_ai       : an ACCEPTED non-review mask of that species exists but is
                   only model-proposed (source_type in {auto, exemplar, model}).
  pending_expert : a non-rejected REVIEW mask is still awaiting an expert ID.
                   Labeled by each distinct tentative code in mask.reviews[]
                   (excluding the synthetic 'overlap' reviewer), or the
                   literal 'REVIEW' when there is none. Never overrides a
                   found_* outcome for the same code; beats not_found only.
  not_found      : the image is reviewed and a TARGET species has no accepted
                   mask. Only emitted for codes in target_species, and only
                   where may_record_absent allows it (the seam for the one
                   rule, _reefreview.negatives.can_record_absent).
"""

import os
import sys
from datetime import datetime, timezone, timedelta

# scripts/ holds the shared _reefreview package; this file sits at
# scripts/<app>/src/provenance.py.
_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _reefreview.ledger_io import CSV_HEADER, write_frames  # noqa: E402
from _reefreview.manual_sources import MANUAL_SOURCE_TYPES  # noqa: E402

# The one rule for an absent answer, when this tree carries it (the explicit
# negatives work); None leaves this app's older rule in force.
try:
    from _reefreview.negatives import can_record_absent as _can_record_absent  # noqa: E402
except ImportError:
    _can_record_absent = None

# Atlantic Standard Time, fixed UTC-4, no daylight saving.
AST = timezone(timedelta(hours=-4))

_MANUAL_SOURCES = MANUAL_SOURCE_TYPES
_AI_SOURCES = {'auto', 'exemplar', 'model'}


def ast_now():
    """AST ISO-8601 timestamp, second precision, e.g. 2026-06-25T08:13:42-04:00."""
    return datetime.now(AST).isoformat(timespec='seconds')


def _is_review(m):
    return bool(m.get('review')) or m.get('species') == 'REVIEW'


def _is_accepted(m):
    return m.get('status') == 'accepted'


def _is_expert(m):
    eid = m.get('expert_id')
    return isinstance(eid, dict) and eid.get('mode') == 'EXPERT'


def may_record_absent(seg_dict, code):
    """Whether a save may write the absent answer (not_found) for one label.

    Asks the one rule, _reefreview.negatives.can_record_absent, which the
    combined annotator and Edit Masks ask too, so a pending or unlabelled
    mask holds the label unanswered here as well, and a frame nobody
    reviewed records nothing absent. In a tree without that rule, every
    target label with no accepted mask is recorded absent, as before.

    Args:
        seg_dict: one frame record (has 'masks').
        code: the target label code.

    Returns:
        True when the absent answer may be written.
    """
    if _can_record_absent is None:
        return True
    return _can_record_absent(seg_dict, code)


def pending_labels(m):
    """Labels for a still-pending review mask: each distinct non-blank
    tentative code in mask.reviews[] excluding the synthetic 'overlap'
    reviewer, or ['REVIEW'] when there is none."""
    codes = []
    for r in (m.get('reviews') or []):
        if (r.get('reviewer') or '').strip() == 'overlap':
            continue
        code = (r.get('code') or '').strip()
        if code and code not in codes:
            codes.append(code)
    return codes or ['REVIEW']


def compute_label_outcomes(seg_dict, target_species, source, reviewer=''):
    """Return the label_outcomes block for one finished image.

    Args:
        seg_dict: the per-image segmentation dict (has 'masks').
        target_species: iterable of target species codes for this project.
        source: 'step4test' | 'step4loop' | 'step5' | 'model' | 'edit'.
        reviewer: operator initials (may be '').

    Returns:
        {code: {outcome, reviewed, source, reviewer, at}} where outcome is
        'found_expert' | 'found_manual' | 'found_ai' | 'pending_expert' |
        'not_found'.
    """
    at = ast_now()
    targets = set(target_species or [])

    accepted = [m for m in seg_dict.get('masks', [])
                if _is_accepted(m) and not _is_review(m)]
    # Review masks stay OUT of found; they only ever yield pending_expert.
    pending = [m for m in seg_dict.get('masks', [])
               if _is_review(m) and m.get('status') != 'rejected']

    found = {}  # code -> {'manual': bool, 'expert': bool, 'ai': bool}
    for m in accepted:
        code = str(m.get('species') or '').strip()
        if not code:
            continue  # an unlabelled mask is not a label: no outcome, no row
        rec = found.setdefault(code, {'manual': False, 'expert': False, 'ai': False})
        if m.get('source_type') in _MANUAL_SOURCES:
            rec['manual'] = True
        if m.get('source_type') in _AI_SOURCES:
            rec['ai'] = True
        if _is_expert(m):
            rec['expert'] = True

    pending_codes = set()
    for m in pending:
        pending_codes.update(pending_labels(m))

    outcomes = {}
    for code in (set(found) | targets | pending_codes):
        if code in found and found[code]['expert']:
            outcome = 'found_expert'
        elif code in found and found[code]['manual']:
            outcome = 'found_manual'
        elif code in found and found[code]['ai']:
            outcome = 'found_ai'
        elif code in pending_codes:
            outcome = 'pending_expert'
        elif code in targets:
            if not may_record_absent(seg_dict, code):
                continue
            outcome = 'not_found'
        else:
            continue
        outcomes[code] = {
            'outcome': outcome,
            'reviewed': True,
            'source': source,
            'reviewer': reviewer or '',
            'at': at,
        }
    return outcomes


def write_provenance_csv(export_dir, basename, outcomes, project_id):
    """Replace one frame's rows in export_dir/label_provenance.csv.

    Same behaviour as the combined annotator's writer (shared code in
    _reefreview/ledger_io.py): locked with a file lock, unique temp file,
    fsync, mode 0664, no blank label, and every row the frame has under
    step4test, step4loop, step5 or edit is replaced as one group.
    """
    write_frames(export_dir, {basename: outcomes}, project_id)
