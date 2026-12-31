"""The one rule for when a frame counts as a confirmed negative.

Module: _reefreview.negatives
Purpose: a frame with no outline to export becomes a negative (an image with
    an empty label file) only when a person reviewed it and recorded "absent"
    with their initials and a time. A missing, pending or unanswered case
    stays what it is and is left out, with its reason counted. Every place
    that writes or reads negatives (the annotators' YOLO export and label
    ledger, the composite builder, the Train step's split) asks this module,
    so the same frame never reads negative in one file and unanswered in
    another.
Inputs: one frame record from segmentations.json (a dict).
Outputs: negative_status() names the frame's state; can_record_absent() says
    whether a save may write an absent answer for one label; count_left_out()
    and left_out_sentence() summarise the frames an export left out.

The absent answer is the label outcome `not_found` that a person's save
writes (provenance.compute_label_outcomes, called by the annotator when the
reviewer saves the frame). The record is read, never rewritten: an old frame
with no absent answer on record reads as unanswered.

This module imports only the standard library, so any package can import it
without a cycle.
"""

import re
from datetime import datetime

POSITIVE = 'positive'
CONFIRMED_NEGATIVE = 'confirmed_negative'
SCRAPPED = 'scrapped'

# Reasons a frame is left out of an export, in the order every summary lists
# them. Each has one plain sentence in REASON_TEXT.
UNREADABLE = 'unreadable'
AWAITING_EXPERT = 'awaiting_expert'
PENDING = 'pending'
UNLABELLED = 'unlabelled'
UNANSWERED = 'unanswered'
CONFLICTING = 'conflicting'
UNSIGNED = 'unsigned'
EXPERT_BESIDE_OUTLINE = 'expert_beside_outline'
LEFT_OUT_REASONS = (UNANSWERED, PENDING, EXPERT_BESIDE_OUTLINE, AWAITING_EXPERT,
                    UNLABELLED, UNSIGNED, CONFLICTING, UNREADABLE)

REASON_TEXT = {
    UNANSWERED: "Nobody reviewed the frame, or nobody recorded the label absent on it.",
    PENDING: "A mask on the frame is still waiting to be accepted or rejected.",
    EXPERT_BESIDE_OUTLINE: ("An accepted outline is on the frame beside a mask waiting for an "
                            "expert ID, and that mask may be one of the export's labels."),
    AWAITING_EXPERT: "A mask on the frame is waiting for an expert ID.",
    UNLABELLED: "An accepted mask on the frame has no label.",
    UNSIGNED: "The absent answer on record has no reviewer initials or no time.",
    CONFLICTING: "The frame's record says a label is present or pending, but no accepted mask of it is on the frame.",
    UNREADABLE: "The frame's record cannot be read.",
}

# Short words that follow a count in the export summary, one per reason. No
# phrase holds a comma, so the one-line sentence splits cleanly on its
# semicolons.
REASON_SHORT = {
    UNANSWERED: "with no absent answer saved",
    PENDING: "with a mask not yet accepted or rejected",
    EXPERT_BESIDE_OUTLINE: "with an outline beside a mask waiting for an expert ID",
    AWAITING_EXPERT: "with a mask waiting for an expert ID",
    UNLABELLED: "with an accepted mask that has no label",
    UNSIGNED: "with an absent answer missing initials or time",
    CONFLICTING: "whose record disagrees with its masks",
    UNREADABLE: "whose record cannot be read",
}

# What a person does to settle each reason, shown after its short words. No
# phrase holds a comma, for the same reason as REASON_SHORT.
REASON_ACTION = {
    UNANSWERED: "open each and save it",
    PENDING: "accept or reject it",
    EXPERT_BESIDE_OUTLINE: "export again once the expert names the mask",
    AWAITING_EXPERT: "it is exported once the expert names the mask",
    UNLABELLED: "open each and give the mask a label",
    UNSIGNED: "open each and save it again with your initials",
    CONFLICTING: "open each and make the record and the masks agree",
    UNREADABLE: "email Lauren to repair the record",
}

ABSENT_OUTCOME = 'not_found'
ACCEPTED = 'accepted'
REJECTED = 'rejected'
REVIEW_SPECIES = 'REVIEW'

# Reviewer initials as the annotators store them: one to four letters.
_INITIALS_RE = re.compile(r'^[A-Za-z]{1,4}$')


def _species(mask):
    """The mask's label code, stripped; '' when missing, null or blank."""
    value = mask.get('species')
    return value.strip() if isinstance(value, str) else ''


def _is_review(mask):
    """True for a mask flagged for an expert ID."""
    return bool(mask.get('review')) or mask.get('species') == REVIEW_SPECIES


def _masks(seg):
    """The frame's masks as a list of dicts, or None when the list is unreadable.

    A frame with no 'masks' key holds no masks. A 'masks' value that is not a
    list, or a list holding anything but records, cannot be read.
    """
    masks = seg.get('masks')
    if masks is None:
        return []
    if not isinstance(masks, list) or not all(isinstance(m, dict) for m in masks):
        return None
    return masks


def _outcomes(seg):
    """The frame's label_outcomes as {code: record}, or None when unreadable.

    Missing or null reads as no outcomes recorded.
    """
    outcomes = seg.get('label_outcomes')
    if outcomes is None:
        return {}
    if not isinstance(outcomes, dict) or not all(isinstance(r, dict) for r in outcomes.values()):
        return None
    return outcomes


def _is_signed(record):
    """True when an outcome record names a person and a time with its offset.

    Args:
        record: one label_outcomes entry.

    Returns:
        True when 'reviewer' is one to four letters and 'at' is an ISO time
        that carries its UTC offset.
    """
    reviewer = record.get('reviewer')
    at = record.get('at')
    if not isinstance(reviewer, str) or not _INITIALS_RE.match(reviewer.strip()):
        return False
    if not isinstance(at, str) or not at.strip():
        return False
    try:
        stamp = datetime.fromisoformat(at.strip())
    except ValueError:
        return False
    return stamp.tzinfo is not None


def _undecided(mask):
    """True for a mask nobody has accepted or rejected (and not an expert flag)."""
    return mask.get('status') not in (ACCEPTED, REJECTED) and not _is_review(mask)


def negative_status(seg):
    """Name the state of one frame for an export.

    Args:
        seg: one frame record from segmentations.json.

    Returns:
        POSITIVE when an accepted, labelled mask is on the frame (it exports
        with that mask); CONFIRMED_NEGATIVE when a person reviewed the frame,
        no mask on it is undecided, and every label on record was recorded
        absent with initials and a time; SCRAPPED for a scrapped frame; else
        the reason in LEFT_OUT_REASONS the frame is left out.

    Raises:
        TypeError: when seg is not a dict.

    Example:
        >>> negative_status({'masks': [], 'reviewed': False,
        ...                  'label_outcomes': {'PA': {'outcome': 'not_found',
        ...                  'reviewer': 'AT', 'at': '2026-10-05T20:37:00-04:00'}}})
        'unanswered'
    """
    if not isinstance(seg, dict):
        raise TypeError(f"a frame record must be a dict, not {type(seg).__name__}")
    if seg.get('scrapped'):
        return SCRAPPED
    masks = _masks(seg)
    outcomes = _outcomes(seg)
    if masks is None or outcomes is None:
        return UNREADABLE
    live = [m for m in masks if m.get('status') != REJECTED]
    if any(m.get('status') == ACCEPTED and not _is_review(m) and _species(m) for m in live):
        return POSITIVE
    if any(_is_review(m) for m in live):
        return AWAITING_EXPERT
    if any(_undecided(m) for m in live):
        return PENDING
    if any(m.get('status') == ACCEPTED for m in live):
        return UNLABELLED
    if seg.get('reviewed') is not True or not outcomes:
        return UNANSWERED
    if any(r.get('outcome') != ABSENT_OUTCOME for r in outcomes.values()):
        return CONFLICTING
    if not all(_is_signed(r) for r in outcomes.values()):
        return UNSIGNED
    return CONFIRMED_NEGATIVE


def is_confirmed_negative(seg):
    """True only when negative_status(seg) is CONFIRMED_NEGATIVE."""
    return negative_status(seg) == CONFIRMED_NEGATIVE


def can_record_absent(seg, code):
    """Whether a save may write an absent answer for one label on this frame.

    Args:
        seg: one frame record from segmentations.json.
        code: the label code, e.g. 'PA'.

    Returns:
        True only when a person reviewed the frame (its review flag is True),
        the frame is readable and not scrapped, and no mask on it is the label
        or could be it: no accepted or undecided mask of that code, and no
        accepted or undecided mask with no label.
    """
    if not isinstance(seg, dict) or not isinstance(code, str) or not code.strip():
        return False
    if seg.get('scrapped') or seg.get('reviewed') is not True:
        return False
    masks = _masks(seg)
    if masks is None:
        return False
    code = code.strip()
    for m in masks:
        if m.get('status') == REJECTED or _is_review(m):
            continue
        if _species(m) in (code, ''):
            return False
    return True


def labels_confirmed_absent(seg, labels):
    """Whether a person recorded every one of these labels absent on the frame.

    Used where an export covers a chosen label set (the composite): a frame
    holding only other labels is a negative for the set when each label of
    the set carries a signed absent answer and no mask on the frame is, or
    could be, one of them.

    Args:
        seg: one frame record from segmentations.json.
        labels: the label codes of the export, e.g. ['PA'].

    Returns:
        True only when labels is not empty, the frame is readable, and for
        each label can_record_absent() holds and label_outcomes holds a
        signed not_found answer.
    """
    if not isinstance(seg, dict) or not labels:
        return False
    outcomes = _outcomes(seg)
    if outcomes is None or _masks(seg) is None:
        return False
    for code in labels:
        record = outcomes.get(code)
        if not isinstance(record, dict) or record.get('outcome') != ABSENT_OUTCOME:
            return False
        if not _is_signed(record) or not can_record_absent(seg, code):
            return False
    return True


def outline_beside_expert_flag(seg):
    """True when a frame exports an outline while a mask on it waits for an
    expert ID: the flagged mask may be any label, so the frame is no
    negative for the other labels until the expert names it.

    Args:
        seg: one frame record from segmentations.json.
    """
    if not isinstance(seg, dict) or negative_status(seg) != POSITIVE:
        return False
    return any(_is_review(m) for m in _masks(seg) if m.get('status') != REJECTED)


def export_status(seg, labels):
    """Name the state of one frame for an export that trains on `labels`.

    negative_status() reads only the labels a frame has answers for. An
    export trains on its own label set, and an empty label file says "none
    of these labels here", so this narrows it in two ways:
    a frame is a confirmed negative only when every label of the export
    carries a signed absent answer (labels_confirmed_absent), and a frame
    with an outline is held back while a mask nobody decided is, or could
    be, one of the export's labels, or a mask waits for an expert ID (its
    outline would teach the model that the open region is background). Only
    the export's own labels take part: a label outside them never makes a
    signed negative unanswered.

    Args:
        seg: one frame record from segmentations.json.
        labels: the export's label codes, e.g. ['PA', 'OA'].

    Returns:
        POSITIVE, CONFIRMED_NEGATIVE, SCRAPPED, or a reason in
        LEFT_OUT_REASONS: PENDING or EXPERT_BESIDE_OUTLINE for an outline
        beside an open mask; UNANSWERED for a would-be negative when some
        label of the export has no signed absent answer, or labels is empty.

    Raises:
        TypeError: when seg is not a dict.
    """
    status = negative_status(seg)
    codes = {str(c).strip() for c in (labels or []) if str(c).strip()}
    if status == POSITIVE:
        open_masks = [m for m in _masks(seg) if m.get('status') != REJECTED and _undecided(m)]
        if any(_species(m) in codes | {''} for m in open_masks):
            return PENDING
        if outline_beside_expert_flag(seg):
            return EXPERT_BESIDE_OUTLINE
        return POSITIVE
    if status == CONFIRMED_NEGATIVE and not labels_confirmed_absent(seg, sorted(codes)):
        return UNANSWERED
    return status


def count_left_out(statuses):
    """Count the left-out reasons among frame states, in the fixed order.

    Args:
        statuses: iterable of negative_status() results.

    Returns:
        {reason: count} holding only reasons that occur, ordered as
        LEFT_OUT_REASONS.
    """
    seen = {}
    for status in statuses:
        if status in LEFT_OUT_REASONS:
            seen[status] = seen.get(status, 0) + 1
    return {r: seen[r] for r in LEFT_OUT_REASONS if r in seen}


def left_out_heading(counts, noun='frame'):
    """The heading of the left-out summary, e.g. "133 frames left out, not
    exported as negatives:", or '' when nothing was left out.

    Args:
        counts: {reason: count} as count_left_out() returns.
        noun: the singular of the thing counted: 'frame' in an annotator's
            export, 'image' in a training set.
    """
    total = sum(counts.values())
    if not total:
        return ''
    word = noun if total == 1 else noun + 's'
    return f"{total} {word} left out, not exported as negatives:"


def left_out_lines(counts):
    """One line per reason for the summary on screen, the count first and
    the step that settles it last, e.g.
    ["132 with no absent answer saved: open each and save it"]; [] when
    nothing was left out.

    Args:
        counts: {reason: count} as count_left_out() returns.
    """
    lines = []
    for reason, n in counts.items():
        if not n:
            continue
        action = REASON_ACTION.get(reason)
        short = REASON_SHORT.get(reason, reason)
        lines.append(f"{n} {short}: {action}" if action else f"{n} {short}")
    return lines


def left_out_where(counts, noun='frame'):
    """One sentence saying where the left-out frames or images wait, or ''
    when nothing was left out.

    Args:
        counts: {reason: count} as count_left_out() returns.
        noun: the singular of the thing counted, as in left_out_heading().
    """
    if not sum(counts.values()):
        return ''
    if counts.get(AWAITING_EXPERT):
        return (f"{noun.capitalize()}s waiting for an expert ID go to the expert; "
                "the others wait in their annotator's queue.")
    return "They wait in their annotator's queue."


def left_out_sentence(counts, noun='frame'):
    """One plain sentence naming how many frames were left out and why, for
    the export log, the EML description and the composite README.

    Args:
        counts: {reason: count} as count_left_out() returns.
        noun: the singular of the thing counted, as in left_out_heading().

    Returns:
        '' when nothing was left out, else e.g. "133 frames left out, not
        exported as negatives: 132 with no absent answer saved: open each
        and save it; 1 with a mask not yet accepted or rejected: accept or
        reject it."
    """
    heading = left_out_heading(counts, noun)
    if not heading:
        return ''
    return f"{heading} {'; '.join(left_out_lines(counts))}."
