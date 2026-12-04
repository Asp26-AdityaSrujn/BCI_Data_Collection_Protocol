"""
label_matcher.py
================

Purpose:
    Matches researcher-assigned clip emotion labels (from `clips/manifest.csv`)
    against participant self-report ratings (markers 301/302/303 or rating log)
    and writes:
      - `sub-{ID}_ses-{N}_labels_matched.csv` (strictly `label_match == True`)
      - `sub-{ID}_ses-{N}_labels_all.csv` (every clip with match status and
        mismatch reason)

Inputs:
    - Clip manifest entries (alphabetical order, `clip_index`, `filename`,
      `researcher_label`)
    - Session marker events (`CLIP_N_START`, `CLIP_N_END`, `RATING_SUBMIT`)
      and optional rating metadata (`arousal_rating`, `free_text_label`)

Outputs:
    - Two CSV files inside `data/sub-{ID}/ses-{N}/` (or emergency save folder)
    - Structured list of matched and all clip rows returned to `storage.py`

Process:
    Called post-session by `storage.py` in the main process (never during a
    live trial; no match/mismatch feedback is ever surfaced during recording).

Hard Constraints:
    - Exact string, case-insensitive matching (`researcher_label == subject_label`).
    - Unmatched clips are NEVER deleted — they remain in XDF and `labels_all.csv`,
      and are only excluded from `labels_matched.csv` and `torcheeg_export/`.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from config import EMOTION_LABEL_TO_INT, MARKERS, StorageWriteError

# Canonical researcher emotion labels accepted by the pipeline.
# Units: lowercase label string; Acceptable: {"positive", "neutral", "negative"}.
RESEARCHER_LABELS = frozenset(EMOTION_LABEL_TO_INT.keys())

# Mapping from LSL rating submission marker code to canonical subject label.
# 301 = Positive, 302 = Neutral, 303 = Negative.
SUBJECT_MAP: Dict[int, str] = {
    MARKERS.RATING_SUBMIT_POSITIVE: "positive",
    MARKERS.RATING_SUBMIT_NEUTRAL: "neutral",
    MARKERS.RATING_SUBMIT_NEGATIVE: "negative",
}

ALL_LABELS_COLUMNS: List[str] = [
    "clip_index",
    "filename",
    "researcher_label",
    "subject_label",
    "subject_marker_code",
    "label_match",
    "mismatch_reason",
    "arousal_rating",
    "free_text_label",
    "onset_lsl",
    "offset_lsl",
    "duration_s",
    "skipped",
]


def normalize_label(label: Optional[str]) -> str:
    """Normalize an emotion label string for exact case-insensitive comparison."""
    return (label or "").strip().lower()


def match(
    researcher_label: str,
    subject_label_or_code: Union[str, int, None],
) -> bool:
    """
    Return True only when `researcher_label` and the subject's submitted label
    are identical strings (case-insensitive).

    Args:
        researcher_label: Pre-assigned label from `clips/manifest.csv`.
        subject_label_or_code: Either an integer marker code (`301`/`302`/`303`)
            or a string label (`"Positive"`/`"Neutral"`/`"Negative"`).
    """
    res_norm = normalize_label(researcher_label)
    if res_norm not in RESEARCHER_LABELS:
        return False

    if isinstance(subject_label_or_code, int):
        subj_norm = SUBJECT_MAP.get(subject_label_or_code, "")
    else:
        subj_norm = normalize_label(subject_label_or_code)

    if not subj_norm:
        return False
    return res_norm == subj_norm


def extract_clip_trials_from_markers(
    marker_events: Sequence[Dict[str, Any]],
    clips_manifest: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Pair `CLIP_N_START (100+N)`, `CLIP_N_END (200+N)`, and subsequent
    `RATING_SUBMIT (301/302/303)` markers from a chronological marker sequence
    into per-clip records suitable for `process_session_labels()`.

    Each marker dict is expected to have `code` (int) and `timestamp_lsl` (float),
    plus optional `arousal_rating` / `free_text_label` / `skipped`.
    """
    manifest_by_idx = {int(c["clip_index"]): c for c in clips_manifest}
    sorted_events = sorted(marker_events, key=lambda e: float(e.get("timestamp_lsl", 0.0)))

    trials_by_idx: Dict[int, Dict[str, Any]] = {}
    active_clip_idx: Optional[int] = None

    for ev in sorted_events:
        code = int(ev["code"])
        ts = float(ev["timestamp_lsl"])

        if MARKERS.CLIP_START_BASE <= code < MARKERS.CLIP_END_BASE:
            clip_idx = code - MARKERS.CLIP_START_BASE
            active_clip_idx = clip_idx
            clip_meta = manifest_by_idx.get(clip_idx, {})
            trials_by_idx[clip_idx] = {
                "clip_index": clip_idx,
                "filename": clip_meta.get("filename", f"clip_{clip_idx:02d}"),
                "researcher_label": clip_meta.get("researcher_label", ""),
                "onset_lsl": ts,
                "offset_lsl": None,
                "subject_marker_code": None,
                "subject_label": "",
                "arousal_rating": "",
                "free_text_label": "",
                "skipped": bool(ev.get("skipped", False)),
            }
        elif MARKERS.CLIP_END_BASE <= code < MARKERS.RATING_START:
            clip_idx = code - MARKERS.CLIP_END_BASE
            trial = trials_by_idx.get(clip_idx)
            if trial is not None and trial["offset_lsl"] is None:
                trial["offset_lsl"] = ts
        elif code in SUBJECT_MAP and active_clip_idx is not None:
            trial = trials_by_idx.get(active_clip_idx)
            if trial is not None and trial["subject_marker_code"] is None:
                trial["subject_marker_code"] = code
                trial["subject_label"] = SUBJECT_MAP[code]
                if "arousal_rating" in ev and ev["arousal_rating"] is not None:
                    trial["arousal_rating"] = ev["arousal_rating"]
                if "free_text_label" in ev and ev["free_text_label"] is not None:
                    trial["free_text_label"] = ev["free_text_label"]

    # Include any manifest clips that were skipped or never reached (e.g. abort)
    ordered_rows: List[Dict[str, Any]] = []
    for clip_meta in sorted(clips_manifest, key=lambda c: int(c["clip_index"])):
        c_idx = int(clip_meta["clip_index"])
        if c_idx in trials_by_idx:
            ordered_rows.append(trials_by_idx[c_idx])
        else:
            ordered_rows.append(
                {
                    "clip_index": c_idx,
                    "filename": clip_meta.get("filename", f"clip_{c_idx:02d}"),
                    "researcher_label": clip_meta.get("researcher_label", ""),
                    "onset_lsl": None,
                    "offset_lsl": None,
                    "subject_marker_code": None,
                    "subject_label": "",
                    "arousal_rating": "",
                    "free_text_label": "",
                    "skipped": True,
                }
            )
    return ordered_rows


def evaluate_clip_rows(
    clip_records: Iterable[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Evaluate `label_match` and `mismatch_reason` for every clip record.

    Returns:
        `(all_rows, matched_rows)` where `matched_rows` contains strictly
        rows with `label_match == True`.
    """
    all_rows: List[Dict[str, Any]] = []
    matched_rows: List[Dict[str, Any]] = []

    for rec in clip_records:
        res_lbl = normalize_label(rec.get("researcher_label"))
        subj_code = rec.get("subject_marker_code")
        subj_lbl = (
            SUBJECT_MAP[int(subj_code)]
            if subj_code is not None and int(subj_code) in SUBJECT_MAP
            else normalize_label(rec.get("subject_label"))
        )
        skipped = bool(rec.get("skipped", False))

        onset = rec.get("onset_lsl")
        offset = rec.get("offset_lsl")
        duration_s = (
            round(float(offset) - float(onset), 4)
            if onset is not None and offset is not None
            else ""
        )

        is_match = False
        if skipped and onset is None:
            reason = "not_played_or_skipped"
        elif skipped:
            reason = "video_decode_skipped"
        elif not subj_lbl:
            reason = "no_rating_submitted"
        elif match(res_lbl, subj_lbl):
            is_match = True
            reason = "matched"
        else:
            reason = "label_mismatch"

        row = {
            "clip_index": int(rec["clip_index"]),
            "filename": str(rec.get("filename", "")),
            "researcher_label": res_lbl,
            "subject_label": subj_lbl,
            "subject_marker_code": "" if subj_code is None else int(subj_code),
            "label_match": is_match,
            "mismatch_reason": reason,
            "arousal_rating": rec.get("arousal_rating", ""),
            "free_text_label": rec.get("free_text_label", ""),
            "onset_lsl": "" if onset is None else round(float(onset), 6),
            "offset_lsl": "" if offset is None else round(float(offset), 6),
            "duration_s": duration_s,
            "skipped": skipped,
        }
        all_rows.append(row)
        if is_match:
            matched_rows.append(row)

    return all_rows, matched_rows


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def process_session_labels(
    *,
    participant_id: str,
    session_num: str | int,
    out_dir: Path,
    clips_manifest: Sequence[Dict[str, Any]],
    marker_events: Optional[Sequence[Dict[str, Any]]] = None,
    clip_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Match researcher vs subject labels and write both CSV files to `out_dir`:
      - `sub-{ID}_ses-{N}_labels_matched.csv`
      - `sub-{ID}_ses-{N}_labels_all.csv`

    Either `clip_records` (explicit per-clip dicts) or `marker_events` (paired
    via `extract_clip_trials_from_markers`) must be supplied.
    """
    sub = str(participant_id).strip()
    ses = str(session_num).strip()

    if clip_records is None:
        records = extract_clip_trials_from_markers(marker_events or [], clips_manifest)
    else:
        records = list(clip_records)

    all_rows, matched_rows = evaluate_clip_rows(records)

    matched_path = out_dir / f"sub-{sub}_ses-{ses}_labels_matched.csv"
    all_path = out_dir / f"sub-{sub}_ses-{ses}_labels_all.csv"

    try:
        _write_csv(matched_path, matched_rows, ALL_LABELS_COLUMNS)
        _write_csv(all_path, all_rows, ALL_LABELS_COLUMNS)
    except OSError as exc:
        raise StorageWriteError(
            f"Failed writing label CSVs to '{out_dir}': {exc}"
        ) from exc

    return {
        "labels_matched_path": matched_path,
        "labels_all_path": all_path,
        "matched_rows": matched_rows,
        "all_rows": all_rows,
        "n_matched": len(matched_rows),
        "n_total": len(all_rows),
    }
