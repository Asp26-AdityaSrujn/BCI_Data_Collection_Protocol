"""
emotion_config.py
=================

Purpose:
    Defines the expanded 9-class emotion taxonomy and backward-compatible
    3-class coarse valence mapping for the BCI EEG data-collection pipeline.
    Has zero internal dependencies so any module (`config.py`, `label_matcher.py`,
    `pre_session.py`, `experiment.py`, `storage.py`) can import it safely.

Inputs:
    None (pure taxonomy constants and helper lookups).

Outputs:
    - `POSITIVE`, `NEGATIVE`, `NEUTRAL`, `FINE_LABELS`
    - `COARSE_MAP`, `FINE_LABEL_INDEX`, `COARSE_LABEL_INDEX`
    - `FINE_LABEL_TO_MARKER`, `MARKER_TO_FINE_LABEL`, `COARSE_TO_FINE_OPTIONS`
    - `resolve_coarse_label()`, `is_valid_fine_label()`, `is_valid_coarse_label()`

Process:
    Imported across the main process (`pre_session.py`, `experiment.py`,
    `label_matcher.py`, `storage.py`) and offline scripts.

Hard Constraints:
    - Pure taxonomy definition only; no classification, no inference.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 9-class fine emotion taxonomy grouped by coarse valence
# ---------------------------------------------------------------------------
POSITIVE: List[str] = ["joy", "amusement", "inspiration", "tenderness"]
NEGATIVE: List[str] = ["anger", "fear", "disgust", "sadness"]
NEUTRAL: List[str] = ["neutral"]

FINE_LABELS: List[str] = NEUTRAL + POSITIVE + NEGATIVE

COARSE_MAP: Dict[str, str] = {
    "joy": "positive",
    "amusement": "positive",
    "inspiration": "positive",
    "tenderness": "positive",
    "anger": "negative",
    "fear": "negative",
    "disgust": "negative",
    "sadness": "negative",
    "neutral": "neutral",
}

FINE_LABEL_INDEX: Dict[str, int] = {
    "neutral": 0,
    "joy": 1,
    "amusement": 2,
    "inspiration": 3,
    "tenderness": 4,
    "anger": 5,
    "fear": 6,
    "disgust": 7,
    "sadness": 8,
}

COARSE_LABEL_INDEX: Dict[str, int] = {
    "neutral": 0,
    "positive": 1,
    "negative": 2,
}

COARSE_TO_FINE_OPTIONS: Dict[str, List[str]] = {
    "positive": list(POSITIVE),
    "negative": list(NEGATIVE),
    "neutral": list(NEUTRAL),
}

# ---------------------------------------------------------------------------
# LSL Marker codes for expanded 9-class emotion ratings (310–334)
# Legacy 3-class codes (301=positive, 302=neutral, 303=negative) remain
# supported for backward compatibility.
# ---------------------------------------------------------------------------
FINE_LABEL_TO_MARKER: Dict[str, int] = {
    "neutral": 310,      # RATING_NEUTRAL
    "joy": 321,          # RATING_JOY
    "amusement": 322,    # RATING_AMUSEMENT
    "inspiration": 323,  # RATING_INSPIRATION
    "tenderness": 324,   # RATING_TENDERNESS
    "anger": 331,        # RATING_ANGER
    "fear": 332,         # RATING_FEAR
    "disgust": 333,      # RATING_DISGUST
    "sadness": 334,      # RATING_SADNESS
}

MARKER_TO_FINE_LABEL: Dict[int, str] = {
    code: label for label, code in FINE_LABEL_TO_MARKER.items()
}

# Legacy 3-class marker codes (backward-compatible coarse mode)
LEGACY_MARKER_TO_COARSE: Dict[int, str] = {
    301: "positive",
    302: "neutral",
    303: "negative",
}

COARSE_TO_LEGACY_MARKER: Dict[str, int] = {
    "positive": 301,
    "neutral": 302,
    "negative": 303,
}


def is_valid_coarse_label(label: Optional[str]) -> bool:
    """Return True if `label` is one of positive / negative / neutral."""
    if not label:
        return False
    return str(label).strip().lower() in COARSE_LABEL_INDEX


def is_valid_fine_label(label: Optional[str]) -> bool:
    """Return True if `label` is one of the 9 fine emotion labels."""
    if not label:
        return False
    return str(label).strip().lower() in FINE_LABEL_INDEX


def resolve_coarse_label(fine_or_coarse: Optional[str]) -> Optional[str]:
    """Map either a fine or coarse label string to its canonical coarse valence."""
    if not fine_or_coarse:
        return None
    norm = str(fine_or_coarse).strip().lower()
    if norm in COARSE_LABEL_INDEX:
        return norm
    return COARSE_MAP.get(norm)


def marker_to_labels(code: int) -> Tuple[Optional[str], Optional[str]]:
    """
    Decode a rating LSL marker code into `(coarse_label, fine_label)`.

    Supports both new 9-class codes (310, 321–324, 331–334) and legacy
    3-class codes (301–303, where `fine_label` is `None`).
    """
    if code in MARKER_TO_FINE_LABEL:
        fine = MARKER_TO_FINE_LABEL[code]
        return COARSE_MAP[fine], fine
    if code in LEGACY_MARKER_TO_COARSE:
        coarse = LEGACY_MARKER_TO_COARSE[code]
        return coarse, ("neutral" if coarse == "neutral" else None)
    return None, None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate emotion_config taxonomy.")
    parser.add_argument("--dry-run", action="store_true", help="Print taxonomy summary.")
    parser.parse_args()
    print(f"Coarse labels: {list(COARSE_LABEL_INDEX.keys())}")
    print(f"Fine labels ({len(FINE_LABELS)}): {FINE_LABELS}")
    print(f"Marker map: {FINE_LABEL_TO_MARKER}")
