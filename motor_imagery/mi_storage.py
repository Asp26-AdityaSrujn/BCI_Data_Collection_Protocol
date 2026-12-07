"""
motor_imagery/mi_storage.py
===========================

Purpose:
    Post-session Motor Imagery TorchEEG exporter. Epochs strictly the
    4-second imagination window (`MI_IMAGINATION_START` 920 to
    `MI_IMAGINATION_END` 921) — NOT the fixation cue or rest periods — and
    writes `motor_imagery/torcheeg_export/data.npy` and `labels.npy`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from config import MARKERS  # noqa: E402
from motor_imagery.mi_config import (  # noqa: E402
    MI_CHANNELS,
    MI_CLASS_TO_MARKER,
    MI_CLASSES,
    MI_CONFIG,
)

_MARKER_TO_CLASS_INDEX: Dict[int, int] = {
    marker: MI_CLASSES[cls_name] for cls_name, marker in MI_CLASS_TO_MARKER.items()
}


def export_mi_torcheeg(
    *,
    eeg_stream: Optional[Dict[str, Any]],
    marker_events: Sequence[Dict[str, Any]],
    out_dir: Path = MI_CONFIG.torcheeg_dir,
    participant_id: str = "00",
    session_num: str | int = "1",
    channels: Sequence[str] = MI_CHANNELS,
    sample_rate_hz: float = 250.0,
    imagination_s: float = MI_CONFIG.imagination_s,
) -> Dict[str, Any]:
    """
    Epoch the imagination window (`MI_IMAGINATION_START` -> `MI_IMAGINATION_END`)
    into:
      - `motor_imagery/torcheeg_export/data.npy`   `(n_trials, n_samples_imagination_window, n_channels)`
      - `motor_imagery/torcheeg_export/labels.npy` `(n_trials,)` `0=rest, 1=left, 2=right, 3=feet`
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_channels = len(channels)
    target_len = max(1, int(round(float(imagination_s) * float(sample_rate_hz))))

    sorted_events = sorted(marker_events, key=lambda e: float(e.get("timestamp_lsl", 0.0)))
    windows: List[Tuple[float, float, int]] = []
    pending_class: Optional[int] = None
    imag_t0: Optional[float] = None

    for ev in sorted_events:
        code = int(ev["code"])
        ts = float(ev["timestamp_lsl"])
        if code in _MARKER_TO_CLASS_INDEX:
            pending_class = _MARKER_TO_CLASS_INDEX[code]
        elif code == MARKERS.MI_IMAGINATION_START and pending_class is not None:
            imag_t0 = ts
        elif code == MARKERS.MI_IMAGINATION_END and imag_t0 is not None and pending_class is not None:
            windows.append((imag_t0, ts, pending_class))
            pending_class = None
            imag_t0 = None

    has_eeg = eeg_stream is not None and len(eeg_stream.get("time_stamps", [])) > 0
    eeg_ts = np.asarray(eeg_stream["time_stamps"], dtype=np.float64) if has_eeg else np.zeros((0,), dtype=np.float64)
    eeg_data = np.asarray(eeg_stream["time_series"], dtype=np.float32) if has_eeg else np.zeros((0, n_channels), dtype=np.float32)

    epochs: List[np.ndarray] = []
    labels: List[int] = []
    if has_eeg:
        for t0, t1, cls_idx in windows:
            i0 = int(np.searchsorted(eeg_ts, t0, side="left"))
            i1 = int(np.searchsorted(eeg_ts, min(t1, t0 + float(imagination_s)), side="right"))
            seg = eeg_data[i0:i1, :n_channels]
            if len(seg) == 0:
                continue
            buf = np.zeros((target_len, n_channels), dtype=np.float32)
            take = min(len(seg), target_len)
            buf[:take, :] = seg[:take, :]
            epochs.append(buf)
            labels.append(cls_idx)

    data_arr = (
        np.stack(epochs, axis=0)
        if epochs
        else np.zeros((0, target_len, n_channels), dtype=np.float32)
    )
    labels_arr = np.asarray(labels, dtype=np.int64)

    np.save(out_dir / "data.npy", data_arr)
    np.save(out_dir / "labels.npy", labels_arr)
    (out_dir / "subject_info.json").write_text(
        json.dumps(
            {
                "participant_id": str(participant_id),
                "session_num": str(session_num),
                "channels": list(channels),
                "sample_rate_hz": float(sample_rate_hz),
                "class_mapping": MI_CLASSES,
                "shape": list(data_arr.shape),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "out_dir": out_dir,
        "shape": tuple(data_arr.shape),
        "n_trials": int(data_arr.shape[0]),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MI TorchEEG Storage (dry-run test)")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic MI export test.")
    args = parser.parse_args(argv)
    if not args.dry_run:
        print("Pass --dry-run to test synthetic MI TorchEEG export.")
        return 1

    import tempfile

    fs = 250.0
    ts = np.arange(int(10 * fs), dtype=np.float64) / fs
    data = np.random.default_rng(7).normal(0, 5.0, size=(len(ts), 3)).astype(np.float32)
    events = [
        {"code": MARKERS.MI_CUE_LEFT, "timestamp_lsl": 2.0},
        {"code": MARKERS.MI_IMAGINATION_START, "timestamp_lsl": 2.0},
        {"code": MARKERS.MI_IMAGINATION_END, "timestamp_lsl": 6.0},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        res = export_mi_torcheeg(
            eeg_stream={"time_stamps": ts, "time_series": data},
            marker_events=events,
            out_dir=Path(tmp),
            sample_rate_hz=fs,
        )
        assert res["shape"] == (1, 1000, 3)
        print(f"mi_storage --dry-run OK: shape={res['shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
