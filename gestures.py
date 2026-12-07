"""
gestures.py
===========

Purpose:
    Implements the prompted, cued, repeated-trial Gesture Calibration Block
    (`GESTURE_BLOCK`) that runs between the opening saccade task and the
    emotion video clips. Collects clean, labelled EMG/EOG epochs for 8
    facial/ocular gestures without any online classification or participant
    feedback.

Inputs:
    - Active PsychoPy `Window` on Screen 2 (or dry-run mock window)
    - `LSLRelay` (or dry-run print callback)
    - `CONFIG` from `config.py` (`gesture_n_trials`, `gesture_action_s`,
      `gesture_rest_s`, `gesture_inter_type_s`, `gesture_ready_s`,
      `gesture_fixation_s`)

Outputs:
    - LSL markers `700` (`GESTURE_BLOCK_START`), `701` (`GESTURE_BLOCK_END`),
      and per-gesture `CUE` / `REST` markers (`710`–`733`) sent strictly
      AFTER `win.flip()` returns.
    - Status JSON updates for `signal_monitor.py` (when status callbacks are
      supplied).

Process:
    Runs in the main process (`experiment.py`) on Screen 2, or standalone via
    `python gestures.py --dry-run` for hardware-free verification.

Hard Constraints:
    - No classification, decoding, or EEG/EMG-based feedback to participant.
    - Never uses `core.wait()` inside trial loops; uses VSync frame counting.
    - All markers sent AFTER `win.flip()` returns.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from config import CONFIG, MARKERS, ExperimentConfig


@dataclass(frozen=True)
class GestureSpec:
    """Definition of one prompted gesture type in `GESTURE_BLOCK`."""

    index: int
    name: str
    description: str
    cue_marker: int
    rest_marker: int
    offline_channels: str
    expected_shape: str


# Ordered list of 8 gestures (indices 0..7 match TorchEEG labels.npy).
GESTURE_SPECS: List[GestureSpec] = [
    GestureSpec(
        index=0,
        name="JAW_CLENCH",
        description="Clench both teeth firmly",
        cue_marker=MARKERS.JAW_CLENCH_CUE,     # 710
        rest_marker=MARKERS.JAW_CLENCH_REST,   # 711
        offline_channels="TP7 + TP8 (symmetric temporalis/masseter EMG)",
        expected_shape="Sustained broadband high-frequency burst (50–200 Hz), symmetric > JAW_CLENCH_THRESHOLD_UV",
    ),
    GestureSpec(
        index=1,
        name="BLINK_SINGLE",
        description="Perform a single natural blink",
        cue_marker=MARKERS.BLINK_SINGLE_CUE,   # 720
        rest_marker=MARKERS.BLINK_SINGLE_REST, # 721
        offline_channels="AF7 + AF8 (prefrontal vertical EOG)",
        expected_shape="Single sharp positive deflection (> BLINK_THRESHOLD_UV, ~150–400 ms) symmetric across AF7/AF8",
    ),
    GestureSpec(
        index=2,
        name="BLINK_STRONG",
        description="Perform a single hard, deliberate blink",
        cue_marker=MARKERS.BLINK_STRONG_CUE,   # 722
        rest_marker=MARKERS.BLINK_STRONG_REST, # 723
        offline_channels="AF7 + AF8 (EOG + periorbital EMG)",
        expected_shape="Large positive deflection (> BLINK_STRONG_THRESHOLD) with superimposed high-freq orbicularis EMG",
    ),
    GestureSpec(
        index=3,
        name="BLINK_LEFT",
        description="Blink your left eye only (try your best)",
        cue_marker=MARKERS.BLINK_LEFT_CUE,     # 724
        rest_marker=MARKERS.BLINK_LEFT_REST,   # 725
        offline_channels="AF7 vs AF8 (left-dominant EOG)",
        expected_shape="Positive blink deflection where AF7 amplitude > AF8 by BLINK_ASYMMETRY_RATIO",
    ),
    GestureSpec(
        index=4,
        name="BLINK_RIGHT",
        description="Blink your right eye only (try your best)",
        cue_marker=MARKERS.BLINK_RIGHT_CUE,    # 726
        rest_marker=MARKERS.BLINK_RIGHT_REST,  # 727
        offline_channels="AF8 vs AF7 (right-dominant EOG)",
        expected_shape="Positive blink deflection where AF8 amplitude > AF7 by BLINK_ASYMMETRY_RATIO",
    ),
    GestureSpec(
        index=5,
        name="BLINK_DOUBLE",
        description="Perform two rapid blinks (<500 ms apart)",
        cue_marker=MARKERS.BLINK_DOUBLE_CUE,   # 728
        rest_marker=MARKERS.BLINK_DOUBLE_REST, # 729
        offline_channels="AF7 + AF8 (double-peak vertical EOG)",
        expected_shape="Two consecutive positive deflections (> BLINK_THRESHOLD_UV) separated by < 500 ms",
    ),
    GestureSpec(
        index=6,
        name="JAW_LEFT",
        description="Slide your lower jaw to the left",
        cue_marker=MARKERS.JAW_LEFT_CUE,       # 730
        rest_marker=MARKERS.JAW_LEFT_REST,     # 731
        offline_channels="TP7 vs TP8 (left temporalis/pterygoid EMG)",
        expected_shape="High-frequency EMG burst where TP7 amplitude > TP8 by JAW_ASYMMETRY_RATIO",
    ),
    GestureSpec(
        index=7,
        name="JAW_RIGHT",
        description="Slide your lower jaw to the right",
        cue_marker=MARKERS.JAW_RIGHT_CUE,      # 732
        rest_marker=MARKERS.JAW_RIGHT_REST,    # 733
        offline_channels="TP8 vs TP7 (right temporalis/pterygoid EMG)",
        expected_shape="High-frequency EMG burst where TP8 amplitude > TP7 by JAW_ASYMMETRY_RATIO",
    ),
]

GESTURE_BY_CUE_MARKER: Dict[int, GestureSpec] = {
    spec.cue_marker: spec for spec in GESTURE_SPECS
}
GESTURE_BY_NAME: Dict[str, GestureSpec] = {
    spec.name: spec for spec in GESTURE_SPECS
}


def _seconds_to_frames(seconds: float, frame_rate_hz: float) -> int:
    return max(1, int(round(float(seconds) * float(frame_rate_hz))))


def run_gesture_block(
    *,
    win: Any,
    send_marker_fn: Callable[[int, str], Optional[float]],
    frame_rate_hz: float = 60.0,
    cfg: ExperimentConfig = CONFIG,
    status_fn: Optional[Callable[[str, str], None]] = None,
    poll_controls_fn: Optional[Callable[[], None]] = None,
    psy_visual: Any = None,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute the complete `GESTURE_BLOCK` on `win` (or in dry-run mode).

    Returns:
        List of recorded gesture trial summaries for diagnostics/logging.
    """
    def _update_status(phase: str, clip: str) -> None:
        if status_fn is not None:
            status_fn(phase, clip)

    def _poll() -> None:
        if poll_controls_fn is not None:
            poll_controls_fn()

    def _draw_text_and_flip(text: str, height: float = 1.1, color: str = "white") -> float:
        if dry_run or win is None or psy_visual is None:
            time.sleep(0.016)
            return time.monotonic()
        stim = psy_visual.TextStim(
            win,
            text=text,
            color=color,
            height=height,
            wrapWidth=24.0,
            alignText="center",
        )
        stim.draw()
        return float(win.flip())

    def _hold_frames(text: str, duration_s: float, *, height: float = 1.1) -> None:
        n_frames = _seconds_to_frames(duration_s, frame_rate_hz)
        if dry_run or win is None or psy_visual is None:
            # 16 ms per step in dry-run (capped in --fast mode by caller's durations)
            steps = max(1, min(n_frames, int(round(duration_s / 0.016))))
            for _ in range(steps):
                _poll()
                time.sleep(0.016)
            return
        stim = psy_visual.TextStim(
            win,
            text=text,
            color="white",
            height=height,
            wrapWidth=24.0,
            alignText="center",
        )
        for _ in range(n_frames):
            _poll()
            stim.draw()
            win.flip()

    _update_status("GESTURE_BLOCK", "Starting")
    _draw_text_and_flip(
        "Gesture Calibration\n\n"
        "You will be prompted to perform simple blinks and jaw movements.\n"
        "Wait for the 'NOW' cue before acting, and relax during 'Rest'.",
        height=0.95,
    )
    # Marker 700: GESTURE_BLOCK_START sent after flip
    send_marker_fn(MARKERS.GESTURE_BLOCK_START, "gesture_block_start")
    _hold_frames(
        "Gesture Calibration\n\n"
        "You will be prompted to perform simple blinks and jaw movements.\n"
        "Wait for the 'NOW' cue before acting, and relax during 'Rest'.",
        2.0,
        height=0.95,
    )

    records: List[Dict[str, Any]] = []
    n_trials = int(cfg.gesture_n_trials)

    for g_idx, spec in enumerate(GESTURE_SPECS):
        _update_status("GESTURE_BLOCK", f"{spec.name} ({g_idx + 1}/{len(GESTURE_SPECS)})")

        # 1. Instruction screen: "Get ready to [gesture name + description]" for 2 s
        ready_text = f"Get ready to:\n\n{spec.name}\n{spec.description}"
        _hold_frames(ready_text, cfg.gesture_ready_s, height=1.0)

        for trial_idx in range(n_trials):
            _poll()
            _update_status(
                "GESTURE_BLOCK",
                f"{spec.name} {trial_idx + 1}/{n_trials}",
            )

            # 2. Fixation cross: 1 s preparation
            _hold_frames("+", cfg.gesture_fixation_s, height=1.4)

            # 3. "NOW" cue text (large, centered): CUE marker sent AFTER flip()
            _draw_text_and_flip("NOW", height=2.0, color="white")
            # Cue markers 710/720/722/724/726/728/730/732:
            # Offline analysis inspects `spec.offline_channels` for `spec.expected_shape`.
            cue_ts = send_marker_fn(spec.cue_marker, f"{spec.name.lower()}_cue_t{trial_idx + 1}")

            # 4. Action window: CONFIG.gesture_action_s (default 2.0 s)
            _hold_frames("NOW", cfg.gesture_action_s, height=2.0)

            # 5. "Rest" text: REST marker sent AFTER flip()
            _draw_text_and_flip("Rest", height=1.3, color="white")
            rest_ts = send_marker_fn(spec.rest_marker, f"{spec.name.lower()}_rest_t{trial_idx + 1}")

            # 6. Rest period: CONFIG.gesture_rest_s (default 2.0 s)
            _hold_frames("Rest", cfg.gesture_rest_s, height=1.3)

            records.append(
                {
                    "gesture_index": spec.index,
                    "gesture_name": spec.name,
                    "trial": trial_idx + 1,
                    "cue_marker": spec.cue_marker,
                    "rest_marker": spec.rest_marker,
                    "cue_ts": cue_ts,
                    "rest_ts": rest_ts,
                }
            )

        # Inter-gesture rest screen (10 s) with next gesture name
        if g_idx + 1 < len(GESTURE_SPECS):
            next_spec = GESTURE_SPECS[g_idx + 1]
            inter_s = float(cfg.gesture_inter_type_s)
            n_sec = max(1, int(round(inter_s)))
            for rem in range(n_sec, 0, -1):
                _poll()
                _hold_frames(
                    f"Short Break ({rem}s)\n\nNext gesture: {next_spec.name}\n{next_spec.description}",
                    min(1.0, inter_s / n_sec),
                    height=1.0,
                )

    # Marker 701: GESTURE_BLOCK_END sent after flip
    _draw_text_and_flip("Gesture Calibration Complete", height=1.1)
    send_marker_fn(MARKERS.GESTURE_BLOCK_END, "gesture_block_end")
    _hold_frames("Gesture Calibration Complete", 1.0, height=1.1)
    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gesture Calibration Block (dry-run capable)")
    parser.add_argument("--dry-run", action="store_true", help="Print LSL markers and sleep 16 ms instead of PsychoPy/LSL.")
    parser.add_argument("--trials", type=int, default=None, help="Override gesture_n_trials for testing.")
    parser.add_argument("--fast", action="store_true", help="Use 0.05 s windows in dry-run for rapid verification.")
    args = parser.parse_args(argv)

    cfg = ExperimentConfig()
    if args.trials is not None:
        cfg.gesture_n_trials = args.trials
    if args.fast:
        cfg.gesture_n_trials = args.trials or 1
        cfg.gesture_ready_s = 0.05
        cfg.gesture_fixation_s = 0.05
        cfg.gesture_action_s = 0.05
        cfg.gesture_rest_s = 0.05
        cfg.gesture_inter_type_s = 0.05

    def _dry_marker(code: int, note: str) -> float:
        ts = time.monotonic()
        print(f"[DRY-RUN MARKER] code={code} note={note} t={ts:.4f}")
        return ts

    if not args.dry_run:
        print("Use run_session.py for live PsychoPy+LSL execution, or pass --dry-run to test standalone.")
        return 1

    recs = run_gesture_block(
        win=None,
        send_marker_fn=_dry_marker,
        cfg=cfg,
        dry_run=True,
    )
    print(f"Dry-run completed: {len(recs)} gesture trials across {len(GESTURE_SPECS)} gesture types.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
