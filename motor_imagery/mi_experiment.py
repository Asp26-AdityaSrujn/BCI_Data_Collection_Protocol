"""
motor_imagery/mi_experiment.py
==============================

Purpose:
    Standalone Graz BCI Paradigm II motor imagery experiment on Screen 2.
    Completely independent of `run_session.py` and `experiment.py`.

Inputs:
    - `motor_imagery/mi_config.py`
    - `lsl_relay.py` (shared LSL marker outlet)

Outputs:
    - LSL markers `900`–`931` sent strictly AFTER `win.flip()` returns.
    - Trial list returned for `mi_storage.py`.

Hard Constraints:
    - No online classification, decoding, or EEG-based feedback.
    - Never uses `core.wait()` inside trial loops; uses VSync frame counting.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from config import MARKERS  # noqa: E402
from motor_imagery.mi_config import (  # noqa: E402
    MI_CLASS_TO_MARKER,
    MI_CLASSES,
    MI_CONFIG,
    MIConfig,
)


def _cue_symbol(class_name: str) -> str:
    if class_name == "LEFT_HAND":
        return "<---  LEFT HAND"
    if class_name == "RIGHT_HAND":
        return "RIGHT HAND  --->"
    if class_name == "FEET":
        return "v  FEET  v"
    return "REST (RELAX)"


def run_mi_experiment(
    *,
    win: Any,
    send_marker_fn: Callable[[int, str], Optional[float]],
    frame_rate_hz: float = 60.0,
    cfg: MIConfig = MI_CONFIG,
    psy_visual: Any = None,
    psy_event: Any = None,
    rng: Optional[random.Random] = None,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute Graz BCI Paradigm II across `cfg.n_runs` runs.
    """
    if rng is None:
        rng = random.Random(101)

    def _draw_and_flip(text: str, height: float = 1.3) -> float:
        if dry_run or win is None or psy_visual is None:
            time.sleep(0.016)
            return time.monotonic()
        stim = psy_visual.TextStim(
            win, text=text, color="white", height=height, wrapWidth=24.0, alignText="center"
        )
        stim.draw()
        return float(win.flip())

    def _hold_frames(text: str, duration_s: float, height: float = 1.3) -> None:
        if dry_run or win is None or psy_visual is None:
            time.sleep(0.016)
            return
        n_frames = max(1, int(round(duration_s * frame_rate_hz)))
        stim = psy_visual.TextStim(
            win, text=text, color="white", height=height, wrapWidth=24.0, alignText="center"
        )
        for _ in range(n_frames):
            stim.draw()
            win.flip()

    _draw_and_flip(
        "Motor Imagery Session (Graz Paradigm II)\n\n"
        "Imagine the movement shown by each arrow without tensing your muscles.\n"
        "Keep your gaze on the center.",
        height=0.95,
    )
    send_marker_fn(MARKERS.MI_SESSION_START, "mi_session_start")

    class_names = list(MI_CLASSES.keys())
    trial_records: List[Dict[str, Any]] = []

    for run_idx in range(cfg.n_runs):
        # Balanced class order per run
        per_class = max(1, cfg.trials_per_run // len(class_names))
        run_classes = class_names * per_class
        while len(run_classes) < cfg.trials_per_run:
            run_classes.append(rng.choice(class_names))
        rng.shuffle(run_classes)

        for t_idx, cls_name in enumerate(run_classes):
            # 0–2 s: Fixation cross (MI_FIXATION = 910)
            _draw_and_flip("+", height=1.5)
            fix_ts = send_marker_fn(MARKERS.MI_FIXATION, f"mi_r{run_idx + 1}_t{t_idx + 1}_fix")
            _hold_frames("+", cfg.fixation_s, height=1.5)

            # 2 s: Arrow cue onset (MI_CUE_LEFT/RIGHT/FEET/REST_CLASS = 911–914)
            # Graz Paradigm II (Pfurtscheller & Neuper, 2001):
            # Expected mu (8–12 Hz) and beta (18–26 Hz) event-related desynchronization
            # (ERD) over contralateral sensorimotor cortex:
            #   LEFT_HAND  -> contralateral ERD at C4
            #   RIGHT_HAND -> contralateral ERD at C3
            #   FEET       -> central ERD at Cz
            #   REST       -> baseline idle sensorimotor mu/beta rhythm
            cue_txt = _cue_symbol(cls_name)
            _draw_and_flip(cue_txt, height=1.4)
            cue_code = MI_CLASS_TO_MARKER[cls_name]
            send_marker_fn(cue_code, f"mi_cue_{cls_name.lower()}")
            imag_start_ts = send_marker_fn(
                MARKERS.MI_IMAGINATION_START, f"mi_imag_start_{cls_name.lower()}"
            )

            # 2–6 s: 4 s kinesthetic motor imagery window
            _hold_frames(cue_txt, cfg.imagination_s, height=1.4)

            # 6 s: MI_IMAGINATION_END (921)
            _draw_and_flip("Rest", height=1.2)
            imag_end_ts = send_marker_fn(
                MARKERS.MI_IMAGINATION_END, f"mi_imag_end_{cls_name.lower()}"
            )

            # 6–8 s: Inter-trial rest
            _hold_frames("Rest", cfg.rest_s, height=1.2)

            trial_records.append(
                {
                    "run": run_idx + 1,
                    "trial": t_idx + 1,
                    "class_name": cls_name,
                    "class_index": MI_CLASSES[cls_name],
                    "cue_marker": cue_code,
                    "fixation_lsl": fix_ts,
                    "imagination_start_lsl": imag_start_ts,
                    "imagination_end_lsl": imag_end_ts,
                }
            )

        # Inter-run rest (60 s countdown + subject-paced extension)
        if run_idx + 1 < cfg.n_runs:
            _draw_and_flip(f"Run {run_idx + 1} Complete — Rest ({int(cfg.inter_run_rest_s)}s)", height=1.0)
            send_marker_fn(MARKERS.MI_REST_START, f"mi_run_{run_idx + 1}_rest_start")
            if not dry_run and win is not None and psy_visual is not None:
                for rem in range(int(cfg.inter_run_rest_s), 0, -1):
                    _hold_frames(f"Run Rest — {rem}s", 1.0, height=1.0)
                if psy_event is not None:
                    _draw_and_flip("Press SPACE when ready for next run.", height=1.0)
                    psy_event.clearEvents()
                    while not psy_event.getKeys(keyList=["space"]):
                        win.flip()
            else:
                time.sleep(0.016)
            _draw_and_flip("Starting Next Run", height=1.0)
            send_marker_fn(MARKERS.MI_REST_END, f"mi_run_{run_idx + 1}_rest_end")

    _draw_and_flip("Motor Imagery Session Complete", height=1.1)
    send_marker_fn(MARKERS.MI_SESSION_END, "mi_session_end")
    return trial_records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Graz Paradigm II MI Experiment (dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Print markers and sleep 16 ms.")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs in dry-run.")
    parser.add_argument("--trials", type=int, default=4, help="Trials per run in dry-run.")
    args = parser.parse_args(argv)
    if not args.dry_run:
        print("Use motor_imagery/mi_session.py for live runs, or pass --dry-run.")
        return 1
    cfg = MIConfig(n_runs=args.runs, trials_per_run=args.trials)
    recs = run_mi_experiment(
        win=None,
        send_marker_fn=lambda code, note: print(f"[MI DRY-RUN] code={code} note={note}") or time.monotonic(),
        cfg=cfg,
        dry_run=True,
    )
    print(f"MI dry-run completed: {len(recs)} trials.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
