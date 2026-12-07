"""
attention_task.py
=================

Purpose:
    Implements the N-back Attention / Focus Block (`ATTENTION_BLOCK`) that runs
    after the emotion video clips and before the math reasoning / closing
    baselines. Presents 0-back, 1-back, and 2-back consonant sequences to
    elicit graded cognitive load (alpha suppression + frontal theta increase)
    without any scoring or feedback to the participant.

Inputs:
    - Active PsychoPy `Window` on Screen 2 (or dry-run mock window)
    - `LSLRelay` (or dry-run print callback)
    - `CONFIG` from `config.py` (`nback_levels`, `nback_trials_per_block`,
      `nback_target_rate`, `nback_stim_on_ms`, `nback_isi_ms`, `nback_rest_s`)

Outputs:
    - LSL markers `800`/`801` (`ATTENTION_BLOCK_START`/`END`), `810`
      (`NBACK_TRIAL_ONSET`), `820` (`NBACK_RESPONSE`), `830`/`831`
      (`NBACK_REST_START`/`END`) sent strictly AFTER `win.flip()` returns.
    - Structured trial/response records for BIDS `events.tsv` storage.

Process:
    Runs in the main process (`experiment.py`) on Screen 2, or standalone via
    `python attention_task.py --dry-run`.

Hard Constraints:
    - Do NOT score or display accuracy/feedback to the participant.
    - Never uses `core.wait()` inside trial loops; uses VSync frame counting.
    - All markers sent AFTER `win.flip()` returns.
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from config import CONFIG, MARKERS, ExperimentConfig, encode_nback_marker

# Consonants only (vowels excluded to avoid word/syllable chunking)
NBACK_CONSONANTS: Tuple[str, ...] = (
    "B", "C", "D", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "V", "W", "X", "Z",
)
ZERO_BACK_TARGET: str = "X"


def generate_nback_sequence(
    n_level: int,
    n_trials: int = 20,
    target_rate: float = 0.25,
    rng: Optional[random.Random] = None,
) -> List[Tuple[str, bool]]:
    """
    Generate a consonant sequence of length `n_trials` with exact target count
    `round(n_trials * target_rate)` at valid positions (`idx >= n_level`).
    """
    if rng is None:
        rng = random.Random()

    n_targets = max(1, int(round(n_trials * target_rate)))
    eligible_indices = list(range(max(0, n_level), n_trials))
    n_targets = min(n_targets, len(eligible_indices))
    target_positions = set(rng.sample(eligible_indices, n_targets))

    seq: List[Tuple[str, bool]] = []
    for idx in range(n_trials):
        is_target = idx in target_positions
        if n_level == 0:
            if is_target:
                letter = ZERO_BACK_TARGET
            else:
                choices = [c for c in NBACK_CONSONANTS if c != ZERO_BACK_TARGET]
                letter = rng.choice(choices)
        else:
            if is_target:
                letter = seq[idx - n_level][0]
            else:
                forbidden = seq[idx - n_level][0] if idx >= n_level else None
                choices = [c for c in NBACK_CONSONANTS if c != forbidden]
                letter = rng.choice(choices)
        seq.append((letter, is_target))
    return seq


def _seconds_to_frames(seconds: float, frame_rate_hz: float) -> int:
    return max(1, int(round(float(seconds) * float(frame_rate_hz))))


def run_attention_block(
    *,
    win: Any,
    send_marker_fn: Callable[[int, str], Optional[float]],
    frame_rate_hz: float = 60.0,
    cfg: ExperimentConfig = CONFIG,
    status_fn: Optional[Callable[[str, str], None]] = None,
    poll_controls_fn: Optional[Callable[[], None]] = None,
    psy_visual: Any = None,
    psy_event: Any = None,
    rng: Optional[random.Random] = None,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute the 0-back, 1-back, and 2-back attention blocks in sequence.

    Returns:
        List of trial/response dicts for BIDS `events.tsv` logging.
    """
    if rng is None:
        rng = random.Random(42)

    def _update_status(phase: str, clip: str) -> None:
        if status_fn is not None:
            status_fn(phase, clip)

    def _poll() -> None:
        if poll_controls_fn is not None:
            poll_controls_fn()

    def _draw_text_and_flip(text: str, height: float = 1.2) -> float:
        if dry_run or win is None or psy_visual is None:
            time.sleep(0.016)
            return time.monotonic()
        stim = psy_visual.TextStim(
            win,
            text=text,
            color="white",
            height=height,
            wrapWidth=24.0,
            alignText="center",
        )
        stim.draw()
        return float(win.flip())

    def _wait_for_space(text: str) -> None:
        if dry_run or win is None or psy_visual is None or psy_event is None:
            _draw_text_and_flip(text, height=0.95)
            return
        stim = psy_visual.TextStim(
            win,
            text=text,
            color="white",
            height=0.95,
            wrapWidth=24.0,
            alignText="center",
        )
        psy_event.clearEvents()
        while True:
            _poll()
            stim.draw()
            win.flip()
            keys = psy_event.getKeys(keyList=["space"])
            if keys:
                return

    stim_on_s = float(cfg.nback_stim_on_ms) / 1000.0
    isi_s = float(cfg.nback_isi_ms) / 1000.0
    on_frames = _seconds_to_frames(stim_on_s, frame_rate_hz)
    isi_frames = _seconds_to_frames(isi_s, frame_rate_hz)

    trial_records: List[Dict[str, Any]] = []
    levels = list(cfg.nback_levels)

    for b_idx, n_level in enumerate(levels):
        if n_level == 0:
            instr = (
                "Attention Task — 0-Back\n\n"
                f"Press SPACE whenever you see the letter '{ZERO_BACK_TARGET}'.\n\n"
                "Press SPACE to begin."
            )
        else:
            instr = (
                f"Attention Task — {n_level}-Back\n\n"
                f"Press SPACE whenever the current letter matches the letter\n"
                f"shown {n_level} step(s) earlier.\n\n"
                "Press SPACE to begin."
            )

        _update_status("ATTENTION_BLOCK", f"{n_level}-back instructions")
        _wait_for_space(instr)

        # Marker 800: ATTENTION_BLOCK_START (high byte = N level)
        _draw_text_and_flip("+", height=1.2)
        send_marker_fn(
            encode_nback_marker(MARKERS.ATTENTION_BLOCK_START, n_level),
            f"nback_{n_level}_start",
        )

        sequence = generate_nback_sequence(
            n_level=n_level,
            n_trials=int(cfg.nback_trials_per_block),
            target_rate=float(cfg.nback_target_rate),
            rng=rng,
        )

        for t_idx, (letter, is_target) in enumerate(sequence):
            _poll()
            _update_status("ATTENTION_BLOCK", f"{n_level}-back {t_idx + 1}/{len(sequence)}")

            # Letter stimulus onset + NBACK_TRIAL_ONSET(810) sent AFTER flip()
            onset_ts = _draw_text_and_flip(letter, height=2.2)
            send_marker_fn(
                encode_nback_marker(MARKERS.NBACK_TRIAL_ONSET, n_level, int(is_target)),
                f"nback_{n_level}_t{t_idx + 1}_{letter}_target={int(is_target)}",
            )

            responded = False
            response_ts: Optional[float] = None
            is_correct = False

            if dry_run or win is None or psy_visual is None or psy_event is None:
                # Simulated 16 ms frames for dry-run
                time.sleep(0.016)
                if is_target:
                    responded = True
                    is_correct = True
                    response_ts = send_marker_fn(
                        encode_nback_marker(MARKERS.NBACK_RESPONSE, 1),
                        f"nback_{n_level}_resp_correct",
                    )
            else:
                psy_event.clearEvents()
                letter_stim = psy_visual.TextStim(
                    win, text=letter, color="white", height=2.2, alignText="center"
                )
                for phase_frames, draw_letter in ((on_frames - 1, True), (isi_frames, False)):
                    for _ in range(max(0, phase_frames)):
                        _poll()
                        if draw_letter:
                            letter_stim.draw()
                        flip_ts = float(win.flip())
                        if not responded:
                            keys = psy_event.getKeys(keyList=["space"])
                            if keys:
                                responded = True
                                is_correct = bool(is_target)
                                response_ts = send_marker_fn(
                                    encode_nback_marker(
                                        MARKERS.NBACK_RESPONSE,
                                        1 if is_correct else 0,
                                    ),
                                    f"nback_{n_level}_resp_{'correct' if is_correct else 'false_alarm'}",
                                )
                                _ = flip_ts

            trial_records.append(
                {
                    "n_level": n_level,
                    "trial_index": t_idx + 1,
                    "letter": letter,
                    "is_target": bool(is_target),
                    "responded": responded,
                    "is_correct": is_correct if responded else (not is_target),
                    "onset_lsl": onset_ts,
                    "response_lsl": response_ts,
                }
            )

        # Marker 801: ATTENTION_BLOCK_END (high byte = N level)
        _draw_text_and_flip(f"{n_level}-Back Complete", height=1.1)
        send_marker_fn(
            encode_nback_marker(MARKERS.ATTENTION_BLOCK_END, n_level),
            f"nback_{n_level}_end",
        )

        # 15 s rest between N-back difficulty blocks
        if b_idx + 1 < len(levels):
            _draw_text_and_flip("Rest\n\nRelax before the next level.", height=1.1)
            send_marker_fn(MARKERS.NBACK_REST_START, "nback_rest_start")

            rest_s = float(cfg.nback_rest_s)
            if dry_run or win is None or psy_visual is None:
                time.sleep(0.016)
            else:
                n_sec = max(1, int(round(rest_s)))
                per_sec_frames = _seconds_to_frames(1.0, frame_rate_hz)
                for rem in range(n_sec, 0, -1):
                    rest_stim = psy_visual.TextStim(
                        win,
                        text=f"Rest — {rem}s\n\nRelax before the next level.",
                        color="white",
                        height=1.1,
                        alignText="center",
                    )
                    for _ in range(per_sec_frames):
                        _poll()
                        rest_stim.draw()
                        win.flip()

            _draw_text_and_flip("Get Ready", height=1.1)
            send_marker_fn(MARKERS.NBACK_REST_END, "nback_rest_end")

    return trial_records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="N-Back Attention Block (dry-run capable)")
    parser.add_argument("--dry-run", action="store_true", help="Print LSL markers and sleep 16 ms instead of PsychoPy/LSL.")
    parser.add_argument("--trials", type=int, default=None, help="Override nback_trials_per_block.")
    args = parser.parse_args(argv)

    if not args.dry_run:
        print("Use run_session.py for live PsychoPy+LSL execution, or pass --dry-run to test standalone.")
        return 1

    cfg = ExperimentConfig()
    if args.trials is not None:
        cfg.nback_trials_per_block = args.trials

    def _dry_marker(code: int, note: str) -> float:
        ts = time.monotonic()
        print(f"[DRY-RUN MARKER] code={code} note={note} t={ts:.4f}")
        return ts

    recs = run_attention_block(
        win=None,
        send_marker_fn=_dry_marker,
        cfg=cfg,
        dry_run=True,
    )
    print(f"Dry-run completed: {len(recs)} N-back trials across levels {cfg.nback_levels}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
