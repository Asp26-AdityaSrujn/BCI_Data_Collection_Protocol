"""
motor_imagery/mi_session.py
===========================

Purpose:
    Standalone CLI entrypoint for Motor Imagery (Graz BCI Paradigm II) data
    collection. Completely separate from `run_session.py`.

Usage:
    python motor_imagery/mi_session.py --subject 01 --session 1
    python motor_imagery/mi_session.py --subject 01 --session 1 --dry-run
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional, Sequence

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from motor_imagery.mi_config import (  # noqa: E402
    MI_CHANNELS,
    MI_CONFIG,
    validate_mi_hardware_config,
)
from motor_imagery.mi_experiment import run_mi_experiment  # noqa: E402
from motor_imagery.mi_storage import export_mi_torcheeg  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone Motor Imagery (Graz BCI Paradigm II) Session"
    )
    parser.add_argument("--subject", required=True, help="Participant ID (e.g. 01)")
    parser.add_argument("--session", required=True, help="Session number (e.g. 1)")
    parser.add_argument("--single-screen", action="store_true", help="Run on screen 0.")
    parser.add_argument("--check-only", action="store_true", help="Validate MI config only.")
    parser.add_argument("--dry-run", action="store_true", help="Run dry-run without PsychoPy/LSL.")
    args = parser.parse_args(argv)

    validate_mi_hardware_config()
    if args.check_only:
        print(f"MI config valid: channels={MI_CHANNELS}")
        return 0

    if args.dry_run:
        marker_log = []

        def _dry_mark(code: int, note: str) -> float:
            ts = time.monotonic()
            marker_log.append({"code": code, "timestamp_lsl": ts, "note": note})
            print(f"[MI DRY-RUN] code={code} note={note}")
            return ts

        cfg = MI_CONFIG
        cfg.n_runs = 1
        cfg.trials_per_run = 4
        recs = run_mi_experiment(win=None, send_marker_fn=_dry_mark, cfg=cfg, dry_run=True)
        out_dir = Path(cfg.torcheeg_dir) / f"sub-{args.subject}_ses-{args.session}"
        export_mi_torcheeg(
            eeg_stream=None,
            marker_events=marker_log,
            out_dir=out_dir,
            participant_id=args.subject,
            session_num=args.session,
        )
        print(f"MI dry-run session complete ({len(recs)} trials). Exported to {out_dir}")
        return 0

    # Live execution path
    from lsl_relay import LSLRelay, lsl_now  # noqa: E402
    from psychopy import event as psy_event, visual as psy_visual  # type: ignore  # noqa: E402

    screen_idx = 0 if args.single_screen else MI_CONFIG.stimulus_screen
    win = psy_visual.Window(
        screen=screen_idx,
        fullscr=True,
        color=[0, 0, 0],
        colorSpace="rgb",
        waitBlanking=True,
        allowGUI=False,
        units="deg",
    )
    relay = LSLRelay(channels=MI_CHANNELS)
    relay.create_outlets()
    try:
        run_mi_experiment(
            win=win,
            send_marker_fn=lambda code, note: relay.send_marker(code, timestamp=lsl_now(), note=note),
            frame_rate_hz=float(win.getActualFrameRate() or 60.0),
            cfg=MI_CONFIG,
            psy_visual=psy_visual,
            psy_event=psy_event,
            dry_run=False,
        )
    finally:
        win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
