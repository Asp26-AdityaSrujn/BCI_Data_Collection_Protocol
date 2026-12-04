"""
tools/validate_timing.py
========================

Purpose:
    Measures PsychoPy `win.flip()`-to-LSL-marker latency and frame-interval
    jitter on Screen 2 (or Screen 1 with `--single-screen`). Flashes white
    vs mid-gray frames across N trials, sends an LSL marker immediately AFTER
    each `win.flip()` returns, and pulls it back from a local LSL `StreamInlet`
    to verify sub-5 ms marker dispatch/loopback timing.

Inputs:
    - `config.py` (`CONFIG`, `MARKERS`)
    - `lsl_relay.py` (`LSLRelay`, `lsl_now`)
    - CLI `--trials`, `--single-screen`

Outputs:
    - Prints frame-interval statistics (Hz, dropped/jittered frames) and
      flip-to-marker LSL loopback latency (mean, median, p95, max in ms).

Process:
    Standalone calibration script (`python tools/validate_timing.py`).

Hard Constraints:
    - Markers sent strictly AFTER `win.flip()` returns.
    - No `core.wait()` inside the trial loop — uses frame counting.
    - Uses `pylsl.local_clock()` for all timestamps, never `time.time()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG, MARKERS
from lsl_relay import LSLRelay, lsl_now

try:
    import pylsl  # type: ignore
except ImportError:
    pylsl = None  # type: ignore

try:
    from psychopy import visual as psy_visual  # type: ignore
except ImportError:
    psy_visual = None  # type: ignore


def validate_timing(*, n_trials: int = 30, single_screen: bool = False) -> int:
    """
    Run `n_trials` flash trials and measure flip-to-marker LSL latency.
    """
    if pylsl is None or psy_visual is None:
        print(
            "Both `pylsl` and `psychopy` are required to run tools/validate_timing.py.",
            file=sys.stderr,
        )
        return 2

    CONFIG.apply_single_screen(single_screen)

    relay = LSLRelay(cfg=CONFIG, create_eeg=False, create_markers=True)
    streams = pylsl.resolve_byprop("name", CONFIG.lsl_marker_stream_name, 1, timeout=5.0)
    if not streams:
        relay.close()
        raise RuntimeError("Could not resolve local BCI_Markers LSL stream.")
    inlet = pylsl.StreamInlet(streams[0], max_buflen=5)

    win = psy_visual.Window(
        screen=int(CONFIG.STIMULUS_SCREEN),
        fullscr=True,
        color=[0, 0, 0],
        colorSpace="rgb",
        waitBlanking=True,
        allowGUI=False,
        units="deg",
    )

    flash_patch = psy_visual.Rect(
        win, width=8.0, height=8.0, pos=(0, 0), fillColor=[1, 1, 1], lineColor=[1, 1, 1]
    )

    flip_intervals_ms = []
    latencies_ms = []
    prev_flip_ts: Optional[float] = None

    try:
        # Warmup frames
        for _ in range(15):
            win.flip()
            prev_flip_ts = lsl_now()

        for trial_idx in range(n_trials):
            # 10 blank frames (frame-counted, no core.wait)
            for _ in range(10):
                win.flip()
                now_ts = lsl_now()
                if prev_flip_ts is not None:
                    flip_intervals_ms.append((now_ts - prev_flip_ts) * 1000.0)
                prev_flip_ts = now_ts

            # White flash frame + marker strictly AFTER win.flip() returns
            flash_patch.draw()
            win.flip()
            flip_return_ts = lsl_now()
            if prev_flip_ts is not None:
                flip_intervals_ms.append((flip_return_ts - prev_flip_ts) * 1000.0)
            prev_flip_ts = flip_return_ts

            # Marker 21 (test flash event) pushed with flip_return_ts
            relay.send_marker(MARKERS.SACCADE_CENTER, timestamp=flip_return_ts, note=f"timing_{trial_idx}")
            sample, _inlet_ts = inlet.pull_sample(timeout=1.0)
            recv_ts = lsl_now()
            if sample is not None:
                latencies_ms.append((recv_ts - flip_return_ts) * 1000.0)
    finally:
        win.close()
        relay.close()

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    fi_arr = np.asarray(flip_intervals_ms, dtype=np.float64)
    print(f"Trials completed      : {len(lat_arr)}/{n_trials}")
    print(
        f"Flip interval (ms)    : mean={np.mean(fi_arr):.3f}  "
        f"std={np.std(fi_arr):.3f}  max={np.max(fi_arr):.3f}"
    )
    print(
        f"Flip->Marker LSL (ms) : mean={np.mean(lat_arr):.3f}  "
        f"median={np.median(lat_arr):.3f}  p95={np.percentile(lat_arr, 95):.3f}  "
        f"max={np.max(lat_arr):.3f}"
    )
    if float(np.percentile(lat_arr, 95)) < 5.0:
        print("PASS: 95th percentile flip-to-marker latency < 5.0 ms.")
        return 0
    print("WARN: 95th percentile latency >= 5.0 ms; check OS real-time / VSync settings.")
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure PsychoPy flip-to-marker LSL latency.")
    parser.add_argument("--trials", type=int, default=30, help="Number of flash trials")
    parser.add_argument("--single-screen", action="store_true", help="Run on screen 0")
    args = parser.parse_args(argv)
    return validate_timing(n_trials=args.trials, single_screen=args.single_screen)


if __name__ == "__main__":
    raise SystemExit(main())
