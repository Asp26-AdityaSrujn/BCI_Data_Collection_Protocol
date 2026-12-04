"""
tools/channel_probe.py
======================

Purpose:
    Diagnostic tool to identify which physical serial column (0..N-1) maps to
    which BioAmp EXG Pill / scalp electrode (`AF7`, `AF8`, `TP7`, `TP8`).
    Connect one Pill or tap one electrode at a time; the tool prints per-column
    RMS and peak-to-peak microvolts every 2 seconds and highlights the active
    channel.

Inputs:
    - `hardware_config.py` (`SERIAL_PORT`, `BAUD_RATE`, `PACKET_FORMAT`,
      `SAMPLE_RATE_HZ`, `ADC_VREF_V`, `FIRMWARE_READY_STR`, `DEFAULT_CHANNELS`)
    - CLI `--port`, `--window` (seconds per probe report), `--rounds`

Outputs:
    - Console table mapping serial column index -> RMS (µV), peak-to-peak (µV),
      and dominant active column indicator.

Process:
    Standalone hardware verification script (`python tools/channel_probe.py`).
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

from config import SerialDisconnectError, SerialParseError
import hardware_config as hw
from pre_session import get_timestamp_s, open_serial_and_handshake, read_next_sample


def run_channel_probe(
    *,
    port: Optional[str] = None,
    window_s: float = 2.0,
    rounds: int = 10,
) -> int:
    """
    Stream live samples and print per-column RMS / peak-to-peak µV for `rounds`
    windows so the operator can verify electrode-to-column mapping.
    """
    hw.validate_hardware_config(require_impedance_cmd=False, require_ready_str=True)
    assert hw.BAUD_RATE is not None
    assert hw.PACKET_FORMAT is not None
    assert hw.SAMPLE_RATE_HZ is not None
    assert hw.FIRMWARE_READY_STR is not None

    channels = list(hw.DEFAULT_CHANNELS)
    n_ch = len(channels)
    resolved_port = port or hw.SERIAL_PORT or ""

    ser = open_serial_and_handshake(
        port=resolved_port,
        baud_rate=int(hw.BAUD_RATE),
        ready_str=str(hw.FIRMWARE_READY_STR),
        timeout_s=float(hw.FIRMWARE_TIMEOUT_S),
    )

    samples_per_win = max(20, int(round(float(hw.SAMPLE_RATE_HZ) * float(window_s))))
    print(
        "Tap/connect one electrode at a time. Watching columns "
        f"0..{n_ch - 1} ({channels}) for {rounds} x {window_s:.1f}s windows..."
    )

    try:
        for r_idx in range(1, rounds + 1):
            buf = []
            consec_err = 0
            deadline = get_timestamp_s() + max(window_s * 3.0, 5.0)
            while len(buf) < samples_per_win:
                if get_timestamp_s() > deadline:
                    raise SerialDisconnectError("Timed out reading channel probe window.")
                try:
                    counts = read_next_sample(ser, str(hw.PACKET_FORMAT), n_ch)
                    consec_err = 0
                    buf.append([hw.adc_counts_to_uv(c) for c in counts])
                except SerialParseError:
                    consec_err += 1
                    if consec_err > hw.MAX_CONSECUTIVE_PARSE_ERRORS:
                        raise SerialDisconnectError("Too many consecutive SerialParseError packets.")

            arr = np.asarray(buf, dtype=np.float64)
            centered = arr - np.mean(arr, axis=0, keepdims=True)
            rms = np.sqrt(np.mean(centered ** 2, axis=0))
            ptp = np.ptp(arr, axis=0)
            max_col = int(np.argmax(rms))

            summary = " | ".join(
                f"col{i}({channels[i]}): RMS={rms[i]:7.1f}µV PtP={ptp[i]:7.1f}µV"
                + (" <-- ACTIVE" if i == max_col else "")
                for i in range(n_ch)
            )
            print(f"[Round {r_idx:02d}] {summary}", flush=True)
    finally:
        ser.close()

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Identify ESP32 serial column -> electrode mapping.")
    parser.add_argument("--port", default=None, help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--window", type=float, default=2.0, help="Seconds per probe report")
    parser.add_argument("--rounds", type=int, default=10, help="Number of probe windows to print")
    args = parser.parse_args(argv)

    try:
        return run_channel_probe(port=args.port, window_s=args.window, rounds=args.rounds)
    except hw.FirmwareNotReadyError as exc:
        print(f"[FirmwareNotReadyError] {exc}", file=sys.stderr)
        return 2
    except SerialDisconnectError as exc:
        print(f"[SerialDisconnectError] {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
