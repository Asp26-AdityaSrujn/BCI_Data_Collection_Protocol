"""
tools/measure_sample_rate.py
============================

Purpose:
    Measures and prints the actual sustained ESP32 USB serial ADC sample rate
    (Hz) and inter-sample jitter so the hardware operator can populate
    `SAMPLE_RATE_HZ` in `hardware_config.py`.

Inputs:
    - `hardware_config.py` (`SERIAL_PORT`, `BAUD_RATE`, `PACKET_FORMAT`,
      `FIRMWARE_READY_STR`, `DEFAULT_CHANNELS`)
    - CLI `--port` and `--duration` (default 15.0 s)

Outputs:
    - Prints measured sample rate (Hz), total valid packets, parse errors, and
      inter-packet interval percentiles to stdout.

Process:
    Standalone hardware calibration CLI tool (`python tools/measure_sample_rate.py`).

Hard Constraints:
    - Checks `BAUD_RATE`, `PACKET_FORMAT`, and `FIRMWARE_READY_STR` for `None`
      at startup and raises `FirmwareNotReadyError` with instructions.
    - Uses `pylsl.local_clock()` (when installed, else `time.monotonic()`) for
      timestamps, never `time.time()`.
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


def measure_sample_rate(
    *,
    port: Optional[str] = None,
    duration_s: float = 15.0,
    n_channels: Optional[int] = None,
) -> float:
    """
    Connect to the ESP32 serial stream and measure actual sample rate over
    `duration_s` seconds.

    Raises:
        FirmwareNotReadyError: If `BAUD_RATE`, `PACKET_FORMAT`, or
            `FIRMWARE_READY_STR` is `None`.
        SerialDisconnectError: If the serial port fails or exceeds 100
            consecutive parse errors.
    """
    baud = int(hw.require_hw_constant("BAUD_RATE", hw.BAUD_RATE))
    pkt_fmt = str(hw.require_hw_constant("PACKET_FORMAT", hw.PACKET_FORMAT))
    ready_str = str(hw.require_hw_constant("FIRMWARE_READY_STR", hw.FIRMWARE_READY_STR))
    if pkt_fmt not in ("csv", "binary"):
        raise hw.FirmwareNotReadyError(
            f"Hardware constant 'PACKET_FORMAT'={pkt_fmt!r} must be 'csv' or 'binary'."
        )

    ch_count = int(n_channels or len(hw.DEFAULT_CHANNELS))
    resolved_port = port or hw.SERIAL_PORT or ""

    ser = open_serial_and_handshake(
        port=resolved_port,
        baud_rate=baud,
        ready_str=ready_str,
        timeout_s=float(hw.FIRMWARE_TIMEOUT_S),
    )

    timestamps = []
    parse_errors = 0
    consec_errors = 0
    try:
        # Discard first 0.5 s warm-up packets after opening port
        warmup_end = get_timestamp_s() + 0.5
        while get_timestamp_s() < warmup_end:
            try:
                read_next_sample(ser, pkt_fmt, ch_count)
            except SerialParseError:
                pass

        t_start = get_timestamp_s()
        t_end = t_start + float(duration_s)
        while True:
            now = get_timestamp_s()
            if now >= t_end:
                break
            try:
                read_next_sample(ser, pkt_fmt, ch_count)
                consec_errors = 0
                timestamps.append(get_timestamp_s())
            except SerialParseError:
                consec_errors += 1
                parse_errors += 1
                if consec_errors > hw.MAX_CONSECUTIVE_PARSE_ERRORS:
                    raise SerialDisconnectError(
                        f"Exceeded {hw.MAX_CONSECUTIVE_PARSE_ERRORS} consecutive "
                        "SerialParseError packets."
                    )
    finally:
        ser.close()

    if len(timestamps) < 2:
        raise SerialDisconnectError(
            f"Insufficient samples received ({len(timestamps)}) in {duration_s:.1f} s."
        )

    elapsed = timestamps[-1] - timestamps[0]
    actual_hz = (len(timestamps) - 1) / elapsed
    diffs_ms = np.diff(np.asarray(timestamps, dtype=np.float64)) * 1000.0

    print(f"Port                : {resolved_port} @ {baud} bps ({pkt_fmt})")
    print(f"Duration            : {elapsed:.3f} s")
    print(f"Valid packets       : {len(timestamps)}")
    print(f"Parse errors        : {parse_errors}")
    print(f"Measured Sample Rate: {actual_hz:.2f} Hz")
    print(
        f"Inter-sample dt (ms): mean={np.mean(diffs_ms):.3f}  "
        f"p95={np.percentile(diffs_ms, 95):.3f}  max={np.max(diffs_ms):.3f}"
    )
    print(f"\nSuggested hardware_config.py setting: SAMPLE_RATE_HZ = {round(actual_hz, 1)}")
    return float(actual_hz)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure actual ESP32 serial sample rate.")
    parser.add_argument("--port", default=None, help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--duration", type=float, default=15.0, help="Measurement window in seconds")
    parser.add_argument("--channels", type=int, default=None, help="Channel count override (3 or 4)")
    args = parser.parse_args(argv)

    try:
        measure_sample_rate(port=args.port, duration_s=args.duration, n_channels=args.channels)
        return 0
    except hw.FirmwareNotReadyError as exc:
        print(f"[FirmwareNotReadyError] {exc}", file=sys.stderr)
        return 2
    except SerialDisconnectError as exc:
        print(f"[SerialDisconnectError] {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
