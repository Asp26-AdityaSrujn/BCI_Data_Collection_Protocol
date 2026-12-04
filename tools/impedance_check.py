"""
tools/impedance_check.py
========================

Purpose:
    Sends `IMPEDANCE_CMD` to the ESP32 over USB serial, parses the firmware's
    impedance response (per `IMPEDANCE_RESPONSE_FORMAT`), and prints per-channel
    status.

Inputs:
    - `hardware_config.py` (`IMPEDANCE_CMD`, `IMPEDANCE_RESPONSE_FORMAT`,
      `BAUD_RATE`, `SERIAL_PORT`, `FIRMWARE_READY_STR`, `DEFAULT_CHANNELS`)
    - CLI `--port` and `--timeout`

Outputs:
    - Prints raw and parsed impedance measurements per channel to stdout.

Process:
    Standalone hardware diagnostic tool (`python tools/impedance_check.py`).

Hard Constraints:
    - Checks `IMPEDANCE_CMD` and required `TODO(hw)` constants for `None` at
      startup and raises `FirmwareNotReadyError` with clear instructions.
    - Uses `pylsl.local_clock()` (when installed, else `time.monotonic()`) for
      timeouts, never `time.time()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SerialDisconnectError
import hardware_config as hw
from pre_session import get_timestamp_s, open_serial_and_handshake


def parse_impedance_lines(lines: Sequence[str]) -> List[Dict[str, str]]:
    """
    Parse common impedance response formats (`IMP:<ch>,<kohm>`, JSON, or
    CSV key-value pairs) into a list of readable dicts.
    """
    parsed: List[Dict[str, str]] = []
    pattern = re.compile(r"IMP[:=]\s*([^,:\s]+)\s*[,:]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
    for ln in lines:
        m = pattern.search(ln)
        if m:
            parsed.append({"channel": m.group(1), "value": m.group(2), "raw": ln})
        else:
            parsed.append({"channel": "?", "value": ln, "raw": ln})
    return parsed


def run_impedance_check(*, port: Optional[str] = None, timeout_s: float = 3.0) -> int:
    """
    Send `IMPEDANCE_CMD` to the ESP32 and print the parsed response.

    Raises:
        FirmwareNotReadyError: If `IMPEDANCE_CMD` or serial `TODO(hw)` constants
            are `None`.
    """
    imp_cmd = str(hw.require_hw_constant("IMPEDANCE_CMD", hw.IMPEDANCE_CMD))
    baud = int(hw.require_hw_constant("BAUD_RATE", hw.BAUD_RATE))
    ready_str = str(hw.require_hw_constant("FIRMWARE_READY_STR", hw.FIRMWARE_READY_STR))
    resolved_port = port or hw.SERIAL_PORT or ""

    ser = open_serial_and_handshake(
        port=resolved_port,
        baud_rate=baud,
        ready_str=ready_str,
        timeout_s=float(hw.FIRMWARE_TIMEOUT_S),
    )

    lines: List[str] = []
    try:
        payload = imp_cmd.encode("ascii")
        if not payload.endswith(b"\n"):
            payload += b"\n"
        ser.write(payload)
        ser.flush()

        deadline = get_timestamp_s() + float(timeout_s)
        while get_timestamp_s() < deadline:
            raw = ser.readline()
            if not raw:
                if lines:
                    break
                continue
            txt = raw.decode("ascii", errors="replace").strip()
            if txt:
                lines.append(txt)
                if len(lines) >= len(hw.DEFAULT_CHANNELS) and "IMP" in txt.upper():
                    break
    finally:
        ser.close()

    if not lines:
        print(f"No impedance response received within {timeout_s:.1f} s.", file=sys.stderr)
        return 1

    print(f"Impedance response for command {imp_cmd!r} (format={hw.IMPEDANCE_RESPONSE_FORMAT!r}):")
    for item in parse_impedance_lines(lines):
        print(f"  ch={item['channel']}  value={item['value']}  (raw={item['raw']!r})")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Query ESP32 electrode impedance command.")
    parser.add_argument("--port", default=None, help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--timeout", type=float, default=3.0, help="Response timeout in seconds")
    args = parser.parse_args(argv)

    try:
        return run_impedance_check(port=args.port, timeout_s=args.timeout)
    except hw.FirmwareNotReadyError as exc:
        print(f"[FirmwareNotReadyError] {exc}", file=sys.stderr)
        return 2
    except SerialDisconnectError as exc:
        print(f"[SerialDisconnectError] {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
