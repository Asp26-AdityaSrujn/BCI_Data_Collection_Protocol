"""
pre_session.py
==============

Purpose:
    Pre-session hardware & environment gate executed before launching the
    signal monitor, LSL recorder, or PsychoPy experiment. Verifies that all
    `TODO(hw)` constants in `hardware_config.py` are populated, validates the
    stimulus clip manifest and display setup (monitors + refresh rate), opens
    the ESP32 USB serial stream, waits for `FIRMWARE_READY_STR`, collects 10 s
    of quiet EEG to check per-channel signal quality and Fpz reference
    integrity, writes `sub-{ID}_ses-{N}_metadata.json`, and blocks on Screen 1
    if any check fails until resolved or explicitly overridden by the operator.

Inputs:
    - Participant/session info (`participant_id`, `session_num`, demographics)
    - `hardware_config.py` constants
    - `config.py` (`CONFIG` thresholds, screen indices, `clips/manifest.csv`)
    - Live ESP32 USB serial stream (or injected/mock serial stream for tests)

Outputs:
    - `data/sub-{ID}/ses-{N}/sub-{ID}_ses-{N}_metadata.json` (or fallback in
      `~/eeg_emergency_save/` on `StorageWriteError`)
    - Gate status report dictionary returned to `run_session.py`

Process:
    Runs in the main orchestrator process (`run_session.py`) or standalone via
    CLI (`python pre_session.py ...`) prior to starting `signal_monitor.py`
    and `experiment.py`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    CONFIG,
    EMOTION_LABEL_TO_INT,
    ClipManifestError,
    ExperimentConfig,
    FrameRateMismatchError,
    MonitorNotFoundError,
    SerialDisconnectError,
    SerialParseError,
    StorageWriteError,
)
from emotion_config import (
    COARSE_MAP,
    is_valid_coarse_label,
    is_valid_fine_label,
)
import hardware_config as hw
from hardware_config import FirmwareNotReadyError

try:
    import pylsl  # type: ignore
except ImportError:  # pragma: no cover - surfaced clearly at runtime if missing
    pylsl = None  # type: ignore

try:
    import serial  # type: ignore
except ImportError:  # pragma: no cover - surfaced clearly when opening real port
    serial = None  # type: ignore


# =============================================================================
# TIMING HELPER
# =============================================================================


def get_timestamp_s() -> float:
    """
    Return high-resolution clock in seconds using `pylsl.local_clock()`.
    Falls back to `time.monotonic()` only when `pylsl` is not installed in the
    current environment (never uses `time.time()`).
    """
    if pylsl is not None:
        return float(pylsl.local_clock())
    return float(time.monotonic())


# =============================================================================
# DISPLAY DETECTION & VALIDATION (Screen 1 / Screen 2 + Refresh Rate)
# =============================================================================


def detect_displays() -> List[Dict[str, Any]]:
    """
    Enumerate connected displays with their bounding rectangles and refresh
    rates in Hz.

    Returns:
        List of dicts sorted left-to-right/primary-first with keys:
        `index`, `name`, `x`, `y`, `width`, `height`, `refresh_hz`, `primary`.
    """
    if sys.platform.startswith("win"):
        return _detect_displays_windows()
    return _detect_displays_fallback()


def _detect_displays_windows() -> List[Dict[str, Any]]:
    """Query Win32 `EnumDisplayMonitors` and `EnumDisplaySettingsW`."""
    import ctypes
    import ctypes.wintypes

    user32 = ctypes.windll.user32

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.wintypes.DWORD),
            ("rcMonitor", ctypes.wintypes.RECT),
            ("rcWork", ctypes.wintypes.RECT),
            ("dwFlags", ctypes.wintypes.DWORD),
            ("szDevice", ctypes.wintypes.WCHAR * 32),
        ]

    class DEVMODEW(ctypes.Structure):
        _fields_ = [
            ("dmDeviceName", ctypes.wintypes.WCHAR * 32),
            ("dmSpecVersion", ctypes.wintypes.WORD),
            ("dmDriverVersion", ctypes.wintypes.WORD),
            ("dmSize", ctypes.wintypes.WORD),
            ("dmDriverExtra", ctypes.wintypes.WORD),
            ("dmFields", ctypes.wintypes.DWORD),
            ("dmPositionX", ctypes.c_long),
            ("dmPositionY", ctypes.c_long),
            ("dmDisplayOrientation", ctypes.wintypes.DWORD),
            ("dmDisplayFixedOutput", ctypes.wintypes.DWORD),
            ("dmColor", ctypes.c_short),
            ("dmDuplex", ctypes.c_short),
            ("dmYResolution", ctypes.c_short),
            ("dmTTOption", ctypes.c_short),
            ("dmCollate", ctypes.c_short),
            ("dmFormName", ctypes.wintypes.WCHAR * 32),
            ("dmLogPixels", ctypes.wintypes.WORD),
            ("dmBitsPerPel", ctypes.wintypes.DWORD),
            ("dmPelsWidth", ctypes.wintypes.DWORD),
            ("dmPelsHeight", ctypes.wintypes.DWORD),
            ("dmDisplayFlags", ctypes.wintypes.DWORD),
            ("dmDisplayFrequency", ctypes.wintypes.DWORD),
            ("dmICMMethod", ctypes.wintypes.DWORD),
            ("dmICMIntent", ctypes.wintypes.DWORD),
            ("dmMediaType", ctypes.wintypes.DWORD),
            ("dmDitherType", ctypes.wintypes.DWORD),
            ("dmReserved1", ctypes.wintypes.DWORD),
            ("dmReserved2", ctypes.wintypes.DWORD),
            ("dmPanningWidth", ctypes.wintypes.DWORD),
            ("dmPanningHeight", ctypes.wintypes.DWORD),
        ]

    raw_monitors: List[Dict[str, Any]] = []
    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.wintypes.BOOL,
        ctypes.wintypes.HMONITOR,
        ctypes.wintypes.HDC,
        ctypes.POINTER(ctypes.wintypes.RECT),
        ctypes.wintypes.LPARAM,
    )

    def _callback(hmon, _hdc, _rect, _lparam) -> int:
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            devmode = DEVMODEW()
            devmode.dmSize = ctypes.sizeof(DEVMODEW)
            refresh_hz = 0.0
            ENUM_CURRENT_SETTINGS = -1
            if user32.EnumDisplaySettingsW(
                info.szDevice, ENUM_CURRENT_SETTINGS, ctypes.byref(devmode)
            ):
                refresh_hz = float(devmode.dmDisplayFrequency)
            rc = info.rcMonitor
            raw_monitors.append(
                {
                    "name": info.szDevice,
                    "x": int(rc.left),
                    "y": int(rc.top),
                    "width": int(rc.right - rc.left),
                    "height": int(rc.bottom - rc.top),
                    "refresh_hz": refresh_hz,
                    "primary": bool(info.dwFlags & 1),
                }
            )
        return 1

    user32.EnumDisplayMonitors(None, None, MONITORENUMPROC(_callback), 0)
    # Place primary monitor at index 0, then remaining monitors left-to-right.
    raw_monitors.sort(key=lambda m: (not m["primary"], m["x"], m["y"]))
    for idx, mon in enumerate(raw_monitors):
        mon["index"] = idx
    return raw_monitors


def _detect_displays_fallback() -> List[Dict[str, Any]]:
    """Cross-platform fallback using pyglet if available."""
    try:
        import pyglet  # type: ignore

        display = pyglet.canvas.get_display()
        screens = display.get_screens()
        out: List[Dict[str, Any]] = []
        for idx, scr in enumerate(screens):
            mode = scr.get_mode()
            refresh = float(getattr(mode, "rate", 0.0) or 0.0)
            out.append(
                {
                    "index": idx,
                    "name": f"Screen-{idx}",
                    "x": int(scr.x),
                    "y": int(scr.y),
                    "width": int(scr.width),
                    "height": int(scr.height),
                    "refresh_hz": refresh,
                    "primary": idx == 0,
                }
            )
        return out
    except Exception:
        return []


def check_displays(
    cfg: ExperimentConfig = CONFIG,
    displays: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify that both `OPERATOR_SCREEN` and `STIMULUS_SCREEN` exist and that
    `STIMULUS_SCREEN` matches `expected_refresh_hz ± refresh_tolerance_hz`.

    Raises:
        MonitorNotFoundError: If a requested display index is unavailable.
        FrameRateMismatchError: If stimulus screen refresh rate is out of spec.
    """
    screens = displays if displays is not None else detect_displays()
    if not screens:
        raise MonitorNotFoundError(
            "No physical displays could be detected. Cannot assign OPERATOR_SCREEN "
            f"({cfg.OPERATOR_SCREEN}) or STIMULUS_SCREEN ({cfg.STIMULUS_SCREEN})."
        )

    for label, idx in (
        ("OPERATOR_SCREEN", cfg.OPERATOR_SCREEN),
        ("STIMULUS_SCREEN", cfg.STIMULUS_SCREEN),
    ):
        if idx < 0 or idx >= len(screens):
            raise MonitorNotFoundError(
                f"{label}={idx} not found (only {len(screens)} display(s) detected: "
                f"indices 0..{len(screens) - 1}). Connect/extend the second monitor "
                "or pass --single-screen to run_session.py / pre_session.py."
            )

    stim_screen = screens[cfg.STIMULUS_SCREEN]
    measured_hz = float(stim_screen.get("refresh_hz", 0.0))
    if measured_hz > 0.0:
        diff = abs(measured_hz - float(cfg.expected_refresh_hz))
        if diff > float(cfg.refresh_tolerance_hz):
            raise FrameRateMismatchError(
                f"STIMULUS_SCREEN (index {cfg.STIMULUS_SCREEN}) refresh rate is "
                f"{measured_hz:.2f} Hz, expected {cfg.expected_refresh_hz:.2f} ± "
                f"{cfg.refresh_tolerance_hz:.2f} Hz. Fix OS display refresh settings "
                "before starting the session."
            )

    return {
        "passed": True,
        "displays": screens,
        "operator_screen": screens[cfg.OPERATOR_SCREEN],
        "stimulus_screen": stim_screen,
    }


# =============================================================================
# CLIP MANIFEST VALIDATION
# =============================================================================


def validate_clip_manifest(cfg: ExperimentConfig = CONFIG) -> List[Dict[str, Any]]:
    """
    Validate `clips/manifest.csv` and verify every referenced video file exists
    and carries a valid `researcher_label` (`positive`, `neutral`, or `negative`).

    Returns:
        Alphabetically sorted list of clip metadata dicts with `clip_index`,
        `filename`, `path`, and `researcher_label`.

    Raises:
        ClipManifestError: On missing file, missing columns, invalid label,
            empty manifest, or missing video file on disk.
    """
    manifest_path = cfg.manifest_path
    if not manifest_path.exists():
        raise ClipManifestError(
            f"Clip manifest not found at '{manifest_path}'. Create manifest.csv "
            "with columns 'filename,researcher_label' inside clips/."
        )

    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ClipManifestError(f"Manifest '{manifest_path}' is empty.")
            fieldnames_lower = {name.strip().lower(): name for name in reader.fieldnames}
            has_new_cols = (
                "researcher_label_coarse" in fieldnames_lower
                and "researcher_label_fine" in fieldnames_lower
            )
            has_legacy_col = "researcher_label" in fieldnames_lower
            if "filename" not in fieldnames_lower or (not has_new_cols and not has_legacy_col):
                raise ClipManifestError(
                    f"Manifest '{manifest_path}' must contain 'filename' and both "
                    f"'researcher_label_coarse' & 'researcher_label_fine' "
                    f"(or legacy 'researcher_label'). Found: {reader.fieldnames}"
                )
            fn_col = fieldnames_lower["filename"]

            entries: List[Dict[str, Any]] = []
            for row_idx, row in enumerate(reader, start=2):
                filename = (row.get(fn_col) or "").strip()
                if not filename:
                    raise ClipManifestError(
                        f"Manifest '{manifest_path}' row {row_idx}: empty 'filename'."
                    )
                if has_new_cols:
                    coarse_lbl = (row.get(fieldnames_lower["researcher_label_coarse"]) or "").strip().lower()
                    fine_lbl = (row.get(fieldnames_lower["researcher_label_fine"]) or "").strip().lower()
                    if not is_valid_coarse_label(coarse_lbl):
                        raise ClipManifestError(
                            f"Manifest '{manifest_path}' row {row_idx} ('{filename}'): "
                            f"invalid researcher_label_coarse '{coarse_lbl}'. "
                            f"Allowed: {sorted(EMOTION_LABEL_TO_INT.keys())}."
                        )
                    if not is_valid_fine_label(fine_lbl):
                        raise ClipManifestError(
                            f"Manifest '{manifest_path}' row {row_idx} ('{filename}'): "
                            f"invalid researcher_label_fine '{fine_lbl}'. "
                            f"Allowed: {sorted(COARSE_MAP.keys())}."
                        )
                    if COARSE_MAP[fine_lbl] != coarse_lbl:
                        raise ClipManifestError(
                            f"Manifest '{manifest_path}' row {row_idx} ('{filename}'): "
                            f"researcher_label_fine '{fine_lbl}' maps to '{COARSE_MAP[fine_lbl]}', "
                            f"not '{coarse_lbl}'."
                        )
                else:
                    coarse_lbl = (row.get(fieldnames_lower["researcher_label"]) or "").strip().lower()
                    if not is_valid_coarse_label(coarse_lbl):
                        raise ClipManifestError(
                            f"Manifest '{manifest_path}' row {row_idx} ('{filename}'): "
                            f"invalid researcher_label '{coarse_lbl}'. Allowed: "
                            f"{sorted(EMOTION_LABEL_TO_INT.keys())}."
                        )
                    fine_lbl = "neutral" if coarse_lbl == "neutral" else ""

                clip_path = Path(cfg.clips_dir) / filename
                if not clip_path.is_file():
                    raise ClipManifestError(
                        f"Manifest '{manifest_path}' row {row_idx}: video file "
                        f"'{clip_path}' does not exist."
                    )
                entries.append(
                    {
                        "filename": filename,
                        "path": str(clip_path),
                        "researcher_label": coarse_lbl,
                        "researcher_label_coarse": coarse_lbl,
                        "researcher_label_fine": fine_lbl,
                        "expected_duration_s": (
                            float(row[fieldnames_lower["expected_duration_s"]])
                            if "expected_duration_s" in fieldnames_lower
                            and (row.get(fieldnames_lower["expected_duration_s"]) or "").strip()
                            else None
                        ),
                        "notes": (
                            (row.get(fieldnames_lower["notes"]) or "").strip()
                            if "notes" in fieldnames_lower
                            else ""
                        ),
                    }
                )
    except ClipManifestError:
        raise
    except Exception as exc:
        raise ClipManifestError(
            f"Failed to read manifest '{manifest_path}': {exc}"
        ) from exc

    if not entries:
        raise ClipManifestError(
            f"Manifest '{manifest_path}' contains zero clip rows."
        )

    # Sort alphabetically by filename per protocol ("FOR EACH CLIP in clips/manifest.csv (alphabetical)")
    entries.sort(key=lambda item: item["filename"].lower())
    for idx, entry in enumerate(entries):
        entry["clip_index"] = idx
    return entries


# =============================================================================
# SERIAL PACKET PARSING & FIRMWARE HANDSHAKE
# =============================================================================


def parse_csv_sample(line: bytes, n_channels: int) -> List[int]:
    """
    Parse one newline-terminated CSV ADC line into `n_channels` integer counts.

    Raises:
        SerialParseError: On UTF-8 decode failure, wrong channel count,
            non-integer token, or out-of-range ADC count.
    """
    try:
        text = line.decode("ascii", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise SerialParseError(f"Non-ASCII serial bytes in CSV line: {exc}") from exc

    if not text:
        raise SerialParseError("Empty CSV serial line.")

    parts = [p.strip() for p in text.split(",")]
    if len(parts) != n_channels:
        raise SerialParseError(
            f"Expected {n_channels} CSV columns, got {len(parts)}: {text!r}"
        )

    counts: List[int] = []
    for token in parts:
        try:
            val = int(token)
        except ValueError as exc:
            raise SerialParseError(
                f"Non-integer ADC token {token!r} in CSV line {text!r}"
            ) from exc
        if not (hw.ADC_MIN <= val <= hw.ADC_MAX):
            raise SerialParseError(
                f"ADC count {val} outside [{hw.ADC_MIN}, {hw.ADC_MAX}]"
            )
        counts.append(val)
    return counts


def parse_binary_payload(payload: bytes, n_channels: int) -> List[int]:
    """
    Parse raw binary payload bytes (after `BINARY_SYNC_BYTES`) into `n_channels`
    integer ADC counts using `BINARY_SAMPLE_DTYPE`.

    Raises:
        SerialParseError: On truncated payload or out-of-range ADC count.
    """
    dtype = hw.BINARY_SAMPLE_DTYPE
    fmt = dtype[0] + (dtype[1:] * n_channels) if dtype[0] in "<>!@" else dtype * n_channels
    expected_bytes = struct.calcsize(fmt)
    if len(payload) != expected_bytes:
        raise SerialParseError(
            f"Expected {expected_bytes} binary payload bytes, got {len(payload)}."
        )
    values = struct.unpack(fmt, payload)
    counts: List[int] = []
    for val in values:
        ival = int(val)
        if not (hw.ADC_MIN <= ival <= hw.ADC_MAX):
            raise SerialParseError(
                f"Binary ADC count {ival} outside [{hw.ADC_MIN}, {hw.ADC_MAX}]"
            )
        counts.append(ival)
    return counts


def read_next_sample(ser: Any, packet_format: str, n_channels: int) -> List[int]:
    """
    Read and parse one sample from an open serial-like object.

    Raises:
        SerialDisconnectError: On low-level port I/O errors or EOF.
        SerialParseError: On malformed frame/line.
    """
    if packet_format == "csv":
        try:
            raw_line = ser.readline()
        except Exception as exc:
            raise SerialDisconnectError(f"Serial read failed: {exc}") from exc
        if not raw_line:
            raise SerialDisconnectError("Serial read timed out / returned EOF.")
        return parse_csv_sample(raw_line, n_channels)

    if packet_format == "binary":
        sync = hw.BINARY_SYNC_BYTES
        dtype = hw.BINARY_SAMPLE_DTYPE
        fmt = dtype[0] + (dtype[1:] * n_channels) if dtype[0] in "<>!@" else dtype * n_channels
        payload_len = struct.calcsize(fmt)
        try:
            # Scan forward up to 64 bytes to align on sync header
            matched = 0
            scanned = 0
            while matched < len(sync):
                b = ser.read(1)
                if not b:
                    raise SerialDisconnectError("Serial read timed out waiting for binary sync.")
                scanned += 1
                if b[0] == sync[matched]:
                    matched += 1
                elif b[0] == sync[0]:
                    matched = 1
                else:
                    matched = 0
                if scanned > 64 + len(sync):
                    raise SerialParseError("Failed to find binary sync bytes within 64 bytes.")
            payload = ser.read(payload_len)
        except (SerialDisconnectError, SerialParseError):
            raise
        except Exception as exc:
            raise SerialDisconnectError(f"Serial binary read failed: {exc}") from exc
        if len(payload) != payload_len:
            raise SerialDisconnectError("Serial binary payload truncated at EOF/timeout.")
        return parse_binary_payload(payload, n_channels)

    raise FirmwareNotReadyError(
        f"Unsupported PACKET_FORMAT={packet_format!r}. Set PACKET_FORMAT to 'csv' or 'binary'."
    )


def open_serial_and_handshake(
    port: str,
    baud_rate: int,
    ready_str: str,
    timeout_s: float,
) -> Any:
    """
    Open the ESP32 serial port at `baud_rate` and, if `ready_str` is non-empty,
    wait up to `timeout_s` for the firmware banner.

    Raises:
        SerialDisconnectError: If pyserial is missing or port cannot be opened.
        FirmwareNotReadyError: If `ready_str` is non-empty and not seen before
            `timeout_s` expires.
    """
    if serial is None:
        raise SerialDisconnectError(
            "pyserial is not installed. Install with `pip install pyserial`."
        )
    if not port:
        raise SerialDisconnectError(
            "No serial port specified. Set SERIAL_PORT in hardware_config.py or pass --port."
        )

    try:
        ser = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=hw.SERIAL_READ_TIMEOUT_S,
        )
    except Exception as exc:
        raise SerialDisconnectError(
            f"Unable to open serial port '{port}' at {baud_rate} bps: {exc}"
        ) from exc

    if ready_str:
        deadline = get_timestamp_s() + float(timeout_s)
        seen_lines: List[str] = []
        while get_timestamp_s() < deadline:
            try:
                raw = ser.readline()
            except Exception as exc:
                ser.close()
                raise SerialDisconnectError(
                    f"Serial error while waiting for FIRMWARE_READY_STR: {exc}"
                ) from exc
            if not raw:
                continue
            decoded = raw.decode("ascii", errors="replace").strip()
            if decoded:
                seen_lines.append(decoded)
            if ready_str in decoded:
                return ser

        ser.close()
        preview = seen_lines[-3:] if seen_lines else ["<no data received>"]
        raise FirmwareNotReadyError(
            f"Timed out after {timeout_s:.1f} s waiting for FIRMWARE_READY_STR="
            f"{ready_str!r} on '{port}' at {baud_rate} bps. Last lines: {preview}"
        )

    return ser


def collect_quiet_eeg(
    ser: Any,
    *,
    packet_format: str,
    sample_rate_hz: float,
    duration_s: float,
    n_channels: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Collect `duration_s` of quiet EEG samples from an open serial stream.

    Returns:
        `(raw_counts, uv_samples, parse_error_count)` where both arrays have
        shape `(n_samples, n_channels)`.

    Raises:
        SerialDisconnectError: On port drop or `> MAX_CONSECUTIVE_PARSE_ERRORS`
            consecutive `SerialParseError` packets.
    """
    target_samples = max(1, int(round(float(sample_rate_hz) * float(duration_s))))
    raw_rows: List[List[int]] = []
    uv_rows: List[List[float]] = []

    consecutive_parse_errors = 0
    total_parse_errors = 0
    max_wait_s = max(float(duration_s) * 2.5, float(duration_s) + 5.0)
    deadline = get_timestamp_s() + max_wait_s

    while len(raw_rows) < target_samples:
        if get_timestamp_s() > deadline:
            raise SerialDisconnectError(
                f"Quiet EEG capture timed out after {max_wait_s:.1f} s "
                f"(collected {len(raw_rows)}/{target_samples} samples)."
            )
        try:
            counts = read_next_sample(ser, packet_format, n_channels)
            consecutive_parse_errors = 0
        except SerialParseError:
            consecutive_parse_errors += 1
            total_parse_errors += 1
            if consecutive_parse_errors > hw.MAX_CONSECUTIVE_PARSE_ERRORS:
                raise SerialDisconnectError(
                    f"Exceeded {hw.MAX_CONSECUTIVE_PARSE_ERRORS} consecutive "
                    "SerialParseError packets during quiet EEG check."
                )
            continue

        raw_rows.append(counts)
        uv_rows.append([hw.adc_counts_to_uv(c) for c in counts])

    return (
        np.asarray(raw_rows, dtype=np.int32),
        np.asarray(uv_rows, dtype=np.float64),
        total_parse_errors,
    )


# =============================================================================
# SIGNAL QUALITY & REFERENCE INTEGRITY CHECKS
# =============================================================================


def compute_mains_ratio(
    signal_uv: np.ndarray,
    sample_rate_hz: float,
    mains_freq_hz: float = CONFIG.mains_freq_hz,
    band_half_hz: float = CONFIG.mains_band_half_hz,
) -> float:
    """
    Compute the ratio of power spectral density around `mains_freq_hz` (50 Hz)
    to the median power in the neighboring EEG band `[10, 40] Hz` (excluding
    the mains band).

    Returns:
        Dimensionless power ratio (`>= 0.0`). Returns `0.0` if `sample_rate_hz`
        Nyquist frequency is below `mains_freq_hz`.
    """
    n = len(signal_uv)
    if n < 16 or sample_rate_hz <= 2.0 * (mains_freq_hz + band_half_hz):
        return 0.0

    centered = signal_uv - np.mean(signal_uv)
    window = np.hanning(n)
    spectrum = np.fft.rfft(centered * window)
    psd = (np.abs(spectrum) ** 2) / np.sum(window ** 2)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate_hz))

    mains_mask = (freqs >= mains_freq_hz - band_half_hz) & (
        freqs <= mains_freq_hz + band_half_hz
    )
    ref_mask = (freqs >= 10.0) & (freqs <= 40.0) & (~mains_mask)

    if not np.any(mains_mask) or not np.any(ref_mask):
        return 0.0

    mains_power = float(np.mean(psd[mains_mask]))
    ref_power = float(np.median(psd[ref_mask]))
    if ref_power <= 1e-12:
        return float("inf") if mains_power > 1e-9 else 0.0
    return mains_power / ref_power


def evaluate_signal_quality(
    raw_counts: np.ndarray,
    uv_samples: np.ndarray,
    channels: Sequence[str],
    sample_rate_hz: float,
    cfg: ExperimentConfig = CONFIG,
) -> Dict[str, Any]:
    """
    Evaluate all pre-session EEG gate criteria over the quiet capture window:
      - Connected: `variance > cfg.min_variance_uv2`
      - Not clipping: fraction at `ADC_MIN` or `ADC_MAX` < `cfg.max_clipping_fraction`
      - DC offset: `abs(mean_uv) < cfg.max_dc_offset_uv`
      - 50 Hz ratio: `mains_ratio < cfg.max_mains_ratio`
      - Reference integrity: `(max_var - min_var) / max_var > cfg.min_ref_variance_spread`

    Returns:
        Structured report dict with `passed`, `failures`, `channel_results`,
        and `reference_integrity`.
    """
    if raw_counts.ndim != 2 or uv_samples.shape != raw_counts.shape:
        raise ValueError("raw_counts and uv_samples must be matching 2D arrays.")
    if raw_counts.shape[1] != len(channels):
        raise ValueError(
            f"Channel count mismatch: array has {raw_counts.shape[1]} columns, "
            f"expected {len(channels)} ({list(channels)})."
        )

    channel_results: Dict[str, Dict[str, Any]] = {}
    variances: List[float] = []
    failures: List[str] = []

    for ch_idx, ch_name in enumerate(channels):
        ch_raw = raw_counts[:, ch_idx]
        ch_uv = uv_samples[:, ch_idx]

        variance_uv2 = float(np.var(ch_uv))
        dc_offset_uv = float(np.mean(ch_uv))
        rail_hits = int(np.sum((ch_raw <= hw.ADC_MIN) | (ch_raw >= hw.ADC_MAX)))
        clip_fraction = float(rail_hits) / float(len(ch_raw))
        mains_ratio = compute_mains_ratio(
            ch_uv,
            sample_rate_hz=sample_rate_hz,
            mains_freq_hz=cfg.mains_freq_hz,
            band_half_hz=cfg.mains_band_half_hz,
        )

        connected_ok = variance_uv2 > cfg.min_variance_uv2
        clipping_ok = clip_fraction < cfg.max_clipping_fraction
        dc_ok = abs(dc_offset_uv) < cfg.max_dc_offset_uv
        mains_ok = mains_ratio < cfg.max_mains_ratio
        ch_passed = connected_ok and clipping_ok and dc_ok and mains_ok

        if not connected_ok:
            failures.append(
                f"{ch_name}: disconnected/flatline (variance={variance_uv2:.3f} µV² "
                f"<= {cfg.min_variance_uv2:.2f} µV²)"
            )
        if not clipping_ok:
            failures.append(
                f"{ch_name}: ADC clipping ({clip_fraction * 100:.2f}% at rail "
                f">= {cfg.max_clipping_fraction * 100:.2f}%)"
            )
        if not dc_ok:
            failures.append(
                f"{ch_name}: DC offset too high ({dc_offset_uv:.1f} µV, "
                f"limit ±{cfg.max_dc_offset_uv:.1f} µV)"
            )
        if not mains_ok:
            failures.append(
                f"{ch_name}: 50 Hz mains ratio too high ({mains_ratio:.2f}x "
                f">= {cfg.max_mains_ratio:.2f}x)"
            )

        variances.append(variance_uv2)
        channel_results[ch_name] = {
            "variance_uv2": round(variance_uv2, 4),
            "dc_offset_uv": round(dc_offset_uv, 3),
            "clip_fraction": round(clip_fraction, 6),
            "mains_50hz_ratio": round(mains_ratio, 4) if np.isfinite(mains_ratio) else "inf",
            "checks": {
                "connected": connected_ok,
                "not_clipping": clipping_ok,
                "dc_offset": dc_ok,
                "mains_50hz": mains_ok,
            },
            "passed": ch_passed,
        }

    max_var = max(variances) if variances else 0.0
    min_var = min(variances) if variances else 0.0
    variance_spread = ((max_var - min_var) / max_var) if max_var > 0.0 else 0.0
    ref_ok = variance_spread > cfg.min_ref_variance_spread
    if not ref_ok:
        failures.append(
            f"Reference ({hw.REFERENCE_ELECTRODE}) integrity failed: channel variance "
            f"spread {variance_spread * 100:.2f}% <= {cfg.min_ref_variance_spread * 100:.1f}%"
        )

    return {
        "passed": len(failures) == 0,
        "n_samples": int(raw_counts.shape[0]),
        "duration_s": round(float(raw_counts.shape[0]) / float(sample_rate_hz), 3),
        "channels": channel_results,
        "reference_integrity": {
            "reference_electrode": hw.REFERENCE_ELECTRODE,
            "variance_spread_fraction": round(variance_spread, 4),
            "threshold_fraction": cfg.min_ref_variance_spread,
            "passed": ref_ok,
        },
        "failures": failures,
    }


# =============================================================================
# METADATA PERSISTENCE WITH EMERGENCY SAVE FALLBACK
# =============================================================================


def save_metadata(
    participant_id: str,
    session_num: str | int,
    metadata: Dict[str, Any],
    cfg: ExperimentConfig = CONFIG,
) -> Path:
    """
    Write `sub-{ID}_ses-{N}_metadata.json` into `data/sub-{ID}/ses-{N}/`.
    On write failure, raises `StorageWriteError` after writing a backup copy to
    `~/eeg_emergency_save/` (or raises if both fail).
    """
    sub = str(participant_id).strip()
    ses = str(session_num).strip()
    filename = f"sub-{sub}_ses-{ses}_metadata.json"
    target_dir = cfg.session_dir(sub, ses)
    target_path = target_dir / filename

    payload = json.dumps(metadata, indent=2, sort_keys=False)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path.write_text(payload, encoding="utf-8")
        return target_path
    except OSError as primary_exc:
        fallback_dir = cfg.emergency_save_dir / f"sub-{sub}_ses-{ses}"
        fallback_path = fallback_dir / filename
        try:
            fallback_dir.mkdir(parents=True, exist_ok=True)
            fallback_path.write_text(payload, encoding="utf-8")
        except OSError as fallback_exc:
            raise StorageWriteError(
                f"Failed writing metadata to '{target_path}' ({primary_exc}) AND "
                f"emergency save '{fallback_path}' ({fallback_exc})."
            ) from fallback_exc

        print(
            f"[STORAGE WARNING] Primary metadata write failed ({primary_exc}). "
            f"Emergency copy saved to: {fallback_path}",
            file=sys.stderr,
        )
        return fallback_path


# =============================================================================
# SCREEN 1 OPERATOR GATE UI
# =============================================================================


def show_gate_on_screen1(
    title: str,
    lines: Sequence[str],
    *,
    operator_screen_idx: int = CONFIG.OPERATOR_SCREEN,
    allow_retry: bool = True,
    allow_override: bool = False,
    use_gui: bool = True,
) -> str:
    """
    Display gate diagnostics on Screen 1 (`OPERATOR_SCREEN`) and block until the
    operator chooses `"retry"`, `"override"` (when permitted), or `"abort"`.

    Hard blockers (`FirmwareNotReadyError`, `ClipManifestError`,
    `MonitorNotFoundError`, `FrameRateMismatchError`) set `allow_override=False`
    so the session cannot start until fixed.
    """
    banner = f"\n=== PRE-SESSION GATE: {title} ===\n" + "\n".join(f"  - {ln}" for ln in lines)
    print(banner, file=sys.stderr, flush=True)

    if not use_gui:
        return "abort"

    try:
        import tkinter as tk
    except Exception:
        return _prompt_cli_gate(allow_retry=allow_retry, allow_override=allow_override)

    displays = detect_displays()
    mon = (
        displays[operator_screen_idx]
        if 0 <= operator_screen_idx < len(displays)
        else {"x": 80, "y": 80, "width": 1280, "height": 720}
    )

    choice = {"action": "abort"}
    try:
        root = tk.Tk()
        root.title(f"BCI Pre-Session Gate (Screen {operator_screen_idx + 1})")
        win_w, win_h = 760, 480
        pos_x = int(mon["x"]) + max(0, (int(mon["width"]) - win_w) // 2)
        pos_y = int(mon["y"]) + max(0, (int(mon["height"]) - win_h) // 2)
        root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        root.configure(bg="#181b20")
        root.attributes("-topmost", True)

        header = tk.Label(
            root,
            text=title,
            fg="#ff6b6b",
            bg="#181b20",
            font=("Segoe UI", 15, "bold"),
            anchor="w",
        )
        header.pack(fill="x", padx=20, pady=(18, 8))

        text_box = tk.Text(
            root,
            wrap="word",
            bg="#101216",
            fg="#e9ecef",
            font=("Consolas", 10),
            relief="flat",
            padx=12,
            pady=12,
        )
        text_box.insert("1.0", "\n".join(lines))
        text_box.configure(state="disabled")
        text_box.pack(fill="both", expand=True, padx=20, pady=8)

        btn_frame = tk.Frame(root, bg="#181b20")
        btn_frame.pack(fill="x", padx=20, pady=(6, 18))

        def _pick(act: str) -> None:
            choice["action"] = act
            root.destroy()

        if allow_retry:
            tk.Button(
                btn_frame,
                text="Retry Checks (R)",
                command=lambda: _pick("retry"),
                bg="#2b8a3e",
                fg="white",
                font=("Segoe UI", 10, "bold"),
                padx=14,
                pady=6,
            ).pack(side="left", padx=(0, 10))
            root.bind("<r>", lambda _e: _pick("retry"))
            root.bind("<R>", lambda _e: _pick("retry"))

        if allow_override:
            tk.Button(
                btn_frame,
                text="Operator Override (O)",
                command=lambda: _pick("override"),
                bg="#d97706",
                fg="white",
                font=("Segoe UI", 10, "bold"),
                padx=14,
                pady=6,
            ).pack(side="left", padx=(0, 10))
            root.bind("<o>", lambda _e: _pick("override"))
            root.bind("<O>", lambda _e: _pick("override"))

        tk.Button(
            btn_frame,
            text="Abort Session (Esc)",
            command=lambda: _pick("abort"),
            bg="#c92a2a",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=6,
        ).pack(side="right")
        root.bind("<Escape>", lambda _e: _pick("abort"))
        root.protocol("WM_DELETE_WINDOW", lambda: _pick("abort"))

        root.mainloop()
        return choice["action"]
    except Exception:
        return _prompt_cli_gate(allow_retry=allow_retry, allow_override=allow_override)


def _prompt_cli_gate(*, allow_retry: bool, allow_override: bool) -> str:
    """Terminal fallback when Tkinter cannot open a window."""
    if not sys.stdin.isatty():
        return "abort"
    opts = []
    if allow_retry:
        opts.append("[R]etry")
    if allow_override:
        opts.append("[O]verride")
    opts.append("[A]bort")
    while True:
        ans = input(f"Gate action ({' / '.join(opts)}): ").strip().lower()
        if ans in ("r", "retry") and allow_retry:
            return "retry"
        if ans in ("o", "override") and allow_override:
            return "override"
        if ans in ("a", "abort", "q", ""):
            return "abort"


# =============================================================================
# MAIN PRE-SESSION GATE ENTRYPOINT
# =============================================================================


def run_pre_session_gate(
    *,
    participant_id: str,
    session_num: str | int,
    participant_info: Optional[Dict[str, Any]] = None,
    port: Optional[str] = None,
    channels: Optional[List[str]] = None,
    cfg: ExperimentConfig = CONFIG,
    use_gui: bool = True,
    serial_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Execute all pre-session gate checks (steps 2a–2f) in strict order:
      1) Validate `hardware_config.py` `TODO(hw)` constants (`FirmwareNotReadyError`).
      2) Validate displays & stimulus refresh rate (`MonitorNotFoundError`,
         `FrameRateMismatchError`).
      3) Validate `clips/manifest.csv` (`ClipManifestError`).
      4) Loop until signal checks pass or operator overrides:
         a. Open ESP32 serial port at `BAUD_RATE`.
         b. Wait for `FIRMWARE_READY_STR` (if non-empty) within `FIRMWARE_TIMEOUT_S`.
         c. Collect `CONFIG.quiet_check_duration_s` (10 s) quiet EEG.
         d. Check per-channel variance, clipping, DC offset, 50 Hz ratio, and
            Fpz reference variance spread.
      5) Write `sub-{ID}_ses-{N}_metadata.json` with hardware values, timestamp,
         participant demographics, and check results.

    Returns:
        Dictionary containing `metadata_path`, `metadata`, `clips`, `displays`,
        `quality_report`, and `operator_override`.
    """
    active_channels = list(channels if channels is not None else hw.DEFAULT_CHANNELS)
    resolved_port = port or hw.SERIAL_PORT

    # 1. Hardware constants check — hard block on TODO(hw) None values
    try:
        hw.validate_hardware_config(
            require_impedance_cmd=False,
            require_ready_str=True,
            channels=active_channels,
        )
    except FirmwareNotReadyError as exc:
        show_gate_on_screen1(
            "BLOCKED: FirmwareNotReadyError",
            [str(exc)],
            operator_screen_idx=cfg.OPERATOR_SCREEN,
            allow_retry=False,
            allow_override=False,
            use_gui=use_gui,
        )
        raise

    # 2. Display & refresh rate check — hard block unless --single-screen fixed it
    try:
        display_info = check_displays(cfg)
    except (MonitorNotFoundError, FrameRateMismatchError) as exc:
        show_gate_on_screen1(
            f"BLOCKED: {type(exc).__name__}",
            [str(exc)],
            operator_screen_idx=0,
            allow_retry=False,
            allow_override=False,
            use_gui=use_gui,
        )
        raise

    # 3. Clip manifest check — hard block on missing/invalid manifest or video files
    try:
        clips = validate_clip_manifest(cfg)
    except ClipManifestError as exc:
        show_gate_on_screen1(
            "BLOCKED: ClipManifestError",
            [str(exc)],
            operator_screen_idx=cfg.OPERATOR_SCREEN,
            allow_retry=False,
            allow_override=False,
            use_gui=use_gui,
        )
        raise

    # 4. Serial connection + 10 s quiet EEG check loop (supports Retry / Override)
    assert hw.BAUD_RATE is not None
    assert hw.PACKET_FORMAT is not None
    assert hw.SAMPLE_RATE_HZ is not None
    assert hw.FIRMWARE_READY_STR is not None

    operator_override = False
    quality_report: Dict[str, Any] = {}
    parse_errors = 0

    while True:
        ser = None
        try:
            if serial_factory is not None:
                ser = serial_factory()
            else:
                ser = open_serial_and_handshake(
                    port=resolved_port or "",
                    baud_rate=int(hw.BAUD_RATE),
                    ready_str=str(hw.FIRMWARE_READY_STR),
                    timeout_s=float(hw.FIRMWARE_TIMEOUT_S),
                )

            raw_counts, uv_samples, parse_errors = collect_quiet_eeg(
                ser,
                packet_format=str(hw.PACKET_FORMAT),
                sample_rate_hz=float(hw.SAMPLE_RATE_HZ),
                duration_s=float(cfg.quiet_check_duration_s),
                n_channels=len(active_channels),
            )
        except FirmwareNotReadyError as exc:
            show_gate_on_screen1(
                "BLOCKED: FirmwareNotReadyError",
                [str(exc)],
                operator_screen_idx=cfg.OPERATOR_SCREEN,
                allow_retry=False,
                allow_override=False,
                use_gui=use_gui,
            )
            raise
        except SerialDisconnectError as exc:
            action = show_gate_on_screen1(
                "BLOCKED: SerialDisconnectError",
                [
                    str(exc),
                    "Check USB cable, COM port, and ESP32 power, then Retry or Abort.",
                ],
                operator_screen_idx=cfg.OPERATOR_SCREEN,
                allow_retry=True,
                allow_override=False,
                use_gui=use_gui,
            )
            if action == "retry":
                continue
            raise
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass

        quality_report = evaluate_signal_quality(
            raw_counts,
            uv_samples,
            channels=active_channels,
            sample_rate_hz=float(hw.SAMPLE_RATE_HZ),
            cfg=cfg,
        )
        quality_report["parse_errors_during_quiet_check"] = parse_errors

        if quality_report["passed"]:
            break

        action = show_gate_on_screen1(
            "SIGNAL QUALITY GATE FAILED",
            quality_report["failures"]
            + [
                "",
                "Fix electrode contact / ground / shielding and click Retry,",
                "or click Operator Override to log override and proceed.",
            ],
            operator_screen_idx=cfg.OPERATOR_SCREEN,
            allow_retry=True,
            allow_override=True,
            use_gui=use_gui,
        )
        if action == "retry":
            continue
        if action == "override":
            operator_override = True
            break
        raise RuntimeError(
            "Pre-session gate aborted by operator: " + "; ".join(quality_report["failures"])
        )

    # 5. Save metadata.json
    metadata: Dict[str, Any] = {
        "participant_id": str(participant_id),
        "session_num": str(session_num),
        "participant_info": participant_info or {},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "lsl_clock_s": get_timestamp_s(),
        "serial_port": resolved_port,
        "hardware_config": hw.get_hardware_metadata(active_channels),
        "experiment_config": {
            "operator_screen": cfg.OPERATOR_SCREEN,
            "stimulus_screen": cfg.STIMULUS_SCREEN,
            "single_screen": cfg.single_screen,
            "expected_refresh_hz": cfg.expected_refresh_hz,
            "quiet_check_duration_s": cfg.quiet_check_duration_s,
            "collect_arousal": cfg.collect_arousal,
            "n_clips": len(clips),
        },
        "displays": display_info["displays"],
        "gate_checks": quality_report,
        "operator_override": operator_override,
    }

    metadata_path = save_metadata(participant_id, session_num, metadata, cfg=cfg)
    return {
        "passed": True,
        "operator_override": operator_override,
        "metadata_path": metadata_path,
        "metadata": metadata,
        "clips": clips,
        "displays": display_info,
        "quality_report": quality_report,
    }


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run BCI EEG pre-session hardware and signal-quality gate."
    )
    parser.add_argument("--sub", default="00", help="Participant ID (e.g. 01)")
    parser.add_argument("--ses", default="1", help="Session number (e.g. 1)")
    parser.add_argument("--port", default=None, help="ESP32 serial port (e.g. COM3)")
    parser.add_argument(
        "--single-screen",
        action="store_true",
        help="Override OPERATOR_SCREEN and STIMULUS_SCREEN both to 0.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run hardware/signal gate checks standalone (alias for default CLI mode).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable Tkinter gate dialog and print diagnostics to stderr only.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    CONFIG.apply_single_screen(args.single_screen)

    try:
        result = run_pre_session_gate(
            participant_id=args.sub,
            session_num=args.ses,
            port=args.port,
            cfg=CONFIG,
            use_gui=not args.no_gui,
        )
        print(
            f"[PRE-SESSION GATE PASSED] override={result['operator_override']} "
            f"metadata={result['metadata_path']}"
        )
        return 0
    except FirmwareNotReadyError as exc:
        print(f"[GATE BLOCKED - FirmwareNotReadyError] {exc}", file=sys.stderr)
        return 2
    except (
        MonitorNotFoundError,
        FrameRateMismatchError,
        ClipManifestError,
        SerialDisconnectError,
        StorageWriteError,
    ) as exc:
        print(f"[GATE BLOCKED - {type(exc).__name__}] {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"[GATE ABORTED] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
