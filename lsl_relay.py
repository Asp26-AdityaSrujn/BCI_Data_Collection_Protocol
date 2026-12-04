"""
lsl_relay.py
============

Purpose:
    Creates and manages the Lab Streaming Layer (LSL) outlets for the pipeline:
    1) `BCI_EEG` (N channels, float32, microvolts, nominal sample rate from
       `hardware_config.SAMPLE_RATE_HZ`, `Fpz` reference metadata)
    2) `BCI_Markers` (1 channel, int32, irregular rate event codes)

    Exposes `LSLRelay` and `send_marker(code)` so `serial_reader.py` and
    `experiment.py` push samples to outlets created once at startup (never
    inside trial loops).

Inputs:
    - `hardware_config.py` (`SAMPLE_RATE_HZ`, `DEFAULT_CHANNELS`,
      `REFERENCE_ELECTRODE`, AFE/MCU metadata)
    - `config.py` (`CONFIG`, `MARKERS`)
    - Event codes and optional PsychoPy `win.flip()` timestamps from `experiment.py`

Outputs:
    - Live LSL `StreamOutlet` objects (`eeg_outlet`, `marker_outlet`)
    - In-memory chronological marker log (`get_marker_log()`) for `storage.py`
      post-session BIDS/label reconciliation

Process:
    Imported and owned by the main process (`run_session.py` / `experiment.py`);
    `eeg_outlet` is shared with the `serial_reader.py` daemon thread.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence

from config import CONFIG, ExperimentConfig, LSLOutletDropped
import hardware_config as hw

try:
    import pylsl  # type: ignore
except ImportError:  # pragma: no cover - checked clearly at runtime
    pylsl = None  # type: ignore


def lsl_now() -> float:
    """
    Return current LSL clock in seconds (`pylsl.local_clock()`).

    Raises:
        RuntimeError: If `pylsl` is not installed.
    """
    if pylsl is None:
        raise RuntimeError(
            "pylsl is required for LSL timestamps and streams. "
            "Install with `pip install pylsl`."
        )
    return float(pylsl.local_clock())


def create_eeg_outlet(
    channels: Optional[Sequence[str]] = None,
    cfg: ExperimentConfig = CONFIG,
) -> Any:
    """
    Create the single EEG LSL `StreamOutlet` once at session startup.

    Attaches BIDS-friendly channel labels, units (`microvolts`), hardware filter
    corners (`0.5–40 Hz`), and `Fpz` reference metadata to the LSL XML header.

    Raises:
        FirmwareNotReadyError: If `hardware_config.SAMPLE_RATE_HZ` is `None`.
        LSLOutletDropped: If `pylsl` is unavailable or outlet creation fails.
    """
    hw.validate_hardware_config(
        require_impedance_cmd=False,
        require_ready_str=True,
        channels=list(channels) if channels is not None else None,
    )
    if pylsl is None:
        raise LSLOutletDropped("pylsl is not installed; cannot create EEG LSL outlet.")

    active_channels = list(channels if channels is not None else hw.DEFAULT_CHANNELS)
    fs = float(hw.require_hw_constant("SAMPLE_RATE_HZ", hw.SAMPLE_RATE_HZ))

    try:
        info = pylsl.StreamInfo(
            name=cfg.lsl_eeg_stream_name,
            type=cfg.lsl_eeg_stream_type,
            channel_count=len(active_channels),
            nominal_srate=fs,
            channel_format=pylsl.cf_float32,
            source_id=cfg.lsl_eeg_source_id,
        )
        desc = info.desc()
        acq = desc.append_child("acquisition")
        acq.append_child_value("manufacturer", hw.HARDWARE_MANUFACTURER)
        acq.append_child_value("model", f"{hw.AFE_MODEL} + {hw.MCU_MODEL}")
        acq.append_child_value("reference", hw.REFERENCE_ELECTRODE)
        acq.append_child_value(
            "hardware_filter",
            f"{hw.AFE_BANDPASS_LOW_HZ}-{hw.AFE_BANDPASS_HIGH_HZ} Hz bandpass",
        )

        chns = desc.append_child("channels")
        for label in active_channels:
            ch = chns.append_child("channel")
            ch.append_child_value("label", label)
            ch.append_child_value("unit", "microvolts")
            ch.append_child_value("type", "EEG")
            ch.append_child_value("reference", hw.REFERENCE_ELECTRODE)

        return pylsl.StreamOutlet(info, chunk_size=0, max_buffered=360)
    except Exception as exc:
        raise LSLOutletDropped(f"Failed to create EEG LSL outlet: {exc}") from exc


def create_marker_outlet(cfg: ExperimentConfig = CONFIG) -> Any:
    """
    Create the single integer event marker LSL `StreamOutlet` once at startup.

    Raises:
        LSLOutletDropped: If `pylsl` is unavailable or outlet creation fails.
    """
    if pylsl is None:
        raise LSLOutletDropped("pylsl is not installed; cannot create Marker LSL outlet.")

    try:
        info = pylsl.StreamInfo(
            name=cfg.lsl_marker_stream_name,
            type=cfg.lsl_marker_stream_type,
            channel_count=1,
            nominal_srate=pylsl.IRREGULAR_RATE,
            channel_format=pylsl.cf_int32,
            source_id=cfg.lsl_marker_source_id,
        )
        desc = info.desc()
        chns = desc.append_child("channels")
        ch = chns.append_child("channel")
        ch.append_child_value("label", "EventMarker")
        ch.append_child_value("type", "Markers")
        return pylsl.StreamOutlet(info, chunk_size=1, max_buffered=360)
    except Exception as exc:
        raise LSLOutletDropped(f"Failed to create Marker LSL outlet: {exc}") from exc


class LSLRelay:
    """
    Thread-safe owner of the session's EEG and Marker LSL outlets.

    Outlets are created once before the session starts and never recreated
    mid-session. If pushing to an outlet fails, `LSLOutletDropped` is raised
    so the session aborts cleanly and preserves recorded data.
    """

    def __init__(
        self,
        *,
        channels: Optional[Sequence[str]] = None,
        cfg: ExperimentConfig = CONFIG,
        create_eeg: bool = True,
        create_markers: bool = True,
    ) -> None:
        self.cfg = cfg
        self.channels = list(channels if channels is not None else hw.DEFAULT_CHANNELS)
        self._lock = threading.Lock()
        self._closed = False
        self._marker_log: List[Dict[str, Any]] = []

        self.eeg_outlet: Optional[Any] = (
            create_eeg_outlet(self.channels, cfg=cfg) if create_eeg else None
        )
        self.marker_outlet: Optional[Any] = (
            create_marker_outlet(cfg=cfg) if create_markers else None
        )

    def ensure_marker_outlet(self) -> Any:
        """Create the Marker outlet if deferred until step 6 of startup."""
        with self._lock:
            if self._closed:
                raise LSLOutletDropped("LSLRelay is already closed.")
            if self.marker_outlet is None:
                self.marker_outlet = create_marker_outlet(self.cfg)
            return self.marker_outlet

    def send_marker(
        self,
        code: int,
        timestamp: Optional[float] = None,
        *,
        note: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Push a single integer event marker code to the `BCI_Markers` LSL outlet.

        Args:
            code: Integer marker code (see `config.MarkerCodes`, e.g. `1` = EXP_START,
                `2` = EXP_END, `100+N` = CLIP_N_START, `200+N` = CLIP_N_END,
                `300` = RATING_START, `301..303` = RATING_SUBMIT, `500` = BLINK_FLAG).
            timestamp: Exact event timestamp in LSL clock domain. For visual
                stimuli on Screen 2, MUST be the timestamp captured immediately
                after `win.flip()` returns (or PsychoPy flip timestamp mapped to
                `pylsl.local_clock()`). When `None`, `pylsl.local_clock()` is used.
            note: Optional human-readable description stored in the local log.
            extra: Optional structured metadata (e.g. `stim_file`, `subject_label`).

        Returns:
            The LSL timestamp at which the marker was pushed.

        Raises:
            LSLOutletDropped: If the marker outlet is closed or push fails.
        """
        with self._lock:
            if self._closed or self.marker_outlet is None:
                raise LSLOutletDropped(
                    f"Cannot send marker {code}: Marker LSL outlet is not active."
                )
            ts = float(timestamp) if timestamp is not None else lsl_now()
            try:
                # Timestamp source: `timestamp` arg (win.flip() return) or pylsl.local_clock()
                self.marker_outlet.push_sample([int(code)], timestamp=ts)
            except Exception as exc:
                raise LSLOutletDropped(
                    f"Marker LSL push_sample(code={code}) failed: {exc}"
                ) from exc

            entry: Dict[str, Any] = {
                "timestamp_lsl": ts,
                "code": int(code),
                "note": note,
            }
            if extra:
                entry.update(extra)
            self._marker_log.append(entry)
            return ts

    def get_marker_log(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of all markers sent during this session."""
        with self._lock:
            return list(self._marker_log)

    def close(self) -> None:
        """Release LSL outlet references cleanly at session end."""
        with self._lock:
            self._closed = True
            self.eeg_outlet = None
            self.marker_outlet = None


# Module-level convenience singleton / helper for scripts calling `send_marker(code)`
_DEFAULT_RELAY: Optional[LSLRelay] = None


def set_default_relay(relay: Optional[LSLRelay]) -> None:
    """Register the active `LSLRelay` used by module-level `send_marker()`."""
    global _DEFAULT_RELAY
    _DEFAULT_RELAY = relay


def send_marker(
    code: int,
    timestamp: Optional[float] = None,
    *,
    note: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Convenience wrapper around the active `LSLRelay.send_marker()`.

    Comment on marker codes:
        See `config.MarkerCodes` for the full registry (1..999 + math high-byte).
    """
    if _DEFAULT_RELAY is None:
        raise LSLOutletDropped(
            f"No active LSLRelay registered when sending marker {code}."
        )
    return _DEFAULT_RELAY.send_marker(code, timestamp=timestamp, note=note, extra=extra)
