"""
serial_reader.py
================

Purpose:
    Background daemon thread (`SerialEEGReader`) that continuously reads raw
    12-bit ADC frames from the ESP32 USB serial stream, converts ADC counts to
    input-referred microvolts (µV), and pushes unmodified raw samples to the
    `BCI_EEG` LSL outlet with `pylsl.local_clock()` timestamps.

Inputs:
    - `hardware_config.py` (`SERIAL_PORT`, `BAUD_RATE`, `PACKET_FORMAT`,
      `SAMPLE_RATE_HZ`, `FIRMWARE_READY_STR`, `ADC_VREF_V`, `AMP_GAIN`,
      `DEFAULT_CHANNELS`)
    - `config.py` (`CONFIG`, `MAX_CONSECUTIVE_PARSE_ERRORS`)
    - `eeg_outlet` created once at startup by `lsl_relay.py`

Outputs:
    - Continuous µV samples pushed to `BCI_EEG` LSL `StreamOutlet`
    - Thread-safe status events (`first_sample_event`, `last_error`,
      optional read-only `on_blink` callback for `BLINK_FLAG(500)`)

Process:
    Runs as a `daemon=True` Python `threading.Thread` inside the main
    orchestrator process (`run_session.py`) so it terminates automatically if
    the main process exits.

Hard Constraints:
    - NEVER filters, clips, or modifies EEG samples pushed to LSL (no online
      artifact rejection).
    - NEVER creates an LSL outlet inside the sample loop.
    - Uses `pylsl.local_clock()` for every sample timestamp, never `time.time()`.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, List, Optional, Sequence

from config import (
    CONFIG,
    ExperimentConfig,
    LSLOutletDropped,
    SerialDisconnectError,
    SerialParseError,
)
import hardware_config as hw
from hardware_config import FirmwareNotReadyError
from pre_session import open_serial_and_handshake, read_next_sample

try:
    import pylsl  # type: ignore
except ImportError:  # pragma: no cover - surfaced clearly at runtime
    pylsl = None  # type: ignore


logger = logging.getLogger(__name__)


def _lsl_clock() -> float:
    """Return `pylsl.local_clock()` timestamp (never `time.time()`)."""
    if pylsl is None:
        raise LSLOutletDropped("pylsl is not installed; cannot timestamp EEG samples.")
    return float(pylsl.local_clock())


class SerialEEGReader(threading.Thread):
    """
    Daemon thread reading ESP32 ADC packets and streaming µV samples to LSL.

    Always runs with `daemon=True` so it exits automatically when the main
    process terminates.
    """

    def __init__(
        self,
        *,
        eeg_outlet: Any,
        port: Optional[str] = None,
        channels: Optional[Sequence[str]] = None,
        cfg: ExperimentConfig = CONFIG,
        on_error: Optional[Callable[[BaseException], None]] = None,
        on_blink: Optional[Callable[[float], None]] = None,
        serial_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        # Hard constraint: must run as a daemon thread
        super().__init__(name="SerialEEGReader", daemon=True)

        self.active_channels = list(channels if channels is not None else hw.DEFAULT_CHANNELS)
        # Fail fast if any TODO(hw) constant is still None
        hw.validate_hardware_config(
            require_impedance_cmd=False,
            require_ready_str=True,
            channels=self.active_channels,
        )

        self.eeg_outlet = eeg_outlet
        self.port = port or hw.SERIAL_PORT
        self.cfg = cfg
        self.on_error = on_error
        self.on_blink = on_blink
        self._serial_factory = serial_factory

        self._stop_event = threading.Event()
        self.first_sample_event = threading.Event()
        self.last_error: Optional[BaseException] = None

        self.sample_count: int = 0
        self.parse_error_count: int = 0
        self._consecutive_parse_errors: int = 0

        # Precompute EOG channel indices (AF7, AF8) for read-only blink detection
        self._eog_indices: List[int] = [
            idx
            for idx, ch in enumerate(self.active_channels)
            if ch in self.cfg.eog_channels
        ]
        self._last_blink_ts: float = -1e9
        self._blink_refractory_s: float = 0.35

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the serial reader daemon thread to exit and wait up to `timeout` s."""
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=timeout)

    def wait_for_first_sample(self, timeout: Optional[float] = None) -> bool:
        """
        Block until the first EEG sample has been pushed to LSL (or an error
        occurs). Returns True if a sample was pushed, False on timeout/error.
        """
        wait_s = (
            float(timeout)
            if timeout is not None
            else float(self.cfg.lsl_first_sample_timeout_s)
        )
        return self.first_sample_event.wait(timeout=wait_s)

    def _emit_error(self, exc: BaseException) -> None:
        self.last_error = exc
        logger.error("SerialEEGReader fatal error: %s", exc)
        if self.on_error is not None:
            try:
                self.on_error(exc)
            except Exception:
                pass

    def _check_blink_readonly(self, samples_uv: Sequence[float], ts: float) -> None:
        """
        Read-only blink detector on AF7/AF8 (`CONFIG.blink_threshold_uv`).
        Does NOT modify `samples_uv`; only invokes `on_blink(ts)` so the main
        process can emit `BLINK_FLAG(500)`.
        """
        if self.on_blink is None or not self._eog_indices:
            return
        if (ts - self._last_blink_ts) < self._blink_refractory_s:
            return
        max_eog = max(abs(samples_uv[i]) for i in self._eog_indices)
        if max_eog >= float(self.cfg.blink_threshold_uv):
            self._last_blink_ts = ts
            try:
                self.on_blink(ts)
            except Exception:
                pass

    def run(self) -> None:
        assert hw.BAUD_RATE is not None
        assert hw.PACKET_FORMAT is not None
        assert hw.FIRMWARE_READY_STR is not None

        packet_format = str(hw.PACKET_FORMAT)
        ready_str = str(hw.FIRMWARE_READY_STR)
        n_channels = len(self.active_channels)

        ser = None
        try:
            if self._serial_factory is not None:
                ser = self._serial_factory()
            else:
                ser = open_serial_and_handshake(
                    port=self.port or "",
                    baud_rate=int(hw.BAUD_RATE),
                    ready_str=ready_str,
                    timeout_s=float(hw.FIRMWARE_TIMEOUT_S),
                )

            while not self._stop_event.is_set():
                try:
                    raw_counts = read_next_sample(ser, packet_format, n_channels)
                    self._consecutive_parse_errors = 0
                except SerialParseError as parse_exc:
                    # Ignore stray FIRMWARE_READY_STR echo on board reset
                    if ready_str and ready_str in str(parse_exc):
                        continue
                    self._consecutive_parse_errors += 1
                    self.parse_error_count += 1
                    logger.warning(
                        "SerialParseError #%d (consecutive=%d): %s",
                        self.parse_error_count,
                        self._consecutive_parse_errors,
                        parse_exc,
                    )
                    if self._consecutive_parse_errors > hw.MAX_CONSECUTIVE_PARSE_ERRORS:
                        raise SerialDisconnectError(
                            f"Exceeded {hw.MAX_CONSECUTIVE_PARSE_ERRORS} consecutive "
                            "SerialParseError packets."
                        ) from parse_exc
                    continue

                # Convert raw 12-bit ADC counts -> unmodified input-referred µV
                samples_uv = [float(hw.adc_counts_to_uv(c)) for c in raw_counts]

                # Timestamp source: pylsl.local_clock() captured at sample arrival
                ts = _lsl_clock()
                try:
                    # LSL push_sample timestamp source: pylsl.local_clock()
                    self.eeg_outlet.push_sample(samples_uv, timestamp=ts)
                except Exception as lsl_exc:
                    raise LSLOutletDropped(
                        f"EEG LSL push_sample failed mid-session: {lsl_exc}"
                    ) from lsl_exc

                self.sample_count += 1
                if not self.first_sample_event.is_set():
                    self.first_sample_event.set()

                self._check_blink_readonly(samples_uv, ts)

        except (
            FirmwareNotReadyError,
            SerialDisconnectError,
            LSLOutletDropped,
        ) as fatal_exc:
            if not self._stop_event.is_set():
                self._emit_error(fatal_exc)
        except Exception as unexpected_exc:
            if not self._stop_event.is_set():
                self._emit_error(
                    SerialDisconnectError(
                        f"Unexpected serial reader failure: {unexpected_exc}"
                    )
                )
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
