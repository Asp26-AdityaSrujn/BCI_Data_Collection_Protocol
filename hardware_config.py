"""
hardware_config.py
==================

Purpose:
    Central repository of all EEG acquisition hardware constants, electrode
    montage definitions, ADC/AFE electrical parameters, and serial protocol
    settings for the BioAmp EXG Pill + ESP32 BCI data-collection pipeline.

Inputs:
    None (pure configuration module; values are edited directly by the
    operator/engineer once measured on the physical hardware).

Outputs:
    Named hardware constants, `FirmwareNotReadyError`, and validation helpers
    (`require_hw_constant`, `validate_hardware_config`, `get_hardware_metadata`)
    imported by `pre_session.py`, `serial_reader.py`, `storage.py`, and
    `tools/*.py`.

Process:
    Imported in the main pipeline process (`run_session.py`, `pre_session.py`),
    the `serial_reader.py` daemon thread, and standalone `tools/` scripts.

Scope Note:
    Strictly hardware acquisition configuration. No signal-processing filters
    that alter saved raw data, and no decoding/classification parameters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class FirmwareNotReadyError(RuntimeError):
    """
    Exception raised when a required `TODO(hw)` hardware constant is still
    `None`, invalid, or when the ESP32 firmware fails to emit its expected
    startup ready banner (`FIRMWARE_READY_STR`) within `FIRMWARE_TIMEOUT_S`.

    Trigger:
        - Calling `require_hw_constant()` / `validate_hardware_config()` while
          any required `TODO(hw)` constant in `hardware_config.py` is `None`.
        - Opening the ESP32 serial port and not receiving `FIRMWARE_READY_STR`
          before `FIRMWARE_TIMEOUT_S` expires.

    Handler behavior:
        - Pre-session gate (`pre_session.py`) catches this error, displays the
          missing constant name / remediation instructions on Screen 1, blocks
          session startup, and prevents `experiment.py` from launching.
    """


# =============================================================================
# 1. TODO(hw) CONSTANTS — MUST BE MEASURED / CONFIRMED BEFORE DATA COLLECTION
# =============================================================================

# TODO(hw): Measure the effective ADC full-scale reference voltage of the ESP32.
# What value is needed:
#   Float in Volts (typically ~3.3 V, or ~1.1 V–3.9 V depending on ESP32 ADC
#   attenuation setting such as ADC_ATTEN_DB_11).
# How to measure:
#   1) Check `analogSetAttenuation(...)` / `adc1_config_channel_atten(...)` in
#      the ESP32 firmware to determine the configured full-scale range.
#   2) Apply a known precision DC voltage (e.g., 1.000 V or 1.650 V from a
#      calibrated bench supply/DAC, measured simultaneously with a digital
#      multimeter) to the ESP32 ADC pin and compute:
#      ADC_VREF_V = V_measured * (ADC_MAX / raw_adc_reading).
# Units: Volts (V)
# Acceptable range: 0.95 V to 3.95 V (ESP32 SAR ADC operating range)
# What happens if wrong:
#   All converted microvolt (µV) amplitudes, DC offset gate checks (< 200 µV),
#   and BIDS/TorchEEG voltage scaling will be linearly mis-scaled.
ADC_VREF_V: Optional[float] = None

# TODO(hw): Set the USB serial baud rate configured in the ESP32 firmware.
# What value is needed:
#   Integer bits per second matching `Serial.begin(<BAUD_RATE>)` in firmware
#   (common values: 115200, 230400, 460800, 921600).
# How to measure:
#   Inspect `Serial.begin(...)` in the ESP32 `.ino`/C++ source, or probe with a
#   serial monitor at standard rates until clean ASCII/binary frames appear,
#   then verify throughput headroom with `tools/measure_sample_rate.py`.
# Units: bits per second (bps)
# Acceptable range: 9600 to 2000000 bps (must exceed bytes_per_sample * fs * 10)
# What happens if wrong:
#   Serial port returns garbled bytes (`SerialParseError`), stalls, or drops
#   samples if baud rate is too slow for the packet rate.
BAUD_RATE: Optional[int] = None

# TODO(hw): Specify the serial packet encoding emitted by the ESP32 firmware.
# What value is needed:
#   Exact lowercase string `"csv"` or `"binary"`.
# How to measure:
#   Connect to the ESP32 with a serial terminal at `BAUD_RATE`:
#   - If human-readable lines like `2048,2051,2040,2049\n` appear, use `"csv"`.
#   - If fixed-length raw byte frames appear, use `"binary"` and also confirm
#     the binary frame layout constants below.
# Units: categorical string ("csv" | "binary")
# Acceptable range: "csv" or "binary"
# What happens if wrong:
#   `serial_reader.py` will fail to parse every incoming packet, triggering
#   `SerialParseError` and aborting after `MAX_CONSECUTIVE_PARSE_ERRORS`.
PACKET_FORMAT: Optional[str] = None

# TODO(hw): Measure the true sustained sampling rate of the ESP32 ADC stream.
# What value is needed:
#   Float in Hertz (Hz), e.g. 250.0 or 500.0 (must be >= 2.5x the 40 Hz AFE
#   low-pass cutoff to avoid aliasing; >= 250 Hz recommended for EEG/EOG).
# How to measure:
#   Once `BAUD_RATE` and `PACKET_FORMAT` are set, stream over USB for >= 30 s
#   using `python tools/measure_sample_rate.py --port <PORT>` and enter the
#   measured steady-state rate (or nominal timer-driven rate verified to <1%).
# Units: Hertz (Hz, samples per second per channel)
# Acceptable range: 100.0 Hz to 2000.0 Hz
# What happens if wrong:
#   LSL stream nominal_srate metadata, 50 Hz mains-noise FFT bins in
#   `pre_session.py`, and TorchEEG epoch sample counts will be wrong, causing
#   time-axis drift and inaccurate spectral checks.
SAMPLE_RATE_HZ: Optional[float] = None

# TODO(hw): Record the exact startup banner emitted by the ESP32 firmware.
# What value is needed:
#   Substring/line printed by the ESP32 on serial open/reset (e.g., `"READY"`
#   or `"BIOAMP_ESP32_V1_OK"`). Set to `""` only if firmware intentionally
#   prints no banner (if `None`, startup treats it as unconfigured TODO(hw)).
# How to measure:
#   Open the ESP32 serial port at `BAUD_RATE`, toggle DTR/reset the board, and
#   capture the first line printed before sample streaming begins.
# Units: ASCII string
# Acceptable range: Non-empty string (<= 128 chars), or "" if disabled by design
# What happens if wrong:
#   `pre_session.py` will block until `FIRMWARE_TIMEOUT_S` expires and raise
#   `FirmwareNotReadyError`, preventing the session from starting.
FIRMWARE_READY_STR: Optional[str] = None

# TODO(hw): Record the command string sent to the ESP32 to query electrode
# impedance / lead-off status.
# What value is needed:
#   ASCII command (without or with newline per firmware expectation, e.g.,
#   `"IMP?\n"`) handled by the ESP32 serial command parser.
# How to measure:
#   Check the firmware's `Serial.readStringUntil(...)` command table, or test
#   interactively in a serial terminal and verify with `tools/impedance_check.py`.
# Units: ASCII command string
# Acceptable range: Non-empty string matching firmware protocol
# What happens if wrong:
#   `tools/impedance_check.py` will time out or receive an unknown-command
#   error instead of impedance values.
IMPEDANCE_CMD: Optional[str] = None


# =============================================================================
# 2. SERIAL PORT & CONNECTION PARAMETERS
# =============================================================================

# Default OS serial port path (e.g., "COM3" on Windows, "/dev/ttyUSB0" on Linux).
# Can be overridden at runtime via `--port` in `run_session.py` / `pre_session.py`.
# Units: OS device path string (or None to require CLI argument / auto-select)
# Acceptable range: Valid OS serial device identifier
# What happens if wrong: Serial port open fails during pre-session gate.
SERIAL_PORT: Optional[str] = None

# Maximum seconds to wait for `FIRMWARE_READY_STR` after opening the port.
# Units: seconds (s)
# Acceptable range: 1.0 s to 15.0 s (ESP32 bootloader + Wi-Fi/BLE off reset ~1-2 s)
# What happens if wrong: Too short causes false `FirmwareNotReadyError` on slow
# USB-UART reset; too long delays operator feedback when wrong firmware is flashed.
FIRMWARE_TIMEOUT_S: float = 5.0

# Read timeout for each blocking serial read call in `serial_reader.py`.
# Units: seconds (s)
# Acceptable range: 0.1 s to 3.0 s
# What happens if wrong: Too short triggers spurious timeout warnings; too long
# slows clean thread shutdown and disconnect detection.
SERIAL_READ_TIMEOUT_S: float = 1.0

# Number of consecutive malformed/unparseable serial packets before escalating
# `SerialParseError` to `SerialDisconnectError` (per specification: >100).
# Units: packet count
# Acceptable range: 50 to 500 packets
# What happens if wrong: Too small aborts on a single USB glitch; too large
# delays error detection if baud rate or cable fails mid-session.
MAX_CONSECUTIVE_PARSE_ERRORS: int = 100

# Line terminator for CSV packets (`b"\n"` or `b"\r\n"`).
# Units: bytes; Acceptable: b"\n" or b"\r\n".
PACKET_TERMINATOR: bytes = b"\n"

# Optional binary frame layout (used only when PACKET_FORMAT == "binary").
# By default, ESP32 binary packets are packed directly as:
#   struct.pack('<' + 'H' * N_CHANNELS, ch1, ch2, ...)
# Set `BINARY_SYNC_BYTES` if firmware prepends a sync header (e.g., b"\xAA\x55").
# Units: bytes / struct format characters
# Acceptable range: Must match ESP32 firmware binary struct packing
# What happens if wrong: Byte misalignment causes garbage channel values.
BINARY_SYNC_BYTES: bytes = b""
BINARY_SAMPLE_DTYPE: str = "<H"  # Little-endian uint16 (12-bit 0..4095 packed in 2 bytes)

# Optional impedance response format and ground check command (if firmware supports them).
# TODO(hw): Set IMPEDANCE_RESPONSE_FORMAT (e.g. "IMP:<ch>,<kohm>\n") if IMPEDANCE_CMD is used.
IMPEDANCE_RESPONSE_FORMAT: Optional[str] = None
# TODO(hw): Set GROUND_CHECK_CMD if firmware has an explicit ground check;
# None = infer from baseline variance.
GROUND_CHECK_CMD: Optional[str] = None


# =============================================================================
# 3. ANALOG FRONT-END (BIOAMP EXG PILL) & ADC PARAMETERS
# =============================================================================

# ESP32 ADC bit resolution.
# Units: bits
# Acceptable range: 9 to 12 bits on ESP32 (default 12-bit)
# What happens if wrong: `ADC_MAX` and microvolt scaling factor will be wrong
# by powers of 2.
ADC_BITS: int = 12

# Minimum raw integer code produced by the ADC.
# Units: ADC counts
# Acceptable range: 0 (unipolar ADC)
# What happens if wrong: Rail/clipping detection at lower rail will misfire.
ADC_MIN: int = 0

# Maximum raw integer code produced by the 12-bit ADC (2**12 - 1 = 4095).
# Units: ADC counts
# Acceptable range: 4095 for 12-bit ADC
# What happens if wrong: Upper rail clipping detection and V->counts scale break.
ADC_MAX: int = (1 << ADC_BITS) - 1  # 4095

# Mid-scale zero-signal ADC code (BioAmp EXG Pill biases output at VRef / 2).
# Units: ADC counts
# Acceptable range: ~2047.5 for 12-bit unipolar ADC biased at mid-supply
# What happens if wrong: Introduces an artificial DC offset equal to the error
# in counts * LSB_uV, potentially tripping the <200 µV DC offset gate check.
ADC_MIDPOINT: float = ADC_MAX / 2.0  # 2047.5

# Nominal BioAmp EXG Pill voltage gain (~1000x per datasheet).
# Units: dimensionless (V_out / V_in)
# Acceptable range: 900.0 to 1100.0 (nominal 1000.0; calibrate per pill if needed)
# What happens if wrong: Recorded µV values are scaled inversely to gain error.
AMP_GAIN: float = 1000.0

# Built-in hardware analog bandpass filter corners on BioAmp EXG Pill.
# Units: Hertz (Hz)
# Acceptable range: 0.5 Hz (high-pass) to 40.0 Hz (low-pass) per BioAmp spec
# What happens if wrong: BIDS sidecar metadata (`HardwareFilters`) will be
# inaccurate for downstream TorchEEG / MNE preprocessing.
AFE_BANDPASS_LOW_HZ: float = 0.5
AFE_BANDPASS_HIGH_HZ: float = 40.0

# Hardware description strings exported to BIDS `*_eeg.json` and metadata.
HARDWARE_MANUFACTURER: str = "Upside Down Labs (BioAmp EXG Pill) + Espressif (ESP32)"
AFE_MODEL: str = "BioAmp EXG Pill"
MCU_MODEL: str = "ESP32"


# =============================================================================
# 4. ELECTRODE MONTAGE & CHANNEL CONFIGURATION
# =============================================================================

# Minimum and maximum number of EEG/EOG channels supported by this pipeline.
# Units: channel count
# Acceptable range: 3 to 4 channels
# What happens if wrong: Exceeding 4 channels breaks the default montage and
# may exceed ESP32 ADC1 channel count / serial bandwidth.
MIN_CHANNELS: int = 3
MAX_CHANNELS: int = 4

# Reference electrode location (10-10 system). All BioAmp EXG Pill channels
# share this common reference electrode.
# Units: 10-10 electrode name
# Acceptable range: "Fpz" (or another documented scalp/mastoid site)
# What happens if wrong: BIDS `EEGReference` sidecar will misdocument montage.
REFERENCE_ELECTRODE: str = "Fpz"

# Default ordered list of active EEG channels corresponding to serial columns
# 0..N-1. AF7 and AF8 sit on the forehead/lateral supraorbital area and also
# capture horizontal/vertical EOG deflections (blinks and saccades).
# Units: 10-10 electrode names
# Acceptable range: 3 or 4 valid channel names matching `tools/channel_probe.py`
# What happens if wrong: Left/right hemisphere and frontal/temporal labels in
# XDF, BIDS `channels.tsv`/`eeg.json`, and TorchEEG exports will be swapped.
DEFAULT_CHANNELS: List[str] = ["AF7", "AF8", "TP7", "TP8"]

# Subset of `DEFAULT_CHANNELS` that also carry prominent EOG activity.
# Units: list of electrode names (must be a subset of active channels)
# Acceptable range: ["AF7", "AF8"]
# What happens if wrong: Metadata documentation for EOG-sensitive sites is wrong.
EOG_CHANNELS: List[str] = ["AF7", "AF8"]


# =============================================================================
# 5. VALIDATION & CONVERSION HELPERS
# =============================================================================

_TODO_HW_INSTRUCTIONS: Dict[str, str] = {
    "ADC_VREF_V": (
        "Measure the ESP32 ADC reference voltage in Volts (typically 3.3 V or "
        "calibrated Vref) using a multimeter + known DC input, then set "
        "ADC_VREF_V in hardware_config.py."
    ),
    "BAUD_RATE": (
        "Inspect Serial.begin(...) in the ESP32 firmware (e.g., 115200 or "
        "921600) and set BAUD_RATE in hardware_config.py."
    ),
    "PACKET_FORMAT": (
        "Inspect the ESP32 serial stream and set PACKET_FORMAT to 'csv' or "
        "'binary' in hardware_config.py."
    ),
    "SAMPLE_RATE_HZ": (
        "Run tools/measure_sample_rate.py against the connected ESP32 to "
        "measure actual Hz, then set SAMPLE_RATE_HZ in hardware_config.py."
    ),
    "FIRMWARE_READY_STR": (
        "Check the startup banner printed by the ESP32 on reset and set "
        "FIRMWARE_READY_STR in hardware_config.py (or '' if firmware has none)."
    ),
    "IMPEDANCE_CMD": (
        "Check the ESP32 firmware command table for impedance checking and "
        "set IMPEDANCE_CMD in hardware_config.py."
    ),
}


def require_hw_constant(name: str, value: Any) -> Any:
    """
    Verify that a `TODO(hw)` constant is configured (not `None`).

    Raises:
        FirmwareNotReadyError: Includes the exact constant name and human-
            readable measurement instructions from `_TODO_HW_INSTRUCTIONS`.
    """
    if value is None:
        instructions = _TODO_HW_INSTRUCTIONS.get(
            name,
            f"Measure and configure `{name}` in hardware_config.py before running.",
        )
        raise FirmwareNotReadyError(
            f"Hardware constant '{name}' is None (TODO(hw)). {instructions}"
        )
    return value


def validate_hardware_config(
    *,
    require_impedance_cmd: bool = False,
    require_ready_str: bool = True,
    channels: Optional[List[str]] = None,
) -> None:
    """
    Validate all hardware constants needed before opening the ESP32 stream.

    Args:
        require_impedance_cmd: If True, also require `IMPEDANCE_CMD` to be set
            (used by `tools/impedance_check.py`).
        require_ready_str: If True, require `FIRMWARE_READY_STR` to be non-None
            (empty string `""` is accepted when firmware intentionally emits no
            banner).
        channels: Optional channel list override; defaults to `DEFAULT_CHANNELS`.

    Raises:
        FirmwareNotReadyError: If any required `TODO(hw)` constant is `None` or
            out of valid range.
    """
    vref = require_hw_constant("ADC_VREF_V", ADC_VREF_V)
    if not isinstance(vref, (int, float)) or not (0.95 <= float(vref) <= 3.95):
        raise FirmwareNotReadyError(
            f"Hardware constant 'ADC_VREF_V'={vref!r} is out of range [0.95, 3.95] V."
        )

    baud = require_hw_constant("BAUD_RATE", BAUD_RATE)
    if not isinstance(baud, int) or isinstance(baud, bool) or not (9600 <= baud <= 2_000_000):
        raise FirmwareNotReadyError(
            f"Hardware constant 'BAUD_RATE'={baud!r} must be an integer in [9600, 2000000]."
        )

    fmt = require_hw_constant("PACKET_FORMAT", PACKET_FORMAT)
    if fmt not in ("csv", "binary"):
        raise FirmwareNotReadyError(
            f"Hardware constant 'PACKET_FORMAT'={fmt!r} must be 'csv' or 'binary'."
        )

    fs = require_hw_constant("SAMPLE_RATE_HZ", SAMPLE_RATE_HZ)
    if not isinstance(fs, (int, float)) or not (100.0 <= float(fs) <= 2000.0):
        raise FirmwareNotReadyError(
            f"Hardware constant 'SAMPLE_RATE_HZ'={fs!r} must be in [100.0, 2000.0] Hz."
        )

    if require_ready_str:
        ready = require_hw_constant("FIRMWARE_READY_STR", FIRMWARE_READY_STR)
        if not isinstance(ready, str):
            raise FirmwareNotReadyError(
                f"Hardware constant 'FIRMWARE_READY_STR'={ready!r} must be a string."
            )

    if require_impedance_cmd:
        imp = require_hw_constant("IMPEDANCE_CMD", IMPEDANCE_CMD)
        if not isinstance(imp, str) or len(imp) == 0:
            raise FirmwareNotReadyError(
                f"Hardware constant 'IMPEDANCE_CMD'={imp!r} must be a non-empty string."
            )

    active_channels = channels if channels is not None else DEFAULT_CHANNELS
    if not (MIN_CHANNELS <= len(active_channels) <= MAX_CHANNELS):
        raise FirmwareNotReadyError(
            f"Channel count {len(active_channels)} must be between "
            f"{MIN_CHANNELS} and {MAX_CHANNELS}."
        )


def adc_counts_to_uv(raw_counts: float) -> float:
    """
    Convert a raw integer/float ADC sample into input-referred microvolts (µV).

    Formula:
        V_adc (V) = (raw_counts - ADC_MIDPOINT) * (ADC_VREF_V / ADC_MAX)
        V_eeg (µV) = (V_adc / AMP_GAIN) * 1e6

    Raises:
        FirmwareNotReadyError: If `ADC_VREF_V` is still `None`.
    """
    vref = float(require_hw_constant("ADC_VREF_V", ADC_VREF_V))
    v_adc = (float(raw_counts) - ADC_MIDPOINT) * (vref / float(ADC_MAX))
    return (v_adc / float(AMP_GAIN)) * 1_000_000.0


def get_hardware_metadata(channels: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Return a JSON-serializable dictionary of all hardware configuration values
    for inclusion in `sub-{ID}_ses-{N}_metadata.json`.
    """
    active_channels = list(channels if channels is not None else DEFAULT_CHANNELS)
    return {
        "manufacturer": HARDWARE_MANUFACTURER,
        "afe_model": AFE_MODEL,
        "mcu_model": MCU_MODEL,
        "adc_bits": ADC_BITS,
        "adc_min": ADC_MIN,
        "adc_max": ADC_MAX,
        "adc_midpoint": ADC_MIDPOINT,
        "adc_vref_v": ADC_VREF_V,
        "amp_gain": AMP_GAIN,
        "afe_bandpass_low_hz": AFE_BANDPASS_LOW_HZ,
        "afe_bandpass_high_hz": AFE_BANDPASS_HIGH_HZ,
        "baud_rate": BAUD_RATE,
        "packet_format": PACKET_FORMAT,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "firmware_ready_str": FIRMWARE_READY_STR,
        "impedance_cmd": IMPEDANCE_CMD,
        "firmware_timeout_s": FIRMWARE_TIMEOUT_S,
        "serial_read_timeout_s": SERIAL_READ_TIMEOUT_S,
        "max_consecutive_parse_errors": MAX_CONSECUTIVE_PARSE_ERRORS,
        "reference_electrode": REFERENCE_ELECTRODE,
        "channels": active_channels,
        "eog_channels": [ch for ch in EOG_CHANNELS if ch in active_channels],
    }
