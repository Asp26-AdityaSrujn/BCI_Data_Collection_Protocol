"""
config.py
=========

Purpose:
    Central experiment, stimulus timing, display, signal-quality threshold,
    LSL stream naming, event marker code, and file-path configuration for the
    SEED-inspired BCI EEG emotion & eye-movement data-collection pipeline.

Inputs:
    None (defaults defined here; runtime overrides such as `--single-screen`
    or participant/session IDs are applied to the `CONFIG` instance by
    `run_session.py` or `pre_session.py`).

Outputs:
    `CONFIG` (singleton `ExperimentConfig` dataclass), `MARKERS` (event code
    registry), and pipeline exception classes imported across all modules.

Process:
    Imported by `run_session.py`, `pre_session.py`, `signal_monitor.py`,
    `lsl_relay.py`, `serial_reader.py`, `experiment.py`, `label_matcher.py`,
    `storage.py`, and `tools/*.py`.

Scope Note:
    Strictly data-collection and signal-monitoring parameters. Contains no
    classification, decoding, or real-time participant feedback settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


# =============================================================================
# PIPELINE EXCEPTIONS (shared across modules to prevent circular imports)
# =============================================================================


class SerialDisconnectError(IOError):
    """
    Raised when the ESP32 USB serial connection drops unexpectedly, times out
    repeatedly with no incoming bytes, or exceeds `MAX_CONSECUTIVE_PARSE_ERRORS`.

    Trigger:
        - `serial.SerialException` / `OSError` during read or port open.
        - More than `MAX_CONSECUTIVE_PARSE_ERRORS` (100) consecutive
          `SerialParseError` packets.

    Handler behavior:
        - `run_session.py` / `experiment.py` displays a clear error on both
          Screen 1 and Screen 2, cleanly closes the XDF/LSL recording, and
          triggers `storage.py` to preserve all collected partial data.
    """


class SerialParseError(ValueError):
    """
    Raised when a single serial line or binary frame cannot be decoded into
    the expected number of valid 12-bit ADC channel values.

    Trigger:
        - Non-numeric CSV tokens, wrong column count, out-of-range ADC values
          outside `[ADC_MIN, ADC_MAX]`, or missing binary sync/checksum bytes.

    Handler behavior:
        - `serial_reader.py` skips the malformed sample, logs a warning, and
          increments a consecutive-error counter; exceeding
          `MAX_CONSECUTIVE_PARSE_ERRORS` escalates to `SerialDisconnectError`.
    """


class VideoDecodeError(RuntimeError):
    """
    Raised when a stimulus video file in `clips/` cannot be opened, decoded,
    or lacks valid video frames in PsychoPy.

    Trigger:
        - Corrupt video container, unsupported codec, or missing video file
          referenced by `clips/manifest.csv`.

    Handler behavior:
        - `experiment.py` logs the failing clip filename/index, skips that
          clip without crashing the session, and continues to the next clip.
    """


class ClipManifestError(ValueError):
    """
    Raised when `clips/manifest.csv` is missing, malformed, empty, missing
    required columns, contains invalid emotion labels, or references missing
    video files.

    Trigger:
        - Pre-session validation (`pre_session.py`) inspects `clips/manifest.csv`
          and verifies every listed file and `researcher_label`.

    Handler behavior:
        - Pre-session gate blocks session startup with the specific manifest
          row/column or missing-file error message on Screen 1.
    """


class MonitorNotFoundError(RuntimeError):
    """
    Raised when the requested `OPERATOR_SCREEN` or `STIMULUS_SCREEN` display
    index does not exist on the host OS.

    Trigger:
        - Dual-monitor configuration (`OPERATOR_SCREEN=0`, `STIMULUS_SCREEN=1`)
          detected on a single-monitor setup without `--single-screen`.

    Handler behavior:
        - Pre-session gate blocks startup and instructs operator either to
          connect/extend the second display or re-run with `--single-screen`.
    """


class FrameRateMismatchError(RuntimeError):
    """
    Raised when the PsychoPy stimulus monitor's actual refresh rate deviates
    from `EXPECTED_REFRESH_HZ` by more than `REFRESH_TOLERANCE_HZ` (or fails
    frame-interval stability check).

    Trigger:
        - OS display refresh rate set to e.g. 59 Hz / 120 Hz / variable VRR
          when `EXPECTED_REFRESH_HZ` expects 60 Hz for deterministic frame
          counting.

    Handler behavior:
        - Pre-session gate blocks until the operator fixes OS display settings
          or aligns `EXPECTED_REFRESH_HZ` in `config.py`.
    """


class StorageWriteError(IOError):
    """
    Raised when writing XDF, BIDS, CSV, or TorchEEG files to the primary
    `data/` directory fails (e.g., permission denied or disk full).

    Trigger:
        - `OSError` / `PermissionError` during `pre_session.py` metadata write
          or `storage.py` post-session export.

    Handler behavior:
        - Storage layer automatically falls back to `~/eeg_emergency_save/`,
          writes available files there, and prints the emergency directory path
          prominently on Screen 1.
    """


class LSLOutletDropped(RuntimeError):
    """
    Raised when an LSL EEG or Marker outlet fails, closes unexpectedly, or
    cannot push samples due to buffer/process loss mid-session.

    Trigger:
        - `pylsl` outlet loss or closed recorder/relay state during session.

    Handler behavior:
        - Abort cleanly and save all data collected so far via `storage.py`.
          Never attempt to recreate an LSL outlet mid-session.
    """


# =============================================================================
# LSL EVENT MARKER CODES
# =============================================================================


class MarkerCodes:
    """
    Integer event marker registry pushed to the `BCI_Markers` LSL stream.

    Notes:
        - All markers are 32-bit integers (`int32` LSL channel format).
        - For emotion clips, `clip_index` is 0-based (first alphabetical clip
          is index 0 -> start=100, end=200).
        - For math trials, the choice index (1..4 or 0..3) is encoded in the
          upper 16-bit word: `(choice_idx << 16) | base_code` so it never
          collides with bits 0..11 of `401` (`0x191`) or `402` (`0x192`).
    """

    EXP_START: int = 1             # Experiment script initialized on Screen 2
    EXP_END: int = 2               # Experiment protocol completed or cleanly aborted
    EXP_ABORT: int = 3             # Operator aborted session (A key / Escape)

    BASELINE_EO_START: int = 10    # Opening 60 s eyes-open fixation baseline start
    BASELINE_EO_END: int = 11      # Opening 60 s eyes-open fixation baseline end
    BASELINE_EC_START: int = 12    # Opening 60 s eyes-closed baseline start
    BASELINE_EC_END: int = 13      # Opening 60 s eyes-closed baseline end
    BASELINE2_EO_START: int = 14   # Closing 60 s eyes-open fixation baseline start
    BASELINE2_EO_END: int = 15     # Closing 60 s eyes-open fixation baseline end

    SACCADE_BLOCK_START: int = 20  # Saccade calibration block start
    SACCADE_CENTER: int = 21       # Saccade calibration target shown at CENTER (0°)
    SACCADE_LEFT: int = 22         # Saccade calibration target shown at LEFT (-ecc)
    SACCADE_RIGHT: int = 23        # Saccade calibration target shown at RIGHT (+ecc)
    SACCADE_BLOCK_END: int = 24    # Saccade calibration block end

    REST_START: int = 30           # Inter-clip rest / washout break start
    REST_END: int = 31             # Inter-clip rest / washout break end

    CLIP_START_BASE: int = 100     # Video clip onset: 100 + clip_index
    CLIP_END_BASE: int = 200       # Video clip offset: 200 + clip_index

    RATING_START: int = 300            # Emotion self-report rating screen onset
    RATING_SUBMIT_POSITIVE: int = 301  # Participant submitted "Positive"
    RATING_SUBMIT_NEUTRAL: int = 302   # Participant submitted "Neutral"
    RATING_SUBMIT_NEGATIVE: int = 303  # Participant submitted "Negative"

    MATH_START: int = 400          # Math reasoning baseline block start
    MATH_TRIAL_ONSET: int = 401    # Individual arithmetic trial onset (ORed w/ high byte)
    MATH_RESPONSE: int = 402       # Participant arithmetic response (ORed w/ high byte)
    MATH_END: int = 403            # Math reasoning baseline block end

    BLINK_FLAG: int = 500          # Operator/monitor blink event marker
    PAUSE_START: int = 600         # Operator paused experiment (P key)
    PAUSE_END: int = 601           # Operator resumed experiment (P key)
    HARDWARE_OVERRIDE: int = 999   # Operator overrode a failed pre-session check


MARKERS = MarkerCodes()

# Canonical emotion label strings and integer encoding for TorchEEG export:
# 0 = neutral, 1 = positive, 2 = negative (per specification).
EMOTION_LABEL_TO_INT: Dict[str, int] = {
    "neutral": 0,
    "positive": 1,
    "negative": 2,
}

RATING_LABEL_TO_MARKER: Dict[str, int] = {
    "positive": MARKERS.RATING_SUBMIT_POSITIVE,
    "neutral": MARKERS.RATING_SUBMIT_NEUTRAL,
    "negative": MARKERS.RATING_SUBMIT_NEGATIVE,
}


def encode_math_marker(base_code: int, correct_choice_idx: int) -> int:
    """
    Pack the answer choice index into the upper word of a math marker code
    (`MATH_TRIAL_ONSET=401` or `MATH_RESPONSE=402`) without overlapping bits
    0..11 of the base code.

    Example:
        `encode_math_marker(401, 2)` -> `(2 << 16) | 401` = `131473` (`0x00020191`).
    """
    if not (0 <= correct_choice_idx <= 255):
        raise ValueError(f"correct_choice_idx must fit in 1 byte (0..255), got {correct_choice_idx}")
    return (int(correct_choice_idx) << 16) | int(base_code)


# =============================================================================
# EXPERIMENT & PIPELINE CONFIGURATION
# =============================================================================


@dataclass
class ExperimentConfig:
    """
    Mutable runtime configuration object (`CONFIG`) holding paths, monitor
    indices, session timings, and signal-quality gate thresholds.
    """

    # -------------------------------------------------------------------------
    # Paths & directories
    # -------------------------------------------------------------------------
    # Root directory of the pipeline repository.
    # Units: filesystem path; Acceptable: existing writable directory.
    # Wrong value effect: Relative paths for clips/data resolve to wrong place.
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)

    # Folder containing stimulus video files and `manifest.csv`.
    # Units: filesystem path; Acceptable: readable directory with manifest.csv.
    # Wrong value effect: `ClipManifestError` blocks pre-session gate.
    clips_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "clips")

    # Manifest CSV filename inside `clips_dir`.
    # Columns required: `filename`, `researcher_label` (positive/neutral/negative).
    manifest_filename: str = "manifest.csv"

    # Root directory where BIDS-like session folders `data/sub-{ID}/ses-{N}/` are written.
    # Units: filesystem path; Acceptable: writable directory with sufficient disk space.
    # Wrong value effect: Triggers `StorageWriteError` and fallback emergency save.
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "data")

    # Fallback emergency save root directory if `data_dir` write fails.
    # Units: filesystem path; Acceptable: `~/eeg_emergency_save`.
    emergency_save_dir: Path = field(
        default_factory=lambda: Path.home() / "eeg_emergency_save"
    )

    # Small JSON file polled at 2 Hz by `signal_monitor.py` for phase/clip/pause state.
    # Units: filesystem path; Acceptable: writable temp/runtime JSON file.
    # Wrong value effect: Operator monitor status bar will not update phase/clip.
    status_file_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / ".session_status.json"
    )

    # -------------------------------------------------------------------------
    # Display / Screen assignment
    # -------------------------------------------------------------------------
    # OS display index for operator UI (`pre_session.py` & `signal_monitor.py`).
    # Units: 0-based monitor index; Acceptable: 0..N-1.
    # Wrong value effect: `MonitorNotFoundError` or UI appears on participant screen.
    OPERATOR_SCREEN: int = 0

    # OS display index for PsychoPy stimulus presentation (`experiment.py`).
    # Units: 0-based monitor index; Acceptable: 0..N-1 (1 for dual-screen setup).
    # Wrong value effect: `MonitorNotFoundError` unless `--single-screen` is passed.
    STIMULUS_SCREEN: int = 1

    # Single-screen testing override flag (sets both screens to index 0).
    single_screen: bool = False

    # Expected refresh rate of `STIMULUS_SCREEN` for PsychoPy frame counting.
    # Units: Hertz (Hz); Acceptable range: 50.0 to 240.0 Hz (standard 60.0 Hz).
    # Wrong value effect: `FrameRateMismatchError` blocks gate; if bypassed,
    # frame-counted stimulus durations drift proportionally.
    expected_refresh_hz: float = 60.0

    # Maximum allowed deviation between measured refresh rate and `expected_refresh_hz`.
    # Units: Hertz (Hz); Acceptable range: 0.5 to 5.0 Hz.
    # Wrong value effect: Too tight causes false blocks on 59.94 Hz displays; too
    # loose allows 120 Hz vs 60 Hz mismatch (2x speed stimuli).
    refresh_tolerance_hz: float = 2.0

    # -------------------------------------------------------------------------
    # LSL stream names & recording
    # -------------------------------------------------------------------------
    # Name and source_id for the EEG LSL outlet.
    lsl_eeg_stream_name: str = "BCI_EEG"
    lsl_eeg_stream_type: str = "EEG"
    lsl_eeg_source_id: str = "bioamp_esp32_eeg_01"

    # Name and source_id for the event marker LSL outlet.
    lsl_marker_stream_name: str = "BCI_Markers"
    lsl_marker_stream_type: str = "Markers"
    lsl_marker_source_id: str = "psychopy_markers_01"

    # Startup handshake timeouts.
    # Units: seconds (s); Acceptable range: 2.0 to 30.0 s.
    monitor_startup_timeout_s: float = 15.0
    recorder_startup_timeout_s: float = 15.0
    lsl_first_sample_timeout_s: float = 10.0

    # -------------------------------------------------------------------------
    # Session protocol timings (SEED-inspired, ~30-40 min total)
    # -------------------------------------------------------------------------
    # Opening eyes-open baseline duration.
    # Units: seconds (s); Acceptable range: 30.0 to 120.0 s (default 60.0 s).
    baseline_eo_s: float = 60.0

    # Opening eyes-closed baseline duration.
    # Units: seconds (s); Acceptable range: 30.0 to 120.0 s (default 60.0 s).
    baseline_ec_s: float = 60.0

    # Closing eyes-open baseline duration.
    # Units: seconds (s); Acceptable range: 30.0 to 120.0 s (default 60.0 s).
    baseline2_eo_s: float = 60.0

    # Saccade calibration task parameters (~2 min total).
    # Each C -> L -> C -> R cycle has 4 targets * (500 ms on + 500 ms off) = 4.0 s.
    # 30 repetitions * 4.0 s = 120.0 s (2 min).
    # Units: seconds / degrees; Acceptable: dot 0.2-0.5 deg, 500 ms on/off.
    saccade_dot_deg: float = 0.3
    saccade_eccentricity_deg: float = 10.0
    saccade_on_s: float = 0.5
    saccade_off_s: float = 0.5
    saccade_total_s: float = 120.0

    # Blank screen pause between video clip offset and rating screen onset.
    # Units: seconds (s); Acceptable: 0.5 s (500 ms per protocol).
    post_clip_blank_s: float = 0.5

    # Maximum clip playback duration before forcing CLIP_END (safety cap).
    # Units: seconds (s); Acceptable range: 30.0 to 600.0 s (default 240.0 s).
    clip_max_s: float = 240.0

    # Forced minimum viewing time on rating screen before proceeding.
    # Units: seconds (s); Acceptable range: 5.0 to 30.0 s (default 15.0 s).
    # Wrong value effect: Too short allows impulsive clicks without reflection.
    rating_min_s: float = 15.0

    # Whether to show an optional arousal slider (1-9) alongside valence buttons.
    collect_arousal: bool = False

    # Mandatory countdown rest duration after each clip rating.
    # Units: seconds (s); Acceptable range: 10.0 to 60.0 s (default 20.0 s).
    break_min_s: float = 20.0

    # Maximum rest duration (countdown + optional SPACE wait) before auto-advance.
    # Units: seconds (s); Acceptable range: >= break_min_s (default 45.0 s).
    break_max_s: float = 45.0

    # Math reasoning baseline parameters (~3 min total).
    # Units: trial count / seconds; Acceptable: 20 trials, max 8.0 s per trial.
    math_num_trials: int = 20
    math_max_trial_s: float = 8.0

    # Auto-dismiss delay on final thank-you screen.
    # Units: seconds (s); Acceptable: 10.0 s.
    thank_you_s: float = 10.0

    # -------------------------------------------------------------------------
    # Pre-session hardware gate & real-time signal monitor thresholds
    # -------------------------------------------------------------------------
    # Quiet EEG collection window during pre-session gate.
    # Units: seconds (s); Acceptable range: 5.0 to 20.0 s (default 10.0 s).
    quiet_check_duration_s: float = 10.0

    # Minimum per-channel signal variance to consider electrode connected (not flatline).
    # Units: µV²; Acceptable range: 0.5 to 10.0 µV² (BioAmp noise floor ~1-5 µV²).
    # Wrong value effect: Too high rejects very quiet resting EEG; too low misses
    # shorted/disconnected ADC inputs pinned near a constant count.
    min_variance_uv2: float = 1.0

    # Maximum allowed fraction of samples hitting ADC rails (`ADC_MIN` or `ADC_MAX`).
    # Units: fraction [0.0, 1.0]; Acceptable: 0.01 (< 1% per protocol).
    max_clipping_fraction: float = 0.01

    # Maximum allowed absolute DC offset in µV during quiet check.
    # Units: microvolts (µV); Acceptable: 200.0 µV (< 200 µV per protocol).
    max_dc_offset_uv: float = 200.0

    # Mains hum center frequency and band half-width for 50 Hz ratio check.
    # Units: Hertz (Hz); Acceptable: 50.0 Hz (or 60.0 Hz in North America).
    mains_freq_hz: float = 50.0
    mains_band_half_hz: float = 2.0

    # Maximum allowed ratio of 50 Hz power to neighboring EEG band power (10-40 Hz excl. 50 Hz).
    # Units: dimensionless ratio; Acceptable: 5.0 (< 5x per protocol).
    max_mains_ratio: float = 5.0

    # Minimum relative spread `(max_var - min_var) / max_var` across channels to
    # confirm Fpz reference integrity (prevents shorted/identical all-channel rail).
    # Units: fraction [0.0, 1.0]; Acceptable: 0.05 (> 5% per protocol).
    min_ref_variance_spread: float = 0.05

    # Real-time `signal_monitor.py` display and status thresholds.
    # Rolling time window displayed per stacked channel panel.
    # Units: seconds (s); Acceptable: 5.0 s (per protocol).
    monitor_window_s: float = 5.0

    # Poll interval for shared status JSON in `signal_monitor.py` (2 Hz = 0.5 s).
    # Units: seconds (s); Acceptable: 0.5 s.
    monitor_status_poll_s: float = 0.5

    # Yellow/Red RMS & 50 Hz thresholds for `signal_monitor.py`.
    # Green: RMS < noise_ok_uv, no clipping, 50 Hz ratio < 3x
    # Yellow: RMS between noise_ok_uv and noise_warn_uv, or 50 Hz ratio 3-6x
    # Red: clipping, flat line, or 50 Hz ratio > 6x
    noise_ok_uv: float = 35.0
    noise_warn_uv: float = 75.0
    monitor_yellow_dc_offset_uv: float = 120.0
    monitor_yellow_mains_ratio: float = 3.0
    monitor_red_mains_ratio: float = 6.0
    monitor_yellow_clipping_fraction: float = 0.002

    # Automatic blink detection threshold on AF7/AF8 (deflection in µV) for
    # triggering BLINK_FLAG(500) during monitoring/saccades (read-only; never
    # alters saved EEG samples).
    # Units: microvolts (µV); Acceptable range: 40.0 to 150.0 µV.
    blink_threshold_uv: float = 75.0
    eog_channels: tuple[str, ...] = ("AF7", "AF8")

    # -------------------------------------------------------------------------
    # TorchEEG export parameters
    # -------------------------------------------------------------------------
    # Fixed target sample count per clip for `torcheeg_export/data.npy` if clips
    # differ slightly in duration, or None to pad/truncate to max/min clip length.
    # Units: integer samples or None.
    torcheeg_samples_per_clip: int | None = None

    def apply_single_screen(self, enabled: bool) -> None:
        """Override both screen indices to 0 for single-monitor testing."""
        self.single_screen = bool(enabled)
        if self.single_screen:
            self.OPERATOR_SCREEN = 0
            self.STIMULUS_SCREEN = 0

    @property
    def saccade_repetitions(self) -> int:
        """Number of C-L-C-R cycles required to fill `saccade_total_s`."""
        cycle_s = 4.0 * (self.saccade_on_s + self.saccade_off_s)
        return max(1, int(round(self.saccade_total_s / cycle_s)))

    @property
    def manifest_path(self) -> Path:
        """Full path to `clips/manifest.csv`."""
        return Path(self.clips_dir) / self.manifest_filename

    def session_dir(self, participant_id: str, session_num: str | int) -> Path:
        """Return BIDS session directory `data/sub-{ID}/ses-{N}`."""
        sub = str(participant_id).strip()
        ses = str(session_num).strip()
        return Path(self.data_dir) / f"sub-{sub}" / f"ses-{ses}"


CONFIG = ExperimentConfig()
