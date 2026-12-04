# BCI EEG Data Collection Pipeline

A Python research pipeline for collecting emotion and eye-movement EEG/EOG data using **BioAmp EXG Pills**, an **ESP32** microcontroller over USB serial, **Lab Streaming Layer (LSL)**, **PyQtGraph**, and **PsychoPy**.

> **Scope:** Strictly data collection and raw signal storage. No classification, decoding, online artifact rejection, cloud upload, or EEG-based participant feedback is included in this repository.

---

## Architecture Overview

Two separate OS processes run simultaneously, synchronized via Lab Streaming Layer (`BCI_EEG` and `BCI_Markers`) with no shared memory:

- **Screen 1 (Operator — `signal_monitor.py`)**: PyQtGraph real-time per-channel trace monitor, quality status indicators (green/yellow/red), blink indicator, and keyboard controls (`P` pause, `A` abort + clean save, `O` override).
- **Screen 2 (Participant — `experiment.py`)**: Fullscreen PsychoPy session locked to VSync (`waitBlanking=True`), presenting instructions, baselines, saccade calibration, video clips, self-assessment ratings, rest breaks, and a math reasoning baseline.

### Repository Structure

| File | Responsibility |
| --- | --- |
| `hardware_config.py` | Single source of truth for hardware constants (`TODO(hw)` placeholders) and validation helpers |
| `config.py` | Experiment durations, monitor indices, marker codes, signal-check thresholds, and custom exceptions |
| `pre_session.py` | Pre-session hardware & signal-quality gate (serial handshake, 10 s baseline checks, `metadata.json`) |
| `serial_reader.py` | Daemon thread reading ESP32 serial packets, converting ADC counts to µV, and pushing to LSL |
| `lsl_relay.py` | Creates and owns `BCI_EEG` and `BCI_Markers` LSL outlets and exposes `send_marker()` |
| `signal_monitor.py` | Separate-process PyQtGraph live monitor on Screen 1 |
| `experiment.py` | PsychoPy stimulus protocol on Screen 2 |
| `label_matcher.py` | Matches researcher clip labels against participant ratings (`labels_matched.csv`, `labels_all.csv`) |
| `storage.py` | Post-session XDF validation, BIDS-EEG export, and TorchEEG `.npy` export |
| `run_session.py` | Single entry point orchestrating the full session lifecycle |
| `tools/measure_sample_rate.py` | Measures sustained ESP32 serial sampling rate |
| `tools/channel_probe.py` | Identifies which serial column corresponds to each physical electrode |
| `tools/validate_timing.py` | Measures PsychoPy `win.flip()` to LSL marker latency |
| `tools/impedance_check.py` | Sends `IMPEDANCE_CMD` to ESP32 and prints per-channel impedance |

---

## System Requirements

| Component | Minimum | Recommended |
| --- | --- | --- |
| **OS** | Ubuntu 22.04 LTS | Ubuntu 22.04 LTS (real-time scheduling `SCHED_FIFO`, low USB serial jitter) |
| **CPU** | 4-core, 2.5 GHz | 6-core, 3.5 GHz (Intel i5 12th gen+) |
| **RAM** | 8 GB | 16 GB |
| **GPU** | Integrated (Intel Iris / AMD Vega) | Discrete with 2 GB VRAM (drives Monitor 2 VSync & video decode) |
| **Monitors** | 2 physical displays | Monitor 1: operator; Monitor 2: >=60 Hz, >=1080p, low-latency mode ON |
| **USB** | Direct USB 2.0 port (no hub) | Direct motherboard USB 2.0 port (CH340 / CP2102) |
| **Storage** | 50 GB free SSD | 100 GB NVMe SSD |
| **Python** | 3.10 | 3.11 (use `venv`, not `conda`) |

### Linux OS Setup (Recommended)

```bash
# USB serial driver (if CH340/CH341)
sudo apt update && sudo apt install -y ch341 python3-tk

# Real-time audio/scheduling permissions
sudo usermod -a -G audio $USER
# Add to /etc/security/limits.conf:
#   @audio - rtprio 95
#   @audio - memlock unlimited

# Lock CPU governor & disable display blanking
sudo cpupower frequency-set -g performance
xset -dpms && xset s off
```

---

## Installation

> **Python Version Requirement:** `psychopy` does **not** support Python 3.13 or 3.14 (`2024.x` requires Python `3.8–3.10`; `2026.2.x` requires Python `3.10–3.12`). If your system default is Python 3.14+, install Python 3.10 (or 3.11/3.12) first and create the virtual environment with that version.

Create and activate a Python virtual environment, then install dependencies from `requirements.txt`:

```bash
python3.10 -m venv .venv        # Windows: py -3.10 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on `signal_monitor.py`:** `PyQt6` is listed in `requirements.txt`. If your environment already uses `PyQt5`, `signal_monitor.py` automatically falls back to `PyQt5`.

> **Note on `LabRecorder`:** `storage.py` / `run_session.py` can use the `LabRecorder` CLI if installed on `PATH` or fall back to its built-in LSL-to-XDF recorder.

---

## Hardware Configuration (`hardware_config.py`)

Before running a session, fill in all `TODO(hw)` constants in `hardware_config.py`. Any unconfigured `None` constant will block startup with `FirmwareNotReadyError`:

- `ADC_VREF_V` — Effective ESP32 ADC full-scale voltage (Volts)
- `BAUD_RATE` — Serial baud rate matching `Serial.begin(...)`
- `PACKET_FORMAT` — `"csv"` or `"binary"`
- `SAMPLE_RATE_HZ` — Measured ESP32 sampling rate (Hz)
- `FIRMWARE_READY_STR` — Startup banner string (or `""` if intentionally disabled)
- `IMPEDANCE_CMD` — Serial command for impedance check (if supported)

### Hardware Verification Checklist

Run these tools in order before your first participant session:

```bash
# 1. Measure sustained sample rate
python tools/measure_sample_rate.py --port /dev/ttyUSB0 --duration 30

# 2. Verify channel-to-electrode order
python tools/channel_probe.py --port /dev/ttyUSB0

# 3. Check impedance (if firmware supports IMPEDANCE_CMD)
python tools/impedance_check.py --port /dev/ttyUSB0

# 4. Run full pre-session hardware & signal-quality gate
python pre_session.py --check-only --port /dev/ttyUSB0

# 5. Validate PsychoPy flip-to-marker timing
python tools/validate_timing.py --trials 30
```

---

## Stimulus Clips Setup

Place `.mp4` video clips in `clips/` alongside a `clips/manifest.csv` file:

```csv
filename,researcher_label,expected_duration_s,notes
clip_01_happy.mp4,positive,150,SEED-style positive clip
clip_02_neutral.mp4,neutral,180,Documentary excerpt
clip_03_sad.mp4,negative,140,
```

- `researcher_label` must be one of `positive`, `neutral`, or `negative`.
- Clips are validated during the pre-session gate; missing files or malformed rows raise `ClipManifestError`.

---

## Running a Session

Launch the full pipeline via the single entry point:

```bash
python run_session.py
```

### Common CLI Flags

- `--sub <ID>` / `--ses <N>` — Set participant ID and session number (skips setup GUI if both provided)
- `--port <PORT>` — Override `hardware_config.SERIAL_PORT` (e.g. `/dev/ttyUSB0` or `COM3`)
- `--single-screen` — Override both `OPERATOR_SCREEN` and `STIMULUS_SCREEN` to `0` for single-monitor testing
- `--collect-arousal` — Enable the optional 1–9 arousal slider on the rating screen
- `--no-gui` — Disable Tkinter setup/gate dialogs (prints diagnostics to stderr)

Example single-monitor dry run:

```bash
python run_session.py --sub 01 --ses 1 --port COM3 --single-screen
```

### Operator Controls (Screen 1)

- `P` — Pause / resume experiment (`PAUSE_START` / `PAUSE_END`)
- `A` — Abort with clean save (`EXP_ABORT`, saves partial session)
- `O` — Override a failed pre-session check (logs `HARDWARE_OVERRIDE`)

---

## Output Format

Sessions are saved in BIDS-compatible structure under `data/sub-{ID}/ses-{N}/`:

```text
data/sub-{ID}/ses-{N}/
  sub-{ID}_ses-{N}_task-emotion_eeg.xdf
  sub-{ID}_ses-{N}_task-emotion_events.tsv
  sub-{ID}_ses-{N}_eeg.json
  sub-{ID}_ses-{N}_metadata.json
  sub-{ID}_ses-{N}_labels_matched.csv
  sub-{ID}_ses-{N}_labels_all.csv
  torcheeg_export/
    data.npy          # shape: (n_matched_clips, n_samples_per_clip, n_channels)
    labels.npy        # shape: (n_matched_clips,) -> 0=neutral, 1=positive, 2=negative
    subject_info.json
```

Only clips where `researcher_label == subject_label` (case-insensitive) are included in `labels_matched.csv` and `torcheeg_export/`. All clips remain preserved in the `.xdf` recording and `labels_all.csv`.
