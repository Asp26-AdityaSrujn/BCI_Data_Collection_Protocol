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
| `emotion_config.py` | Expanded 9-class emotion taxonomy, coarse valence map, and rating marker mappings |
| `config.py` | Experiment durations, monitor indices, marker codes (`1`–`999`), `TODO(tune)` signal thresholds, and exceptions |
| `pre_session.py` | Pre-session hardware & signal-quality gate (serial handshake, 10 s baseline checks, `metadata.json`) |
| `serial_reader.py` | Daemon thread reading ESP32 serial packets, converting ADC counts to µV, and pushing to LSL |
| `lsl_relay.py` | Creates and owns `BCI_EEG` and `BCI_Markers` LSL outlets and exposes `send_marker()` |
| `signal_monitor.py` | Separate-process PyQtGraph live monitor on Screen 1 |
| `gestures.py` | Prompted, cued 8-gesture EMG/EOG calibration block (`GESTURE_BLOCK`, `--dry-run` capable) |
| `attention_task.py` | 0-back / 1-back / 2-back cognitive load block (`ATTENTION_BLOCK`, `--dry-run` capable) |
| `experiment.py` | PsychoPy stimulus protocol on Screen 2 (baselines, saccades, gestures, emotion clips, N-back, math) |
| `label_matcher.py` | Coarse & fine label matching (`labels_matched.csv` with `coarse_match` + `fine_match`, `labels_all.csv`) |
| `storage.py` | Post-session XDF validation, BIDS-EEG export, and TorchEEG exports (`emotion`, `gestures`, `attention`) |
| `run_session.py` | Single entry point orchestrating the full session lifecycle |
| `motor_imagery/` | Standalone Graz BCI Paradigm II module (`mi_session.py`, `mi_config.py`, `mi_experiment.py`, `mi_storage.py`) |
| `tools/` | Calibration & diagnostics (`measure_sample_rate.py`, `channel_probe.py`, `validate_timing.py`, `impedance_check.py`) |

### Session Timeline (35–40 min)

1. Participant info GUI + pre-session hardware/signal gate (`pre_session.py`)
2. Opening baselines: Eyes Open (60 s) + Eyes Closed (60 s)
3. Saccade calibration task (`C → L → C → R`, ~2 min)
4. **Gesture calibration block** (`gestures.py` — 8 facial/ocular gestures, ~8–10 min)
5. Emotion video clips + 15 s rating (`two_step` / `fine` / `coarse`) + rest
6. **Attention / N-back block** (`attention_task.py` — 0-back, 1-back, 2-back, ~3 min)
7. Math reasoning baseline (~3 min)
8. Closing Eyes Open baseline (60 s) + post-session storage (`storage.py`)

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

Place `.mp4` video clips in `clips/` alongside a `clips/manifest.csv` file using the expanded 9-class taxonomy:

```csv
filename,researcher_label_coarse,researcher_label_fine,expected_duration_s,notes
clip_01_joy.mp4,positive,joy,150,SEED-style positive clip
clip_02_neutral.mp4,neutral,neutral,180,Documentary excerpt
clip_03_sadness.mp4,negative,sadness,140,
```

- `researcher_label_coarse`: `positive`, `neutral`, or `negative`
- `researcher_label_fine`: `neutral`, `joy`, `amusement`, `inspiration`, `tenderness`, `anger`, `fear`, `disgust`, or `sadness`
- Legacy 3-class manifests with a single `researcher_label` column remain backward-compatible.
- Clips are validated during the pre-session gate; missing files, invalid labels, or coarse/fine mismatches raise `ClipManifestError`.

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

### Standalone Dry-Run Testing (No Hardware Required)

```bash
python emotion_config.py --dry-run
python label_matcher.py --dry-run
python gestures.py --dry-run --fast
python attention_task.py --dry-run --trials 4
```

### Standalone Motor Imagery Session (`motor_imagery/`)

Motor imagery (Graz BCI Paradigm II, `C3`/`C4`/`Cz`) is completely separate from `run_session.py`. See [motor_imagery/README.md](motor_imagery/README.md) for electrode setup and usage:

```bash
python motor_imagery/mi_session.py --subject 01 --session 1 --dry-run
python motor_imagery/mi_session.py --subject 01 --session 1
```

---

## Output Format

Sessions are saved in BIDS-compatible structure under `data/sub-{ID}/ses-{N}/`:

```text
data/sub-{ID}/ses-{N}/
  sub-{ID}_ses-{N}_task-emotion_eeg.xdf
  sub-{ID}_ses-{N}_task-emotion_events.tsv
  sub-{ID}_ses-{N}_eeg.json
  sub-{ID}_ses-{N}_metadata.json
  sub-{ID}_ses-{N}_labels_matched.csv        # includes coarse_match + fine_match
  sub-{ID}_ses-{N}_labels_all.csv
  torcheeg_export/
    data.npy                                 # legacy coarse export
    labels.npy
    subject_info.json
    emotion/
      data.npy                               # (n_matched, n_samples, n_channels)
      labels_coarse.npy                      # 0=neutral, 1=positive, 2=negative
      labels_fine.npy                        # 0..8 fine emotion index
      subject_info.json
    gestures/<gesture_name>/
      data.npy                               # (n_trials, n_samples_action_window, n_channels)
      labels.npy                             # gesture index 0..7
    attention/
      data.npy                               # (n_total_trials, n_samples_per_trial, n_channels)
      labels.npy                             # N-back level (0, 1, 2)
```

Matching follows `CONFIG.label_match_mode` (`"coarse"` or `"fine"`), while `labels_matched.csv` always records both `coarse_match` and `fine_match`. All clips remain preserved in the `.xdf` recording and `labels_all.csv`.
