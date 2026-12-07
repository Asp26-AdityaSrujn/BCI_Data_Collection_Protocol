"""
motor_imagery/mi_config.py
==========================

Purpose:
    Standalone hardware and paradigm configuration for the Motor Imagery (MI)
    module (Graz BCI Paradigm II). Completely separate from `run_session.py`.

Inputs:
    Imports shared hardware metadata from parent `hardware_config.py`.

Outputs:
    MI-specific electrode configuration (`MI_CHANNELS`, `MI_N_CHANNELS`),
    Graz paradigm timings, marker codes (900–931), and validation helpers.

Process:
    Imported only by `motor_imagery/mi_experiment.py`, `mi_storage.py`, and
    `mi_session.py`. Never imported by `run_session.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import hardware_config as hw  # noqa: E402
from hardware_config import FirmwareNotReadyError  # noqa: E402

# =============================================================================
# MI HARDWARE / ELECTRODE CONSTANTS (TODO(hw) — CONFIRM BEFORE LIVE MI RUN)
# =============================================================================

# TODO(hw): Confirm which additional BioAmp EXG Pills are wired for Motor Imagery.
# What value is needed:
#   List of 10-20 sensorimotor electrode names in exact ESP32 ADC channel order.
#   Standalone MI requires 3 Pills at C3, C4, Cz. If combined with the 4-ch
#   prefrontal/temporal montage, extend to 7 channels and update MI_STANDALONE_MODE.
# How to measure:
#   Run `python tools/channel_probe.py --port <PORT>` touching C3, C4, Cz in turn.
MI_CHANNELS: List[str] = ["C3", "C4", "Cz"]

# TODO(hw): Confirm total number of active MI channels streamed by the ESP32.
# Units: integer channel count; Acceptable: 3 (standalone) or 7 (combined).
MI_N_CHANNELS: Optional[int] = 3  # TODO(hw): set to 3 (standalone) or 7 (combined)

# TODO(hw): Confirm whether MI runs on a dedicated 3-ch ESP32 or shares the main board.
MI_SERIAL_PORT: Optional[str] = None  # TODO(hw): e.g. "/dev/ttyUSB1" or hardware_config.SERIAL_PORT

# TODO(hw): Confirm MI reference electrode placement (typically A1/A2 linked mastoids or Fpz).
MI_REFERENCE_ELECTRODE: Optional[str] = "Fpz"  # TODO(hw): confirm physical reference wire

# =============================================================================
# GRAZ BCI PARADIGM II TIMINGS & CLASSES
# =============================================================================

MI_CLASSES: Dict[str, int] = {
    "REST": 0,
    "LEFT_HAND": 1,
    "RIGHT_HAND": 2,
    "FEET": 3,
}

MI_CLASS_TO_MARKER: Dict[str, int] = {
    "LEFT_HAND": 911,
    "RIGHT_HAND": 912,
    "FEET": 913,
    "REST": 914,
}


@dataclass
class MIConfig:
    """Configuration for standalone Graz BCI Paradigm II motor imagery runs."""

    stimulus_screen: int = 1
    operator_screen: int = 0
    single_screen: bool = False

    # Graz Paradigm II trial structure (8.0 s total per trial)
    fixation_s: float = 2.0      # 0–2 s: fixation cross
    imagination_s: float = 4.0   # 2–6 s: arrow cue + kinesthetic motor imagery
    rest_s: float = 2.0          # 6–8 s: inter-trial rest

    # Run structure: 5 runs, balanced across 4 classes
    n_runs: int = 5
    trials_per_run: int = 12
    inter_run_rest_s: float = 60.0

    # Output root inside motor_imagery/
    data_dir: Path = Path(__file__).resolve().parent / "data"
    torcheeg_dir: Path = Path(__file__).resolve().parent / "torcheeg_export"


MI_CONFIG = MIConfig()


def validate_mi_hardware_config() -> None:
    """Ensure MI-specific hardware constants are configured before live capture."""
    if MI_N_CHANNELS is None or int(MI_N_CHANNELS) <= 0:
        raise FirmwareNotReadyError("MI_N_CHANNELS is None — configure in motor_imagery/mi_config.py.")
    if len(MI_CHANNELS) != int(MI_N_CHANNELS):
        raise FirmwareNotReadyError(
            f"MI_CHANNELS ({len(MI_CHANNELS)}) does not match MI_N_CHANNELS ({MI_N_CHANNELS})."
        )
    if not MI_REFERENCE_ELECTRODE:
        raise FirmwareNotReadyError("MI_REFERENCE_ELECTRODE is unset in motor_imagery/mi_config.py.")
    _ = hw.ADC_BITS  # verify parent hardware_config is reachable
