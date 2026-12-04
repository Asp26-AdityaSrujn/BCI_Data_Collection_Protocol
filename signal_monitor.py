"""
signal_monitor.py
=================

Purpose:
    Real-time operator EEG signal monitor built with PyQtGraph (never
    matplotlib). Subscribes read-only to the `BCI_EEG` and `BCI_Markers` LSL
    streams, renders one stacked rolling 5 s panel per channel with Green /
    Yellow / Red signal-quality badges, displays session phase / clip number /
    elapsed time in a top status bar, flashes a blink indicator on
    `BLINK_FLAG(500)` markers, and provides operator keyboard shortcuts
    (`P` = pause, `A` = abort+save, `O` = override).

Inputs:
    - LSL `BCI_EEG` stream (microvolt samples)
    - LSL `BCI_Markers` stream (event marker codes, including `BLINK_FLAG=500`)
    - Shared session status JSON (`CONFIG.status_file_path`), polled at 2 Hz
      (never shared memory or pipes)

Outputs:
    - Visual GUI rendered on `CONFIG.OPERATOR_SCREEN` (Screen 1)
    - LSL inlet confirmation (`MONITOR_INLET_READY` on stdout + `--ready-file`
      if supplied)
    - Operator command JSON (`<status_file>.cmd.json`) when `P`/`A`/`O` pressed

Process:
    Runs as a completely separate OS process (`subprocess.Popen`) launched by
    `run_session.py`, isolating UI rendering load from PsychoPy VSync timing
    on Screen 2. Exits cleanly on `SIGTERM`.

Hard Constraints:
    - Read-only monitor: NEVER modifies or filters saved EEG data.
    - NEVER performs classification or sends feedback to the participant.
    - Uses `pylsl.local_clock()` for timing, never `time.time()`.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import signal
import sys
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

from config import CONFIG, MARKERS, ExperimentConfig
import hardware_config as hw
from pre_session import compute_mains_ratio, detect_displays

try:
    import pylsl  # type: ignore
except ImportError:  # pragma: no cover
    pylsl = None  # type: ignore

try:
    from PyQt6 import QtCore, QtGui, QtWidgets  # type: ignore
    QT_LIB = "PyQt6"
except ImportError:
    try:
        from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore
        QT_LIB = "PyQt5"
    except ImportError:  # pragma: no cover
        QtCore = None  # type: ignore
        QtGui = None  # type: ignore
        QtWidgets = None  # type: ignore
        QT_LIB = ""

try:
    import pyqtgraph as pg  # type: ignore
except ImportError:  # pragma: no cover
    pg = None  # type: ignore


def _lsl_clock() -> float:
    """Return `pylsl.local_clock()` timestamp (never `time.time()`)."""
    if pylsl is None:
        raise RuntimeError("pylsl is required for signal_monitor.py.")
    return float(pylsl.local_clock())


def command_file_for_status(status_path: Path) -> Path:
    """Return companion JSON file path used by Screen 1 to send P/A/O commands."""
    return status_path.with_name(status_path.stem + "_cmd.json")


def evaluate_channel_badge(
    window_uv: np.ndarray,
    sample_rate_hz: float,
    cfg: ExperimentConfig = CONFIG,
) -> Dict[str, Any]:
    """
    Compute per-channel Green / Yellow / Red status from the rolling 5 s buffer.

    Status rules (`config.py` thresholds):
        - Red: flatline (`var <= min_variance_uv2`), rail clipping
          (`clip_frac >= max_clipping_fraction`), 50 Hz ratio `> monitor_red_mains_ratio`,
          or RMS `>= noise_warn_uv`.
        - Yellow: RMS in `[noise_ok_uv, noise_warn_uv)`, 50 Hz ratio in
          `[monitor_yellow_mains_ratio, monitor_red_mains_ratio]`, or DC offset
          `>= monitor_yellow_dc_offset_uv`.
        - Green: all metrics within nominal range.
    """
    if len(window_uv) < 10:
        return {"color": "yellow", "rms_uv": 0.0, "mains_ratio": 0.0, "reason": "buffering"}

    centered = window_uv - np.mean(window_uv)
    rms_uv = float(np.sqrt(np.mean(centered ** 2)))
    var_uv2 = float(np.var(window_uv))
    dc_uv = float(np.mean(window_uv))
    mains_ratio = compute_mains_ratio(
        window_uv,
        sample_rate_hz=sample_rate_hz,
        mains_freq_hz=cfg.mains_freq_hz,
        band_half_hz=cfg.mains_band_half_hz,
    )

    # Approximate rail saturation in µV domain if raw ADC counts are unavailable
    vref = float(hw.ADC_VREF_V or 3.3)
    rail_uv = ((hw.ADC_MAX - hw.ADC_MIDPOINT) * (vref / hw.ADC_MAX) / hw.AMP_GAIN) * 1e6
    clip_frac = float(np.mean(np.abs(window_uv) >= 0.98 * rail_uv))

    if var_uv2 <= cfg.min_variance_uv2:
        return {"color": "red", "rms_uv": rms_uv, "mains_ratio": mains_ratio, "reason": "FLATLINE"}
    if clip_frac >= cfg.max_clipping_fraction:
        return {"color": "red", "rms_uv": rms_uv, "mains_ratio": mains_ratio, "reason": "CLIPPING"}
    if mains_ratio > cfg.monitor_red_mains_ratio:
        return {"color": "red", "rms_uv": rms_uv, "mains_ratio": mains_ratio, "reason": "50Hz HIGH"}
    if rms_uv >= cfg.noise_warn_uv:
        return {"color": "red", "rms_uv": rms_uv, "mains_ratio": mains_ratio, "reason": "RMS HIGH"}

    if (
        rms_uv >= cfg.noise_ok_uv
        or mains_ratio >= cfg.monitor_yellow_mains_ratio
        or abs(dc_uv) >= cfg.monitor_yellow_dc_offset_uv
    ):
        return {"color": "yellow", "rms_uv": rms_uv, "mains_ratio": mains_ratio, "reason": "WARN"}

    return {"color": "green", "rms_uv": rms_uv, "mains_ratio": mains_ratio, "reason": "OK"}


def run_signal_monitor(
    *,
    participant_id: str,
    session_num: str | int,
    screen_idx: int = CONFIG.OPERATOR_SCREEN,
    status_file: Path = CONFIG.status_file_path,
    ready_file: Optional[Path] = None,
    cfg: ExperimentConfig = CONFIG,
) -> int:
    """
    Launch the PyQtGraph operator signal monitor window on `screen_idx`.
    Blocks in the Qt event loop until `SIGTERM`, window close, or `A` abort.
    """
    if pylsl is None:
        raise RuntimeError("pylsl is required by signal_monitor.py.")
    if QtWidgets is None or pg is None:
        raise RuntimeError(
            "PyQtGraph and PyQt6 (or PyQt5) are required by signal_monitor.py. "
            "Install with `pip install pyqtgraph PyQt6`."
        )

    # Resolve LSL EEG stream (block up to monitor_startup_timeout_s)
    print(f"[signal_monitor] Resolving LSL stream '{cfg.lsl_eeg_stream_name}'...", flush=True)
    eeg_streams = pylsl.resolve_byprop(
        "name", cfg.lsl_eeg_stream_name, 1, timeout=cfg.monitor_startup_timeout_s
    )
    if not eeg_streams:
        raise RuntimeError(
            f"Timed out waiting for LSL stream '{cfg.lsl_eeg_stream_name}'."
        )
    eeg_inlet = pylsl.StreamInlet(eeg_streams[0], max_buflen=10, recover=True)
    stream_info = eeg_inlet.info()
    n_channels = int(stream_info.channel_count())
    fs = float(stream_info.nominal_srate() or hw.SAMPLE_RATE_HZ or 250.0)

    # Extract channel labels from LSL XML metadata
    channel_names: List[str] = []
    ch_node = stream_info.desc().child("channels").child("channel")
    for idx in range(n_channels):
        lbl = ch_node.child_value("label") if not ch_node.empty() else ""
        channel_names.append(
            lbl or (hw.DEFAULT_CHANNELS[idx] if idx < len(hw.DEFAULT_CHANNELS) else f"CH{idx + 1}")
        )
        ch_node = ch_node.next_sibling()

    # Optional Marker inlet for BLINK_FLAG(500) flash indicator
    marker_inlet: Optional[Any] = None
    marker_streams = pylsl.resolve_byprop("name", cfg.lsl_marker_stream_name, 1, timeout=1.0)
    if marker_streams:
        marker_inlet = pylsl.StreamInlet(marker_streams[0], max_buflen=5, recover=True)

    # Confirm LSL inlet found for run_session.py handshake
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.write_text(
            json.dumps(
                {
                    "inlet_connected": True,
                    "stream_name": cfg.lsl_eeg_stream_name,
                    "channels": channel_names,
                    "sample_rate_hz": fs,
                    "timestamp_lsl": _lsl_clock(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print("MONITOR_INLET_READY", flush=True)

    pg.setConfigOptions(antialias=False, background="#111418", foreground="#e9ecef")
    app = QtWidgets.QApplication(sys.argv)

    # Pin window to Screen 1 (`screen_idx`)
    displays = detect_displays()
    mon = (
        displays[screen_idx]
        if 0 <= screen_idx < len(displays)
        else {"x": 50, "y": 50, "width": 1200, "height": 800}
    )

    window = QtWidgets.QMainWindow()
    window.setWindowTitle(
        f"BCI EEG Signal Monitor — sub-{participant_id} ses-{session_num} (Screen {screen_idx + 1})"
    )
    window.setGeometry(
        int(mon["x"]) + 20,
        int(mon["y"]) + 20,
        max(800, int(mon["width"]) - 40),
        max(600, int(mon["height"]) - 60),
    )

    central = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(central)
    layout.setContentsMargins(10, 8, 10, 8)
    layout.setSpacing(6)

    # Top status bar
    status_label = QtWidgets.QLabel(
        f"SESSION: sub-{participant_id}  ses-{session_num}  |  Phase: INIT  |  Clip: —  |  00:00"
    )
    status_label.setStyleSheet(
        "background:#1b2028; color:#f8f9fa; padding:8px; font-weight:bold; font-size:13px;"
    )
    layout.addWidget(status_label)

    # Rolling 5 s buffers + stacked PyQtGraph panels (one per channel)
    buf_len = max(50, int(round(cfg.monitor_window_s * fs)))
    buffers: List[Deque[float]] = [deque([0.0] * buf_len, maxlen=buf_len) for _ in range(n_channels)]
    time_axis = np.linspace(-cfg.monitor_window_s, 0.0, buf_len)

    curves: List[Any] = []
    badge_labels: List[QtWidgets.QLabel] = []
    badge_colors = {
        "green": ("#2b8a3e", "GREEN"),
        "yellow": ("#d97706", "YELLOW"),
        "red": ("#c92a2a", "RED"),
    }

    for ch_idx, ch_name in enumerate(channel_names):
        row = QtWidgets.QHBoxLayout()
        badge = QtWidgets.QLabel(f" {ch_name}\n [INIT] ")
        badge.setFixedWidth(165)
        badge.setStyleSheet(
            "background:#1b2028; color:#e9ecef; padding:6px; font-family:Consolas; font-size:11px;"
        )
        row.addWidget(badge)
        badge_labels.append(badge)

        plot = pg.PlotWidget()
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setLabel("left", ch_name, units="µV")
        plot.showGrid(x=True, y=True, alpha=0.2)
        curve = plot.plot(time_axis, np.zeros(buf_len), pen=pg.mkPen("#4dabf7", width=1.4))
        curves.append(curve)
        row.addWidget(plot, stretch=1)
        layout.addLayout(row, stretch=1)

    # Bottom operator bar: blink indicator + keyboard legend
    footer_layout = QtWidgets.QHBoxLayout()
    blink_label = QtWidgets.QLabel("BLINK: —")
    blink_label.setStyleSheet(
        "background:#1b2028; color:#adb5bd; padding:6px 12px; font-weight:bold;"
    )
    controls_label = QtWidgets.QLabel(
        "Keys: [P] Pause/Resume   [A] Abort + Save   [O] Override Check"
    )
    controls_label.setStyleSheet("background:#1b2028; color:#ced4da; padding:6px 12px;")
    footer_layout.addWidget(blink_label)
    footer_layout.addWidget(controls_label, stretch=1)
    layout.addLayout(footer_layout)

    window.setCentralWidget(central)

    # State variables (LSL clock domain)
    start_lsl = _lsl_clock()
    state: Dict[str, Any] = {
        "phase": "STARTING",
        "clip": "—",
        "paused": False,
        "last_blink_lsl": None,
        "marker_inlet": marker_inlet,
        "cmd_seq": 0,
    }
    cmd_path = command_file_for_status(status_file)

    def _write_operator_cmd(cmd_name: str) -> None:
        state["cmd_seq"] += 1
        payload = {
            "seq": state["cmd_seq"],
            "command": cmd_name,
            "timestamp_lsl": _lsl_clock(),
        }
        try:
            cmd_path.parent.mkdir(parents=True, exist_ok=True)
            cmd_path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    # Install keyboard filter for P / A / O (PyQt6 + PyQt5 enum compatible)
    _key_press_type = getattr(QtCore.QEvent, "Type", QtCore.QEvent).KeyPress
    _qt_key_ns = getattr(QtCore.Qt, "Key", QtCore.Qt)

    class _KeyFilter(QtCore.QObject):
        def eventFilter(self, obj, event):  # type: ignore[override]
            if event.type() == _key_press_type:
                key = event.key()
                if key == _qt_key_ns.Key_P:
                    _write_operator_cmd("toggle_pause")
                    return True
                if key == _qt_key_ns.Key_A:
                    _write_operator_cmd("abort")
                    return True
                if key == _qt_key_ns.Key_O:
                    _write_operator_cmd("override")
                    return True
            return False

    key_filter = _KeyFilter()
    app.installEventFilter(key_filter)

    # Fast LSL drain + curve update (~30 Hz)
    def _update_signals() -> None:
        samples, _timestamps = eeg_inlet.pull_chunk(timeout=0.0, max_samples=256)
        if samples:
            for row_vals in samples:
                for i in range(min(n_channels, len(row_vals))):
                    buffers[i].append(float(row_vals[i]))
            for i in range(n_channels):
                curves[i].setData(time_axis, np.asarray(buffers[i], dtype=np.float64))

        # Check Marker inlet (or resolve lazily if marker outlet started after monitor)
        m_inlet = state["marker_inlet"]
        if m_inlet is None:
            found = pylsl.resolve_byprop("name", cfg.lsl_marker_stream_name, 1, timeout=0.0)
            if found:
                m_inlet = pylsl.StreamInlet(found[0], max_buflen=5, recover=True)
                state["marker_inlet"] = m_inlet
        if m_inlet is not None:
            m_samples, m_ts = m_inlet.pull_chunk(timeout=0.0, max_samples=32)
            for m_row, ts_val in zip(m_samples, m_ts):
                if m_row and int(m_row[0]) == MARKERS.BLINK_FLAG:
                    state["last_blink_lsl"] = float(ts_val)

        # Update blink flash indicator (highlights for 1.0 s)
        now_lsl = _lsl_clock()
        if state["last_blink_lsl"] is not None:
            age = now_lsl - float(state["last_blink_lsl"])
            if age <= 1.0:
                blink_label.setText(f"BLINK DETECTED ({age:.1f}s ago)")
                blink_label.setStyleSheet(
                    "background:#e67700; color:#ffffff; padding:6px 12px; font-weight:bold;"
                )
            else:
                blink_label.setText(f"BLINK: {age:.0f}s ago")
                blink_label.setStyleSheet(
                    "background:#1b2028; color:#adb5bd; padding:6px 12px; font-weight:bold;"
                )

    # 2 Hz status file poll + Green/Yellow/Red badge refresh (500 ms per spec)
    def _poll_status_and_badges() -> None:
        if status_file.exists():
            try:
                data = json.loads(status_file.read_text(encoding="utf-8"))
                state["phase"] = str(data.get("phase", state["phase"]))
                state["clip"] = str(data.get("clip", state["clip"]))
                state["paused"] = bool(data.get("paused", state["paused"]))
            except Exception:
                pass

        elapsed_s = max(0, int(_lsl_clock() - start_lsl))
        mm, ss = divmod(elapsed_s, 60)
        pause_tag = "  [PAUSED]" if state["paused"] else ""
        status_label.setText(
            f"SESSION: sub-{participant_id}  ses-{session_num}  |  "
            f"Phase: {state['phase']}  |  Clip: {state['clip']}  |  {mm:02d}:{ss:02d}{pause_tag}"
        )

        for i, ch_name in enumerate(channel_names):
            arr = np.asarray(buffers[i], dtype=np.float64)
            info = evaluate_channel_badge(arr, fs, cfg=cfg)
            bg_hex, tag = badge_colors[info["color"]]
            badge_labels[i].setText(
                f"{ch_name} [{tag}]\n"
                f"RMS:{info['rms_uv']:.1f}µV 50Hz:{info['mains_ratio']:.1f}x\n"
                f"{info['reason']}"
            )
            badge_labels[i].setStyleSheet(
                f"background:{bg_hex}; color:#ffffff; padding:6px; "
                "font-family:Consolas; font-size:11px; font-weight:bold;"
            )

    sig_timer = QtCore.QTimer()
    sig_timer.timeout.connect(_update_signals)
    sig_timer.start(33)  # ~30 fps trace refresh

    poll_timer = QtCore.QTimer()
    poll_timer.timeout.connect(_poll_status_and_badges)
    poll_timer.start(int(round(cfg.monitor_status_poll_s * 1000)))  # 2 Hz (500 ms)

    # Handle SIGTERM / SIGINT cleanly
    def _handle_term(_signum, _frame) -> None:
        QtCore.QTimer.singleShot(0, app.quit)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    # Periodic no-op timer so Python processes SIGTERM/SIGINT while in Qt loop
    sig_pump = QtCore.QTimer()
    sig_pump.timeout.connect(lambda: None)
    sig_pump.start(200)

    window.show()
    exec_fn = getattr(app, "exec", None) or getattr(app, "exec_")
    return int(exec_fn())


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyQtGraph EEG Signal Monitor (Screen 1)")
    parser.add_argument("--sub", default="00", help="Participant ID")
    parser.add_argument("--ses", default="1", help="Session number")
    parser.add_argument("--screen", type=int, default=CONFIG.OPERATOR_SCREEN, help="Monitor index")
    parser.add_argument(
        "--status-file",
        type=Path,
        default=CONFIG.status_file_path,
        help="Shared JSON file written by experiment.py and polled at 2 Hz",
    )
    parser.add_argument(
        "--ready-file",
        type=Path,
        default=None,
        help="Optional JSON path written once LSL inlet is connected",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    return run_signal_monitor(
        participant_id=args.sub,
        session_num=args.ses,
        screen_idx=args.screen,
        status_file=args.status_file,
        ready_file=args.ready_file,
        cfg=CONFIG,
    )


if __name__ == "__main__":
    raise SystemExit(main())
