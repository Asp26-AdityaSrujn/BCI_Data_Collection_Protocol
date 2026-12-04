"""
run_session.py
==============

Purpose:
    Single entry point orchestrating the entire BCI EEG data-collection session
    in exact startup and teardown order:
      1) Participant info GUI (ID, session, age, handedness, cap size)
      2) Pre-session hardware & environment gate (`pre_session.py`)
      3) Create EEG LSL outlet (`lsl_relay.py`)
      4) Launch `signal_monitor.py` subprocess on Screen 1 & wait for inlet ACK
      5) Launch XDF recorder subprocess (`LabRecorderCLI` or `storage.py --record-xdf`)
         & wait for XDF file creation
      6) Start `serial_reader.py` daemon thread & wait for first LSL sample
      7) Create Marker LSL outlet (`lsl_relay.py`)
      8) Run PsychoPy session (`experiment.py`) on Screen 2
      9) On normal exit, abort, `SerialDisconnectError`, or `KeyboardInterrupt`:
         stop serial thread, stop recorder subprocess, run `storage.py`
         post-session validation/BIDS/TorchEEG export, and terminate
         `signal_monitor.py` with `SIGTERM`.

Inputs:
    - CLI flags (`--single-screen`, `--port`, `--sub`, `--ses`, `--collect-arousal`)
    - Participant info dialog inputs
    - `hardware_config.py`, `config.py`, `clips/manifest.csv`

Outputs:
    - Full BIDS + XDF + TorchEEG session folder under `data/sub-{ID}/ses-{N}/`
      (or `~/eeg_emergency_save/` on `StorageWriteError`)

Process:
    Main orchestrator process. Spawns `signal_monitor.py` and the XDF recorder
    as separate OS subprocesses and `serial_reader.py` as a daemon thread.

Hard Constraints:
    - `storage.py` ALWAYS runs in `finally` even if aborted or interrupted.
    - Uses `pylsl.local_clock()` for timing waits, never `time.time()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional, Sequence

from config import (
    CONFIG,
    MARKERS,
    ClipManifestError,
    ExperimentConfig,
    FrameRateMismatchError,
    LSLOutletDropped,
    MonitorNotFoundError,
    SerialDisconnectError,
    StorageWriteError,
)
import hardware_config as hw
from hardware_config import FirmwareNotReadyError
from lsl_relay import LSLRelay, lsl_now, set_default_relay
from pre_session import detect_displays, run_pre_session_gate, show_gate_on_screen1
from serial_reader import SerialEEGReader
from storage import finalize_session_storage


def prompt_participant_info_gui(
    *,
    default_sub: str = "01",
    default_ses: str = "1",
    default_port: Optional[str] = None,
    operator_screen_idx: int = CONFIG.OPERATOR_SCREEN,
) -> Dict[str, Any]:
    """
    Display a clean Tkinter participant setup dialog on Screen 1 to collect
    Participant ID, Session number, Age, Handedness, Cap size, and Serial Port.
    """
    import tkinter as tk
    from tkinter import messagebox

    displays = detect_displays()
    mon = (
        displays[operator_screen_idx]
        if 0 <= operator_screen_idx < len(displays)
        else {"x": 80, "y": 80, "width": 1280, "height": 720}
    )

    result: Dict[str, Any] = {}
    root = tk.Tk()
    root.title("BCI EEG Session Setup")
    w, h = 440, 360
    px = int(mon["x"]) + max(0, (int(mon["width"]) - w) // 2)
    py = int(mon["y"]) + max(0, (int(mon["height"]) - h) // 2)
    root.geometry(f"{w}x{h}+{px}+{py}")
    root.resizable(False, False)

    fields = [
        ("Participant ID:", default_sub),
        ("Session Number:", default_ses),
        ("Age:", "25"),
        ("Handedness (R/L/A):", "R"),
        ("Cap Size (S/M/L):", "M"),
        ("Serial Port:", default_port or hw.SERIAL_PORT or ""),
    ]
    vars_list = []
    for row_i, (label_txt, default_val) in enumerate(fields):
        tk.Label(root, text=label_txt, anchor="w", font=("Segoe UI", 10)).grid(
            row=row_i, column=0, padx=16, pady=8, sticky="w"
        )
        var = tk.StringVar(value=str(default_val))
        tk.Entry(root, textvariable=var, width=24, font=("Segoe UI", 10)).grid(
            row=row_i, column=1, padx=12, pady=8, sticky="ew"
        )
        vars_list.append(var)

    def _submit() -> None:
        sub = vars_list[0].get().strip()
        ses = vars_list[1].get().strip()
        age = vars_list[2].get().strip()
        hand = vars_list[3].get().strip().upper()
        cap = vars_list[4].get().strip().upper()
        port = vars_list[5].get().strip()
        if not sub or not ses:
            messagebox.showerror("Missing Input", "Participant ID and Session are required.")
            return
        result.update(
            {
                "participant_id": sub,
                "session_num": ses,
                "age": age,
                "handedness": hand,
                "cap_size": cap,
                "port": port or None,
            }
        )
        root.destroy()

    def _cancel() -> None:
        root.destroy()

    btn_frame = tk.Frame(root)
    btn_frame.grid(row=len(fields), column=0, columnspan=2, pady=18)
    tk.Button(
        btn_frame, text="Start Pre-Session Gate", command=_submit, bg="#2b8a3e", fg="white", padx=12, pady=5
    ).pack(side="left", padx=8)
    tk.Button(btn_frame, text="Cancel", command=_cancel, padx=12, pady=5).pack(side="left", padx=8)
    root.bind("<Return>", lambda _e: _submit())
    root.protocol("WM_DELETE_WINDOW", _cancel)

    root.mainloop()
    if not result:
        raise KeyboardInterrupt("Session setup cancelled by operator.")
    return result


def _wait_for_file(path: Path, timeout_s: float) -> bool:
    deadline = lsl_now() + float(timeout_s)
    while lsl_now() < deadline:
        if path.is_file() and path.stat().st_size > 0:
            return True
        time.sleep(0.05)
    return False


def _stop_subprocess(proc: Optional[subprocess.Popen[Any]], name: str, timeout_s: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_s)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            print(f"[run_session] Warning: failed to terminate {name} cleanly.", file=sys.stderr)


def _start_recorder_subprocess(xdf_path: Path, cfg: ExperimentConfig) -> subprocess.Popen[Any]:
    """
    Launch `LabRecorderCLI` if installed on PATH, otherwise launch `storage.py
    --record-xdf <xdf_path>` as a separate OS subprocess.
    """
    xdf_path.parent.mkdir(parents=True, exist_ok=True)
    lab_cli = shutil.which("LabRecorderCLI")
    if lab_cli:
        cmd = [
            lab_cli,
            str(xdf_path),
            f'name="{cfg.lsl_eeg_stream_name}"',
            f'name="{cfg.lsl_marker_stream_name}"',
        ]
    else:
        cmd = [
            sys.executable,
            str(cfg.project_root / "storage.py"),
            "--record-xdf",
            str(xdf_path),
        ]
    return subprocess.Popen(cmd)


def run_session(
    *,
    participant_id: Optional[str] = None,
    session_num: Optional[str] = None,
    port: Optional[str] = None,
    single_screen: bool = False,
    collect_arousal: bool = False,
    use_gui: bool = True,
    cfg: ExperimentConfig = CONFIG,
) -> int:
    """
    Execute the complete end-to-end session orchestration sequence (Steps 1–10).
    """
    cfg.apply_single_screen(single_screen)
    if collect_arousal:
        cfg.collect_arousal = True

    # Fail fast if any TODO(hw) constant in hardware_config.py is None
    try:
        hw.validate_hardware_config(require_impedance_cmd=False, require_ready_str=True)
    except FirmwareNotReadyError as exc:
        show_gate_on_screen1(
            "BLOCKED: FirmwareNotReadyError",
            [str(exc)],
            operator_screen_idx=cfg.OPERATOR_SCREEN,
            allow_retry=False,
            allow_override=False,
            use_gui=use_gui,
        )
        print(f"[BLOCKED - FirmwareNotReadyError] {exc}", file=sys.stderr)
        return 2

    # 1. Participant info GUI (or CLI defaults when --no-gui)
    if use_gui and (participant_id is None or session_num is None):
        pinfo = prompt_participant_info_gui(
            default_sub=participant_id or "01",
            default_ses=session_num or "1",
            default_port=port,
            operator_screen_idx=cfg.OPERATOR_SCREEN,
        )
        sub = pinfo["participant_id"]
        ses = pinfo["session_num"]
        resolved_port = pinfo.get("port") or port
    else:
        sub = participant_id or "01"
        ses = session_num or "1"
        resolved_port = port or hw.SERIAL_PORT
        pinfo = {
            "participant_id": sub,
            "session_num": ses,
            "age": "",
            "handedness": "",
            "cap_size": "",
        }

    # 2. Pre-session hardware gate
    try:
        gate_res = run_pre_session_gate(
            participant_id=sub,
            session_num=ses,
            participant_info=pinfo,
            port=resolved_port,
            cfg=cfg,
            use_gui=use_gui,
        )
    except (
        FirmwareNotReadyError,
        MonitorNotFoundError,
        FrameRateMismatchError,
        ClipManifestError,
        SerialDisconnectError,
        StorageWriteError,
    ) as exc:
        print(f"[PRE-SESSION BLOCKED - {type(exc).__name__}] {exc}", file=sys.stderr)
        return 3

    clips_manifest = gate_res["clips"]
    session_dir = cfg.session_dir(sub, ses)
    session_dir.mkdir(parents=True, exist_ok=True)
    xdf_path = session_dir / f"sub-{sub}_ses-{ses}_task-emotion_eeg.xdf"

    monitor_proc: Optional[subprocess.Popen[Any]] = None
    recorder_proc: Optional[subprocess.Popen[Any]] = None
    reader: Optional[SerialEEGReader] = None
    relay: Optional[LSLRelay] = None
    exp_result: Dict[str, Any] = {"clip_records": [], "aborted": False}

    ready_tmp = Path(tempfile.gettempdir()) / f"bci_monitor_ready_{sub}_{ses}.json"
    if ready_tmp.exists():
        ready_tmp.unlink()

    try:
        # 3a. Create EEG LSL outlet before launching signal_monitor so inlet resolves immediately
        relay = LSLRelay(
            channels=hw.DEFAULT_CHANNELS,
            cfg=cfg,
            create_eeg=True,
            create_markers=False,
        )
        set_default_relay(relay)

        # 3b. Launch signal_monitor.py (subprocess, Screen 1) & wait for LSL inlet ACK
        monitor_cmd = [
            sys.executable,
            str(cfg.project_root / "signal_monitor.py"),
            "--sub",
            str(sub),
            "--ses",
            str(ses),
            "--screen",
            str(cfg.OPERATOR_SCREEN),
            "--status-file",
            str(cfg.status_file_path),
            "--ready-file",
            str(ready_tmp),
        ]
        monitor_proc = subprocess.Popen(monitor_cmd)
        if not _wait_for_file(ready_tmp, cfg.monitor_startup_timeout_s):
            raise RuntimeError(
                "signal_monitor.py failed to confirm LSL EEG inlet connection within "
                f"{cfg.monitor_startup_timeout_s} s."
            )

        # 4. Start LabRecorder / XDF recorder subprocess & wait for XDF file creation
        recorder_proc = _start_recorder_subprocess(xdf_path, cfg)
        if not _wait_for_file(xdf_path, cfg.recorder_startup_timeout_s):
            raise StorageWriteError(
                f"XDF recorder did not create '{xdf_path}' within "
                f"{cfg.recorder_startup_timeout_s} s."
            )

        # 5. Start serial_reader.py daemon thread & wait for first LSL sample
        reader = SerialEEGReader(
            eeg_outlet=relay.eeg_outlet,
            port=resolved_port,
            channels=hw.DEFAULT_CHANNELS,
            cfg=cfg,
            on_blink=lambda ts: relay.send_marker(
                MARKERS.BLINK_FLAG, timestamp=ts, note="auto_blink_flag"
            )
            if relay.marker_outlet is not None
            else None,
        )
        reader.start()
        if not reader.wait_for_first_sample(timeout=cfg.lsl_first_sample_timeout_s):
            if reader.last_error is not None:
                raise reader.last_error
            raise SerialDisconnectError(
                f"serial_reader.py pushed no LSL sample within "
                f"{cfg.lsl_first_sample_timeout_s} s."
            )

        # 6. Create Marker LSL outlet
        relay.ensure_marker_outlet()
        if gate_res.get("operator_override"):
            # Marker 999: operator overrode pre-session gate check
            relay.send_marker(MARKERS.HARDWARE_OVERRIDE, note="pre_session_override")

        # 7. Launch PsychoPy experiment on Screen 2
        from experiment import ExperimentSession

        session = ExperimentSession(
            relay=relay,
            clips_manifest=clips_manifest,
            participant_id=sub,
            session_num=ses,
            cfg=cfg,
            serial_error_getter=lambda: reader.last_error if reader is not None else None,
        )
        exp_result = session.run()

    except KeyboardInterrupt:
        print("\n[run_session] KeyboardInterrupt caught — performing clean save...", file=sys.stderr)
        if relay is not None and relay.marker_outlet is not None:
            try:
                # Marker 3: EXP_ABORT on KeyboardInterrupt
                relay.send_marker(MARKERS.EXP_ABORT, note="keyboard_interrupt")
            except Exception:
                pass
    except (SerialDisconnectError, LSLOutletDropped, FrameRateMismatchError) as exc:
        print(f"\n[run_session] Session interrupted ({type(exc).__name__}): {exc}", file=sys.stderr)
        show_gate_on_screen1(
            f"SESSION ERROR: {type(exc).__name__}",
            [str(exc), "", "Closing XDF and saving all collected partial data..."],
            operator_screen_idx=cfg.OPERATOR_SCREEN,
            allow_retry=False,
            allow_override=False,
            use_gui=False,
        )
    finally:
        # 9. Always stop serial thread, stop recorder, and run storage.py
        if reader is not None:
            reader.stop(timeout=2.5)

        _stop_subprocess(recorder_proc, "XDF recorder", timeout_s=6.0)

        marker_log = relay.get_marker_log() if relay is not None else []
        if relay is not None:
            relay.close()
        set_default_relay(None)

        if xdf_path.exists():
            try:
                storage_res = finalize_session_storage(
                    participant_id=sub,
                    session_num=ses,
                    xdf_path=xdf_path,
                    clips_manifest=clips_manifest,
                    marker_log=marker_log,
                    clip_records=exp_result.get("clip_records") or None,
                    channels=hw.DEFAULT_CHANNELS,
                    sample_rate_hz=hw.SAMPLE_RATE_HZ,
                    cfg=cfg,
                )
                print(
                    f"[STORAGE SAVED] dir={storage_res['output_dir']}  "
                    f"eeg_samples={storage_res['n_eeg_samples']}  "
                    f"matched_clips={storage_res['torcheeg']['n_matched_clips']}"
                )
            except StorageWriteError as st_exc:
                print(f"[CRITICAL STORAGE ERROR] {st_exc}", file=sys.stderr)
        else:
            print(f"[STORAGE WARNING] No XDF file found at '{xdf_path}' to package.", file=sys.stderr)

        # 10. Terminate signal_monitor.py via SIGTERM
        _stop_subprocess(monitor_proc, "signal_monitor.py", timeout_s=3.0)
        if ready_tmp.exists():
            try:
                ready_tmp.unlink()
            except Exception:
                pass

    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-entry BCI EEG Data Collection Runner")
    parser.add_argument("--sub", default=None, help="Participant ID (skips GUI prompt if --ses also set)")
    parser.add_argument("--ses", default=None, help="Session number")
    parser.add_argument("--port", default=None, help="ESP32 USB serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument(
        "--single-screen",
        action="store_true",
        help="Override both OPERATOR_SCREEN and STIMULUS_SCREEN to 0 for single-monitor testing.",
    )
    parser.add_argument(
        "--collect-arousal",
        action="store_true",
        help="Enable optional 1-9 arousal slider on the rating screen.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable Tkinter setup/gate dialogs (requires --sub and --ses or defaults).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    return run_session(
        participant_id=args.sub,
        session_num=args.ses,
        port=args.port,
        single_screen=args.single_screen,
        collect_arousal=args.collect_arousal,
        use_gui=not args.no_gui,
        cfg=CONFIG,
    )


if __name__ == "__main__":
    raise SystemExit(main())
