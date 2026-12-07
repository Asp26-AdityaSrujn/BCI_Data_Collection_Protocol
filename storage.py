"""
storage.py
==========

Purpose:
    Handles both live LSL-to-XDF recording (when invoked as a subprocess via
    `--record-xdf` if `LabRecorderCLI` is unavailable) and post-session storage
    assembly:
      1) Validate the recorded `.xdf` file (`pyxdf` or built-in XDF 1.0 parser)
      2) Assemble BIDS-EEG files (`*_task-emotion_events.tsv`, `*_eeg.json`)
      3) Run `label_matcher.process_session_labels()` for `*_labels_matched.csv`
         and `*_labels_all.csv`
      4) Export `torcheeg_export/data.npy`, `labels.npy`, and `subject_info.json`
         for matched clips only (raw unmodified EEG epochs, no filtering)
      5) Handle `StorageWriteError` with automatic `~/eeg_emergency_save/` fallback

Inputs:
    - Recorded XDF file (`sub-{ID}_ses-{N}_task-emotion_eeg.xdf`)
    - Clips manifest (`clips/manifest.csv`), session marker log, and metadata
    - `hardware_config.py`, `config.py`

Outputs:
    - `data/sub-{ID}/ses-{N}/sub-{ID}_ses-{N}_task-emotion_eeg.xdf`
    - `data/sub-{ID}/ses-{N}/sub-{ID}_ses-{N}_task-emotion_events.tsv`
    - `data/sub-{ID}/ses-{N}/sub-{ID}_ses-{N}_eeg.json`
    - `data/sub-{ID}/ses-{N}/sub-{ID}_ses-{N}_labels_matched.csv`
    - `data/sub-{ID}/ses-{N}/sub-{ID}_ses-{N}_labels_all.csv`
    - `data/sub-{ID}/ses-{N}/torcheeg_export/{data.npy, labels.npy, subject_info.json}`

Process:
    - Recorder mode (`--record-xdf`): separate OS subprocess launched by `run_session.py`
    - Post-session mode (`finalize_session_storage`): main process after session
      end, abort, `SerialDisconnectError`, or `KeyboardInterrupt`.

Hard Constraints:
    - Always runs even if the session was aborted (never deletes partial data).
    - No filtering or artifact rejection applied to saved EEG epochs.
    - Uses `pylsl.local_clock()` for LSL recording timestamps, never `time.time()`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import signal
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from config import (
    CONFIG,
    EMOTION_LABEL_TO_INT,
    MARKERS,
    ExperimentConfig,
    StorageWriteError,
)
import hardware_config as hw
from emotion_config import (
    COARSE_LABEL_INDEX,
    FINE_LABEL_INDEX,
    resolve_coarse_label,
)
from gestures import GESTURE_BY_CUE_MARKER, GESTURE_SPECS
from label_matcher import SUBJECT_MAP, process_session_labels

try:
    import pylsl  # type: ignore
except ImportError:  # pragma: no cover
    pylsl = None  # type: ignore

try:
    import pyxdf  # type: ignore
except ImportError:
    pyxdf = None  # type: ignore


# =============================================================================
# XDF 1.0 BINARY WRITER (SUBPROCESS RECORDER FALLBACK WHEN LABRECORDER ABSENT)
# =============================================================================

_XDF_MAGIC = b"XDF:"
_TAG_FILE_HEADER = 1
_TAG_STREAM_HEADER = 2
_TAG_SAMPLES = 3
_TAG_CLOCK_OFFSET = 4
_TAG_STREAM_FOOTER = 6


def _write_varlen_int(fh: Any, value: int) -> None:
    if value < 256:
        fh.write(b"\x01")
        fh.write(struct.pack("<B", value))
    elif value < (1 << 32):
        fh.write(b"\x04")
        fh.write(struct.pack("<I", value))
    else:
        fh.write(b"\x08")
        fh.write(struct.pack("<Q", value))


def _write_xdf_chunk(fh: Any, tag: int, payload: bytes) -> None:
    chunk_len = 2 + len(payload)  # 2-byte uint16 tag + payload
    _write_varlen_int(fh, chunk_len)
    fh.write(struct.pack("<H", tag))
    fh.write(payload)


def _read_varlen_int(fh: Any) -> Optional[int]:
    nbytes_raw = fh.read(1)
    if not nbytes_raw:
        return None
    nbytes = nbytes_raw[0]
    raw = fh.read(nbytes)
    if len(raw) != nbytes:
        return None
    if nbytes == 1:
        return struct.unpack("<B", raw)[0]
    if nbytes == 4:
        return struct.unpack("<I", raw)[0]
    if nbytes == 8:
        return struct.unpack("<Q", raw)[0]
    raise ValueError(f"Unsupported XDF varlen width: {nbytes}")


def record_lsl_to_xdf(
    xdf_path: Path,
    *,
    stream_names: Sequence[str] = (
        CONFIG.lsl_eeg_stream_name,
        CONFIG.lsl_marker_stream_name,
    ),
    resolve_timeout_s: float = 15.0,
) -> int:
    """
    Subscribe to LSL streams (`BCI_EEG`, `BCI_Markers`) and write a standard
    XDF 1.0 file continuously until `SIGTERM` / `SIGINT`.

    Writes the XDF FileHeader immediately so `run_session.py` detects XDF file
    creation before starting `serial_reader.py` and `experiment.py`.
    """
    if pylsl is None:
        raise RuntimeError("pylsl is required to record LSL streams to XDF.")

    xdf_path.parent.mkdir(parents=True, exist_ok=True)
    stop_requested = {"flag": False}

    def _on_signal(_signum, _frame) -> None:
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    inlets: Dict[int, Dict[str, Any]] = {}
    seen_uids: set[str] = set()
    next_stream_id = 1

    with xdf_path.open("wb") as fh:
        fh.write(_XDF_MAGIC)
        file_hdr_xml = (
            '<?xml version="1.0"?><info><version>1.0</version></info>'
        ).encode("utf-8")
        _write_xdf_chunk(fh, _TAG_FILE_HEADER, file_hdr_xml)
        fh.flush()
        print(f"XDF_FILE_CREATED:{xdf_path}", flush=True)

        last_resolve_lsl = -10.0
        last_offset_lsl = -10.0

        while not stop_requested["flag"]:
            now_lsl = float(pylsl.local_clock())

            # Discover any requested LSL streams that come online (EEG / Markers)
            if (now_lsl - last_resolve_lsl) >= 0.25 and len(seen_uids) < len(stream_names):
                last_resolve_lsl = now_lsl
                for sname in stream_names:
                    found = pylsl.resolve_byprop("name", sname, 1, timeout=0.05)
                    for info in found:
                        uid = str(info.uid())
                        if uid in seen_uids:
                            continue
                        seen_uids.add(uid)
                        sid = next_stream_id
                        next_stream_id += 1
                        inlet = pylsl.StreamInlet(info, max_buflen=60, recover=True)
                        full_info = inlet.info()
                        xml_bytes = str(full_info.as_xml()).encode("utf-8")
                        _write_xdf_chunk(
                            fh, _TAG_STREAM_HEADER, struct.pack("<I", sid) + xml_bytes
                        )
                        ch_fmt = int(full_info.channel_format())
                        ch_count = int(full_info.channel_count())
                        inlets[sid] = {
                            "inlet": inlet,
                            "name": sname,
                            "type": str(full_info.type()),
                            "channel_count": ch_count,
                            "channel_format": ch_fmt,
                            "sample_count": 0,
                            "first_ts": None,
                            "last_ts": None,
                        }
                fh.flush()

            # Periodically write ClockOffset chunks every 5 s
            if inlets and (now_lsl - last_offset_lsl) >= 5.0:
                last_offset_lsl = now_lsl
                for sid, meta in inlets.items():
                    try:
                        offset = float(meta["inlet"].time_correction(timeout=0.05))
                        coll_time = float(pylsl.local_clock())
                        _write_xdf_chunk(
                            fh,
                            _TAG_CLOCK_OFFSET,
                            struct.pack("<Idd", sid, coll_time, offset),
                        )
                    except Exception:
                        pass

            # Drain samples from all active inlets
            any_data = False
            for sid, meta in inlets.items():
                samples, timestamps = meta["inlet"].pull_chunk(
                    timeout=0.01, max_samples=256
                )
                if not samples:
                    continue
                any_data = True
                n_samp = len(samples)
                buf = bytearray()
                buf.extend(struct.pack("<I", sid))
                # Write sample count (varlen int)
                if n_samp < 256:
                    buf.append(1)
                    buf.extend(struct.pack("<B", n_samp))
                else:
                    buf.append(4)
                    buf.extend(struct.pack("<I", n_samp))

                is_int = meta["channel_format"] in (
                    pylsl.cf_int32,
                    pylsl.cf_int16,
                    pylsl.cf_int8,
                )
                pack_fmt = "<i" if is_int else "<f"

                for row, ts in zip(samples, timestamps):
                    ts_f = float(ts)
                    if meta["first_ts"] is None:
                        meta["first_ts"] = ts_f
                    meta["last_ts"] = ts_f
                    meta["sample_count"] += 1
                    # Timestamp byte=8 + double timestamp (8 bytes)
                    buf.append(8)
                    buf.extend(struct.pack("<d", ts_f))
                    for val in row[: meta["channel_count"]]:
                        buf.extend(struct.pack(pack_fmt, int(val) if is_int else float(val)))

                _write_xdf_chunk(fh, _TAG_SAMPLES, bytes(buf))

            if any_data:
                fh.flush()

        # Final drain + StreamFooter chunks on clean exit / SIGTERM
        for sid, meta in inlets.items():
            samples, timestamps = meta["inlet"].pull_chunk(timeout=0.05, max_samples=512)
            if samples:
                buf = bytearray()
                buf.extend(struct.pack("<I", sid))
                n_samp = len(samples)
                if n_samp < 256:
                    buf.append(1)
                    buf.extend(struct.pack("<B", n_samp))
                else:
                    buf.append(4)
                    buf.extend(struct.pack("<I", n_samp))
                is_int = meta["channel_format"] in (
                    pylsl.cf_int32,
                    pylsl.cf_int16,
                    pylsl.cf_int8,
                )
                pack_fmt = "<i" if is_int else "<f"
                for row, ts in zip(samples, timestamps):
                    ts_f = float(ts)
                    if meta["first_ts"] is None:
                        meta["first_ts"] = ts_f
                    meta["last_ts"] = ts_f
                    meta["sample_count"] += 1
                    buf.append(8)
                    buf.extend(struct.pack("<d", ts_f))
                    for val in row[: meta["channel_count"]]:
                        buf.extend(struct.pack(pack_fmt, int(val) if is_int else float(val)))
                _write_xdf_chunk(fh, _TAG_SAMPLES, bytes(buf))

            first_ts = float(meta["first_ts"] or 0.0)
            last_ts = float(meta["last_ts"] or first_ts)
            footer_xml = (
                f'<?xml version="1.0"?><info>'
                f"<first_timestamp>{first_ts}</first_timestamp>"
                f"<last_timestamp>{last_ts}</last_timestamp>"
                f"<sample_count>{meta['sample_count']}</sample_count>"
                f"<clock_offsets/></info>"
            ).encode("utf-8")
            _write_xdf_chunk(
                fh, _TAG_STREAM_FOOTER, struct.pack("<I", sid) + footer_xml
            )
        fh.flush()

    return 0


# =============================================================================
# XDF READER & VALIDATOR (pyxdf + PURE-PYTHON FALLBACK)
# =============================================================================


def _load_xdf_builtin(xdf_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Minimal pure-Python XDF 1.0 reader fallback used when `pyxdf` is not
    installed in the environment.
    """
    streams: Dict[int, Dict[str, Any]] = {}
    header_info: Dict[str, Any] = {}

    with xdf_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != _XDF_MAGIC:
            raise ValueError(f"Invalid XDF file '{xdf_path}' (bad magic {magic!r}).")

        while True:
            chunk_len = _read_varlen_int(fh)
            if chunk_len is None:
                break
            tag_bytes = fh.read(2)
            if len(tag_bytes) < 2:
                break
            tag = struct.unpack("<H", tag_bytes)[0]
            payload = fh.read(chunk_len - 2)
            if len(payload) < (chunk_len - 2):
                break

            if tag == _TAG_FILE_HEADER:
                header_info["xml"] = payload.decode("utf-8", errors="replace")
            elif tag == _TAG_STREAM_HEADER:
                sid = struct.unpack("<I", payload[:4])[0]
                xml_str = payload[4:].decode("utf-8", errors="replace")
                root = ET.fromstring(xml_str)
                name = root.findtext("name") or f"Stream{sid}"
                stype = root.findtext("type") or ""
                ch_count = int(root.findtext("channel_count") or 1)
                srate = float(root.findtext("nominal_srate") or 0.0)
                cfmt = (root.findtext("channel_format") or "float32").lower()
                streams[sid] = {
                    "info": {
                        "name": [name],
                        "type": [stype],
                        "channel_count": [str(ch_count)],
                        "nominal_srate": [str(srate)],
                        "channel_format": [cfmt],
                        "stream_id": sid,
                    },
                    "_samples": [],
                    "_timestamps": [],
                    "_ch_count": ch_count,
                    "_cfmt": cfmt,
                }
            elif tag == _TAG_SAMPLES:
                pos = 0
                sid = struct.unpack("<I", payload[pos:pos + 4])[0]
                pos += 4
                nlen = payload[pos]
                pos += 1
                if nlen == 1:
                    n_samp = payload[pos]
                elif nlen == 4:
                    n_samp = struct.unpack("<I", payload[pos:pos + 4])[0]
                else:
                    n_samp = struct.unpack("<Q", payload[pos:pos + 8])[0]
                pos += nlen

                st = streams.get(sid)
                if st is None:
                    continue
                ch_count = st["_ch_count"]
                cfmt = st["_cfmt"]
                fmt_char = "i" if "int" in cfmt else ("d" if "double" in cfmt else "f")
                samp_fmt = "<" + fmt_char * ch_count
                samp_size = struct.calcsize(samp_fmt)

                last_ts = st["_timestamps"][-1] if st["_timestamps"] else 0.0
                srate = float(st["info"]["nominal_srate"][0])
                for _ in range(n_samp):
                    ts_flag = payload[pos]
                    pos += 1
                    if ts_flag == 8:
                        ts_val = struct.unpack("<d", payload[pos:pos + 8])[0]
                        pos += 8
                    elif ts_flag == 0:
                        ts_val = last_ts + (1.0 / srate if srate > 0 else 0.0)
                    else:
                        ts_val = last_ts
                    last_ts = ts_val
                    vals = struct.unpack(samp_fmt, payload[pos:pos + samp_size])
                    pos += samp_size
                    st["_timestamps"].append(ts_val)
                    st["_samples"].append(list(vals))

    out_streams: List[Dict[str, Any]] = []
    for st in streams.values():
        cfmt = st["_cfmt"]
        dtype = np.int32 if "int" in cfmt else np.float32
        ts_arr = np.asarray(st["_timestamps"], dtype=np.float64)
        ts_arr = np.nan_to_num(ts_arr, nan=0.0)
        data_arr = (
            np.asarray(st["_samples"], dtype=dtype)
            if st["_samples"]
            else np.empty((0, st["_ch_count"]), dtype=dtype)
        )
        out_streams.append(
            {
                "info": st["info"],
                "time_series": data_arr,
                "time_stamps": ts_arr,
            }
        )
    return out_streams, header_info


def load_and_validate_xdf(xdf_path: Path) -> Dict[str, Any]:
    """
    Load an XDF file via `pyxdf` (or built-in XDF 1.0 fallback) and verify
    that it exists, parses cleanly, and summarizes EEG + Marker streams.
    """
    if not xdf_path.is_file() or xdf_path.stat().st_size < 16:
        raise StorageWriteError(f"XDF file missing or empty: '{xdf_path}'")

    if pyxdf is not None:
        streams, header = pyxdf.load_xdf(str(xdf_path))
    else:
        streams, header = _load_xdf_builtin(xdf_path)

    eeg_stream = next(
        (s for s in streams if (s.get("info", {}).get("type") or [""])[0] == "EEG"),
        None,
    )
    marker_stream = next(
        (s for s in streams if (s.get("info", {}).get("type") or [""])[0] == "Markers"),
        None,
    )

    n_eeg = int(len(eeg_stream["time_stamps"])) if eeg_stream is not None else 0
    n_markers = int(len(marker_stream["time_stamps"])) if marker_stream is not None else 0

    return {
        "valid": True,
        "streams": streams,
        "header": header,
        "eeg_stream": eeg_stream,
        "marker_stream": marker_stream,
        "n_eeg_samples": n_eeg,
        "n_markers": n_markers,
    }


# =============================================================================
# BIDS-EEG EXPORTS (`*_events.tsv`, `*_eeg.json`)
# =============================================================================


def _marker_code_to_trial_type(code: int) -> str:
    if code == MARKERS.EXP_START:
        return "EXP_START"
    if code == MARKERS.EXP_END:
        return "EXP_END"
    if code == MARKERS.EXP_ABORT:
        return "EXP_ABORT"
    if code == MARKERS.BASELINE_EO_START:
        return "BASELINE_EO_START"
    if code == MARKERS.BASELINE_EO_END:
        return "BASELINE_EO_END"
    if code == MARKERS.BASELINE_EC_START:
        return "BASELINE_EC_START"
    if code == MARKERS.BASELINE_EC_END:
        return "BASELINE_EC_END"
    if code == MARKERS.BASELINE2_EO_START:
        return "BASELINE2_EO_START"
    if code == MARKERS.BASELINE2_EO_END:
        return "BASELINE2_EO_END"
    if code == MARKERS.SACCADE_BLOCK_START:
        return "SACCADE_BLOCK_START"
    if code == MARKERS.SACCADE_CENTER:
        return "SACCADE_CENTER"
    if code == MARKERS.SACCADE_LEFT:
        return "SACCADE_LEFT"
    if code == MARKERS.SACCADE_RIGHT:
        return "SACCADE_RIGHT"
    if code == MARKERS.SACCADE_BLOCK_END:
        return "SACCADE_BLOCK_END"
    if code == MARKERS.REST_START:
        return "REST_START"
    if code == MARKERS.REST_END:
        return "REST_END"
    if MARKERS.CLIP_START_BASE <= code < MARKERS.CLIP_END_BASE:
        return "CLIP_START"
    if MARKERS.CLIP_END_BASE <= code < MARKERS.RATING_START:
        return "CLIP_END"
    if code == MARKERS.RATING_START:
        return "RATING_START"
    if code in SUBJECT_MAP:
        return "RATING"
    if code == MARKERS.MATH_START:
        return "MATH_START"
    if code == MARKERS.MATH_END:
        return "MATH_END"
    if (code & 0xFFF) == MARKERS.MATH_TRIAL_ONSET:
        return "MATH_TRIAL_ONSET"
    if (code & 0xFFF) == MARKERS.MATH_RESPONSE:
        return "MATH_RESPONSE"
    if code == MARKERS.BLINK_FLAG:
        return "BLINK_FLAG"
    if code == MARKERS.PAUSE_START:
        return "PAUSE_START"
    if code == MARKERS.PAUSE_END:
        return "PAUSE_END"
    if code == MARKERS.GESTURE_BLOCK_START:
        return "GESTURE_BLOCK_START"
    if code == MARKERS.GESTURE_BLOCK_END:
        return "GESTURE_BLOCK_END"
    if code in GESTURE_BY_CUE_MARKER:
        return f"GESTURE_CUE_{GESTURE_BY_CUE_MARKER[code].name}"
    for gspec in GESTURE_SPECS:
        if code == gspec.rest_marker:
            return f"GESTURE_REST_{gspec.name}"
    base = code & 0xFFF
    if base == MARKERS.ATTENTION_BLOCK_START:
        return "ATTENTION_BLOCK_START"
    if base == MARKERS.ATTENTION_BLOCK_END:
        return "ATTENTION_BLOCK_END"
    if base == MARKERS.NBACK_TRIAL_ONSET:
        return "NBACK_TRIAL_ONSET"
    if base == MARKERS.NBACK_RESPONSE:
        return "NBACK_RESPONSE"
    if code == MARKERS.NBACK_REST_START:
        return "NBACK_REST_START"
    if code == MARKERS.NBACK_REST_END:
        return "NBACK_REST_END"
    if code == MARKERS.HARDWARE_OVERRIDE:
        return "HARDWARE_OVERRIDE"
    return f"MARKER_{code}"


def write_bids_events_tsv(
    out_path: Path,
    marker_events: Sequence[Dict[str, Any]],
    all_clip_rows: Sequence[Dict[str, Any]],
    clips_manifest: Sequence[Dict[str, Any]],
    t0_lsl: float,
) -> Path:
    """
    Write BIDS-compliant `sub-{ID}_ses-{N}_task-emotion_events.tsv`.
    """
    manifest_by_idx = {int(c["clip_index"]): c for c in clips_manifest}
    clip_row_by_idx = {int(r["clip_index"]): r for r in all_clip_rows}

    columns = [
        "onset",
        "duration",
        "trial_type",
        "value",
        "stim_file",
        "subject_label",
        "researcher_label",
        "label_match",
    ]
    sorted_events = sorted(marker_events, key=lambda e: float(e.get("timestamp_lsl", 0.0)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        active_clip_idx: Optional[int] = None

        for ev in sorted_events:
            code = int(ev["code"])
            ts = float(ev["timestamp_lsl"])
            onset = round(max(0.0, ts - t0_lsl), 6)
            ttype = _marker_code_to_trial_type(code)
            stim_file = ""
            subj_lbl = ""
            res_lbl = ""
            lbl_match = ""

            if MARKERS.CLIP_START_BASE <= code < MARKERS.CLIP_END_BASE:
                active_clip_idx = code - MARKERS.CLIP_START_BASE
                stim_file = manifest_by_idx.get(active_clip_idx, {}).get("filename", "")
            elif MARKERS.CLIP_END_BASE <= code < MARKERS.RATING_START:
                cidx = code - MARKERS.CLIP_END_BASE
                stim_file = manifest_by_idx.get(cidx, {}).get("filename", "")
            elif code in SUBJECT_MAP and active_clip_idx is not None:
                crow = clip_row_by_idx.get(active_clip_idx, {})
                stim_file = crow.get("filename", "")
                subj_lbl = SUBJECT_MAP[code]
                res_lbl = crow.get("researcher_label", "")
                lbl_match = str(bool(crow.get("label_match", False))).lower()

            writer.writerow(
                {
                    "onset": onset,
                    "duration": float(ev.get("duration", 0.0)),
                    "trial_type": ttype,
                    "value": code,
                    "stim_file": stim_file,
                    "subject_label": subj_lbl,
                    "researcher_label": res_lbl,
                    "label_match": lbl_match,
                }
            )
    return out_path


def write_bids_eeg_sidecar(
    out_path: Path,
    *,
    channels: Sequence[str],
    sample_rate_hz: float,
    recording_duration_s: float,
    cfg: ExperimentConfig = CONFIG,
) -> Path:
    """
    Write BIDS-EEG sidecar `sub-{ID}_ses-{N}_eeg.json` (Pernet et al., 2019).
    """
    eog_count = sum(1 for ch in channels if ch in cfg.eog_channels)
    sidecar = {
        "TaskName": "emotion",
        "TaskDescription": (
            "SEED-inspired passive emotion film induction, saccade calibration, "
            "and mathematical reasoning baseline."
        ),
        "SamplingFrequency": float(sample_rate_hz),
        "PowerLineFrequency": float(cfg.mains_freq_hz),
        "EEGReference": hw.REFERENCE_ELECTRODE,
        "EEGChannelCount": len(channels),
        "EOGChannelCount": eog_count,
        "EEGChannelNames": list(channels),
        "Manufacturer": hw.HARDWARE_MANUFACTURER,
        "ManufacturersModelName": f"{hw.AFE_MODEL} + {hw.MCU_MODEL}",
        "HardwareFilters": {
            "AnalogBandpassFilter": {
                "LowCutoffHz": hw.AFE_BANDPASS_LOW_HZ,
                "HighCutoffHz": hw.AFE_BANDPASS_HIGH_HZ,
            }
        },
        "SoftwareFilters": "n/a",
        "RecordingType": "continuous",
        "RecordingDuration": round(float(recording_duration_s), 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return out_path


# =============================================================================
# TORCHEEG EXPORT (MATCHED CLIPS ONLY, UNMODIFIED RAW EPOCHS)
# =============================================================================


def export_torcheeg(
    *,
    eeg_stream: Optional[Dict[str, Any]],
    matched_rows: Sequence[Dict[str, Any]],
    out_dir: Path,
    participant_id: str,
    session_num: str | int,
    channels: Sequence[str],
    sample_rate_hz: float,
    samples_per_clip: Optional[int] = CONFIG.torcheeg_samples_per_clip,
) -> Dict[str, Any]:
    """
    Slice raw unmodified EEG segments for matched clips only and write:
      - `torcheeg_export/data.npy`   shape `(n_matched_clips, n_samples_per_clip, n_channels)`
      - `torcheeg_export/labels.npy` shape `(n_matched_clips,)` (0=neutral, 1=pos, 2=neg)
      - `torcheeg_export/subject_info.json`
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_channels = len(channels)

    raw_segments: List[np.ndarray] = []
    label_ints: List[int] = []
    exported_clips: List[Dict[str, Any]] = []

    if eeg_stream is not None and len(eeg_stream.get("time_stamps", [])) > 0:
        eeg_ts = np.asarray(eeg_stream["time_stamps"], dtype=np.float64)
        eeg_data = np.asarray(eeg_stream["time_series"], dtype=np.float32)

        for row in matched_rows:
            onset = row.get("onset_lsl")
            offset = row.get("offset_lsl")
            if onset in ("", None) or offset in ("", None):
                continue
            t_start = float(onset)
            t_end = float(offset)
            i0 = int(np.searchsorted(eeg_ts, t_start, side="left"))
            i1 = int(np.searchsorted(eeg_ts, t_end, side="right"))
            seg = eeg_data[i0:i1, :n_channels]
            if len(seg) == 0:
                continue
            raw_segments.append(seg)
            label_ints.append(EMOTION_LABEL_TO_INT[row["researcher_label"]])
            exported_clips.append(
                {
                    "clip_index": int(row["clip_index"]),
                    "filename": row["filename"],
                    "label_str": row["researcher_label"],
                    "label_int": EMOTION_LABEL_TO_INT[row["researcher_label"]],
                    "raw_sample_count": int(len(seg)),
                }
            )

    if raw_segments:
        target_len = (
            int(samples_per_clip)
            if samples_per_clip is not None
            else min(len(seg) for seg in raw_segments)
        )
        uniform = np.zeros((len(raw_segments), target_len, n_channels), dtype=np.float32)
        for idx, seg in enumerate(raw_segments):
            take = min(len(seg), target_len)
            uniform[idx, :take, :] = seg[:take, :]
        labels_arr = np.asarray(label_ints, dtype=np.int64)
    else:
        target_len = int(samples_per_clip or 0)
        uniform = np.zeros((0, target_len, n_channels), dtype=np.float32)
        labels_arr = np.zeros((0,), dtype=np.int64)

    data_path = out_dir / "data.npy"
    labels_path = out_dir / "labels.npy"
    info_path = out_dir / "subject_info.json"

    np.save(data_path, uniform)
    np.save(labels_path, labels_arr)
    info_payload = {
        "participant_id": str(participant_id),
        "session_num": str(session_num),
        "channels": list(channels),
        "sample_rate_hz": float(sample_rate_hz),
        "label_mapping": EMOTION_LABEL_TO_INT,
        "shape": list(uniform.shape),
        "n_matched_clips": int(uniform.shape[0]),
        "n_samples_per_clip": int(target_len),
        "n_channels": int(n_channels),
        "clips": exported_clips,
    }
    info_path.write_text(json.dumps(info_payload, indent=2), encoding="utf-8")

    return {
        "data_path": data_path,
        "labels_path": labels_path,
        "subject_info_path": info_path,
        "shape": tuple(uniform.shape),
        "n_matched_clips": int(uniform.shape[0]),
    }


def export_torcheeg_emotion(
    *,
    eeg_stream: Optional[Dict[str, Any]],
    matched_rows: Sequence[Dict[str, Any]],
    out_dir: Path,
    participant_id: str,
    session_num: str | int,
    channels: Sequence[str],
    sample_rate_hz: float,
    samples_per_clip: Optional[int] = CONFIG.torcheeg_samples_per_clip,
) -> Dict[str, Any]:
    """
    Export matched emotion epochs to `torcheeg_export/emotion/`:
      - `data.npy`          shape `(n_matched, n_samples, n_channels)`
      - `labels_coarse.npy` shape `(n_matched,)` values `0/1/2`
      - `labels_fine.npy`   shape `(n_matched,)` values `0..8` (`-1` if legacy 3-class)
      - `subject_info.json`
    """
    emotion_dir = out_dir / "emotion"
    emotion_dir.mkdir(parents=True, exist_ok=True)
    n_channels = len(channels)

    raw_segments: List[np.ndarray] = []
    coarse_ints: List[int] = []
    fine_ints: List[int] = []
    exported_clips: List[Dict[str, Any]] = []

    if eeg_stream is not None and len(eeg_stream.get("time_stamps", [])) > 0:
        eeg_ts = np.asarray(eeg_stream["time_stamps"], dtype=np.float64)
        eeg_data = np.asarray(eeg_stream["time_series"], dtype=np.float32)

        for row in matched_rows:
            onset = row.get("onset_lsl")
            offset = row.get("offset_lsl")
            if onset in ("", None) or offset in ("", None):
                continue
            i0 = int(np.searchsorted(eeg_ts, float(onset), side="left"))
            i1 = int(np.searchsorted(eeg_ts, float(offset), side="right"))
            seg = eeg_data[i0:i1, :n_channels]
            if len(seg) == 0:
                continue

            c_lbl = (row.get("researcher_label_coarse") or resolve_coarse_label(row.get("researcher_label")) or "neutral").lower()
            f_lbl = (row.get("researcher_label_fine") or "").lower()
            c_int = COARSE_LABEL_INDEX.get(c_lbl, 0)
            f_int = FINE_LABEL_INDEX.get(f_lbl, -1)

            raw_segments.append(seg)
            coarse_ints.append(c_int)
            fine_ints.append(f_int)
            exported_clips.append(
                {
                    "clip_index": int(row["clip_index"]),
                    "filename": row["filename"],
                    "coarse_label": c_lbl,
                    "fine_label": f_lbl,
                    "coarse_int": c_int,
                    "fine_int": f_int,
                    "raw_sample_count": int(len(seg)),
                }
            )

    if raw_segments:
        target_len = (
            int(samples_per_clip)
            if samples_per_clip is not None
            else min(len(seg) for seg in raw_segments)
        )
        uniform = np.zeros((len(raw_segments), target_len, n_channels), dtype=np.float32)
        for idx, seg in enumerate(raw_segments):
            take = min(len(seg), target_len)
            uniform[idx, :take, :] = seg[:take, :]
        coarse_arr = np.asarray(coarse_ints, dtype=np.int64)
        fine_arr = np.asarray(fine_ints, dtype=np.int64)
    else:
        target_len = int(samples_per_clip or 0)
        uniform = np.zeros((0, target_len, n_channels), dtype=np.float32)
        coarse_arr = np.zeros((0,), dtype=np.int64)
        fine_arr = np.zeros((0,), dtype=np.int64)

    np.save(emotion_dir / "data.npy", uniform)
    np.save(emotion_dir / "labels_coarse.npy", coarse_arr)
    np.save(emotion_dir / "labels_fine.npy", fine_arr)
    (emotion_dir / "subject_info.json").write_text(
        json.dumps(
            {
                "participant_id": str(participant_id),
                "session_num": str(session_num),
                "channels": list(channels),
                "sample_rate_hz": float(sample_rate_hz),
                "coarse_mapping": COARSE_LABEL_INDEX,
                "fine_mapping": FINE_LABEL_INDEX,
                "shape": list(uniform.shape),
                "clips": exported_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "emotion_dir": emotion_dir,
        "shape": tuple(uniform.shape),
        "n_matched": int(uniform.shape[0]),
    }


def export_torcheeg_gestures(
    *,
    eeg_stream: Optional[Dict[str, Any]],
    marker_events: Sequence[Dict[str, Any]],
    out_dir: Path,
    channels: Sequence[str],
    sample_rate_hz: float,
    action_s: float = CONFIG.gesture_action_s,
) -> Dict[str, Any]:
    """
    Export raw gesture epochs to `torcheeg_export/gestures/<gesture_name>/`:
      - `data.npy`   shape `(n_trials, n_samples_per_action_window, n_channels)`
      - `labels.npy` shape `(n_trials,)` — all same value, gesture index `0..7`
    """
    gestures_root = out_dir / "gestures"
    gestures_root.mkdir(parents=True, exist_ok=True)
    n_channels = len(channels)
    target_len = max(1, int(round(float(action_s) * float(sample_rate_hz))))

    sorted_events = sorted(marker_events, key=lambda e: float(e.get("timestamp_lsl", 0.0)))
    trials_by_name: Dict[str, List[Tuple[float, float]]] = {s.name: [] for s in GESTURE_SPECS}

    active_spec = None
    active_cue_ts: Optional[float] = None
    for ev in sorted_events:
        code = int(ev["code"])
        ts = float(ev["timestamp_lsl"])
        if code in GESTURE_BY_CUE_MARKER:
            active_spec = GESTURE_BY_CUE_MARKER[code]
            active_cue_ts = ts
        elif active_spec is not None and active_cue_ts is not None and code == active_spec.rest_marker:
            trials_by_name[active_spec.name].append((active_cue_ts, ts))
            active_spec = None
            active_cue_ts = None

    has_eeg = eeg_stream is not None and len(eeg_stream.get("time_stamps", [])) > 0
    eeg_ts = np.asarray(eeg_stream["time_stamps"], dtype=np.float64) if has_eeg else np.zeros((0,), dtype=np.float64)
    eeg_data = np.asarray(eeg_stream["time_series"], dtype=np.float32) if has_eeg else np.zeros((0, n_channels), dtype=np.float32)

    summary: Dict[str, int] = {}
    for spec in GESTURE_SPECS:
        g_dir = gestures_root / spec.name
        g_dir.mkdir(parents=True, exist_ok=True)
        windows = trials_by_name[spec.name]
        epochs: List[np.ndarray] = []
        if has_eeg:
            for t0, t1 in windows:
                i0 = int(np.searchsorted(eeg_ts, t0, side="left"))
                i1 = int(np.searchsorted(eeg_ts, min(t1, t0 + float(action_s)), side="right"))
                seg = eeg_data[i0:i1, :n_channels]
                if len(seg) == 0:
                    continue
                buf = np.zeros((target_len, n_channels), dtype=np.float32)
                take = min(len(seg), target_len)
                buf[:take, :] = seg[:take, :]
                epochs.append(buf)
        data_arr = (
            np.stack(epochs, axis=0)
            if epochs
            else np.zeros((0, target_len, n_channels), dtype=np.float32)
        )
        labels_arr = np.full((data_arr.shape[0],), spec.index, dtype=np.int64)
        np.save(g_dir / "data.npy", data_arr)
        np.save(g_dir / "labels.npy", labels_arr)
        summary[spec.name] = int(data_arr.shape[0])

    return {"gestures_dir": gestures_root, "counts": summary}


def export_torcheeg_attention(
    *,
    eeg_stream: Optional[Dict[str, Any]],
    marker_events: Sequence[Dict[str, Any]],
    out_dir: Path,
    channels: Sequence[str],
    sample_rate_hz: float,
    trial_duration_s: float = (CONFIG.nback_stim_on_ms + CONFIG.nback_isi_ms) / 1000.0,
) -> Dict[str, Any]:
    """
    Export raw N-back attention epochs to `torcheeg_export/attention/`:
      - `data.npy`   shape `(n_total_trials, n_samples_per_trial, n_channels)`
      - `labels.npy` shape `(n_total_trials,)` — values `0, 1, 2` (N level)
    """
    attn_dir = out_dir / "attention"
    attn_dir.mkdir(parents=True, exist_ok=True)
    n_channels = len(channels)
    target_len = max(1, int(round(float(trial_duration_s) * float(sample_rate_hz))))

    has_eeg = eeg_stream is not None and len(eeg_stream.get("time_stamps", [])) > 0
    eeg_ts = np.asarray(eeg_stream["time_stamps"], dtype=np.float64) if has_eeg else np.zeros((0,), dtype=np.float64)
    eeg_data = np.asarray(eeg_stream["time_series"], dtype=np.float32) if has_eeg else np.zeros((0, n_channels), dtype=np.float32)

    epochs: List[np.ndarray] = []
    n_levels: List[int] = []
    for ev in sorted(marker_events, key=lambda e: float(e.get("timestamp_lsl", 0.0))):
        code = int(ev["code"])
        if (code & 0xFFF) == MARKERS.NBACK_TRIAL_ONSET and has_eeg:
            n_level = (code >> 16) & 0xFF
            t0 = float(ev["timestamp_lsl"])
            t1 = t0 + float(trial_duration_s)
            i0 = int(np.searchsorted(eeg_ts, t0, side="left"))
            i1 = int(np.searchsorted(eeg_ts, t1, side="right"))
            seg = eeg_data[i0:i1, :n_channels]
            if len(seg) == 0:
                continue
            buf = np.zeros((target_len, n_channels), dtype=np.float32)
            take = min(len(seg), target_len)
            buf[:take, :] = seg[:take, :]
            epochs.append(buf)
            n_levels.append(int(n_level))

    data_arr = (
        np.stack(epochs, axis=0)
        if epochs
        else np.zeros((0, target_len, n_channels), dtype=np.float32)
    )
    labels_arr = np.asarray(n_levels, dtype=np.int64)
    np.save(attn_dir / "data.npy", data_arr)
    np.save(attn_dir / "labels.npy", labels_arr)
    return {
        "attention_dir": attn_dir,
        "shape": tuple(data_arr.shape),
        "n_trials": int(data_arr.shape[0]),
    }


# =============================================================================
# FULL POST-SESSION PACKAGING WITH EMERGENCY SAVE FALLBACK
# =============================================================================


def _markers_from_xdf_stream(marker_stream: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if marker_stream is None:
        return []
    ts_arr = marker_stream.get("time_stamps", [])
    series = marker_stream.get("time_series", [])
    events: List[Dict[str, Any]] = []
    for row, ts in zip(series, ts_arr):
        val = row[0] if isinstance(row, (list, tuple, np.ndarray)) else row
        events.append({"code": int(val), "timestamp_lsl": float(ts)})
    return events


def finalize_session_storage(
    *,
    participant_id: str,
    session_num: str | int,
    xdf_path: Path,
    clips_manifest: Sequence[Dict[str, Any]],
    marker_log: Optional[Sequence[Dict[str, Any]]] = None,
    clip_records: Optional[Sequence[Dict[str, Any]]] = None,
    channels: Optional[Sequence[str]] = None,
    sample_rate_hz: Optional[float] = None,
    cfg: ExperimentConfig = CONFIG,
) -> Dict[str, Any]:
    """
    Validate XDF, assemble BIDS outputs + label CSVs + TorchEEG export inside
    `data/sub-{ID}/ses-{N}/`. On any write failure (`OSError`), automatically
    falls back to `~/eeg_emergency_save/sub-{ID}_ses-{N}/`, copies the XDF if
    needed, and prints the emergency path clearly.
    """
    sub = str(participant_id).strip()
    ses = str(session_num).strip()
    active_channels = list(channels if channels is not None else hw.DEFAULT_CHANNELS)
    fs = float(sample_rate_hz or hw.SAMPLE_RATE_HZ or 250.0)

    xdf_info = load_and_validate_xdf(xdf_path)
    eeg_stream = xdf_info["eeg_stream"]
    xdf_markers = _markers_from_xdf_stream(xdf_info["marker_stream"])

    # Prefer rich marker_log (carries arousal/free-text/skipped metadata) when available,
    # falling back to raw XDF markers.
    effective_markers = list(marker_log) if marker_log else xdf_markers

    eeg_ts = (
        np.asarray(eeg_stream["time_stamps"], dtype=np.float64)
        if eeg_stream is not None
        else np.asarray([], dtype=np.float64)
    )
    all_ts = list(eeg_ts) + [float(e["timestamp_lsl"]) for e in effective_markers]
    t0_lsl = min(all_ts) if all_ts else 0.0
    t_end_lsl = max(all_ts) if all_ts else t0_lsl
    recording_duration_s = max(0.0, t_end_lsl - t0_lsl)

    primary_dir = cfg.session_dir(sub, ses)
    emergency_dir = cfg.emergency_save_dir / f"sub-{sub}_ses-{ses}"

    def _write_all(target_dir: Path) -> Dict[str, Any]:
        target_dir.mkdir(parents=True, exist_ok=True)
        target_xdf = target_dir / f"sub-{sub}_ses-{ses}_task-emotion_eeg.xdf"
        if xdf_path.resolve() != target_xdf.resolve() and xdf_path.exists():
            shutil.copy2(xdf_path, target_xdf)

        label_res = process_session_labels(
            participant_id=sub,
            session_num=ses,
            out_dir=target_dir,
            clips_manifest=clips_manifest,
            marker_events=effective_markers,
            clip_records=clip_records,
        )
        events_path = write_bids_events_tsv(
            target_dir / f"sub-{sub}_ses-{ses}_task-emotion_events.tsv",
            marker_events=effective_markers,
            all_clip_rows=label_res["all_rows"],
            clips_manifest=clips_manifest,
            t0_lsl=t0_lsl,
        )
        sidecar_path = write_bids_eeg_sidecar(
            target_dir / f"sub-{sub}_ses-{ses}_eeg.json",
            channels=active_channels,
            sample_rate_hz=fs,
            recording_duration_s=recording_duration_s,
            cfg=cfg,
        )
        torcheeg_res = export_torcheeg(
            eeg_stream=eeg_stream,
            matched_rows=label_res["matched_rows"],
            out_dir=target_dir / "torcheeg_export",
            participant_id=sub,
            session_num=ses,
            channels=active_channels,
            sample_rate_hz=fs,
            samples_per_clip=cfg.torcheeg_samples_per_clip,
        )
        emotion_res = export_torcheeg_emotion(
            eeg_stream=eeg_stream,
            matched_rows=label_res["matched_rows"],
            out_dir=target_dir / "torcheeg_export",
            participant_id=sub,
            session_num=ses,
            channels=active_channels,
            sample_rate_hz=fs,
            samples_per_clip=cfg.torcheeg_samples_per_clip,
        )
        gestures_res = export_torcheeg_gestures(
            eeg_stream=eeg_stream,
            marker_events=effective_markers,
            out_dir=target_dir / "torcheeg_export",
            channels=active_channels,
            sample_rate_hz=fs,
            action_s=cfg.gesture_action_s,
        )
        attention_res = export_torcheeg_attention(
            eeg_stream=eeg_stream,
            marker_events=effective_markers,
            out_dir=target_dir / "torcheeg_export",
            channels=active_channels,
            sample_rate_hz=fs,
            trial_duration_s=(cfg.nback_stim_on_ms + cfg.nback_isi_ms) / 1000.0,
        )
        return {
            "output_dir": target_dir,
            "xdf_path": target_xdf,
            "events_tsv_path": events_path,
            "eeg_json_path": sidecar_path,
            "labels": label_res,
            "torcheeg": torcheeg_res,
            "torcheeg_emotion": emotion_res,
            "torcheeg_gestures": gestures_res,
            "torcheeg_attention": attention_res,
            "n_eeg_samples": xdf_info["n_eeg_samples"],
            "n_markers": xdf_info["n_markers"],
            "emergency_save": target_dir == emergency_dir,
        }

    try:
        return _write_all(primary_dir)
    except (OSError, StorageWriteError) as primary_exc:
        try:
            res = _write_all(emergency_dir)
        except Exception as fallback_exc:
            raise StorageWriteError(
                f"Primary storage write failed ({primary_exc}) AND emergency save "
                f"'{emergency_dir}' failed ({fallback_exc})."
            ) from fallback_exc

        print(
            f"\n[STORAGE EMERGENCY SAVE] Primary write to '{primary_dir}' failed "
            f"({primary_exc}).\nAll session files saved safely to: {emergency_dir}\n",
            file=sys.stderr,
            flush=True,
        )
        return res


# =============================================================================
# CLI ENTRYPOINT (SUBPROCESS RECORDER OR POST-SESSION FINALIZER)
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LSL XDF recorder subprocess and post-session BIDS/TorchEEG storage."
    )
    parser.add_argument(
        "--record-xdf",
        type=Path,
        default=None,
        help="Run in live LSL-to-XDF subprocess recorder mode writing to this path.",
    )
    parser.add_argument(
        "--finalize-xdf",
        type=Path,
        default=None,
        help="Validate and package an existing XDF file into BIDS + TorchEEG.",
    )
    parser.add_argument("--sub", default="00", help="Participant ID")
    parser.add_argument("--ses", default="1", help="Session number")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.record_xdf is not None:
        return record_lsl_to_xdf(args.record_xdf)
    if args.finalize_xdf is not None:
        from pre_session import validate_clip_manifest

        manifest = validate_clip_manifest(CONFIG)
        res = finalize_session_storage(
            participant_id=args.sub,
            session_num=args.ses,
            xdf_path=args.finalize_xdf,
            clips_manifest=manifest,
            cfg=CONFIG,
        )
        print(f"[STORAGE COMPLETE] output_dir={res['output_dir']}")
        return 0
    print("Specify either --record-xdf <path> or --finalize-xdf <path>.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
