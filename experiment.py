"""
experiment.py
=============

Purpose:
    PsychoPy stimulus presentation session running fullscreen on Screen 2
    (`CONFIG.STIMULUS_SCREEN`). Implements the complete SEED-inspired 30–40 min
    data-collection protocol:
      a) Welcome & self-paced instructions
      b) Opening Baseline EO (60 s fixation) & Baseline EC (60 s eyes closed)
      c) Saccade calibration task (~2 min, C -> L -> C -> R, 0.3° dot)
      d) Emotion video clips from `clips/manifest.csv` (alphabetical),
         followed by 500 ms blank, 15 s-minimum valence (+ optional arousal)
         rating screen, and automated rest countdown
      e) Mathematical reasoning baseline (20 trials, max 8 s each, 4 choices)
      f) Closing Baseline EO (60 s fixation)
      g) Thank-you screen (10 s auto-dismiss)

Inputs:
    - `clips_manifest`: alphabetically sorted clip list from `pre_session.py`
    - `relay`: `LSLRelay` with pre-created `BCI_Markers` outlet
    - `config.py` (`CONFIG`, `MARKERS`)
    - Operator command JSON (`<status_file>_cmd.json`) for P/A/O shortcuts
    - Optional `serial_error_getter` callback to detect `SerialDisconnectError`

Outputs:
    - LSL marker events pushed strictly AFTER `win.flip()` returns
    - Live session phase/clip status JSON (`CONFIG.status_file_path`) polled at
      2 Hz by `signal_monitor.py`
    - Detailed `clip_records` list returned for `label_matcher.py` / `storage.py`

Process:
    Runs in the main orchestrator process (`run_session.py`) driving Screen 2,
    completely decoupled from `signal_monitor.py` (separate OS process).

Hard Constraints:
    - NO classification, decoding, or prediction.
    - NO feedback to participant based on EEG signal or math accuracy.
    - Markers sent strictly AFTER `win.flip()` returns.
    - NO `core.wait()` inside trial loops — strictly frame counting.
    - NO LSL outlets created inside trial loops.
    - Uses `pylsl.local_clock()` for all manual timestamps, never `time.time()`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional, Sequence

from config import (
    CONFIG,
    MARKERS,
    RATING_LABEL_TO_MARKER,
    ExperimentConfig,
    FrameRateMismatchError,
    SerialDisconnectError,
    VideoDecodeError,
    encode_math_marker,
)
from attention_task import run_attention_block
from emotion_config import (
    COARSE_TO_FINE_OPTIONS,
    FINE_LABELS,
    FINE_LABEL_TO_MARKER,
)
from gestures import run_gesture_block
from lsl_relay import LSLRelay, lsl_now
from signal_monitor import command_file_for_status

try:
    from psychopy import event as psy_event  # type: ignore
    from psychopy import visual as psy_visual  # type: ignore
except ImportError:  # pragma: no cover - verified clearly at runtime
    psy_event = None  # type: ignore
    psy_visual = None  # type: ignore

logger = logging.getLogger(__name__)


class SessionAbortedError(RuntimeError):
    """Raised internally when operator presses A or Escape for clean abort+save."""


def _write_status_file(
    status_path: Path,
    *,
    phase: str,
    clip: str,
    paused: bool,
) -> None:
    payload = {
        "phase": phase,
        "clip": clip,
        "paused": paused,
        "timestamp_lsl": lsl_now(),
    }
    try:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def _generate_math_trials(n_trials: int, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Generate `n_trials` easy-to-medium arithmetic/geometric sequence puzzles
    with 4 distinct integer choices (`1`..`4`). Never scored or fed back.
    """
    rng = random.Random(seed)
    trials: List[Dict[str, Any]] = []
    for idx in range(n_trials):
        kind = idx % 3
        if kind == 0:
            # Arithmetic progression
            start = rng.randint(2, 15)
            step = rng.randint(2, 9)
            seq = [start + i * step for i in range(5)]
        elif kind == 1:
            # Decreasing arithmetic progression
            start = rng.randint(40, 80)
            step = rng.randint(3, 8)
            seq = [start - i * step for i in range(5)]
        else:
            # Simple geometric / doubling progression
            start = rng.randint(1, 5)
            ratio = rng.choice([2, 3])
            seq = [start * (ratio ** i) for i in range(5)]

        blank_pos = rng.choice([2, 3])
        correct_val = seq[blank_pos]
        display_tokens = [str(v) if i != blank_pos else "__" for i, v in enumerate(seq)]
        prompt = ", ".join(display_tokens)

        distractors = set()
        while len(distractors) < 3:
            delta = rng.choice([-6, -4, -3, -2, -1, 1, 2, 3, 4, 6])
            cand = correct_val + delta
            if cand != correct_val and cand >= 0:
                distractors.add(cand)

        choices = [correct_val] + list(distractors)
        rng.shuffle(choices)
        correct_choice_1based = choices.index(correct_val) + 1  # 1..4 per marker table

        trials.append(
            {
                "trial_index": idx,
                "prompt": prompt,
                "choices": choices,
                "correct_choice": correct_choice_1based,
            }
        )
    return trials


class ExperimentSession:
    """
    Manages the PsychoPy Window on Screen 2 and runs every phase of the
    SEED-inspired BCI data-collection protocol using deterministic frame counting.
    """

    def __init__(
        self,
        *,
        relay: LSLRelay,
        clips_manifest: Sequence[Dict[str, Any]],
        participant_id: str,
        session_num: str | int,
        cfg: ExperimentConfig = CONFIG,
        serial_error_getter: Optional[Callable[[], Optional[BaseException]]] = None,
    ) -> None:
        if psy_visual is None or psy_event is None:
            raise RuntimeError(
                "PsychoPy is required to run experiment.py on Screen 2. "
                "Install PsychoPy in Python 3.10+."
            )

        self.relay = relay
        self.clips_manifest = list(clips_manifest)
        self.participant_id = str(participant_id)
        self.session_num = str(session_num)
        self.cfg = cfg
        self.serial_error_getter = serial_error_getter

        self.cmd_path = command_file_for_status(cfg.status_file_path)
        self._last_cmd_seq = -1
        self.paused = False
        self.clip_records: List[Dict[str, Any]] = []

        self.win = psy_visual.Window(
            screen=int(cfg.STIMULUS_SCREEN),
            fullscr=True,
            color=[0, 0, 0],  # mid-gray in PsychoPy [-1, 1] rgb colorspace
            colorSpace="rgb",
            waitBlanking=True,
            allowGUI=False,
            units="deg",
        )

        # Verify actual refresh rate matches configured expected_refresh_hz
        measured_hz = self.win.getActualFrameRate(
            nIdentical=20, nMaxFrames=120, nWarmUpFrames=10
        )
        if measured_hz is None:
            measured_hz = float(cfg.expected_refresh_hz)
        self.refresh_hz = float(measured_hz)
        if abs(self.refresh_hz - float(cfg.expected_refresh_hz)) > float(
            cfg.refresh_tolerance_hz
        ):
            self.win.close()
            raise FrameRateMismatchError(
                f"PsychoPy measured refresh rate {self.refresh_hz:.2f} Hz on Screen "
                f"{cfg.STIMULUS_SCREEN + 1}, expected {cfg.expected_refresh_hz:.2f} ± "
                f"{cfg.refresh_tolerance_hz:.2f} Hz."
            )

    def _seconds_to_frames(self, seconds: float) -> int:
        return max(1, int(round(float(seconds) * self.refresh_hz)))

    def _check_interrupts_and_pause(self, phase: str, clip_label: str) -> None:
        """
        Check for mid-session `SerialDisconnectError`, Escape key, or operator
        P/A/O commands from `signal_monitor.py`.
        """
        if self.serial_error_getter is not None:
            err = self.serial_error_getter()
            if err is not None:
                self._show_fullscreen_error(
                    "Hardware Serial Disconnected\nSaving all recorded data..."
                )
                if isinstance(err, SerialDisconnectError):
                    raise err
                raise SerialDisconnectError(str(err))

        keys = psy_event.getKeys(keyList=["escape"])
        if "escape" in keys:
            raise SessionAbortedError("Participant/operator pressed Escape.")

        if self.cmd_path.exists():
            try:
                cmd_data = json.loads(self.cmd_path.read_text(encoding="utf-8"))
                seq = int(cmd_data.get("seq", -1))
                if seq > self._last_cmd_seq:
                    self._last_cmd_seq = seq
                    cmd = str(cmd_data.get("command", ""))
                    if cmd == "abort":
                        raise SessionAbortedError("Operator pressed A (Abort + Save).")
                    if cmd == "override":
                        # Marker 999: operator overrode check
                        self.relay.send_marker(
                            MARKERS.HARDWARE_OVERRIDE, note="operator_override"
                        )
                    if cmd == "toggle_pause":
                        self.paused = not self.paused
                        _write_status_file(
                            self.cfg.status_file_path,
                            phase=phase,
                            clip=clip_label,
                            paused=self.paused,
                        )
                        if self.paused:
                            # Marker 600: operator pause start
                            self.relay.send_marker(MARKERS.PAUSE_START, note="pause")
                        else:
                            # Marker 601: operator pause end
                            self.relay.send_marker(MARKERS.PAUSE_END, note="resume")
            except SessionAbortedError:
                raise
            except Exception:
                pass

        if self.paused:
            pause_txt = psy_visual.TextStim(
                self.win,
                text="Session Paused by Operator\nPlease relax and wait...",
                color=[1, 1, 1],
                height=1.0,
                wrapWidth=24,
            )
            while self.paused:
                pause_txt.draw()
                self.win.flip()
                if self.serial_error_getter is not None and self.serial_error_getter() is not None:
                    raise SerialDisconnectError(str(self.serial_error_getter()))
                if "escape" in psy_event.getKeys(keyList=["escape"]):
                    raise SessionAbortedError("Escape pressed while paused.")
                if self.cmd_path.exists():
                    try:
                        cmd_data = json.loads(self.cmd_path.read_text(encoding="utf-8"))
                        seq = int(cmd_data.get("seq", -1))
                        if seq > self._last_cmd_seq:
                            self._last_cmd_seq = seq
                            cmd = str(cmd_data.get("command", ""))
                            if cmd == "abort":
                                raise SessionAbortedError("Operator aborted while paused.")
                            if cmd == "toggle_pause":
                                self.paused = False
                                _write_status_file(
                                    self.cfg.status_file_path,
                                    phase=phase,
                                    clip=clip_label,
                                    paused=False,
                                )
                                # Marker 601: operator pause end
                                self.relay.send_marker(MARKERS.PAUSE_END, note="resume")
                    except SessionAbortedError:
                        raise
                    except Exception:
                        pass

    def _flip_and_mark(self, code: Optional[int] = None, *, note: str = "") -> float:
        """
        Execute `win.flip()` and, strictly AFTER it returns, capture
        `pylsl.local_clock()` and send the marker code.
        """
        self.win.flip()
        # Timestamp source: captured immediately after PsychoPy win.flip() returns
        ts = lsl_now()
        if code is not None:
            self.relay.send_marker(code, timestamp=ts, note=note)
        return ts

    def _run_frames(
        self,
        n_frames: int,
        draw_fn: Optional[Callable[[int], None]],
        *,
        phase: str,
        clip_label: str,
        onset_marker: Optional[int] = None,
        offset_marker: Optional[int] = None,
        note: str = "",
    ) -> None:
        """
        Deterministic frame-counted presentation loop (zero `core.wait()` calls).
        """
        psy_event.clearEvents()
        for frame_idx in range(n_frames):
            self._check_interrupts_and_pause(phase, clip_label)
            if draw_fn is not None:
                draw_fn(frame_idx)
            self.win.flip()
            if frame_idx == 0 and onset_marker is not None:
                # Marker sent strictly AFTER first frame win.flip() returns
                self.relay.send_marker(onset_marker, timestamp=lsl_now(), note=note)

        if offset_marker is not None:
            self.win.color = [0, 0, 0]
            self.win.flip()
            # Marker sent strictly AFTER offset win.flip() returns
            self.relay.send_marker(offset_marker, timestamp=lsl_now(), note=note)

    def _show_fullscreen_error(self, message: str, frames: int = 120) -> None:
        self.win.color = [-0.6, -0.8, -0.8]
        err_stim = psy_visual.TextStim(
            self.win,
            text=message,
            color=[1, 1, 1],
            height=1.1,
            wrapWidth=26,
        )
        for _ in range(frames):
            err_stim.draw()
            self.win.flip()

    def _wait_space(self, text: str, *, phase: str) -> None:
        _write_status_file(self.cfg.status_file_path, phase=phase, clip="—", paused=False)
        stim = psy_visual.TextStim(
            self.win,
            text=text,
            color=[1, 1, 1],
            height=0.95,
            wrapWidth=26,
        )
        psy_event.clearEvents()
        while True:
            self._check_interrupts_and_pause(phase, "—")
            stim.draw()
            self.win.flip()
            keys = psy_event.getKeys(keyList=["space", "escape"])
            if "escape" in keys:
                raise SessionAbortedError("Escape pressed during instructions.")
            if "space" in keys:
                break

    def _run_fixation(
        self,
        duration_s: float,
        *,
        phase: str,
        start_marker: int,
        end_marker: int,
    ) -> None:
        _write_status_file(self.cfg.status_file_path, phase=phase, clip="—", paused=False)
        cross = psy_visual.TextStim(
            self.win,
            text="+",
            color=[-0.5, -0.5, -0.5],  # dark gray fixation cross on mid-gray
            height=1.0,
        )
        self._run_frames(
            self._seconds_to_frames(duration_s),
            lambda _f: cross.draw(),
            phase=phase,
            clip_label="—",
            onset_marker=start_marker,
            offset_marker=end_marker,
            note=phase,
        )

    def _run_eyes_closed(self) -> None:
        _write_status_file(
            self.cfg.status_file_path, phase="BASELINE_EC", clip="—", paused=False
        )
        ec_text = psy_visual.TextStim(
            self.win,
            text=(
                "Please close your eyes gently and sit quietly.\n\n"
                "Keep them closed until the prompt changes."
            ),
            color=[1, 1, 1],
            height=1.0,
            wrapWidth=26,
        )
        self._run_frames(
            self._seconds_to_frames(self.cfg.baseline_ec_s),
            lambda _f: ec_text.draw(),
            phase="BASELINE_EC",
            clip_label="—",
            onset_marker=MARKERS.BASELINE_EC_START,
            offset_marker=MARKERS.BASELINE_EC_END,
            note="baseline_ec",
        )
        cue = psy_visual.TextStim(
            self.win,
            text="You may open your eyes now.\n\nPress SPACE to continue.",
            color=[1, 1, 1],
            height=1.0,
            wrapWidth=24,
        )
        psy_event.clearEvents()
        while True:
            self._check_interrupts_and_pause("BASELINE_EC_DONE", "—")
            cue.draw()
            self.win.flip()
            if "space" in psy_event.getKeys(keyList=["space"]):
                break

    def _run_saccade_task(self) -> None:
        _write_status_file(
            self.cfg.status_file_path, phase="SACCADE", clip="—", paused=False
        )
        self._wait_space(
            "Eye-Movement Task\n\n"
            "A small white dot will appear at the CENTER, LEFT, or RIGHT.\n"
            "Please move only your eyes to look directly at each dot as it appears.\n\n"
            "Press SPACE to begin.",
            phase="SACCADE_INSTRUCTIONS",
        )

        # Marker 20: saccade block start after flip
        self._flip_and_mark(MARKERS.SACCADE_BLOCK_START, note="saccade_start")

        dot = psy_visual.Circle(
            self.win,
            radius=float(self.cfg.saccade_dot_deg) / 2.0,
            fillColor=[1, 1, 1],
            lineColor=[1, 1, 1],
            edges=32,
        )
        ecc = float(self.cfg.saccade_eccentricity_deg)
        on_frames = self._seconds_to_frames(self.cfg.saccade_on_s)
        off_frames = self._seconds_to_frames(self.cfg.saccade_off_s)

        sequence = [
            ("CENTER", 0.0, MARKERS.SACCADE_CENTER),
            ("LEFT", -ecc, MARKERS.SACCADE_LEFT),
            ("CENTER", 0.0, MARKERS.SACCADE_CENTER),
            ("RIGHT", ecc, MARKERS.SACCADE_RIGHT),
        ]

        reps = self.cfg.saccade_repetitions
        for _rep in range(reps):
            for zone_name, x_deg, code in sequence:
                dot.pos = (x_deg, 0.0)
                self._run_frames(
                    on_frames,
                    lambda _f, d=dot: d.draw(),
                    phase="SACCADE",
                    clip_label=zone_name,
                    onset_marker=code,
                    note=f"saccade_{zone_name.lower()}",
                )
                self._run_frames(
                    off_frames,
                    None,
                    phase="SACCADE",
                    clip_label="BLANK",
                )

        # Marker 24: saccade block end after flip
        self._flip_and_mark(MARKERS.SACCADE_BLOCK_END, note="saccade_end")

    def _play_single_clip(self, clip_meta: Dict[str, Any], total_clips: int) -> Dict[str, Any]:
        clip_idx = int(clip_meta["clip_index"])
        filename = str(clip_meta["filename"])
        clip_path = str(clip_meta["path"])
        clip_tag = f"{clip_idx + 1}/{total_clips} ({filename})"
        _write_status_file(
            self.cfg.status_file_path, phase="EMOTION_CLIP", clip=clip_tag, paused=False
        )

        onset_lsl: Optional[float] = None
        offset_lsl: Optional[float] = None
        skipped = False

        # Play fullscreen on black background
        self.win.color = [-1, -1, -1]
        self.win.flip()

        movie = None
        try:
            movie = psy_visual.MovieStim(
                self.win,
                filename=clip_path,
                size=None,
                flipVert=False,
                flipHoriz=False,
                loop=False,
            )
            if callable(getattr(movie, "play", None)):
                movie.play()
            # Fit inside screen while preserving aspect ratio
            if getattr(movie, "size", None) is not None:
                pass

            max_frames = self._seconds_to_frames(self.cfg.clip_max_s)
            frame_i = 0
            while frame_i < max_frames:
                self._check_interrupts_and_pause("EMOTION_CLIP", clip_tag)
                movie.draw()
                self.win.flip()
                if frame_i == 0:
                    # Marker 100 + clip_index sent strictly AFTER first video frame flip
                    onset_lsl = self.relay.send_marker(
                        MARKERS.CLIP_START_BASE + clip_idx,
                        timestamp=lsl_now(),
                        note=f"clip_start:{filename}",
                        extra={"stim_file": filename},
                    )
                frame_i += 1
                if getattr(movie, "isFinished", False):
                    break

            self.win.color = [0, 0, 0]
            self.win.flip()
            # Marker 200 + clip_index sent strictly AFTER clip end flip
            offset_lsl = self.relay.send_marker(
                MARKERS.CLIP_END_BASE + clip_idx,
                timestamp=lsl_now(),
                note=f"clip_end:{filename}",
                extra={"stim_file": filename},
            )
        except (SessionAbortedError, SerialDisconnectError):
            raise
        except Exception as exc:
            # VideoDecodeError handler: skip clip, log, notify briefly, continue
            skipped = True
            v_err = VideoDecodeError(f"Failed decoding clip '{filename}': {exc}")
            logger.error("%s", v_err)
            self.win.color = [0, 0, 0]
            skip_msg = psy_visual.TextStim(
                self.win,
                text=f"Clip skipped due to playback issue ({filename}).\nContinuing shortly...",
                color=[1, 1, 1],
                height=0.9,
                wrapWidth=24,
            )
            self._run_frames(
                self._seconds_to_frames(2.0),
                lambda _f: skip_msg.draw(),
                phase="CLIP_SKIPPED",
                clip_label=clip_tag,
            )
        finally:
            if movie is not None:
                try:
                    movie.stop()
                except Exception:
                    pass
            self.win.color = [0, 0, 0]

        if skipped:
            return {
                "clip_index": clip_idx,
                "filename": filename,
                "researcher_label": clip_meta.get("researcher_label_coarse", clip_meta.get("researcher_label", "")),
                "researcher_label_coarse": clip_meta.get("researcher_label_coarse", clip_meta.get("researcher_label", "")),
                "researcher_label_fine": clip_meta.get("researcher_label_fine", ""),
                "onset_lsl": onset_lsl,
                "offset_lsl": offset_lsl,
                "subject_marker_code": None,
                "subject_label": "",
                "arousal_rating": "",
                "free_text_label": "",
                "skipped": True,
            }

        # 500 ms blank transition
        self._run_frames(
            self._seconds_to_frames(self.cfg.post_clip_blank_s),
            None,
            phase="POST_CLIP_BLANK",
            clip_label=clip_tag,
        )

        # Rating screen (15 s forced minimum)
        subj_label, subj_code, arousal_val = self._run_rating_screen(clip_tag)

        # Automated rest / washout countdown
        self._run_rest_screen(clip_tag)

        return {
            "clip_index": clip_idx,
            "filename": filename,
            "researcher_label": clip_meta.get("researcher_label_coarse", clip_meta.get("researcher_label", "")),
            "researcher_label_coarse": clip_meta.get("researcher_label_coarse", clip_meta.get("researcher_label", "")),
            "researcher_label_fine": clip_meta.get("researcher_label_fine", ""),
            "onset_lsl": onset_lsl,
            "offset_lsl": offset_lsl,
            "subject_marker_code": subj_code,
            "subject_label": subj_label,
            "arousal_rating": arousal_val if arousal_val is not None else "",
            "free_text_label": "",
            "skipped": False,
        }

    def _run_rating_screen(self, clip_tag: str) -> tuple[str, int, Optional[int]]:
        _write_status_file(
            self.cfg.status_file_path, phase="RATING", clip=clip_tag, paused=False
        )
        min_frames = self._seconds_to_frames(self.cfg.rating_min_s)
        mode = (self.cfg.emotion_rating_mode or "two_step").strip().lower()
        if mode not in ("coarse", "fine", "two_step"):
            mode = "two_step"

        title = psy_visual.TextStim(
            self.win,
            text="How did that video clip make you feel?",
            pos=(0, 6.2),
            color=[1, 1, 1],
            height=0.95,
            wrapWidth=26,
        )

        # Prebuild coarse (3 buttons), fine (3x3 grid), and two-step subcategory buttons
        coarse_specs = [
            ("Positive [1]", "positive", (-7.5, 1.0)),
            ("Neutral [2]", "neutral", (0.0, 1.0)),
            ("Negative [3]", "negative", (7.5, 1.0)),
        ]
        coarse_buttons = []
        for label_txt, key_lbl, pos in coarse_specs:
            box = psy_visual.Rect(
                self.win, width=6.2, height=2.2, pos=pos,
                fillColor=[-0.25, -0.25, -0.25], lineColor=[0.9, 0.9, 0.9], lineWidth=2,
            )
            lbl = psy_visual.TextStim(self.win, text=label_txt, pos=pos, color=[1, 1, 1], height=0.82)
            coarse_buttons.append((box, lbl, key_lbl))

        fine_buttons = []
        for idx, fine_lbl in enumerate(FINE_LABELS):
            col = idx % 3
            row = idx // 3
            pos = ((col - 1) * 7.2, 2.8 - row * 2.5)
            box = psy_visual.Rect(
                self.win, width=6.2, height=1.9, pos=pos,
                fillColor=[-0.25, -0.25, -0.25], lineColor=[0.9, 0.9, 0.9], lineWidth=2,
            )
            lbl = psy_visual.TextStim(
                self.win, text=f"{fine_lbl.title()} [{idx + 1}]", pos=pos, color=[1, 1, 1], height=0.75
            )
            fine_buttons.append((box, lbl, fine_lbl))

        subcat_buttons_by_coarse: Dict[str, List[tuple[Any, Any, str]]] = {}
        for coarse_key in ("positive", "negative"):
            opts = COARSE_TO_FINE_OPTIONS[coarse_key]
            btns = []
            for idx, fine_lbl in enumerate(opts):
                pos = (-9.0 + idx * 6.0, 1.0)
                box = psy_visual.Rect(
                    self.win, width=5.4, height=2.2, pos=pos,
                    fillColor=[-0.25, -0.25, -0.25], lineColor=[0.9, 0.9, 0.9], lineWidth=2,
                )
                lbl = psy_visual.TextStim(
                    self.win, text=f"{fine_lbl.title()} [{idx + 1}]", pos=pos, color=[1, 1, 1], height=0.72
                )
                btns.append((box, lbl, fine_lbl))
            subcat_buttons_by_coarse[coarse_key] = btns

        arousal_slider = None
        arousal_prompt = None
        if self.cfg.collect_arousal:
            arousal_prompt = psy_visual.TextStim(
                self.win,
                text="Arousal intensity (1 = Calm, 9 = Very Intense):",
                pos=(0, -4.2),
                color=[1, 1, 1],
                height=0.75,
            )
            arousal_slider = psy_visual.Slider(
                self.win,
                ticks=list(range(1, 10)),
                labels=[str(i) for i in range(1, 10)],
                pos=(0, -5.6),
                size=(16.0, 0.8),
                granularity=1,
                style="rating",
                color=[1, 1, 1],
            )

        timer_txt = psy_visual.TextStim(
            self.win,
            text="",
            pos=(0, -7.6),
            color=[0.85, 0.85, 0.85],
            height=0.72,
        )

        mouse = psy_event.Mouse(win=self.win)
        psy_event.clearEvents()
        selected_coarse: Optional[str] = None
        selected_label: Optional[str] = None
        step = 1
        frame_idx = 0
        onset_sent = False

        while True:
            self._check_interrupts_and_pause("RATING", clip_tag)
            remaining_s = max(0.0, (min_frames - frame_idx) / self.refresh_hz)
            if frame_idx < min_frames:
                timer_txt.text = (
                    f"Selected: {selected_label.upper() if selected_label else '—'}  "
                    f"(Minimum reflection time: {int(remaining_s) + 1} s)"
                )
            else:
                timer_txt.text = (
                    f"Selected: {selected_label.upper() if selected_label else '—'}  "
                    "— Click a button or press number key to submit"
                )

            keys = psy_event.getKeys(keyList=["1", "2", "3", "4", "5", "6", "7", "8", "9", "escape"])
            if "escape" in keys:
                raise SessionAbortedError("Escape pressed on rating screen.")

            if mode == "coarse":
                active_buttons = coarse_buttons
                key_map = {"1": "positive", "2": "neutral", "3": "negative"}
                for k in keys:
                    if k in key_map:
                        selected_label = key_map[k]
                for box, _lbl, key_lbl in active_buttons:
                    if mouse.isPressedIn(box):
                        selected_label = key_lbl
            elif mode == "fine":
                active_buttons = fine_buttons
                key_map = {str(i + 1): lbl for i, lbl in enumerate(FINE_LABELS)}
                for k in keys:
                    if k in key_map:
                        selected_label = key_map[k]
                for box, _lbl, key_lbl in active_buttons:
                    if mouse.isPressedIn(box):
                        selected_label = key_lbl
            else:  # two_step
                if step == 1:
                    active_buttons = coarse_buttons
                    key_map = {"1": "positive", "2": "neutral", "3": "negative"}
                    chosen = None
                    for k in keys:
                        if k in key_map:
                            chosen = key_map[k]
                    for box, _lbl, key_lbl in active_buttons:
                        if mouse.isPressedIn(box):
                            chosen = key_lbl
                    if chosen == "neutral":
                        selected_coarse = "neutral"
                        selected_label = "neutral"
                    elif chosen in ("positive", "negative"):
                        selected_coarse = chosen
                        selected_label = None
                        step = 2
                        psy_event.clearEvents()
                else:
                    assert selected_coarse in subcat_buttons_by_coarse
                    active_buttons = subcat_buttons_by_coarse[selected_coarse]
                    opts = COARSE_TO_FINE_OPTIONS[selected_coarse]
                    key_map = {str(i + 1): lbl for i, lbl in enumerate(opts)}
                    for k in keys:
                        if k in key_map:
                            selected_label = key_map[k]
                    for box, _lbl, key_lbl in active_buttons:
                        if mouse.isPressedIn(box):
                            selected_label = key_lbl

            for box, _lbl, key_lbl in active_buttons:
                box.fillColor = (
                    [-0.1, 0.35, -0.1] if selected_label == key_lbl else [-0.25, -0.25, -0.25]
                )

            title.draw()
            for box, lbl, _key_lbl in active_buttons:
                box.draw()
                lbl.draw()
            if arousal_slider is not None and arousal_prompt is not None:
                arousal_prompt.draw()
                arousal_slider.draw()
            timer_txt.draw()

            self.win.flip()
            if not onset_sent:
                onset_sent = True
                # Marker 300: RATING_START after first rating frame flip
                self.relay.send_marker(
                    MARKERS.RATING_START, timestamp=lsl_now(), note=f"rating_start:{clip_tag}"
                )

            frame_idx += 1
            arousal_ok = (not self.cfg.collect_arousal) or (
                arousal_slider is not None and arousal_slider.getRating() is not None
            )
            if frame_idx >= min_frames and selected_label is not None and arousal_ok:
                break

        arousal_val: Optional[int] = None
        if arousal_slider is not None and arousal_slider.getRating() is not None:
            arousal_val = int(round(float(arousal_slider.getRating())))

        if mode == "coarse":
            submit_code = RATING_LABEL_TO_MARKER[selected_label]
        else:
            submit_code = FINE_LABEL_TO_MARKER[selected_label]
        # Marker 301-303 (coarse) or 310/321-334 (fine/two_step): RATING_SUBMIT
        self.relay.send_marker(
            submit_code,
            timestamp=lsl_now(),
            note=f"rating_submit:{selected_label}",
            extra={"arousal_rating": arousal_val},
        )
        return selected_label, submit_code, arousal_val

    def _run_rest_screen(self, clip_tag: str) -> None:
        _write_status_file(
            self.cfg.status_file_path, phase="REST", clip=clip_tag, paused=False
        )
        min_frames = self._seconds_to_frames(self.cfg.break_min_s)
        max_frames = self._seconds_to_frames(max(self.cfg.break_min_s, self.cfg.break_max_s))

        rest_txt = psy_visual.TextStim(
            self.win,
            text="",
            color=[1, 1, 1],
            height=1.0,
            wrapWidth=26,
        )
        psy_event.clearEvents()

        for f_idx in range(max_frames):
            self._check_interrupts_and_pause("REST", clip_tag)
            if f_idx < min_frames:
                rem = max(1, int((min_frames - f_idx) / self.refresh_hz) + 1)
                rest_txt.text = f"Rest Break\n\nPlease relax and clear your mind.\n\n{rem} s"
            else:
                rem_max = max(1, int((max_frames - f_idx) / self.refresh_hz) + 1)
                rest_txt.text = (
                    "Press SPACE when ready for the next clip\n"
                    f"(auto-advancing in {rem_max} s)"
                )
                if "space" in psy_event.getKeys(keyList=["space"]):
                    break

            rest_txt.draw()
            self.win.flip()
            if f_idx == 0:
                # Marker 30: REST_START after first rest frame flip
                self.relay.send_marker(MARKERS.REST_START, timestamp=lsl_now(), note=clip_tag)

        self.win.flip()
        # Marker 31: REST_END after rest exit flip
        self.relay.send_marker(MARKERS.REST_END, timestamp=lsl_now(), note=clip_tag)

    def _run_math_baseline(self) -> None:
        _write_status_file(
            self.cfg.status_file_path, phase="MATH_BASELINE", clip="—", paused=False
        )
        self._wait_space(
            "Number Sequence Task\n\n"
            "Complete each sequence by pressing 1, 2, 3, or 4.\n"
            "Work steadily; you have up to 8 seconds per item.\n\n"
            "Press SPACE to begin.",
            phase="MATH_INSTRUCTIONS",
        )

        # Marker 400: MATH_START after flip
        self._flip_and_mark(MARKERS.MATH_START, note="math_start")

        trials = _generate_math_trials(self.cfg.math_num_trials)
        max_trial_frames = self._seconds_to_frames(self.cfg.math_max_trial_s)
        iti_frames = self._seconds_to_frames(0.4)

        q_stim = psy_visual.TextStim(self.win, text="", pos=(0, 3.0), color=[1, 1, 1], height=1.3)
        c_stim = psy_visual.TextStim(
            self.win, text="", pos=(0, -2.0), color=[1, 1, 1], height=0.95, wrapWidth=26
        )

        for trial in trials:
            q_stim.text = trial["prompt"]
            c_stim.text = "   ".join(
                f"[{i + 1}] {val}" for i, val in enumerate(trial["choices"])
            )
            correct_idx = int(trial["correct_choice"])
            onset_code = encode_math_marker(MARKERS.MATH_TRIAL_ONSET, correct_idx)

            psy_event.clearEvents()
            responded_key: Optional[int] = None
            for f_idx in range(max_trial_frames):
                self._check_interrupts_and_pause(
                    "MATH_BASELINE", f"Trial {trial['trial_index'] + 1}/{len(trials)}"
                )
                q_stim.draw()
                c_stim.draw()
                self.win.flip()
                if f_idx == 0:
                    # Marker 401 (high byte = correct choice 1..4) after trial onset flip
                    self.relay.send_marker(
                        onset_code,
                        timestamp=lsl_now(),
                        note=f"math_onset:trial={trial['trial_index']}",
                    )

                keys = psy_event.getKeys(keyList=["1", "2", "3", "4", "escape"])
                if "escape" in keys:
                    raise SessionAbortedError("Escape pressed during math task.")
                for k in keys:
                    if k in ("1", "2", "3", "4"):
                        responded_key = int(k)
                        break
                if responded_key is not None:
                    break

            resp_code = encode_math_marker(
                MARKERS.MATH_RESPONSE, responded_key if responded_key is not None else 0
            )
            self.win.flip()
            # Marker 402 (high byte = key pressed 1..4, or 0 on timeout) after flip
            self.relay.send_marker(
                resp_code,
                timestamp=lsl_now(),
                note=f"math_response:key={responded_key}",
            )

            # Brief blank inter-trial interval via frame counting
            self._run_frames(iti_frames, None, phase="MATH_BASELINE", clip_label="ITI")

        # Marker 403: MATH_END after flip
        self._flip_and_mark(MARKERS.MATH_END, note="math_end")

    def run(self) -> Dict[str, Any]:
        """
        Execute the full session protocol (Steps 7a–7h) and close Screen 2 cleanly.
        """
        aborted = False
        abort_reason = ""
        try:
            # Marker 1: EXP_START after initial window flip
            self._flip_and_mark(MARKERS.EXP_START, note="exp_start")

            # 7a. Welcome + task instructions
            self._wait_space(
                "Welcome to the EEG Recording Session\n\n"
                "Please sit comfortably, keep your jaw and shoulders relaxed,\n"
                "and minimize unnecessary head movements during recordings.\n\n"
                "Press SPACE when ready to begin.",
                phase="INSTRUCTIONS",
            )

            # 7b. Opening Baseline EO (60 s)
            self._run_fixation(
                self.cfg.baseline_eo_s,
                phase="BASELINE_EO",
                start_marker=MARKERS.BASELINE_EO_START,
                end_marker=MARKERS.BASELINE_EO_END,
            )

            # 7c. Opening Baseline EC (60 s)
            self._run_eyes_closed()

            # 7d. Saccade task (~2 min)
            self._run_saccade_task()

            # 7e. GESTURE_BLOCK (~8-10 min)
            run_gesture_block(
                win=self.win,
                send_marker_fn=lambda code, note: self.relay.send_marker(
                    code, timestamp=lsl_now(), note=note
                ),
                frame_rate_hz=self.refresh_hz,
                cfg=self.cfg,
                status_fn=lambda phase, clip: _write_status_file(
                    self.cfg.status_file_path, phase=phase, clip=clip, paused=False
                ),
                poll_controls_fn=lambda: self._check_interrupts_and_pause("GESTURE_BLOCK", "—"),
                psy_visual=psy_visual,
            )

            # 7f. Emotion video clips loop
            total_clips = len(self.clips_manifest)
            for clip_meta in self.clips_manifest:
                rec = self._play_single_clip(clip_meta, total_clips)
                self.clip_records.append(rec)

            # 7g. ATTENTION_BLOCK (~3 min N-back)
            run_attention_block(
                win=self.win,
                send_marker_fn=lambda code, note: self.relay.send_marker(
                    code, timestamp=lsl_now(), note=note
                ),
                frame_rate_hz=self.refresh_hz,
                cfg=self.cfg,
                status_fn=lambda phase, clip: _write_status_file(
                    self.cfg.status_file_path, phase=phase, clip=clip, paused=False
                ),
                poll_controls_fn=lambda: self._check_interrupts_and_pause("ATTENTION_BLOCK", "—"),
                psy_visual=psy_visual,
                psy_event=psy_event,
            )

            # 7h. Math reasoning baseline (~3 min)
            self._run_math_baseline()

            # 7i. Closing Baseline EO (60 s)
            self._run_fixation(
                self.cfg.baseline2_eo_s,
                phase="BASELINE2_EO",
                start_marker=MARKERS.BASELINE2_EO_START,
                end_marker=MARKERS.BASELINE2_EO_END,
            )

            # 7h. Thank-you screen (10 s auto-dismiss)
            _write_status_file(
                self.cfg.status_file_path, phase="COMPLETE", clip="—", paused=False
            )
            thanks = psy_visual.TextStim(
                self.win,
                text="Thank you for participating!\n\nThis screen will close automatically.",
                color=[1, 1, 1],
                height=1.1,
                wrapWidth=24,
            )
            self._run_frames(
                self._seconds_to_frames(self.cfg.thank_you_s),
                lambda _f: thanks.draw(),
                phase="THANK_YOU",
                clip_label="—",
            )

            # Marker 2: EXP_END after final flip
            self._flip_and_mark(MARKERS.EXP_END, note="exp_end")

        except (SessionAbortedError, KeyboardInterrupt) as exc:
            aborted = True
            abort_reason = str(exc) or "KeyboardInterrupt"
            try:
                # Marker 3: EXP_ABORT after flip
                self._flip_and_mark(MARKERS.EXP_ABORT, note=abort_reason)
            except Exception:
                pass
        finally:
            try:
                self.win.close()
            except Exception:
                pass

        return {
            "completed": not aborted,
            "aborted": aborted,
            "abort_reason": abort_reason,
            "clip_records": self.clip_records,
        }
