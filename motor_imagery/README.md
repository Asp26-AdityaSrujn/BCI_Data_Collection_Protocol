# Motor Imagery Module (Standalone — Graz BCI Paradigm II)

This subfolder implements an **independent** Motor Imagery (MI) data-collection session (`LEFT_HAND`, `RIGHT_HAND`, `FEET`, `REST`). It is **never** imported or called by `run_session.py`.

---

## 1. Additional BioAmp EXG Pills Needed

The main emotion/EOG/EMG pipeline uses 4 BioAmp EXG Pills (`AF7`, `AF8`, `TP7`, `TP8`). Motor imagery requires **3 additional BioAmp EXG Pills** over the sensorimotor cortex:

| Pill | 10-20 Electrode | Anatomical Position | Expected Signal (Graz Paradigm II) |
| --- | --- | --- | --- |
| **MI Pill 1** | **C3** | Left central (over right-hand motor cortex) | Mu (8–12 Hz) & Beta (18–26 Hz) ERD during **RIGHT_HAND** imagery |
| **MI Pill 2** | **C4** | Right central (over left-hand motor cortex) | Mu (8–12 Hz) & Beta (18–26 Hz) ERD during **LEFT_HAND** imagery |
| **MI Pill 3** | **Cz** | Midline central (vertex, foot motor area) | Mu/Beta ERD during **FEET** imagery |
| **Reference** | `Fpz` (or linked `A1/A2`) | Midline prefrontal or mastoids | Common reference (not recorded as a data channel) |

---

## 2. Verifying MI Channels Are Live Before Running

1. Configure `MI_CHANNELS`, `MI_N_CHANNELS`, and `MI_SERIAL_PORT` in `motor_imagery/mi_config.py`.
2. Probe the serial columns to confirm channel ordering:
   ```bash
   python tools/channel_probe.py --port /dev/ttyUSB0
   ```
   Lightly tap **C3** (channel 0), **C4** (channel 1), and **Cz** (channel 2) one at a time and confirm only the corresponding column spikes.
3. Validate the MI configuration:
   ```bash
   python motor_imagery/mi_session.py --subject 01 --session 1 --check-only
   ```
4. Test the paradigm in dry-run mode (no hardware required):
   ```bash
   python motor_imagery/mi_session.py --subject 01 --session 1 --dry-run
   ```
5. Run a live MI session:
   ```bash
   python motor_imagery/mi_session.py --subject 01 --session 1
   ```

---

## 3. Combining MI Data with Main Session Data in Analysis

- `mi_storage.py` exports only the **4-second imagination window** (`MI_IMAGINATION_START` `920` to `MI_IMAGINATION_END` `921`, `2–6 s` of each `8 s` trial) to `motor_imagery/torcheeg_export/{data.npy, labels.npy}`.
- If you record MI as a **separate session** (3 channels: `C3, C4, Cz`), train/evaluate sensorimotor MI models directly on `motor_imagery/torcheeg_export/` and align participant IDs via `sub-{ID}` in `subject_info.json`.
- If you expand your ESP32 hardware to **7 channels** (`AF7, AF8, TP7, TP8, C3, C4, Cz`), update `MI_CHANNELS` and `MI_N_CHANNELS = 7` in `mi_config.py`; offline analysis can then slice `[:, :, 4:7]` for sensorimotor channels (`C3, C4, Cz`) and `[:, :, 0:4]` for EOG/EMG artifact regression.
