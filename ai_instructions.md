# AI Instructions & Project Context (`bricksorteralpha`)

> **Purpose:** This file preserves the full context, hardware details, design decisions, and next-step checklist from the initial architecture & scaffolding conversation so a local AI session running directly on the Windows workstation can seamlessly take over hardware bring-up, calibration, and iteration.

---

## 1. Hardware & Workstation Summary

### Sorter Mechanics
- **Conveyor / scan platform:** Driven by a LEGO Mindstorms motor on **Port A**.
- **Rotating output chute:** Driven by a LEGO Mindstorms motor on **Port B**.
- **Initial bin layout:** Start simple with **2 output bins** (`bin_0` and `bin_1`) and scale up by adding entries in `config/hardware.yaml` and `config/sort_rules.yaml`.
- **Primary scanner:** USB webcam positioned over the scan platform.
- **Planned camera expansions (already supported in code):**
  1. **Additional physical scan cameras** for extra brick angles (`cameras.scan_cameras` in `config/hardware.yaml`).
  2. **Single-camera 45° mirror multi-view** (`mirror_views` under a scan camera) — captures direct + reflected side angle(s) in one frame, automatically un-mirroring (`flip`) and rotating (`rotate_deg`) reflections before classification and estimating `thickness_mm`.
  3. **Live chute monitor camera** (`cameras.chute_camera`) — shows the chute actively sorting in the live dashboard, saves post-drop snapshots, and checks drop motion for jam warnings.

### Confirmed Mindstorms Hardware Decision: EV3 Main Unit
- The user has **both** an NXT and an EV3 main unit, plus an **EV3 rechargeable battery pack + 10V DC wall power supply**, and **EV3 (31313)** sensors (verified from attached photo):
  1. **EV3 Touch Sensor** (45507 — red cross-axle plunger) → **Recommended on Port 1** as the rotating chute home limit switch.
  2. **EV3 Color Sensor** (45506) → Optional brick-present trigger on Port 2 (`color_reflected`), though webcam background subtraction handles detection without it.
  3. **EV3 Infrared Sensor** (45509) & **EV3 Infrared Beacon** (45508) → Available as spares / optional proximity trigger (`ir_proximity`).
- **Decision:** Standardize on the **EV3 main unit** (`backend: "ev3"` is now the default in `config/hardware.yaml` and `scripts/setup_windows.ps1`).
  - All EV3 and legacy NXT motors/sensors work natively on the EV3.
  - EV3 wall power via the rechargeable pack allows continuous sorting without AA battery voltage sag.
  - Ports C & D remain free for future feeder/agitator motors; the spare NXT unit is available if a second brick is ever needed.
  - Control path: `ev3-dc` over USB (`backend: "ev3"`, stock EV3 firmware, no reflashing) — or optional future upgrade to `ev3dev` Linux on a microSD card for driverless USB-Ethernet networking + onboard PID positioning.

### Host Computer
- **OS:** Windows (HP Z8 workstation)
- **CPU:** Dual Intel Xeon processors
- **RAM:** 128 GB
- **GPU:** NVIDIA Quadro Q6000 (check `nvidia-smi` during setup to confirm whether it is a **Quadro RTX 6000** [Turing, 24 GB VRAM, supports CUDA 12.x PyTorch] or legacy **Quadro 6000** [Fermi, no modern CUDA PyTorch — run OpenCLIP/ONNX on the dual Xeons instead]).

---

## 2. User Requirements & Design Goals

1. **Real-time control from Windows** over USB (lowest latency, ~2–5 ms on EV3 via `ev3-dc`).
2. **Brickognize API** (`POST https://api.brickognize.com/predict/parts/`) for exact BrickLink part-number identification.
3. **Separate local image analysis pipeline** to perform rough sorts **without burning API calls**, supporting:
   - Local **color / color-family** sorting (calibrated CIELAB with specular stud-glare masking)
   - Local **broad part-type** sorting (`brick`, `plate`, `tile`, `slope`, `technic`, `round`, `minifig`, `wheel_tire`, `other` via OpenCLIP zero-shot, custom fine-tuned ONNX, or Geometry fallback)
   - Local **physical size** sorting (`small` / `medium` / `large` via calibrated `px_per_mm` + optional side-profile `thickness_mm`)
   - Local **combined rule** sorting (`color` + `type` + `size`)
   - **Exact part ID** sorting via Brickognize API
   - **Hybrid / Gatekeeper** mode: run local classifier first and only escalate to Brickognize on specific part families or low local confidence.
4. **Automatic dataset capture:** Every scan saves multi-angle cropped images + SQLite metadata (`data/sorter_history.db`) so Brickognize runs automatically build a labeled training dataset (`bricksorter export-dataset`) for training a fast custom local ONNX classifier.
5. **Multi-camera & mirror support:** Optional additional angle webcams, optional single-camera 45° mirror multi-view (with un-mirroring), and optional chute-monitor webcam.

---

## 3. Codebase Map

```text
bricksorteralpha/
├── ai_instructions.md                 # This handoff document
├── README.md                          # User-facing documentation & setup guide
├── pyproject.toml                     # Package metadata & optional extras [ev3], [nxt], [ml], [dev]
├── scripts/
│   └── setup_windows.ps1              # Windows venv + CUDA/CPU + EV3 (default) / NXT setup script
├── config/
│   ├── hardware.yaml                  # Backend (ev3 default / nxt / mock), Port A/B, 2-bin starter, cameras & mirror_views
│   ├── colors.yaml                    # Calibrated CIELAB LEGO swatches & glare thresholds
│   └── sort_rules.yaml                # Rules for all 6 sorting modes + hybrid escalation + dataset logging
├── src/bricksorter/
│   ├── cli.py                         # `bricksorter` CLI (run, test-hardware, calibrate-chute, calibrate-colors, preview-cameras, export-dataset)
│   ├── config.py                      # Typed dataclasses + YAML loader & calibration savers
│   ├── models.py                      # BrickCapture, CameraView, ChuteObservation, predictions, SortDecision
│   ├── pipeline.py                    # State machine (feed -> stabilize -> classify -> rotate -> dispense -> rehome) + live dashboard
│   ├── router.py                      # Declarative rule router across all 6 modes (2 bins -> N bins)
│   ├── calibration.py                 # Interactive chute angle jogger, color swatch calibrator, camera/mirror ROI preview
│   ├── hardware/
│   │   ├── base.py                    # MotionController ABC
│   │   ├── ev3.py                     # Mindstorms EV3 USB/BT controller (ev3-dc) [default]
│   │   ├── nxt.py                     # Mindstorms NXT USB controller (nxt-python 3.x)
│   │   └── mock.py                    # Offline simulated controller
│   ├── vision/
│   │   └── camera.py                  # MultiCameraRig, BrickSegmenter, unmirror_image, extract_mirror_view, ChuteMonitorCamera, MockCameraRig
│   ├── classifiers/
│   │   ├── local_color.py             # Multi-view glare-filtered CIELAB classifier
│   │   ├── local_size.py              # Calibrated physical size bucketer
│   │   ├── local_type.py              # OpenCLIP (CUDA/CPU), custom ONNX, and Geometry fallback
│   │   ├── brickognize.py             # Brickognize API client (throttling, retries, optional secondary-angle retry)
│   │   └── hybrid.py                  # CompositeClassifier coordinating all 6 modes
│   └── dataset/
│       └── logger.py                  # SQLite scan history + ImageFolder training exporter
└── tests/
    └── test_bricksorter.py            # Offline unit & integration test suite
```

---

## 4. Onboarding Playbook for the Local AI Agent on Windows

When the user opens this repository locally on their Windows Z8 workstation, run through these steps in order:

1. **Inspect hardware environment:**
   - Run `nvidia-smi` to confirm exact Quadro model & CUDA driver version (Quadro RTX 6000 -> install CUDA PyTorch; legacy Fermi Quadro 6000 -> use CPU PyTorch on dual Xeons).
   - Confirm the EV3 brick is powered (via EV3 rechargeable pack + wall supply) and connected via Mini-B USB (`PC` port).
2. **Set up Python environment & EV3 USB:**
   - Run `.\scripts\setup_windows.ps1 -Backend ev3 [-Cuda]` and verify `pytest` passes.
   - Ensure 64-bit `libusb-1.0.dll` is installed in `C:\Windows\System32` (or `.venv\Scripts\`) so `pyusb` / `ev3-dc` can open the EV3 over USB, then verify with `bricksorter test-hardware`.
   - *(If USB HID permissions on Windows are finicky with `pyusb`, offer either `hidapi` or booting `ev3dev` on a microSD card for driverless USB-Ethernet.)*
3. **Calibrate cameras & ROIs:**
   - Detect connected USB webcam indices and run `bricksorter preview-cameras`.
   - Tune `roi`, `diff_threshold`, `min_brick_area_px`, and `px_per_mm` in `config/hardware.yaml`.
   - If the user mounts a 45° mirror, enable `mirror_views[0]` and adjust its `roi`, `flip`, and `rotate_deg` while checking the un-mirrored preview tile.
   - If a chute monitor camera is connected, set `chute_camera.enabled: true` and verify its `device_index`.
4. **Calibrate mechanical motion (start gently!):**
   - Mount EV3 Touch Sensor (45507) on Port 1 as the chute home switch.
   - Run `bricksorter calibrate-chute` to verify homing direction (`home_power` sign), conveyor direction (`conveyor.invert`), and record safe `bin_0` / `bin_1` angles.
   - Tune `conveyor.feed_degrees` and `conveyor.drop_degrees` so a single brick advances cleanly into the scan zone and drops reliably into the chute.
5. **Calibrate colors & run first real sorts:**
   - Run `bricksorter calibrate-colors` under the scanner's fixed lighting.
   - Test `bricksorter run --mode color` (0 API calls) -> `type` -> `local_combined` -> `hybrid` -> `brickognize`.
6. **Iterate:**
   - Expand `chute.bins` beyond 2 bins as physical containers are added.
   - Once ~500+ Brickognize scans are logged in `data/sorter_history.db`, export with `bricksorter export-dataset` and train a custom ONNX local classifier on the Z8 workstation.

---

## 5. Conversation History Summary (Initial Remote Session)

- **Turn 1 (User):** Introduced completed hardware: conveyor/scan platform, rotating chute powered by LEGO Mindstorms, and USB webcam scanner.
- **Turn 2 (User):** Asked if real-time control of NXT from Windows is possible.
  - **Answer:** Yes, ~2–5 ms over USB via Direct Commands (`nxt-python` + PyUSB + Zadig WinUSB + `libusb-1.0.dll`).
- **Turn 3 (User):** Asked if continuing the chat on the Windows PC would let the agent do everything directly.
  - **Answer:** Clarified that this initial chat runs in a remote cloud Linux VM, so a local Antigravity session on the Windows PC is needed to access local USB hardware/webcams directly—while scaffolding the full repo on GitHub right now gets everything ready to clone and calibrate locally.
- **Turn 4 (User):** Specified intent to use **Brickognize API** for exact part numbers AND a **separate local image analysis model** for rough color/type sorts to limit API calls.
- **Turn 5 (User):** Specified starter **2 output bins**, **Port A conveyor**, **Port B chute**, HP Z8 workstation (NVIDIA Quadro Q6000, dual Xeon, 128 GB RAM), requested **all sorting types** (color, broad type, size, combined, Brickognize, hybrid), requested GitHub repo `bricksorteralpha`, and attached a photo of their sensors (identified as **EV3** Touch, Color, IR Sensor, and IR Beacon).
- **Turn 6 (User):** Requested saving the conversation context into the repo as `ai_instructions.md`.
- **Turn 7 (User):** Requested designing with options for **additional cameras** (extra brick angles + live chute monitor camera).
- **Turn 8 (User):** Requested including an optional **single-camera mirror multi-view** processing pipeline (capturing multiple angles of each brick using a mirror with one webcam).
- **Turn 9–11 (User):** Confirmed owning **both** an NXT and an EV3 main unit, with a wall power supply/rechargeable pack for the EV3 (not NXT), and decided to standardize on **EV3** (`backend: "ev3"`).
