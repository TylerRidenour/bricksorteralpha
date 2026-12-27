# bricksorteralpha

Automated LEGO brick sorter combining a **USB webcam** (with optional multi-camera angles, single-camera 45° mirror multi-view, and a live chute-monitor camera), **local rough sorting** (color, broad part type, size), **Brickognize API** exact part-number identification, and **LEGO Mindstorms NXT / EV3** real-time motor control from Windows.

## Architecture Overview

```text
Conveyor (Port A) ──► Scan Platform (1+ Webcams or 45° Mirror Multi-View)
                           │
                           ├──► Local Classifiers (0 API calls, fast/offline)
                           │      • CIELAB Color (glare-filtered, calibrated)
                           │      • Broad Type (OpenCLIP GPU/CPU, custom ONNX, or Geometry)
                           │      • Physical Size (calibrated mm + side thickness)
                           │
                           ├──► Brickognize API (exact BrickLink part ID)
                           │      • Full exact mode OR Hybrid gatekeeper escalation
                           │
                           ▼
                    BrickRouter (YAML rules, 2 bins -> N bins)
                           │
                           ▼
              Rotating Chute (Port B) + Touch Home Sensor (Port 1)
                           │
                           ▼
              Optional Chute Monitor Cam (live view + drop verification)
                           │
                           ▼
          SQLite + Multi-Angle Image Logger (builds custom training dataset)
```

## Hardware Setup (LEGO Mindstorms EV3)

- **Intelligent Brick:** **EV3** (default `backend: "ev3"` in [`config/hardware.yaml`](config/hardware.yaml), powered via the EV3 Rechargeable Battery Pack + 10V DC wall power supply for continuous sorting). Legacy **NXT** is also supported by switching to `backend: "nxt"`.
- **Motors:** Both EV3 and NXT motors work on the EV3 brick:
  - **Port A:** Conveyor motor
  - **Port B:** Rotating chute motor
  - **Ports C & D:** Free for future upgrades (hopper agitator, brick singulator, etc.)
- **Sensors:**
  1. **Chute Home Switch (Port 1 — Recommended):** **EV3 Touch Sensor (45507)** mounted as a physical limit switch on the rotating chute. Eliminates cumulative gear backlash via startup homing and automatic re-homing every *N* bricks (`rehome_every_n_bricks: 25`).
  2. **Brick-Present Trigger (Optional, Port 2):** Usually **not required** because the overhead webcam detects brick arrival and settling via background subtraction. If you want an extra hardware trigger, use the **EV3 Color Sensor (45506)** (`color_reflected`) or **EV3 IR Sensor (45509)** (`ir_proximity`).

## Windows Setup (HP Z8 Workstation)

1. Clone and run the setup script in PowerShell:
   ```powershell
   git clone https://github.com/TylerRidenour/bricksorteralpha.git
   cd bricksorteralpha
   .\scripts\setup_windows.ps1 -Backend ev3 -Cuda
   ```
   > **GPU note:** `-Cuda` installs CUDA 12.1 PyTorch (ideal for a **Quadro RTX 6000**). If your workstation has the older Fermi **Quadro 6000**, omit `-Cuda`—your dual Xeons + 128 GB RAM handle OpenCLIP/ONNX smoothly on CPU.

2. **One-time Windows USB setup (`ev3-dc` over USB):**
   - Download the 64-bit **`libusb-1.0.dll`** from the official `libusb` release archive and place it in `C:\Windows\System32` (or in `.venv\Scripts\`).
   - Connect your EV3 via its Mini-B `PC` USB port, power it on, and test with:
     ```powershell
     bricksorter test-hardware
     ```
   - *(Optional alternative later: boot **`ev3dev`** Linux from a microSD card for driverless USB-Ethernet networking and onboard PID control without touching stock firmware.)*

## Ubuntu Linux Setup (Laptop / Workstation)

1. Clone and run the bash setup script:
   ```bash
   git clone https://github.com/TylerRidenour/bricksorteralpha.git
   cd bricksorteralpha
   ./scripts/setup_ubuntu.sh --backend ev3
   ```
   > **Options:** Add `--cuda` if your Ubuntu machine has an NVIDIA GPU. Pass `--skip-apt` or `--skip-udev` to skip system packages or USB permission rules.

2. **USB & Webcam check:**
   - The script installs a udev rule (`/etc/udev/rules.d/99-lego-mindstorms.rules`) for non-root EV3/NXT USB access—unplug and replug your EV3 after setup, then run `bricksorter test-hardware`.
   - On laptops with a built-in webcam (usually index `0`), run `v4l2-ctl --list-devices` to find your external USB webcam's `device_index` (often `2`) and update [`config/hardware.yaml`](config/hardware.yaml).

## Quick Start & Calibration Workflow

Activate your virtual environment first (`.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Ubuntu):

```powershell
# 1. Offline end-to-end dry run (no brick or webcam required)
bricksorter run --mode local_combined --mock --headless --max-bricks 5

# 2. Preview webcam(s), scan ROI, mirror ROI(s), and chute monitor camera
bricksorter preview-cameras

# 3. Home and jog Port B chute to record exact angles for bin_0 and bin_1 (and more later)
bricksorter calibrate-chute

# 4. Calibrate LEGO colors under your fixed scan-platform lighting
bricksorter calibrate-colors

# 5. Smoke-test conveyor (Port A) and chute (Port B)
bricksorter test-hardware
```

## Sorting Modes

All modes share the same hardware pipeline and starter 2-bin layout (`bin_0`, `bin_1` in `config/hardware.yaml` and `config/sort_rules.yaml`):

| Command | API Calls | Description |
| --- | --- | --- |
| `bricksorter run --mode color` | **0** | Calibrated CIELAB color / color-family sort (glare-masked) |
| `bricksorter run --mode type` | **0** | Local broad family sort (OpenCLIP / custom ONNX / Geometry) |
| `bricksorter run --mode size` | **0** | Calibrated physical size (`small` / `medium` / `large`) |
| `bricksorter run --mode local_combined` | **0** | Multi-attribute local rules (`color` + `type` + `size`) |
| `bricksorter run --mode brickognize` | **1/brick** | Exact BrickLink part IDs & categories via Brickognize API |
| `bricksorter run --mode hybrid` | **Selective** | Runs local model first; only calls Brickognize on configured types or low local confidence |

### Keyboard Controls (Live Monitor Window)
- `q` — Stop motors safely and quit
- `p` — Pause / resume sorting
- `b` — Recapture empty conveyor background reference
- `h` — Re-home rotating chute immediately

## Optional Multi-Camera, Mirror Multi-View & Chute Monitor

All camera options live in [`config/hardware.yaml`](config/hardware.yaml) under `cameras:`:

1. **Single-Camera 45° Mirror Multi-View (`mirror_views`):**
   Mount one or two 45° mirrors alongside the scan platform so your primary webcam captures the top view *and* side profile(s) in a single frame. Enable `mirror_views`, set the mirror `roi`, and configure `flip: "horizontal"` (or `"vertical"`/`"both"`) + `rotate_deg` so reflections are automatically un-mirrored before local ML / Brickognize inference.
2. **Additional Physical Angle Cameras (`scan_cameras`):**
   Enable the `side` entry (or add more entries) with their USB `device_index` to fuse multiple physical cameras.
3. **Chute Monitor Camera (`chute_camera`):**
   Set `chute_camera.enabled: true` and aim a webcam at the rotating chute & bins to display a live feed in the dashboard, save post-drop snapshots, and flag potential jams when drop motion isn't detected.

## Building Your Own Fast Local Model Over Time

Every scan is logged to `data/sorter_history.db` along with multi-angle cropped JPEGs in `data/captures/`. After running `brickognize` or `hybrid` mode on a batch of parts, export a clean PyTorch `ImageFolder` dataset:

```powershell
bricksorter export-dataset --output data/training_export --label-field brickognize_category --min-score 0.70
```

Train a lightweight classifier (e.g., MobileNetV3 / ConvNeXt-Tiny), export to `models/lego_type_classifier.onnx`, and switch `type_mode.backend: "onnx"` in `config/sort_rules.yaml`.
