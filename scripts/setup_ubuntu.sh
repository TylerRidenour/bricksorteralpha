#!/usr/bin/env bash
#
# Ubuntu Linux setup helper for bricksorteralpha (Ubuntu 22.04 / 24.04+).
#
# Usage:
#   ./scripts/setup_ubuntu.sh
#   ./scripts/setup_ubuntu.sh --backend ev3
#   ./scripts/setup_ubuntu.sh --backend ev3 --cuda
#   ./scripts/setup_ubuntu.sh --backend both --skip-apt --skip-udev
#
set -euo pipefail

BACKEND="ev3"
CUDA=false
SKIP_APT=false
SKIP_UDEV=false
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
    cat <<'EOF'
Usage: ./scripts/setup_ubuntu.sh [OPTIONS]

Options:
  --backend <ev3|nxt|both>   Mindstorms hardware backend to install (default: ev3)
  --cuda                     Install CUDA 12.1 PyTorch + OpenCLIP + ONNX Runtime GPU
  --skip-apt                 Skip installing Ubuntu system packages via apt
  --skip-udev                Skip installing LEGO Mindstorms USB udev permissions rule
  -h, --help                 Show this help message

Examples:
  ./scripts/setup_ubuntu.sh
  ./scripts/setup_ubuntu.sh --backend ev3 --cuda
  ./scripts/setup_ubuntu.sh --backend nxt
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            if [[ $# -lt 2 ]]; then
                echo "Error: --backend requires a value (ev3, nxt, or both)." >&2
                exit 1
            fi
            BACKEND="$2"
            shift 2
            ;;
        --cuda)
            CUDA=true
            shift
            ;;
        --skip-apt)
            SKIP_APT=true
            shift
            ;;
        --skip-udev)
            SKIP_UDEV=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage
            exit 1
            ;;
    esac
done

case "$BACKEND" in
    ev3|nxt|both) ;;
    *)
        echo "Error: Invalid --backend '$BACKEND'. Must be ev3, nxt, or both." >&2
        exit 1
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== bricksorteralpha Ubuntu Setup ==="
echo "Repo root: $REPO_ROOT"
echo "Backend:   $BACKEND"
echo "CUDA:      $CUDA"
echo

# 1. Verify Python >= 3.10
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: '$PYTHON_BIN' not found. Install Python 3.10+ first." >&2
    exit 1
fi

"$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "Error: Python 3.10 or newer is required (found $("$PYTHON_BIN" --version))." >&2
    exit 1
}

# 2. Install required Ubuntu system packages
if [[ "$SKIP_APT" == false ]]; then
    if command -v apt-get >/dev/null 2>&1; then
        echo "Installing Ubuntu system dependencies (python3-venv, libusb, v4l-utils, OpenCV runtime libs)..."
        SUDO=""
        if [[ "$EUID" -ne 0 ]]; then
            SUDO="sudo"
        fi
        $SUDO apt-get update
        $SUDO apt-get install -y \
            python3-venv \
            python3-pip \
            libusb-1.0-0 \
            v4l-utils \
            libgl1 \
            libglib2.0-0
    else
        echo "Warning: apt-get not found; skipping system package installation."
    fi
else
    echo "Skipping apt system packages (--skip-apt)."
fi

# 3. Install LEGO Mindstorms USB udev rules so EV3/NXT works without sudo
UDEV_RULE_FILE="/etc/udev/rules.d/99-lego-mindstorms.rules"
if [[ "$SKIP_UDEV" == false ]]; then
    echo "Configuring udev USB permissions for LEGO Mindstorms (Vendor ID 0694)..."
    SUDO=""
    if [[ "$EUID" -ne 0 ]]; then
        SUDO="sudo"
    fi
    cat <<'EOF' | $SUDO tee "$UDEV_RULE_FILE" >/dev/null
# LEGO Mindstorms EV3 & NXT USB permissions (allows non-root access via pyusb/ev3-dc/nxt-python)
SUBSYSTEM=="usb", ATTRS{idVendor}=="0694", MODE="0666", TAG+="uaccess"
KERNEL=="hidraw*", ATTRS{idVendor}=="0694", MODE="0666", TAG+="uaccess"
EOF
    if command -v udevadm >/dev/null 2>&1; then
        $SUDO udevadm control --reload-rules
        $SUDO udevadm trigger
    fi
else
    echo "Skipping udev rule setup (--skip-udev)."
fi

# 4. Create Python virtual environment
if [[ ! -d ".venv" ]]; then
    echo "Creating Python virtual environment (.venv)..."
    "$PYTHON_BIN" -m venv .venv
fi

VENV_PYTHON=".venv/bin/python"
VENV_PIP=".venv/bin/pip"

echo "Upgrading pip..."
"$VENV_PYTHON" -m pip install --upgrade pip

# 5. Install bricksorteralpha and hardware backend extras
EXTRAS=("dev")
if [[ "$BACKEND" == "nxt" || "$BACKEND" == "both" ]]; then
    EXTRAS+=("nxt")
fi
if [[ "$BACKEND" == "ev3" || "$BACKEND" == "both" ]]; then
    EXTRAS+=("ev3")
fi

EXTRAS_STR="$(IFS=,; echo "${EXTRAS[*]}")"
echo "Installing bricksorteralpha with extras: [$EXTRAS_STR]..."
"$VENV_PIP" install -e ".[$EXTRAS_STR]"

# 6. Install ML packages (CUDA or CPU)
if [[ "$CUDA" == true ]]; then
    echo "Installing CUDA-enabled PyTorch + OpenCLIP + ONNX Runtime GPU..."
    "$VENV_PIP" install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    "$VENV_PIP" install open-clip-torch onnxruntime-gpu
else
    echo "Installing CPU ML packages (OpenCLIP + ONNX Runtime)..."
    "$VENV_PIP" install -e ".[ml]"
fi

# 7. Run offline smoke test
echo
echo "Running offline smoke test (pytest)..."
"$VENV_PYTHON" -m pytest

echo
echo "Setup complete!"
echo "Next steps:"
echo "  1. Activate venv:   source .venv/bin/activate"
echo "  2. EV3/NXT USB:     Unplug & replug your Mindstorms brick so the new udev rule applies, then run:"
echo "                      bricksorter test-hardware"
echo "  3. Find webcams:    v4l2-ctl --list-devices"
echo "                      (Laptop built-in webcam is usually index 0; update device_index in config/hardware.yaml if needed)"
echo "  4. Preview cams:    bricksorter preview-cameras"
echo "                      (If OpenCV warns about Wayland, prefix with: QT_QPA_PLATFORM=xcb)"
echo "  5. Calibrate chute: bricksorter calibrate-chute"
echo "  6. Dry-run sorter:  bricksorter run --mode local_combined --mock --max-bricks 5"
