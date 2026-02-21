#!/bin/bash
# ============================================================
# macOS Setup Script for Kinect V2 Dance Projects
# ============================================================
# Works on macOS (M1/M2/Intel). Webcam mode works out of the box.
# Optionally builds libfreenect2 for Kinect v2 depth features.
#
# Usage:
#   bash setup_mac.sh           # Webcam only (quick setup)
#   bash setup_mac.sh --kinect  # Build libfreenect2 for Kinect v2
# ============================================================

set -eu

KINECT_MODE=false
if [ "${1:-}" = "--kinect" ]; then
    KINECT_MODE=true
fi

echo "============================================"
echo "  Kinect V2 Dance — macOS Setup"
if $KINECT_MODE; then
    echo "  Mode: Kinect v2 + Webcam"
else
    echo "  Mode: Webcam only"
fi
echo "============================================"

# Check Python 3
if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 is required. Install via: brew install python"
    exit 1
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python: $PYTHON_VERSION"

# ── Kinect v2 support (optional) ───────────────────────────────
if $KINECT_MODE; then
    echo ""
    echo "[Kinect] Checking Homebrew dependencies..."

    if ! command -v brew &>/dev/null; then
        echo "ERROR: Homebrew is required for Kinect v2 support."
        echo "  Install: /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        exit 1
    fi

    # Install build dependencies via Homebrew
    echo "[Kinect] Installing build dependencies..."
    brew install cmake pkg-config libusb 2>/dev/null || true

    # Build libfreenect2 from source
    THIRD_PARTY="third_party"
    mkdir -p "$THIRD_PARTY"

    if [ ! -d "$THIRD_PARTY/libfreenect2" ]; then
        echo "[Kinect] Cloning libfreenect2..."
        git clone https://github.com/OpenKinect/libfreenect2.git "$THIRD_PARTY/libfreenect2"
    fi

    FREENECT_DIR="$THIRD_PARTY/libfreenect2"
    BUILD_DIR="$FREENECT_DIR/build"
    INSTALL_DIR="$FREENECT_DIR/install"

    mkdir -p "$BUILD_DIR"
    echo "[Kinect] Building libfreenect2..."
    cmake -S "$FREENECT_DIR" -B "$BUILD_DIR" \
        -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
        -DENABLE_OPENCL=OFF \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_OPENNI2_DRIVER=OFF

    cmake --build "$BUILD_DIR" -- -j$(sysctl -n hw.ncpu)
    cmake --install "$BUILD_DIR"

    echo "[Kinect] libfreenect2 installed to $INSTALL_DIR"

    # Note: On macOS, no udev rules needed. USB permissions work natively.
fi

# ── Python virtual environment ─────────────────────────────────
if [ ! -d "venv" ]; then
    echo ""
    echo "[Python] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[Python] Virtual environment exists."
fi

source venv/bin/activate

echo "[Python] Installing dependencies..."
pip install --upgrade pip -q

# Core dependencies
pip install -q \
    opencv-python \
    mediapipe \
    numpy \
    "setuptools<81"

# Install pylibfreenect2 if Kinect mode
if $KINECT_MODE; then
    pip install -q pylibfreenect2
    echo "[Kinect] pylibfreenect2 installed"
fi

# Download pose model
echo ""
echo "[Models] Checking pose model..."
MODELS_DIR="shared/models"
mkdir -p "$MODELS_DIR"

if [ ! -f "$MODELS_DIR/pose_landmarker_lite.task" ]; then
    echo "  Downloading pose_landmarker_lite.task..."
    curl -sL -o "$MODELS_DIR/pose_landmarker_lite.task" \
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
fi

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "  To run:"
echo "    source venv/bin/activate"
echo "    python 01-motion-trail-painter/trail_painter.py"
echo ""
if $KINECT_MODE; then
    echo "  Kinect v2 support: ENABLED"
    echo "  Connect your Kinect v2 via USB 3.0 before running."
    echo ""
    echo "  NOTE: M1/M2 Macs need a USB-C to USB-A adapter"
    echo "  for the Kinect v2 USB 3.0 cable."
else
    echo "  Webcam mode — to add Kinect v2 support, re-run:"
    echo "    bash setup_mac.sh --kinect"
fi
echo ""
