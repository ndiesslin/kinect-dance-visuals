#!/usr/bin/env bash
# ============================================================================
# Kinect V2 Dance — One-Click Setup Script for Linux Mint / Ubuntu
# ============================================================================
set -eu

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"

info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
fail()  { echo -e "${RED}[FAIL]${NC}  $*"; exit 1; }

# --------------------------------------------------------------------------
# 1. System packages
# --------------------------------------------------------------------------
info "Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y \
    build-essential cmake pkg-config git \
    python3 python3-pip python3-venv \
    libusb-1.0-0-dev \
    libturbojpeg0-dev \
    libglfw3-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libopengl-dev \
    portaudio19-dev \
    ffmpeg \
    v4l-utils
ok "System packages installed."

# --------------------------------------------------------------------------
# 2. libfreenect2 (Kinect v2 driver)
# --------------------------------------------------------------------------
FREENECT2_DIR="${PROJECT_DIR}/third_party/libfreenect2"

if [ -d "${FREENECT2_DIR}/build" ] && [ -f "${FREENECT2_DIR}/build/lib/libfreenect2.so" ]; then
    ok "libfreenect2 already built — skipping."
else
    info "Cloning and building libfreenect2..."
    mkdir -p "${PROJECT_DIR}/third_party"
    if [ ! -d "${FREENECT2_DIR}" ]; then
        git clone https://github.com/OpenKinect/libfreenect2.git "${FREENECT2_DIR}"
    fi
    mkdir -p "${FREENECT2_DIR}/build"
    cd "${FREENECT2_DIR}/build"
    cmake .. -DCMAKE_INSTALL_PREFIX="${FREENECT2_DIR}/install" \
             -DENABLE_CXX11=ON \
             -DENABLE_OPENCL=OFF
    make -j"$(nproc)"
    sudo make install
    cd "${PROJECT_DIR}"
    ok "libfreenect2 built and installed."
fi

# --------------------------------------------------------------------------
# 3. Udev rules (run Kinect without root)
# --------------------------------------------------------------------------
UDEV_SRC="${FREENECT2_DIR}/platform/linux/udev/90-kinect2.rules"
UDEV_DST="/etc/udev/rules.d/90-kinect2.rules"

if [ -f "${UDEV_SRC}" ] && [ ! -f "${UDEV_DST}" ]; then
    info "Installing Kinect v2 udev rules..."
    sudo cp "${UDEV_SRC}" "${UDEV_DST}"
    sudo udevadm control --reload-rules
    sudo udevadm trigger
    ok "Udev rules installed. Please re-plug Kinect if already connected."
elif [ -f "${UDEV_DST}" ]; then
    ok "Udev rules already in place."
else
    warn "Udev rules source not found — you may need root to access Kinect."
fi

# --------------------------------------------------------------------------
# 4. Python virtual environment
# --------------------------------------------------------------------------
if [ ! -d "${VENV_DIR}" ]; then
    info "Creating Python virtual environment..."
    python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

info "Installing Python dependencies..."
pip install --upgrade pip -q
pip install -r "${PROJECT_DIR}/requirements.txt" -q

# Try to install pylibfreenect2 (may fail if libfreenect2 not found — that's OK)
if pip install pylibfreenect2 -q 2>/dev/null; then
    ok "pylibfreenect2 installed (Kinect v2 Python bindings)."
else
    warn "pylibfreenect2 not installed — Kinect v2 won't be available, but webcam fallback works fine."
fi

ok "Python environment ready at ${VENV_DIR}"

# --------------------------------------------------------------------------
# 5. Done!
# --------------------------------------------------------------------------
echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║          Kinect V2 Dance — Setup Complete! 🍕🎨            ║${NC}"
echo -e "${GREEN}╠══════════════════════════════════════════════════════════════╣${NC}"
echo -e "${GREEN}║                                                            ║${NC}"
echo -e "${GREEN}║  Activate the environment:                                 ║${NC}"
echo -e "${GREEN}║    source venv/bin/activate                                ║${NC}"
echo -e "${GREEN}║                                                            ║${NC}"
echo -e "${GREEN}║  Quick test:                                               ║${NC}"
echo -e "${GREEN}║    python 00-kinect-setup/test_viewer.py                   ║${NC}"
echo -e "${GREEN}║                                                            ║${NC}"
echo -e "${GREEN}║  All projects work with a webcam too — no Kinect needed!   ║${NC}"
echo -e "${GREEN}║                                                            ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
