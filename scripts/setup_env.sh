#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./setup_env.sh [--no-tf] [--with-tf] [--apt-install] [--torch-cpu]
#
# Creates a python venv in .venv and installs packages required for conversion,
# training and export. On WSL (or if you don't need TensorFlow now), the script
# will skip installing TensorFlow by default. Use --with-tf to force installing it.

# Defaults
NO_TF=0
FORCE_TF=0
APT_INSTALL=0
TORCH_CPU=0

# Detect WSL and default to skipping TF (heavy) unless explicitly requested
if grep -qi microsoft /proc/version 2>/dev/null || grep -qi wsl /proc/version 2>/dev/null; then
  DEFAULT_SKIP_TF=1
else
  DEFAULT_SKIP_TF=0
fi

for arg in "$@"; do
  case $arg in
    --no-tf) NO_TF=1 ;;
    --with-tf) FORCE_TF=1 ;;
    --apt-install) APT_INSTALL=1 ;;
    --torch-cpu) TORCH_CPU=1 ;;
    *) ;;
  esac
done

# Resolve final TF choice
if [ "$FORCE_TF" -eq 1 ]; then
  NO_TF=0
elif [ "$NO_TF" -eq 0 ] && [ "$DEFAULT_SKIP_TF" -eq 1 ]; then
  NO_TF=1
fi

PY=python3
if ! command -v $PY >/dev/null 2>&1; then
  echo "Python3 not found. Install python3 (3.8+ recommended)." >&2
  exit 1
fi

if [ "$APT_INSTALL" -eq 1 ]; then
  echo "Running apt-get update and installing recommended system packages (requires sudo)"
  sudo apt update
  sudo apt install -y build-essential git ffmpeg libgl1 pkg-config libsm6 libxext6
fi

$PY -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

pip install --upgrade pip

# Core packages for dataset conversion and training
pip install --upgrade "ultralytics" opencv-python-headless Pillow numpy pandas tqdm

# COCO tools (used by some helpers)
pip install pycocotools

# ONNX and ONNX runtime for conversion/validation
pip install onnx onnxruntime

# Install torch (attempt normal install first; if that fails, and/or --torch-cpu is set,
# fall back to CPU-only wheels from official PyTorch CPU index)
install_torch() {
  set +e
  if [ "$TORCH_CPU" -eq 1 ]; then
    echo "Installing CPU-only PyTorch wheels..."
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
  else
    echo "Attempting to install PyTorch (auto-detect GPU/CUDA)."
    pip install torch torchvision
    RC=$?
    if [ $RC -ne 0 ]; then
      echo "PyTorch install failed; retrying with CPU-only wheels."
      pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
    fi
  fi
  set -e
}

install_torch

if [ "$NO_TF" -eq 0 ]; then
  echo "Installing TensorFlow (optional, needed for tflite export). This may take a while."
  pip install --upgrade --extra-index-url https://storage.googleapis.com/jax-releases/jax_releases tensorflow
else
  echo "Skipping TensorFlow installation (use --with-tf to force install)."
fi

cat > .venv/READY <<'EOF'
This virtual environment contains the tools for VoTT JSON -> YOLO conversion and YOLO training/export.
Activate with: source .venv/bin/activate
EOF

printf "\nSetup complete. Activate the venv with: \033[1msource .venv/bin/activate\033[0m\n"

exit 0