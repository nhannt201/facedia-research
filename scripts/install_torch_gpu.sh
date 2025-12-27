#!/usr/bin/env bash
set -euo pipefail

# Helper to detect NVIDIA GPU/CUDA version and install a matching PyTorch wheel.
# Usage:
#   ./scripts/install_torch_gpu.sh [--force cu121|cu118|cu117]

FORCE=""
for a in "$@"; do
  case $a in
    --force) FORCE="$2"; shift 2; break ;;
    --force=*) FORCE="${a#*=}" ;;
    *) ;;
  esac
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found in WSL. Ensure you have installed NVIDIA drivers for WSL on Windows and updated the WSL kernel."
  echo "See: https://docs.nvidia.com/cuda/wsl-user-guide/index.html"
  exit 1
fi

# Query CUDA version from nvidia-smi (may show the driver-supported CUDA version)
CUDA_VER=$(nvidia-smi --query-gpu=driver_version,cuda_version --format=csv,noheader | head -n1 | awk -F',' '{gsub(" ","",$2); print $2}')
if [ -z "$CUDA_VER" ]; then
  echo "Could not determine CUDA version from nvidia-smi; please verify drivers." >&2
  exit 1
fi

echo "Detected CUDA version: $CUDA_VER"

# Choose an index tag for PyTorch wheel based on CUDA
# Note: mapping might need to be adjusted for newer PyTorch versions. You can force with --force cu121 etc.
INDEX_TAG=""
if [ -n "$FORCE" ]; then
  INDEX_TAG="$FORCE"
else
  # snap to known families
  if [[ "$CUDA_VER" =~ ^12 ]]; then
    INDEX_TAG="cu121"
  elif [[ "$CUDA_VER" =~ ^11\.8 ]]; then
    INDEX_TAG="cu118"
  elif [[ "$CUDA_VER" =~ ^11\.7 ]]; then
    INDEX_TAG="cu117"
  elif [[ "$CUDA_VER" =~ ^11\.[0-6] ]]; then
    INDEX_TAG="cu116"
  else
    echo "CUDA version $CUDA_VER not directly mapped; defaulting to cu118 if available."
    INDEX_TAG="cu118"
  fi
fi

echo "Attempting to install PyTorch wheel for: $INDEX_TAG"

# Install into current venv if activated, otherwise instruct
if [ -z "${VIRTUAL_ENV-}" ]; then
  echo "No virtualenv active. Activate your project's venv (source .venv/bin/activate) first." >&2
  exit 1
fi

set +e
if [ -n "$INDEX_TAG" ]; then
  pip install --upgrade pip
  pip install --index-url https://download.pytorch.org/whl/$INDEX_TAG torch torchvision --extra-index-url https://download.pytorch.org/whl/$INDEX_TAG
  RC=$?i
set -e

if [ ${RC:-1} -ne 0 ]; then
  echo "PyTorch GPU wheel install failed. You can try another --force option (cu121|cu118|cu117) or check https://pytorch.org for the correct wheel." >&2
  exit 1
fi

# Quick smoke check
python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('cuda version:', torch.version.cuda)
PY

echo "Done. If cuda is available, training with ultralytics will use the GPU."