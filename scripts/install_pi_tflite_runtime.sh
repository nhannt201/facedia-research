#!/usr/bin/env bash
set -euo pipefail

# Lightweight helper to attempt installing tflite-runtime on Raspberry Pi / ARM.
# This tries a best-effort pip install and prints guidance if it fails.

if [ "$(uname -m)" != "aarch64" ] && [ "$(uname -m)" != "armv7l" ]; then
  echo "This script is intended for Raspberry Pi (armv7l or aarch64). Current arch: $(uname -m)" >&2
  exit 1
fi

if [ ! -f ".venv/bin/activate" ]; then
  echo "Please create and activate a virtualenv first (./scripts/setup_env.sh)" >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

set +e
pip install --upgrade pip
pip install tflite-runtime
RC=$?
set -e

if [ $RC -eq 0 ]; then
  echo "tflite-runtime installed successfully in the venv."
  exit 0
fi

cat <<'EOF'
Could not pip-install tflite-runtime automatically.
Possible options:
- Use the official pip wheel for your Pi OS/architecture from https://www.piwheels.org/ or TensorFlow Lite guide.
- Install full TensorFlow if your platform supports it.
- See https://www.tensorflow.org/lite/guide/python for platform-specific installation instructions.

Example (Raspberry Pi OS 64-bit, change version as appropriate):
  pip install --extra-index-url https://google-coral.github.io/py-repo/ tflite_runtime

If you tell me your Pi OS and architecture (e.g. Raspberry Pi OS 64-bit, Ubuntu 22.04 arm64, etc.), I can attempt a more specific command.
EOF
