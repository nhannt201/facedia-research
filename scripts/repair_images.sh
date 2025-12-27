#!/usr/bin/env bash
set -euo pipefail

# Wrapper to install jpegtran (libjpeg-turbo-progs) if needed and run the repair script
if ! command -v jpegtran >/dev/null 2>&1; then
  echo "jpegtran not found. Installing libjpeg-turbo-progs (requires sudo)."
  sudo apt update
  sudo apt install -y libjpeg-turbo-progs
fi

# Activate venv if available
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python scripts/repair_images.py "$@"
