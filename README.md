# VoTT → YOLOv8 → TFLite pipeline (for Raspberry Pi 4)

**Objective**: Convert VoTT exported JSON annotations into a YOLOv8 dataset, train a YOLOv8 model, and export a TFLite model suitable to run on Raspberry Pi 4 (ARM).

## Quick steps ✅

1. Setup environment (on WSL/Ubuntu). Choose CPU or GPU paths:

```bash
cd /path/to/repo

# 1) Install recommended system packages (run once):
sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential git ffmpeg libgl1 libsm6 libxext6 pkg-config libatlas-base-dev

# 2a) CPU-only / minimal (quick):
./scripts/setup_env.sh --apt-install --torch-cpu
source .venv/bin/activate

# 2b) GPU (WSL + NVIDIA RTX 30xx):
# - Make sure Windows has the NVIDIA driver for WSL installed (see https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
# - Update WSL kernel: `wsl --update` and restart WSL/Windows
# - Verify GPU is visible inside WSL:
#     nvidia-smi
# - Run setup (no --torch-cpu) and install a matching GPU PyTorch wheel using the helper below:
./scripts/setup_env.sh --apt-install
source .venv/bin/activate
./scripts/install_torch_gpu.sh  # pass --force cu121|cu118 if needed

# Notes:
# - The setup script will skip TensorFlow by default on WSL; use --with-tf if you need TF for TFLite export.
# - If you need help picking the correct PyTorch wheel, run `nvidia-smi` and tell me the CUDA Version shown.
```

2. Convert VoTT JSON to YOLOv8 dataset:

```bash
python scripts/convert_vott_to_yolo.py --vott path/to/vott.json --images-dir path/to/images --out-dir dataset --val-split 0.2
```

3. Train with YOLOv8:

```bash
# quick training (single-run)
./scripts/train_yolov8.sh dataset/data.yaml --epochs 100 --img 640 --batch 16

# recommended: run a robust, long training in background and tail logs
nohup ./scripts/train_yolov8.sh \
  dataset/data.yaml \
  model=yolov8m.pt \
  epochs=150 \
  imgsz=640 \
  batch=8 \
  device=0 \
  workers=$(nproc) \
  augment=1 \
  optimizer=AdamW \
  project=training \
  name=yolov8m_aug_150ep > train_full.log 2>&1 &
# then monitor:
tail -f train_full.log
```

Notes on arguments and behavior:
- `train_yolov8.sh` accepts `--key value`, `--key=value`, or `key=value` styles. Several aliases are supported: `img` → `imgsz`, `optim` → `optimizer`, `gpu` → `device`.
- Boolean-like arguments such as `augment=1` are normalized to `augment=True` for compatibility with Ultralytics CLI. Some older/unsupported flags (e.g., `ema`) may be skipped with a warning—check `Resolved YOLO args:` in your log if an error occurs.

4. Export to TFLite (on your training machine or a server with TF installed):

```bash
./scripts/export_to_tflite.sh runs/train/exp/weights/best.pt --quantize float16
```

5. Run on Raspberry Pi 4:

- Prefer to use TFLite Runtime on Pi instead of full TensorFlow for lighter install.
- On Pi (depending on OS and architecture) install tflite-runtime wheel or pip package recommended for your OS. If you need a script, check official TensorFlow Lite guides.

## Notes & tips 🔧

- The converter handles rectangle bounding boxes and polygon regions (it uses the bounding box of polygons).
- For Raspberry Pi, convert to float16 or int8 (quantized) TFLite for speed and memory efficiency.
- If you want hardware acceleration (Coral Edge TPU), export an EdgeTPU-compiled model (requires special conversion and quantization to uint8).

## Files added
- `scripts/setup_env.sh` — creates venv and installs ultralytics, opencv, onnx, etc.
- `scripts/convert_vott_to_yolo.py` — converter from VoTT JSON to YOLOv8 dataset
- `scripts/train_yolov8.sh` — wrapper to start training using `yolo` CLI
- `scripts/export_to_tflite.sh` — wrapper to export to TFLite using Ultralytics

---

If you want, I can:
- Add a small inference script for Raspberry Pi that uses TFLite to run the exported model and perform detection on camera frames;
- Provide a script to install the recommended TFLite runtime on Raspberry Pi (I'll need your Pi OS / architecture info).

