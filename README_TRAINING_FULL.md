# Hướng dẫn chi tiết Training + Deployment (Tiếng Việt) 🚀

Tài liệu này hướng dẫn từng bước từ **mount dữ liệu**, **chuyển VoTT → YOLO**, **kiểm tra / sửa ảnh hỏng**, **train (GPU)**, **validate**, **inference**, đến **export TFLite** cho Raspberry Pi. Mọi lệnh đều chạy trong WSL Ubuntu (hoặc Linux) và giả sử bạn đã **activate** virtualenv `.venv`.

---

## Mục lục
- ✅ Chuẩn bị môi trường
- 🔌 Mount dataset từ Windows vào WSL
- 🔁 Convert VoTT JSON → YOLO dataset
- 🩺 Kiểm tra và sửa ảnh hỏng
- 🧪 Smoke-test (verify → 1 epoch train → inference)
- 🚀 Full training (tuning tips)
- 📊 Validate & kiểm tra kết quả
- 🐧 Export TFLite cho Raspberry Pi
- 🧩 Troubleshooting nhanh

---

## ✅ Chuẩn bị môi trường
1. Cài các package hệ thống (chạy 1 lần):
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential git ffmpeg \
  libgl1 libsm6 libxext6 pkg-config libatlas-base-dev libjpeg-turbo-progs
```
2. Tạo venv và cài dependencies (ưu tiên CPU/GPU phù hợp):
```bash
# Tạo venv và cài deps (skip TF nếu trên WSL)
./scripts/setup_env.sh --apt-install --torch-cpu
source .venv/bin/activate

# Nếu muốn GPU PyTorch, run the helper after activating venv
./scripts/install_torch_gpu.sh --force cu121   # ví dụ
```
3. Kiểm tra:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
python -c "from ultralytics import YOLO; print('ultralytics ok')"
```

---

## 🔌 Mount dataset từ Windows (VD ổ E:) → WSL
Bạn có thể mount bind folder Windows vào WSL để tiếp cận file nhanh:
```bash
mkdir -p ~/facedia-research/VOTT2025
sudo mount --bind "/mnt/e/FaceDiaLabs/datasets/facedia/VOTT2025" ~/facedia-research/VOTT2025
```
Kiểm tra file JSON và ảnh:
```bash
ls -la ~/facedia-research/VOTT2025/vott-json-export
cat ~/facedia-research/VOTT2025/vott-json-export/FaceDia_Py_Export.json | head
```

---

## 🔁 Convert VoTT → YOLO (script có sẵn)
1. Dry-run (kiểm tra path mapping):
```bash
python scripts/convert_vott_to_yolo.py \
  --vott ~/facedia-research/VOTT2025/vott-json-export/FaceDia_Py_Export.json \
  --images-dir ~/facedia-research/VOTT2025/vott-json-export \
  --out-dir dataset --dry-run --dry-run-n 100 --recursive \
  --path-map /home/jovyan/datasets/VOTT2025=/home/nhan/facedia-research/VOTT2025/vott-json-export
```
2. Convert thực (sẽ tạo `dataset/` với `images/` và `labels/`):
```bash
python scripts/convert_vott_to_yolo.py \
  --vott ~/facedia-research/VOTT2025/vott-json-export/FaceDia_Py_Export.json \
  --images-dir ~/facedia-research/VOTT2025/vott-json-export \
  --out-dir dataset --recursive
```
3. Kiểm tra:
```bash
ls -la dataset/images/train | wc -l
ls -la dataset/images/val | wc -l
head -n 3 dataset/labels/train/*.txt
```

---

## 🩺 Kiểm tra và sửa ảnh hỏng (tự động)
Các warning như `Invalid SOS parameters for sequential JPEG` chỉ ra ảnh JPEG bị lỗi. Script đã có:
- `scripts/repair_images.py` — quét, cố re-encode bằng Pillow, fallback `jpegtran`, move unfixable → `dataset/quarantine`.
- Wrapper: `scripts/repair_images.sh` (cài `jpegtran` nếu thiếu).

**Chạy khám phá (dry-run)**:
```bash
python scripts/repair_images.py --dataset dataset --dry-run
```
**Cố gắng sửa (và quarantine nếu không sửa được)**:
```bash
chmod +x scripts/repair_images.sh
./scripts/repair_images.sh --dataset dataset --fix --jpegtran
# Xem báo cáo
cat dataset/repair_report.txt
```

---

## 🧪 Smoke-test tự động (verify → train 1 epoch → inference)
Sử dụng script đã thêm `scripts/smoke_test.sh`:
```bash
chmod +x scripts/smoke_test.sh
./scripts/smoke_test.sh --dataset dataset --epochs 1 --img 640 --batch 8 --device 0
# Nếu muốn skip repair: add --no-repair
```
Kết quả: train 1 epoch, inference sample, GPU check.

---

## 🚀 Full training — ví dụ & tips
**Example command (balance speed & quality)**:
```bash
# chạy background và lưu log (thay workers=$(nproc) bằng số core thực tế nếu cần)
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

# Theo dõi log realtime
tail -f train_full.log
```
**Tuning tips:**

- Notes about args and script behavior:
  - `train_yolov8.sh` sẽ tự chuyển một số alias (ví dụ `img`→`imgsz`, `optim`→`optimizer`) và chuẩn hoá boolean (ví dụ `augment=1` → `augment=True`).
  - Một số tham số không được Ultralytics CLI hỗ trợ (ví dụ `ema`) sẽ bị bỏ qua bởi script với cảnh báo; kiểm tra `train_full.log` để thấy `Resolved YOLO args:` và debug nếu cần.
- Model: `yolov8n` (fast) → `yolov8s`/`yolov8m`/`yolov8l` (higher capacity).
- Epochs: 50–200 tùy dataset.
- Img size: 640 tốt cho face; giảm nếu OOM.
- Batch: tăng tới khi OOM (GPU memory limit).
- Workers: tăng để tăng IO (vd. `workers=$(nproc)`).
- Augment/EMA: `augment=1 ema=1` tốt cho robust & stable best.pt.
- Resume: `resume=1` để tiếp run trước.
- Mixed precision: Ultralytics auto dùng FP16 when CUDA available.

**Monitor GPU**: `watch -n1 nvidia-smi`

---

## 📊 Validate & Evaluate
```bash
yolo val model=runs/train/exp/weights/best.pt data=dataset/data.yaml
```
Xem mAP, precision, recall. Nếu thấp: increase epochs, augment, bigger model, check dataset balance.

---

## 🔍 Inference test
```bash
python scripts/infer_with_ultralytics.py --model runs/train/exp/weights/best.pt --image dataset/images/val/some.jpg --conf 0.25
```
Kết quả: annotated image saved as `*_pred.jpg`.

---

## 🐧 Export TFLite cho Raspberry Pi
```bash
# (cần TensorFlow in venv to export tflite)
./scripts/export_to_tflite.sh runs/train/exp/weights/best.pt --quantize float16
```
**On Pi:** prefer `tflite-runtime` over full TF; see `scripts/install_pi_tflite_runtime.sh`.

---

## 🧩 Troubleshooting nhanh
- `Invalid SOS parameters`: run `scripts/repair_images.sh` to repair/quarantine.
- `Dataset images not found`: kiểm tra `dataset/data.yaml` (should use relative `images/train`, `images/val`).
- GPU not used: kiểm tra `nvidia-smi` và `torch.cuda.is_available()`.
- OOM: giảm batch hoặc imgsz.

---

## File đã thêm (trong repo)
- `scripts/convert_vott_to_yolo.py` — converter
- `scripts/setup_env.sh`, `scripts/install_torch_gpu.sh` — environment helpers
- `scripts/repair_images.py`, `scripts/repair_images.sh` — repair images
- `scripts/train_yolov8.sh`, `scripts/smoke_test.sh` — training helpers
- `scripts/export_to_tflite.sh`, `scripts/infer_with_ultralytics.py` — export & inference
- `README_TRAINING.md`, `README_TRAINING_FULL.md` — hướng dẫn (Tiếng Việt)

---

Nếu muốn, tôi có thể:
- Commit các thay đổi vào 1 branch (viết commit message),
- Thêm workflow (GitHub Actions) để chạy smoke-test tự động,
- Thêm script để grid-search hyperparams (bằng for-loop simples).

Bạn muốn tôi làm bước nào tiếp theo? ✅