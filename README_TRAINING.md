# Hướng dẫn Training (Tiếng Việt) ✅

Mục tiêu: Chuẩn bị dataset xuất từ VoTT, train YOLOv8, kiểm tra inference và xuất model cho Raspberry Pi.

## Yêu cầu trước khi bắt đầu
- Đã mount folder dataset vào WSL (ví dụ: `/home/nhan/facedia-research/VOTT2025`).
- Virtual environment đã được tạo và kích hoạt:
```bash
./scripts/setup_env.sh --apt-install   # (lần đầu)
source .venv/bin/activate
```
- Các package cần thiết đã cài (`ultralytics`, `torch`, `opencv-python-headless`, `Pillow`, `onnx`, `onnxruntime`).

---

## Các bước chính

### 1) Convert VoTT → YOLO (nếu chưa)
Kiểm tra mapping bằng `--dry-run`:
```bash
python scripts/convert_vott_to_yolo.py \
  --vott ~/facedia-research/VOTT2025/vott-json-export/FaceDia_Py_Export.json \
  --images-dir ~/facedia-research/VOTT2025/vott-json-export \
  --out-dir dataset --dry-run --dry-run-n 100 --recursive \
  --path-map /home/jovyan/datasets/VOTT2025=/home/nhan/facedia-research/VOTT2025/vott-json-export
```

Nếu ổn, chạy convert thật:
```bash
python scripts/convert_vott_to_yolo.py \
  --vott ~/facedia-research/VOTT2025/vott-json-export/FaceDia_Py_Export.json \
  --images-dir ~/facedia-research/VOTT2025/vott-json-export \
  --out-dir dataset --recursive
```

Kiểm tra file:
```bash
ls -la dataset/images/train | wc -l
ls -la dataset/images/val | wc -l
ls -la dataset/labels/train | wc -l
head -n 3 dataset/labels/train/*.txt
```

---

### 2) Kiểm tra nhanh (visualize 1 sample)
```bash
python - <<PY
from PIL import Image, ImageDraw
from pathlib import Path
img = next(Path('dataset/images/train').iterdir())
lab = Path('dataset/labels/train') / (img.stem + '.txt')
im = Image.open(img); w,h = im.size
with open(lab) as f:
  for line in f:
    cls,x,y,ww,hh = map(float,line.split())
    x1,y1,x2,y2 = (x-ww/2)*w,(y-hh/2)*h,(x+ww/2)*w,(y+hh/2)*h
    ImageDraw.Draw(im).rectangle([x1,y1,x2,y2],outline='red',width=2)
im.save('sample_annot.jpg')
print('Saved sample_annot.jpg')
PY
```

---

### 3) Smoke-training (1 epoch) — test pipeline trên GPU
```bash
./scripts/train_yolov8.sh dataset/data.yaml --model yolov8n.pt --epochs 1 --img 640 --batch 16 device=0
```
- `device=0` ép dùng GPU 0 (RTX 3060). Monitor GPU: `watch -n1 nvidia-smi`

### 4) Full training (gợi ý)
- Model: bắt đầu `yolov8n` hoặc `yolov8s`, scale lên `m/l` nếu cần độ chính xác.
- Epochs: 50–200 tùy dataset.
- Img size: 640 hợp với faces; giảm nếu OOM.
- Batch: lớn nhất GPU cho phép, nếu OOM giảm batch.

Ví dụ:
```bash
./scripts/train_yolov8.sh dataset/data.yaml --model yolov8s.pt --epochs 100 --img 640 --batch 16 device=0
```

---

### 5) Validate & Inference
- Validate:
```bash
yolo val model=runs/train/exp/weights/best.pt data=dataset/data.yaml
```
- Inference:
```bash
python scripts/infer_with_ultralytics.py --model runs/train/exp/weights/best.pt --image path/to/test.jpg --conf 0.25
```

---

### 6) Export sang TFLite (Raspberry Pi)
- Export float16 cho Pi 4:
```bash
./scripts/export_to_tflite.sh runs/train/exp/weights/best.pt --quantize float16
```
- Trên Pi cài `tflite-runtime` nhẹ thay vì full TensorFlow (script: `scripts/install_pi_tflite_runtime.sh`).

---

## Tips tuning nhanh
- Dùng augmentation (Ultralytics mặc định) để tăng robustness.
- Nếu imbalance class (chỉ có 1 class ở đây) -> balance bằng augmentation.
- Dùng mixup, mosaic, và tăng epoch nếu underfitting.

---

## Smoke-test tự động
Sử dụng script `scripts/smoke_test.sh` (mô tả bên dưới) để chạy: verify dataset → 1 epoch train → inference → nvidia-smi snapshot.
## Sửa ảnh hỏng tự động (repair)
Một số ảnh JPEG có thể bị corrupt hoặc encoded không chuẩn (ví dụ thông báo "Invalid SOS parameters for sequential JPEG"). Mình đã thêm script `scripts/repair_images.py` để:
- quét `dataset/images` tìm ảnh lỗi;
- thử fix bằng Pillow (re-encode);
- fallback sang `jpegtran` (nếu có) để repair;
- nếu không sửa được, di chuyển file vào `dataset/quarantine` và lưu danh sách `dataset/quarantined.txt`.

Cách chạy:
```bash
# cài jpegtran và chạy với quyền sudo nếu cần (script wrapper sẽ tự cài):
chmod +x scripts/repair_images.sh
./scripts/repair_images.sh --dataset dataset --fix --jpegtran

# nếu chỉ muốn kiểm tra mà không sửa:
python scripts/repair_images.py --dataset dataset --dry-run
```

Sau khi chạy, xem `dataset/repair_report.txt` và `dataset/quarantined.txt` để biết chi tiết.
---

Nếu bạn muốn, mình có thể commit `README_TRAINING.md` vào repo và/hoặc chỉnh thêm nội dung chi tiết theo yêu cầu của bạn.
