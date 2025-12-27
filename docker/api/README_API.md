# API Docker for Facedia (Tiếng Việt)

Mục tiêu: Một API đơn giản để người dùng gửi ảnh (curl / Postman), API trả về danh sách label + bbox. Bao gồm:
- Endpoint `/api/upload` để nhận file (lưu vào `datasets/` với tên thời điểm, trả về `filename` + `predictions`). **Lưu ý: thư mục `datasets` KHÔNG được truy cập trực tiếp qua URL.**
- Endpoint `/api/predict` để nhận file và trả về predictions (không lưu)
- Endpoint `/api/wakeup` để kiểm tra trạng thái server (liveness)
- Ghi chú: Hiện tại chưa có model; API trả về `predictions: []` - khi bạn cung cấp model, chúng ta sẽ chạy inference.

Folder structure (tại `docker/api`):
```
Dockerfile
requirements.txt
app.py
scripts/convert_model.py
datasets/  # nơi lưu ảnh upload
README_API.md
postman_collection.json
```

### Quy tắc lưu ảnh
- Ảnh upload được kiểm tra bằng Pillow; nếu invalid hoặc không phải định dạng hỗ trợ (jpg/png/webp/bmp), API trả về rỗng và KHÔNG lưu ảnh.
- Tên file lưu: `YYYYMMDDhhmmssffffff.ext` (UTC, không dấu gạch ngang) để tránh trùng.

### Convert model trước khi deploy lên Pi
- Dùng `scripts/convert_model.py` để convert `model.pt` sang TFLite (yêu cầu `ultralytics` + TF in env):
```bash
python scripts/convert_model.py --model runs/train/exp/weights/best.pt --out export --format tflite --quantize float16
```
- Copy file TFLite (ví dụ `model.tflite`) vào container hoặc mount volume và set `MODEL_PATH` env var.

### Build & run (local / dev)
```bash
cd docker
docker-compose up --build
# API will be available on http://localhost:8000
```

### Example curl (upload)
```bash
curl -F "file=@/path/to/img.jpg" http://localhost:8000/api/upload
```

### Notes & next steps
- Khi bạn có model TFLite, we will add inference in `app.py` to load the TFLite model and return real predictions.
- Currently `scripts/convert_model.py` attempts to call `ultralytics export` for convenience; you can also run conversion on your training machine then copy the artifact into `docker/api/model/`.

