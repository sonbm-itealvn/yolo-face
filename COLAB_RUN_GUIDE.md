# HƯỚNG DẪN CHẠY TỪ ĐẦU ĐẾN CUỐI TRÊN GOOGLE COLAB (PMX FACE DETECTION – LOW-LIGHT 10 LUX)

Tài liệu này hướng dẫn từng bước (từng Cell) để bạn chạy trọn vẹn quy trình **Giai đoạn 1 → Giai đoạn 5** (chuẩn bị dữ liệu công khai, kiểm tra leakage, đo baseline, kiểm chứng sampler 50/30/20, huấn luyện fine-tune low-light, đánh giá lại và xuất ONNX cho Ambarella CV75) trên **Google Colab**.

---

## BƯỚC 0: Thiết lập Runtime & Kết nối Google Drive

1. Mở [Google Colab](https://colab.research.google.com/) → Tạo Notebook mới.
2. Vào menu **Runtime → Change runtime type → Hardware accelerator: `T4 GPU` (hoặc `L4` / `A100`)**.
3. Chạy **Cell 1** để kiểm tra GPU và gắn Google Drive (giúp lưu checkpoint `best.pt` và dataset không bị mất khi Colab ngắt kết nối):

```python
# === CELL 1: Kiểm tra GPU & Mount Google Drive ===
!nvidia-smi

from google.colab import drive
drive.mount('/content/drive')

# Tạo thư mục lưu kết quả lâu dài trên Drive
!mkdir -p /content/drive/MyDrive/pmx_face_project/runs
!mkdir -p /content/drive/MyDrive/pmx_face_project/weights
!mkdir -p /content/drive/MyDrive/pmx_face_project/raw_datasets
```

---

## BƯỚC 1: Đưa mã nguồn `yolov5-face` lên Google Colab

Nén thư mục `d:\yolov5-face` trên máy bạn thành file `yolov5-face.zip` (đã có sẵn `tools/`, `utils/lowlight.py`, `data/hyp.lowlight.yaml`, `data/mixed_lowlight.yaml`...) rồi tải lên `/content/drive/MyDrive/pmx_face_project/yolov5-face.zip` *(hoặc đẩy lên GitHub cá nhân rồi `git clone`)*.

Chạy **Cell 2**:

```bash
%%bash
# === CELL 2: Giải nén mã nguồn vào /content/yolov5-face ===
cd /content
rm -rf yolov5-face
unzip -q /content/drive/MyDrive/pmx_face_project/yolov5-face.zip -d /content/yolov5-face

# Nếu bên trong zip có thêm 1 tầng thư mục yolov5-face/yolov5-face thì dời lên:
if [ -d "/content/yolov5-face/yolov5-face" ]; then
    mv /content/yolov5-face/yolov5-face/* /content/yolov5-face/
    rm -rf /content/yolov5-face/yolov5-face
fi

ls -la /content/yolov5-face
```

Chuyển thư mục làm việc hiện tại vào `/content/yolov5-face` (**Cell 3**):

```python
# === CELL 3: Cài đặt thư viện & Kiểm tra môi trường ===
%cd /content/yolov5-face

!pip install -q pyyaml tqdm opencv-python-headless pillow scipy thop onnx onnxruntime datasets

import torch, cv2, numpy, yaml
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | NumPy: {numpy.__version__} | OpenCV: {cv2.__version__}")
```

> **Lưu ý tương thích Colab mới (NumPy ≥ 1.24 / PyTorch ≥ 2.6):**
> Chạy nhanh đoạn lệnh bên dưới ở **Cell 3b** để vá lỗi `np.int` cũ của repo `yolov5-face` (tránh lỗi `AttributeError: module 'numpy' has no attribute 'int'` trên Colab):

```python
# === CELL 3b: Vá nhanh np.int -> int trong utils/face_datasets.py (nếu Colab dùng NumPy >= 1.24) ===
from pathlib import Path
p = Path('utils/face_datasets.py')
text = p.read_text(encoding='utf-8')
if 'np.int)' in text:
    p.write_text(text.replace('np.int)', 'int)'), encoding='utf-8')
    print('Patched np.int -> int in utils/face_datasets.py')
else:
    print('Already patched.')
```

---

## BƯỚC 2: Chuẩn bị 3 Bộ Dữ Liệu Công Khai (`WIDER FACE`, `COCO-Face`, `DARK FACE`)

Cấu trúc đích cần đạt bên trong `/content/yolov5-face/datasets/`:

```text
datasets/
├── widerface/
│   ├── train/ (images/, labels/)   # ~12,880 ảnh (Box + 5 landmarks)
│   └── val/   (images/, labels/)   #  ~3,226 ảnh
├── coco_face/
│   ├── train/    (images/, labels/) # ~12,000 ảnh (Box + '-1' landmarks)
│   └── val_5pct/ (images/, labels/) # Tập 5% đánh giá KPI
└── dark_face/
    ├── train/ (images/, labels/)   # 5,000 ảnh (Box + '-1' landmarks)
    └── val/   (images/, labels/)   # 1,000 ảnh (tách liên tiếp)
```

### 2.1. Chuẩn bị `WIDER FACE` (**Cell 4A**)
Tải `WIDER_train.zip`, `WIDER_val.zip` và file nhãn 5 landmarks (`retinaface_gt_v1.1.zip` theo link trong `README.md`) lên Drive rồi giải nén vào `/content/raw/widerface/`, sau đó chạy:

```bash
%%bash
# === CELL 4A: Chuyển WIDER FACE sang chuẩn YOLO-Face 15 cột ===
cd /content/yolov5-face
mkdir -p datasets/widerface/train datasets/widerface/val

python data/train2yolo.py /content/raw/widerface/train datasets/widerface/train
python data/val2yolo.py /content/raw/widerface datasets/widerface/val
```

### 2.2. Chuẩn bị `DARK FACE` từ Hugging Face hoặc ZIP (**Cell 4B**)
Nếu bạn tải sẵn bộ DARK FACE (6,000 ảnh + 6,000 file `.txt` chứa `num_faces` và `x1 y1 x2 y2`) vào `/content/raw/dark_face/image` và `/content/raw/dark_face/label`, chạy thẳng script đã viết sẵn:

```bash
%%bash
# === CELL 4B: Chuyển DARK FACE sang 15 cột & tách 5,000 train / 1,000 val ===
cd /content/yolov5-face

python tools/prepare_darkface.py \
    --images-dir /content/raw/dark_face/image \
    --labels-dir /content/raw/dark_face/label \
    --out-dir datasets/dark_face \
    --val-count 1000
```

### 2.3. Chuẩn bị `COCO-Face` (`train` ~12,000 ảnh và `val_5pct`) (**Cell 4C**)
Nếu nhãn `COCO-Face` của bạn đang ở dạng YOLO 5 cột (`0 cx cy w h`), dùng lại chính `tools/prepare_darkface.py` với `--val-count 0` để tự động thêm 10 cột `-1` thành chuẩn 15 cột:

```bash
%%bash
# === CELL 4C: Chuyển COCO-Face train & val_5pct sang chuẩn 15 cột ===
cd /content/yolov5-face

python tools/prepare_darkface.py \
    --images-dir /content/raw/coco_face/train/images \
    --labels-dir /content/raw/coco_face/train/labels \
    --out-dir datasets/coco_face \
    --val-count 0

# Tương tự cho tập đánh giá 5% (đặt vào datasets/coco_face/val_5pct)
python tools/prepare_darkface.py \
    --images-dir /content/raw/coco_face/val_5pct/images \
    --labels-dir /content/raw/coco_face/val_5pct/labels \
    --out-dir datasets/coco_face_val_tmp \
    --val-count 0

mv datasets/coco_face_val_tmp/train datasets/coco_face/val_5pct
rm -rf datasets/coco_face_val_tmp
```

---

## BƯỚC 3 (GIAI ĐOẠN 1): Kiểm Tra Data Leakage 3 Lớp

Chạy **Cell 5** để xác nhận không có bất kỳ rò rỉ dữ liệu nào giữa tập train và 2 tập eval (`COCO-Face 5%`, `DARK FACE val`) trên cả 3 lớp (`Stem/ID`, `MD5`, `dHash <= 6`):

```bash
%%bash
# === CELL 5: Kiểm tra Data Leakage 3 lớp ===
cd /content/yolov5-face

python tools/check_leakage.py \
    --train datasets/widerface/train datasets/coco_face/train datasets/dark_face/train \
    --eval datasets/coco_face/val_5pct datasets/dark_face/val \
    --dhash-thresh 6 \
    --json-out /content/drive/MyDrive/pmx_face_project/runs/leakage_report.json
```

* **Cổng kiểm duyệt (Gate 1):** Phải in ra `Status : PASS (no leakage)` và cả 3 lớp bằng `0`. Nếu phát hiện trùng dHash/MD5, xóa các ảnh trùng khỏi tập train rồi chạy lại cho đến khi `PASS`.

---

## BƯỚC 4 (GIAI ĐOẠN 2): Đo Mốc Baseline (`width = 0.13`)

Copy trọng số baseline `baseline_w013.pt` từ Google Drive vào `weights/baseline_w013.pt`, sau đó chạy **Cell 6** với bộ tham số đánh giá khóa cứng (`img-size 640`, `conf-thres 0.001`, `iou-thres 0.6`):

```bash
%%bash
# === CELL 6: Đo AP@0.5 của Baseline trên COCO-Face 5% và DARK FACE val ===
cd /content/yolov5-face
cp /content/drive/MyDrive/pmx_face_project/weights/baseline_w013.pt weights/baseline_w013.pt

echo ">>> 1. Baseline on COCO-Face 5%"
python test.py \
    --weights weights/baseline_w013.pt \
    --data data/coco_face_5pct.yaml \
    --img-size 640 \
    --batch-size 32 \
    --conf-thres 0.001 \
    --iou-thres 0.6 \
    --task val \
    --project /content/drive/MyDrive/pmx_face_project/runs/eval \
    --name baseline_coco5

echo ">>> 2. Baseline on DARK FACE val"
python test.py \
    --weights weights/baseline_w013.pt \
    --data data/dark_face_val.yaml \
    --img-size 640 \
    --batch-size 32 \
    --conf-thres 0.001 \
    --iou-thres 0.6 \
    --task val \
    --project /content/drive/MyDrive/pmx_face_project/runs/eval \
    --name baseline_darkface
```

* **Ghi lại 2 con số ở cột `mAP@.5` dòng `all`:**
  * $\text{AP}_{\text{COCO-Face 5\%}}$ (điền vào Mục 2 & Mục 4 báo cáo)
  * $\text{AP}_{\text{DARK FACE val}}$ (điền vào Mục 2 & Mục 4 báo cáo)
  * $\text{Gap}_0 = \text{AP}_{\text{COCO-Face 5\%}} - \text{AP}_{\text{DARK FACE val}}$

---

## BƯỚC 5 (GIAI ĐOẠN 3): Kiểm Chứng Sampler 50/30/20 & Ảnh Synthetic 10lux

Chạy **Cell 7** để kiểm tra tỷ lệ lấy mẫu thực tế trên **100 batches**, đảm bảo 0 ảnh rò rỉ và hiển thị 3 ảnh batch mẫu ngay trên Colab:

```python
# === CELL 7: Verify Sampler 50/30/20 trên 100 batches & xem ảnh preview ===
%cd /content/yolov5-face

!python tools/verify_sampler.py \
    --data data/mixed_lowlight.yaml \
    --hyp data/hyp.lowlight.yaml \
    --img-size 640 \
    --batch-size 32 \
    --num-batches 100 \
    --workers 2 \
    --save-batches 3 \
    --save-dir runs/verify_sampler \
    --eval datasets/coco_face/val_5pct

from IPython.display import Image, display
for i in range(3):
    print(f"--- Preview Batch {i} ---")
    display(Image(filename=f"runs/verify_sampler/verify_batch{i}.jpg"))
```

* **Cổng kiểm duyệt (Gate 3):**
  * Tỷ lệ thực nghiệm trên 100 batches đạt `Well-lit ~0.50`, `Synth 10lux ~0.30`, `Real dark ~0.20` (sai số $< \pm 2\%$).
  * `Eval leakage : 0 forbidden images sampled`.
  * Quan sát ảnh preview: khung bbox và 5 điểm landmarks khớp khuôn mặt; ảnh tối synthetic có độ tối và nhiễu hạt thực tế, không bị đen kịt 100%.

---

## BƯỚC 6 (GIAI ĐOẠN 4): Huấn Luyện Fine-Tune Low-Light 50/30/20

### 6.1. Chỉnh ngưỡng lưu `best.pt` trong `train.py` (**Cell 8a**)
Mặc định `train.py` chỉ bắt đầu chạy validation và lưu `best.pt` khi `epoch > 20`. Khi fine-tune 80 epochs, nên hạ xuống `epoch >= 5`:

```python
# === CELL 8a: Cho phép eval & lưu best.pt sớm từ epoch >= 5 ===
from pathlib import Path
p = Path('train.py')
txt = p.read_text(encoding='utf-8')
if 'and epoch > 20:' in txt:
    p.write_text(txt.replace('and epoch > 20:', 'and epoch >= 5:'), encoding='utf-8')
    print('Updated train.py: validation starts at epoch >= 5')
```

### 6.2. Chạy lệnh Training (**Cell 8b**)
Lưu trực tiếp vào Google Drive (`--project /content/drive/MyDrive/pmx_face_project/runs/train`) để không bị mất kết quả nếu Colab ngắt phiên:

```bash
%%bash
# === CELL 8b: Run 1 - Fine-tune mixed 50/30/20 ===
cd /content/yolov5-face

python train.py \
    --weights weights/baseline_w013.pt \
    --cfg models/your_w013.yaml \
    --data data/mixed_lowlight.yaml \
    --hyp data/hyp.lowlight.yaml \
    --epochs 80 \
    --batch-size 32 \
    --img-size 640 640 \
    --device 0 \
    --workers 2 \
    --project /content/drive/MyDrive/pmx_face_project/runs/train \
    --name lowlight_50_30_20
```

> **Nếu bị ngắt kết nối giữa chừng trên Colab**, chạy tiếp từ checkpoint gần nhất bằng lệnh:
> ```bash
> !python train.py --resume /content/drive/MyDrive/pmx_face_project/runs/train/lowlight_50_30_20/weights/last.pt
> ```

---

## BƯỚC 7 (GIAI ĐOẠN 5): Đánh Giá Lại `best.pt` & Xuất ONNX Cho CV75

Chạy **Cell 9** sau khi training kết thúc:

```bash
%%bash
# === CELL 9: Đánh giá lại best.pt & Xuất ONNX ===
cd /content/yolov5-face
BEST_PT="/content/drive/MyDrive/pmx_face_project/runs/train/lowlight_50_30_20/weights/best.pt"

echo ">>> 1. Evaluate Mixed 50/30/20 on COCO-Face 5% (Target >= 93.0%)"
python test.py \
    --weights "$BEST_PT" \
    --data data/coco_face_5pct.yaml \
    --img-size 640 \
    --batch-size 32 \
    --conf-thres 0.001 \
    --iou-thres 0.6 \
    --task val \
    --project /content/drive/MyDrive/pmx_face_project/runs/eval \
    --name mixed_50_30_20_coco5

echo ">>> 2. Evaluate Mixed 50/30/20 on DARK FACE val"
python test.py \
    --weights "$BEST_PT" \
    --data data/dark_face_val.yaml \
    --img-size 640 \
    --batch-size 32 \
    --conf-thres 0.001 \
    --iou-thres 0.6 \
    --task val \
    --project /content/drive/MyDrive/pmx_face_project/runs/eval \
    --name mixed_50_30_20_darkface

echo ">>> 3. Export Fixed-Shape ONNX (640x640, batch 1) for Ambarella CV75"
python export.py \
    --weights "$BEST_PT" \
    --img_size 640 640 \
    --batch_size 1
```

* **Kiểm tra đầu ra ONNX:**
  * Sinh ra file `best.onnx` ngay cạnh `best.pt` trên Google Drive.
  * Log phải in `pred's shape is (1, 25200, 16)` và sai số `max(|torch_pred - onnx_pred|) < 1e-4`.

---

## XỬ LÝ NHANH CÁC LỖI THƯỜNG GẶP TRÊN GOOGLE COLAB

| Lỗi gặp phải | Nguyên nhân | Cách sửa nhanh trên Colab |
| :--- | :--- | :--- |
| `AttributeError: module 'numpy' has no attribute 'int'` | Colab cài NumPy ≥ 1.24, trong khi repo cũ dùng `np.int` | Chạy **Cell 3b** ở trên (đổi `np.int` → `int`). |
| `UnpicklingError: Weights only load failed` (PyTorch ≥ 2.6) | PyTorch 2.6+ đổi mặc định `torch.load(..., weights_only=True)` | Đặt biến môi trường trước khi chạy lệnh: `export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. |
| `CUDA out of memory` trên GPU T4 (15GB) | `batch-size 32` vượt RAM GPU khi bật mosaic | Giảm xuống `--batch-size 16` (code tự tăng `accumulate` để giữ nominal batch size 64). |
| `RuntimeError: DataLoader worker killed` / nghẽn RAM | Colab free chỉ có ~12GB RAM CPU và 2 vCPU | Giữ `--workers 2` (hoặc `--workers 0` khi debug) và không bật `--cache-images`. |
| `KeyError: 'landmark'` | Dùng nhầm `data/hyp.finetune.yaml` gốc | Luôn dùng `--hyp data/hyp.lowlight.yaml` (đã có sẵn `landmark: 0.005`). |
