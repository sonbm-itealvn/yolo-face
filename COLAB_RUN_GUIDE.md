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
# === CELL 2: Giải nén mã nguồn vào /content/yolo-face ===
cd /content
rm -rf yolo-face
unzip -q /content/drive/MyDrive/pmx_face_project/yolov5-face.zip -d /content/yolo-face

# Nếu bên trong zip có thêm 1 tầng thư mục con thì dời lên:
if [ -d "/content/yolo-face/yolov5-face" ]; then
    mv /content/yolo-face/yolov5-face/* /content/yolo-face/
    rm -rf /content/yolo-face/yolov5-face
elif [ -d "/content/yolo-face/yolo-face" ]; then
    mv /content/yolo-face/yolo-face/* /content/yolo-face/
    rm -rf /content/yolo-face/yolo-face
fi

ls -la /content/yolo-face
```

Chuyển thư mục làm việc hiện tại vào `/content/yolo-face` (**Cell 3**):

```python
# === CELL 3: Cài đặt thư viện & Kiểm tra môi trường ===
%cd /content/yolo-face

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

Cấu trúc đích cần đạt bên trong `/content/yolo-face/datasets/`:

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
Tải trực tiếp `WIDER_train.zip`, `WIDER_val.zip` và file nhãn 5 landmarks (`retinaface_gt_v1.1.zip`, ID Google Drive từ `README.md`) bằng `gdown` ngay trên Colab rồi giải nén và convert sang chuẩn 15 cột:

```bash
%%bash
# === CELL 4A: Tải/Giải nén WIDER FACE & chuyển sang chuẩn YOLO-Face 15 cột ===
set -e
pip install -q gdown
mkdir -p /content/raw/widerface/train /content/raw/widerface/val

# 1) Tải trực tiếp WIDER_train.zip và WIDER_val.zip (~1.8GB)
gdown 15hGDLhsx8bLgLcIRD5DhYt5iBxnjNF1M -O /content/raw/widerface/WIDER_train.zip
gdown 1GUCogbp16PMGa39thoMMeWxp7Rp5oM8Q -O /content/raw/widerface/WIDER_val.zip

# Giải nén và đưa images vào đúng đường dẫn train/images và val/images
unzip -q -o /content/raw/widerface/WIDER_train.zip -d /content/raw/widerface/
unzip -q -o /content/raw/widerface/WIDER_val.zip -d /content/raw/widerface/
rm -rf /content/raw/widerface/train/images /content/raw/widerface/val/images
mv /content/raw/widerface/WIDER_train/images /content/raw/widerface/train/images
mv /content/raw/widerface/WIDER_val/images /content/raw/widerface/val/images
rm -rf /content/raw/widerface/WIDER_train /content/raw/widerface/WIDER_val

# 2) Tải trực tiếp file nhãn 5 landmarks (retinaface_gt_v1.1.zip) theo link trong README.md
gdown 1tU_IjyOwGQfGNUvZGwWWM4SwxKp2PUQ8 -O /content/raw/widerface/retinaface_gt_v1.1.zip
unzip -q -o /content/raw/widerface/retinaface_gt_v1.1.zip -d /content/raw/widerface/gt_tmp

# Copy label.txt vào đúng vị trí train/label.txt và val/label.txt
cp $(find /content/raw/widerface/gt_tmp -path "*/train/label.txt" | head -n 1) /content/raw/widerface/train/label.txt
cp $(find /content/raw/widerface/gt_tmp -path "*/val/label.txt" | head -n 1) /content/raw/widerface/val/label.txt
rm -rf /content/raw/widerface/gt_tmp /content/raw/widerface/retinaface_gt_v1.1.zip

# Kiểm tra nhanh trước khi convert (phải thấy cả images/ và label.txt)
ls -la /content/raw/widerface/train /content/raw/widerface/val

# 3) Chạy script convert của repo
cd /content/yolo-face
rm -rf datasets/widerface
mkdir -p datasets/widerface/train datasets/widerface/val
python data/train2yolo.py /content/raw/widerface/train datasets/widerface/train
python data/val2yolo.py /content/raw/widerface datasets/widerface/val

# Tách gọn *.jpg vào images/ và *.txt vào labels/ cho đồng bộ cấu trúc
for split in train val; do
    mkdir -p datasets/widerface/$split/images datasets/widerface/$split/labels
    mv datasets/widerface/$split/*.jpg datasets/widerface/$split/images/
    mv datasets/widerface/$split/*.txt datasets/widerface/$split/labels/
done

echo "Done! Train images: $(ls datasets/widerface/train/images | wc -l) | Val images: $(ls datasets/widerface/val/images | wc -l)"
```

---

### 2.1b. Script tải các bộ dữ liệu còn lại (`DARK FACE` & `COCO-Face`) (**Cell 4-DL**)

Chạy 2 Cell tải dữ liệu bên dưới **trước khi chạy Bước 2.2 và 2.3** để kéo đủ `DARK FACE` và `COCO-Face` vào `/content/raw/`:

#### A. Tải `DARK FACE` (6,000 ảnh tối thực tế) vào `/content/raw/dark_face/`
* **Cách 1 (Khuyên dùng – tải `DarkFace_Train_2021.zip` từ trang chính thức [CVPRW LowLight](https://flyywh.github.io/CVPRW2019LowLight/) lên Google Drive rồi giải nén):**
```bash
%%bash
# === CELL 4-DL1 (Cách 1): Giải nén DARK FACE từ Drive vào /content/raw/dark_face ===
set -e
mkdir -p /content/raw/dark_face_tmp /content/raw/dark_face

unzip -q -o /content/drive/MyDrive/pmx_face_project/raw_datasets/DarkFace_Train_2021.zip -d /content/raw/dark_face_tmp

# Tự động tìm thư mục image/ và label/ bên trong file zip
IMG_DIR=$(find /content/raw/dark_face_tmp -type d -name "image" | head -n 1)
LBL_DIR=$(find /content/raw/dark_face_tmp -type d -name "label" | head -n 1)

rm -rf /content/raw/dark_face/image /content/raw/dark_face/label
mv "$IMG_DIR" /content/raw/dark_face/image
mv "$LBL_DIR" /content/raw/dark_face/label
rm -rf /content/raw/dark_face_tmp

echo "DARK FACE ready: images=$(ls /content/raw/dark_face/image | wc -l), labels=$(ls /content/raw/dark_face/label | wc -l)"
```

* **Cách 2 (Tải trực tiếp từ Hugging Face nếu bạn dùng repo trên Hugging Face, ví dụ `hieupth/dark_face`):**
```python
# === CELL 4-DL1 (Cách 2 - Thay thế Cách 1): Tải DARK FACE từ Hugging Face ===
from datasets import load_dataset
from pathlib import Path

ds = load_dataset("hieupth/dark_face")  # Đổi tên repo HF nếu bạn dùng mirror khác
out_img = Path("/content/raw/dark_face/image")
out_lbl = Path("/content/raw/dark_face/label")
out_img.mkdir(parents=True, exist_ok=True)
out_lbl.mkdir(parents=True, exist_ok=True)

idx = 0
for split in ds.keys():
    for item in ds[split]:
        img = item["image"]
        w, h = img.size
        img.save(out_img / f"{idx:05d}.png")
        # Hỗ trợ cấu trúc phổ biến: objects['bbox'] hoặc faces/bboxes dạng [x1, y1, x2, y2] hoặc [x, y, w, h]
        boxes = item.get("objects", {}).get("bbox", []) if isinstance(item.get("objects"), dict) else item.get("bboxes", [])
        lines = [str(len(boxes))]
        for b in boxes:
            x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
            lines.append(f"{x1} {y1} {x2} {y2}")
        (out_lbl / f"{idx:05d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        idx += 1

print(f"Exported {idx} DARK FACE samples to /content/raw/dark_face/")
```

#### B. Tải `COCO-Face` (Ảnh COCO 2017 + Nhãn khuôn mặt từ `HapKoM/coco-faces`) vào `/content/raw/coco_face/`
```bash
%%bash
# === CELL 4-DL2: Tải nhãn COCO-Face & ảnh COCO 2017 (xóa zip ngay sau khi giải nén để tiết kiệm ổ đĩa Colab) ===
set -e
mkdir -p /content/raw/coco_src
cd /content/raw/coco_src

# 1) Tải nhãn khuôn mặt COCO-Face (train2017.txt, val2017.txt dạng: filename x1 y1 x2 y2)
rm -rf coco-faces
git clone --depth 1 https://github.com/HapKoM/coco-faces.git

# 2) Tải ảnh gốc COCO 2017 val (~1GB) và train (~18GB)
wget -q --show-progress http://images.cocodataset.org/zips/val2017.zip
unzip -q val2017.zip && rm -f val2017.zip

wget -q --show-progress http://images.cocodataset.org/zips/train2017.zip
unzip -q train2017.zip && rm -f train2017.zip

echo "COCO 2017 downloaded: train=$(ls train2017 | wc -l), val=$(ls val2017 | wc -l)"
```

Chạy tiếp **Cell 4-DL3** để lọc lấy **12,000 ảnh `train`** (khuôn mặt $\ge 16\text{ px}$) và tách **`val_5pct`** (từ `val2017`, hoàn toàn tách biệt với `train`). Vì nhãn trong `HapKoM/coco-faces` có dạng **`filename x1 y1 x2 y2` đã chuẩn hóa `[0, 1]`**, Cell này xuất thẳng sang chuẩn **15 cột YOLO-Face** vào `/content/yolo-face/datasets/coco_face/` (không cần chạy lại `Cell 4C`):

```python
# === CELL 4-DL3: Chuyển COCO-Face (x1 y1 x2 y2 chuẩn hóa [0,1]) thẳng sang chuẩn 15 cột ===
import random, shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

def parse_coco_faces_txt(txt_path: Path):
    by_img = defaultdict(list)
    for ln in txt_path.read_text(encoding='utf-8').splitlines():
        parts = ln.strip().split()
        if len(parts) >= 5:
            fname = Path(parts[0]).name
            x1, y1, x2, y2 = map(float, parts[1:5])
            by_img[fname].append((x1, y1, x2, y2))
    return by_img

def export_subset_15col(by_img, src_img_dir: Path, dst_root: Path, max_imgs=None, min_box_px=16, seed=42):
    dst_img = dst_root / 'images'
    dst_lbl = dst_root / 'labels'
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    names = sorted(by_img.keys())
    if max_imgs and len(names) > max_imgs:
        random.Random(seed).shuffle(names)
        names = names[:max_imgs]

    saved = 0
    for name in names:
        src_p = src_img_dir / name
        if not src_p.is_file():
            continue
        with Image.open(src_p) as im:
            w, h = im.size
        yolo_rows = []
        seen = set()
        for x1, y1, x2, y2 in by_img[name]:
            x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
            y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
            nw, nh = x2 - x1, y2 - y1
            if nw * w < min_box_px or nh * h < min_box_px:
                continue
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            row = f'0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} -1 -1 -1 -1 -1 -1 -1 -1 -1 -1'
            if row not in seen:
                seen.add(row)
                yolo_rows.append(row)
        if not yolo_rows:
            continue
        shutil.copy2(src_p, dst_img / name)
        (dst_lbl / f'{src_p.stem}.txt').write_text('\n'.join(yolo_rows) + '\n', encoding='utf-8')
        saved += 1
    return saved

src = Path('/content/raw/coco_src')
train_map = parse_coco_faces_txt(src / 'coco-faces' / 'train2017.txt')
val_map = parse_coco_faces_txt(src / 'coco-faces' / 'val2017.txt')

n_train = export_subset_15col(train_map, src / 'train2017', Path('/content/yolo-face/datasets/coco_face/train'), max_imgs=12000, min_box_px=16)
n_val = export_subset_15col(val_map, src / 'val2017', Path('/content/yolo-face/datasets/coco_face/val_5pct'), max_imgs=None, min_box_px=8)
print(f'COCO-Face 15-col ready: train={n_train}, val_5pct={n_val}')
```

---

### 2.2. Chuẩn bị `DARK FACE` từ Hugging Face hoặc ZIP (**Cell 4B**)
Nếu bạn tải sẵn bộ DARK FACE (6,000 ảnh + 6,000 file `.txt` chứa `num_faces` và `x1 y1 x2 y2`) vào `/content/raw/dark_face/image` và `/content/raw/dark_face/label`, chạy thẳng script đã viết sẵn:

```bash
%%bash
# === CELL 4B: Chuyển DARK FACE sang 15 cột & tách 5,000 train / 1,000 val ===
cd /content/yolo-face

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
cd /content/yolo-face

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
cd /content/yolo-face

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
cd /content/yolo-face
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
%cd /content/yolo-face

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
cd /content/yolo-face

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
cd /content/yolo-face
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
