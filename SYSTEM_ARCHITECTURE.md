# HỆ THỐNG KIẾN TRÚC DỰ ÁN PMX FACE DETECTION (CV75 DEPLOYMENT)

Tài liệu này mô tả chi tiết kiến trúc hệ thống hiện tại của dự án phát hiện khuôn mặt và điểm đặc trưng (Face & Landmark Detection), cùng với phân tích chuyên sâu về luồng dữ liệu, cấu trúc module, và cơ chế triển khai tối ưu trên chip biên chuyên dụng **Ambarella CV75 SoC (CVflow® 3.0 Engine)**.

---

## 1. TỔNG QUAN HỆ THỐNG (SYSTEM OVERVIEW)

### 1.1. Mục tiêu dự án (Mission Statement)
Xây dựng một hệ thống phát hiện khuôn mặt thời gian thực (Real-time Edge Face Detection) với độ chính xác cao và độ trễ cực thấp, tích hợp trích xuất 5 điểm mốc khuôn mặt (5 facial landmarks: 2 mắt, đỉnh mũi, 2 khóe miệng), được tối ưu hóa chuyên biệt cho bộ vi xử lý thị giác biên **Ambarella CV75**.

### 1.2. Các chỉ số hiệu năng cốt lõi (Target KPIs)
* **Tốc độ suy luận (Inference Speed)**: Đạt **48 ~ 60 FPS** trên SoC Ambarella CV75 (đối chuẩn trực tiếp với mô hình Ambarella RetinaFace chuẩn).
* **Độ chính xác chuẩn (AP on COCO-Face 5%)**: Đạt **93.0% ~ 95.0% AP**.
* **Khả năng chạy Demo thực tế (Real-Time Edge Demo)**: Hoạt động trơn tru theo luồng Camera MIPI -> Hardware IDSP -> NPU CVflow -> Arm Postprocess -> OSD/RTSP Output.
* **Độ bền vững trong môi trường thiếu sáng (Low-light Robustness - 10lux)**: Nhận diện ổn định dưới ánh sáng yếu 10lux.
* **Thu hẹp khoảng cách miền (Domain Gap Reduction)**: Kết quả đánh giá trên **NCU Low-light Benchmark Dataset (10lux)** tiệm cận với độ chính xác trên tập COCO-Face 5% subset.

---

## 2. KIẾN TRÚC MÔ HÌNH HỌC SÂU (DEEP LEARNING MODEL ARCHITECTURE)

Hệ thống được phát triển dựa trên nền tảng **YOLOv5-Face / YOLOv8n-Face**, được tinh chỉnh cấu trúc siêu nhẹ (width_multiple = 0.13) để thỏa mãn ngân sách tính toán khắt khe của chip biên.

```
                           +--------------------------+
                           |   Input Image (3xHxW)    |
                           +--------------------------+
                                        |
                                        v
                           +--------------------------+
                           |  StemBlock / Focus Layer |  Stride 2 / P2
                           +--------------------------+
                                        |
                                        v
                           +--------------------------+
                           |    Backbone (ShuffleV2   |
                           |   / Lightweight CSP)     |  Downsampling P3, P4, P5
                           +--------------------------+
                             |          |          |
                            P3         P4         P5
                             |          |          |
                             v          v          v
                           +--------------------------+
                           |   Neck: PANet / FPN      |  Cross-scale feature fusion
                           |   (Concat + C3 / Conv)   |  (P3/8, P4/16, P5/32)
                           +--------------------------+
                             |          |          |
                             v          v          v
                           +--------------------------+
                           | Multi-task Detection Head|
                           | 16 outputs per anchor:   |
                           | - 4 BBox (x, y, w, h)    |
                           | - 1 Objectness (conf)    |
                           | - 10 Landmarks (5 x (x,y)|
                           | - 1 Class (face prob)    |
                           +--------------------------+
```

### 2.1. Thành phần mạng (Topology Breakdown)
1. **Backbone**:
   * Sử dụng kết hợp giữa **StemBlock** ở tầng đầu vào (giúp giảm kích thước không gian một cách mượt mà, bảo tồn chi tiết cạnh) và các khối **ShuffleV2Block** (Depthwise Separable Convolution + Channel Split & Channel Shuffle).
   * Cấu hình thu nhỏ kênh siêu nhẹ: `width_multiple: 0.13`, giúp giảm FLOPs xuống dưới 0.3 - 0.5 GFLOPs và dung lượng tham số dưới 0.5M params.
2. **Neck**:
   * Cấu trúc **FPN + PANet (Feature Pyramid Network + Path Aggregation Network)** dạng thu gọn:
     * Chiết xuất các mức tỉ lệ đặc trưng:
       - **P3/8 (Small Faces)**: Độ phân giải cao, phù hợp cho khuôn mặt ở khoảng cách xa.
       - **P4/16 (Medium Faces)**: Cân bằng ngữ nghĩa và vị trí.
       - **P5/32 (Large Faces)**: Trường cảm nhận lớn, nhận diện khuôn mặt cận cảnh.
3. **Head (Multi-Task Face & Landmark Head)**:
   * Khác với YOLO phát hiện vật thể thông thường (chỉ dự đoán Bbox + Cls + Obj), Head của mô hình dự đoán đồng thời:
     * **BBox Coordinates**: $4$ giá trị $(\Delta x, \Delta y, \Delta w, \Delta h)$.
     * **Objectness Confidence**: $1$ giá trị ($P_{obj}$).
     * **Facial Landmarks**: $10$ giá trị biểu diễn tọa độ 5 điểm mốc: $(x_1, y_1)$ mắt trái, $(x_2, y_2)$ mắt phải, $(x_3, y_3)$ mũi, $(x_4, y_4)$ khóe miệng trái, $(x_5, y_5)$ khóe miệng phải.
     * **Classification**: $1$ giá trị phân loại khuôn mặt ($P_{face}$).
   * Tổng số kênh dự đoán trên mỗi anchor: $4 + 1 + 10 + 1 = 16$ kênh.

### 2.2. Hàm mất mát đa nhiệm (Multi-Task Loss Formulation)
$$\mathcal{L}_{total} = \lambda_{box} \mathcal{L}_{CIoU} + \lambda_{obj} \mathcal{L}_{BCE}^{obj} + \lambda_{cls} \mathcal{L}_{BCE}^{cls} + \lambda_{landmark} \mathcal{L}_{Wing}$$

* **$\mathcal{L}_{CIoU}$**: Complete IoU Loss tối ưu vị trí, kích thước và tỷ lệ khung hình bounding box.
* **$\mathcal{L}_{BCE}^{obj}, \mathcal{L}_{BCE}^{cls}$**: Binary Cross Entropy Loss (có tích hợp Label Smoothing và tùy chọn Focal Loss) cho tính toán đối tượng và phân loại.
* **$\mathcal{L}_{Wing}$ (Wing Loss)**: Hàm mất mát chuyên biệt cho facial landmark regression, tăng độ nhạy gradient đối với các sai số nhỏ ($< w$), giúp các điểm mốc mắt, mũi, miệng hội tụ chính xác hơn so với Smooth L1 Loss.

---

## 3. KIẾN TRÚC MÃ NGUỒN VÀ LUỒNG DỮ LIỆU (SOURCE CODE ARCHITECTURE)

Cấu trúc thư mục của repository được tổ chức rõ ràng theo chuẩn module hóa:

```
d:\yolov5-face
├── data/
│   ├── images/               # Ảnh mẫu thử nghiệm & minh họa
│   ├── scripts/              # Bash scripts tải dataset (COCO, VOC, Argoverse)
│   ├── train2yolo.py         # Chuyển đổi nhãn WiderFace sang định dạng YOLO 15-cột
│   ├── val2yolo.py           # Chuyển đổi nhãn validation
│   ├── widerface.yaml        # Cấu hình dataset WiderFace
│   ├── hyp.scratch.yaml      # Siêu tham số huấn luyện từ đầu
│   └── hyp.finetune.yaml     # Siêu tham số tinh chỉnh
├── models/
│   ├── common.py             # Định nghĩa module: Conv, StemBlock, ShuffleV2Block, C3...
│   ├── yolo.py               # Trình dựng mạng YOLO, module Detect (Bbox + 5 Landmarks)
│   ├── experimental.py       # Các khối thử nghiệm nâng cao (MixConv, CrossConv...)
│   ├── yolov5n.yaml          # Cấu hình chuẩn Nano
│   ├── yolov5n-0.5.yaml      # Cấu hình thu nhỏ kênh 0.5x
│   └── blazeface.yaml        # Cấu hình BlazeFace tối ưu
├── utils/
│   ├── datasets.py           # Dataloader, Mosaic, Mixup, Landmark transformations
│   ├── loss.py               # Multi-task loss: CIoU, WingLoss, BCE, FocalLoss
│   ├── metrics.py            # Tính toán mAP, PR curves, F1-score
│   ├── autoanchor.py         # K-means tính toán lại Anchor phù hợp dữ liệu
│   ├── general.py            # NMS cho khuôn mặt (non_max_suppression_face)
│   └── torch_utils.py        # Quản lý GPU, model fusion, Profiling
├── widerface_evaluate/       # Bộ script đánh giá theo chuẩn benchmark WiderFace
├── torch2trt/                # Hỗ trợ chuyển đổi sang TensorRT (GPU baseline)
├── detect_face.py            # Pipeline inference trên ảnh/video/webcam
├── test.py                   # Đánh giá mAP trên COCO / Face datasets
├── test_widerface.py         # Đánh giá chi tiết các tập Easy, Medium, Hard
├── export.py                 # Xuất mô hình PyTorch -> ONNX, TensorRT, TorchScript
└── SYSTEM_ARCHITECTURE.md    # Tài liệu kiến trúc hệ thống
```

### 3.1. Luồng dữ liệu và chuyển đổi (Dataflow Lifecycle)

```mermaid
flowchart TD
    A["Raw Dataset (WiderFace, COCO-Face, NCU 10lux)"] --> B["Data Parser (train2yolo.py)"]
    B --> C["15-col Label Format: class, x, y, w, h, 5x(lx, ly)"]
    C --> D["Data Augmentation (Mosaic, MixUp, HSV, Perspective)"]
    D --> E["Training Engine (train.py) - FP16, EMA, Cosine LR"]
    E --> F["Best Checkpoint (*.pt)"]
    F --> G["Model Fusion & Export (export.py)"]
    G --> H["Standard ONNX Graph (Fixed Shapes, Opset 12)"]
    H --> I["Ambarella CVflow Toolchain (CIR / Cavalry Gen)"]
    I --> J["INT8 Cavalry Binary (*.bin)"]
    J --> K["Ambarella CV75 Runtime Engine"]
```

---

## 4. KIẾN TRÚC TRIỂN KHAI PHẦN CỨNG BIÊN (AMBARELLA CV75 EDGE DEPLOYMENT)

### 4.1. Đặc tính phần cứng Ambarella CV75
* **Tiến trình chế tạo**: 5nm FinFET siêu tiết kiệm năng lượng.
* **NPU Core**: **CVflow® 3.0** Engine – kiến trúc mảng xử lý vector (Vector DSP) tối ưu hóa cho mạng nơ-ron tích chập (CNN).
* **CPU Host**: Lõi ARM Cortex-A53 đa nhân xử lý logic ứng dụng và điều khiển luồng.
* **Image Signal Processor (IDSP)**: Bộ xử lý ảnh chuyên dụng phần cứng với khả năng khử nhiễu đa tầng 3DNR, bù sáng HDR, căn chỉnh màu sắc tự động ở cấp độ phần cứng.
* **Bộ điều khiển bộ nhớ**: LPDDR4x/LPDDR5 băng thông cao, hỗ trợ Zero-copy pipeline qua CMA (Contiguous Memory Allocator).

### 4.2. Luồng xử lý thời gian thực trên bo mạch CV75 (End-to-End Edge Pipeline)

```mermaid
sequenceDiagram
    autonumber
    participant Sensor as Camera Sensor (MIPI CSI)
    participant IDSP as CV75 Hardware IDSP
    participant Scaler as Hardware Scaler & Canvas
    participant NPU as CVflow 3.0 NPU (Cavalry)
    participant ARM as ARM Cortex-A53
    participant Display as OSD / RTSP Stream

    Sensor->>IDSP: Truyền dữ liệu RAW Bayer (điều kiện 10lux)
    IDSP->>Scaler: Xử lý 3DNR, Tone Mapping -> Frame YUV420/NV12
    Scaler->>NPU: Hardware Crop & Resize (Zero-copy vào Tensor Buffer)
    NPU->>ARM: Forward Inference INT8 (48~60 FPS) xuất Raw Tensors
    ARM->>ARM: Decode BBox + 5 Landmarks + Fast Batched NMS
    ARM->>Display: Vẽ BBox & Landmarks lên Overlay / Đẩy luồng H.264/H.265
```

---

## 5. BẢNG ĐỐI CHIẾU HIỆN TRẠNG VÀ CÁC THÁCH THỨC KỸ THUẬT

| Mục tiêu / KPI | Trạng thái hiện tại | Đánh giá kỹ thuật | Nút thắt chính (Bottlenecks) |
| :--- | :--- | :--- | :--- |
| **FPS trên CV75: 48 ~ 60 FPS** | **ĐÃ ĐẠT** | Model `width=0.13` tiêu thụ rất ít chu kỳ NPU | Cần giữ nguyên ngân sách FLOPs khi cải tiến mô hình |
| **AP trên COCO-Face 5%: 93 ~ 95%** | **ĐÃ ĐẠT** | Khả năng phát hiện khuôn mặt đủ sáng rất tốt | Nguy cơ suy giảm độ chính xác chuẩn khi fine-tune tập tối |
| **Real-time Demo trên CV75** | **TIỀM NĂNG TỐT** | Đã có pipeline export ONNX | Cần hoàn thiện ứng dụng C++ đa luồng trên Ambarella SDK |
| **Nhận diện thiếu sáng (10lux)** | **CHƯA ĐẠT (CẦN CẢI THIỆN)** | Hiệu năng sụt giảm mạnh ở môi trường tối | Tỉ số tín hiệu trên nhiễu (SNR) thấp; nhiễu hạt cảm biến nặng |
| **Khoảng cách NCU (10lux) vs COCO-Face** | **CHƯA ĐẠT (GAP LỚN)** | Domain shift nghiêm trọng giữa ảnh chuẩn và NCU | Mạng `width=0.13` quá mỏng, thiếu capacity để vừa khử nhiễu vừa trích xuất đặc trưng |

---

Tài liệu này là cơ sở kỹ thuật để triển khai các giải pháp nâng cao hiệu năng trong điều kiện thiếu sáng 10lux và bảo toàn tốc độ 48~60 FPS trên chip Ambarella CV75.
