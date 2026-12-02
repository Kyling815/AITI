# Mô phỏng kiến trúc vNext cho AI Fabric Detect MVP trong môi trường nhà máy

## Tóm tắt điều hành

Dựa trên kiến trúc hiện tại của **AI-Fabric-Detect-MVP**, hai bài báo của **Koulali & Eskil (2023)** và **Biradar et al. (2021)**, cùng spec Machine Vision Wanek/RTC, tôi không khuyến nghị thay hệ thống hiện tại bằng một CNN classifier end-to-end đơn lẻ. Kiến trúc hợp lý hơn là một hệ **Pattern-Aware Hybrid Inspection** gồm hai nhánh: **supervised segmentation để nhận diện lỗi đã biết** và **normal-only anomaly detection để bắt lỗi mới/hiếm**, đặt bên trên một tầng Machine Vision được encoder-synchronized. Repo hiện tại đã có một phần nền móng của nhánh anomaly: ResNet18 `layer2 + layer3`, dense embeddings, projection adapter, memory bank theo fabric, FAISS nearest-neighbor, anomaly map, morphology/connected components và rule engine `GOOD / NEEDS_REVIEW / BAD`. fileciteturn0file0 Public README cũng mô tả hệ thống là CNN/vision embeddings + patch comparison + normal-reference library, với fabric-specific versioned memory banks và fail-safe review logic. citeturn1view0

Hai paper bổ sung cho nhau nhưng không nên được sao chép nguyên mẫu. **Koulali & Eskil** cho ta ba ý quan trọng: khai thác periodicity/motif của vải, chọn patch theo chu kỳ texture và học “normality” chỉ từ Good samples; họ dùng row/column intensity profiles, autocorrelation, overlapping patches, variance filtering và Manhattan distance. fileciteturn0file1 **Biradar et al.** chứng minh một supervised CNN nhiều tầng có thể học local connectivity/homogeneity của texture và phân biệt normal/defect patches, nhưng kiến trúc ba convolutional layers + SVM của họ là một baseline nghiên cứu năm 2021, không phải kiến trúc production nên bê nguyên. fileciteturn0file2

Kiến trúc vNext tôi đề xuất, tạm gọi **PAH-CNN — Pattern-Aware Hybrid CNN**, là:

\[
\boxed{
\text{Encoder-synchronized Machine Vision}
\rightarrow
\text{Quality Gate}
\rightarrow
\text{Fabric-aware Preprocessing}
\rightarrow
\left[
\begin{array}{c}
\text{Supervised Segmentation}\\
+\\
\text{PatchCore-style Anomaly Detection}
\end{array}
\right]
\rightarrow
\text{Evidence Fusion}
\rightarrow
\text{Physical Localization}
}
\]

Đây không chỉ là thay model. Nó thay cách định nghĩa bài toán: **Machine Vision làm input ổn định; Deep Learning đưa ra evidence; Decision Layer quyết định QC; feedback production tạo dữ liệu cho vòng model tiếp theo.**

Đối với thông số Wanek, các constraint được spec gồm khổ vải **1600 mm**, tốc độ **583.33 mm/s = 35 m/min**, lỗi nhỏ nhất mục tiêu **2 mm**, 8 model vải và 7 nhóm lỗi gồm **sọc, xước, thiếu vải, sai màu, nhăn, vết đốm, dính vết bẩn**. RTC đề xuất 4 line-scan camera 4K, FOV khoảng 440 mm/camera, overlap khoảng 20 mm và resolution khoảng 0.107 mm/px. fileciteturn0file3 Với resolution đó, 2 mm tương ứng khoảng **18.7 pixels theo một chiều**, nên về sampling lý thuyết là hợp lý; nhưng khả năng detect thực tế còn phụ thuộc contrast, blur, optics, lighting và representation của model.

Có ba điểm cần giải quyết trước production. Thứ nhất, RTC ghi requirement `WD <= 300 mm` nhưng optical layout lại ghi **WD = 560 mm**; đây là inconsistency cơ khí/quang học phải close trước khi freeze hardware. fileciteturn0file3 Thứ hai, spec dùng **18 pixels area** làm threshold NG thử nghiệm cho scratch/stain; 18 pixels ở 0.107 mm/px chỉ khoảng **0.206 mm²**, không tương đương với requirement “defect 2 mm”. Một defect vuông 2 × 2 mm sẽ chiếm khoảng **349 pixels**. Vì vậy threshold 18 pixels phải được xem là rule thử nghiệm, không phải physical acceptance rule. fileciteturn0file3 Thứ ba, NG-rate/overkill/underkill target, GPU, exact camera model/bit-depth, encoder resolution và dataset đủ cho bảy class hiện **chưa được spec**. fileciteturn0file3

## Cơ sở thiết kế và các ràng buộc

### Trạng thái AI Fabric Detect MVP hiện tại

Kiến trúc đang chạy có thể rút gọn như sau:

```text
Fabric image
    │
    ▼
Resize / preprocessing
    │
    ▼
ResNet18
layer2 + layer3
    │
    ▼
Dense multi-scale embedding
    │
    ▼
Projection Adapter
    │
    ▼
Fabric-specific FAISS Memory Bank
    │
    ▼
Nearest-neighbor distance
    │
    ▼
Anomaly Map
    │
    ▼
Threshold + Morphology
    │
    ▼
Connected Components
    │
    ▼
GOOD / NEEDS_REVIEW / BAD
```

Repo dùng ResNet18 dense features, nối feature từ `layer2` và `layer3`, sau đó so sánh local embeddings với memory bank Good bằng FAISS. FAISS được thiết kế cho similarity search trên dense vectors; implementation chính hỗ trợ L2 và inner product, và cosine similarity có thể thực hiện bằng cách L2-normalize vectors rồi dùng inner product. citeturn2search0turn2search7

Revision hiện tại cho thấy core v5 đã sửa một false-negative của Fabric B bằng localized evidence, nhưng Fabric A vẫn có false-positive rate rất cao trên tập được báo cáo; không có reference nào nên được coi là production-active. fileciteturn0file0 Điều này cho thấy bottleneck không phải “chưa có CNN”: project đã có CNN. Bottleneck là **domain shift + reference coverage + localization + calibration**.

Một điểm cần xử lý về engineering governance: `Revision.md` mà bạn cung cấp mô tả trạng thái tới v5, trong khi phần overview của public README vẫn nói nhiều về v1/v2/v3 và no-active-reference. fileciteturn0file0 citeturn1view0 Đây là dấu hiệu documentation drift; model registry và documentation version nên được đồng bộ tự động trong CI.

### Những gì thực sự nên lấy từ hai paper

Koulali & Eskil chia phương pháp thành preprocessing, automatic period extraction, patch extraction, feature selection và anomaly detection. Period được tính từ average intensity theo hàng/cột, autocorrelation và khoảng cách giữa các peak; patch size được đặt theo pattern period. Trong thí nghiệm, box-pattern có period 26×24 và star-pattern 21×16, dẫn tới filter sizes 27 và 21; họ dùng overlapping extraction và học chỉ từ Good sample. fileciteturn0file1

Đây là luận điểm rất phù hợp với fabric nhưng **không nên copy việc sliding patch stride 1 lên ảnh line-scan 4096²**. Với \(p=27\), stride 1 trên một ảnh 4096² tạo khoảng **16.6 triệu patch/camera**, tương đương hơn **66 triệu patch cho bốn camera**. Điều này hoàn toàn không phù hợp budget khoảng 500 ms của RTC. Vì vậy ta lấy **pattern period làm texture receptive-field prior**, không lấy implementation patch enumeration nguyên bản. RTC đề xuất mỗi camera tạo vùng khoảng 4096×4096 trong khoảng 750 ms và Vision xử lý bốn camera song song trong khoảng 500 ms. fileciteturn0file3

Biradar et al. dùng supervised three-layer CNN với Conv → ReLU → Max Pooling, cuối cùng đưa feature vector vào multiclass linear SVM. Các convolution stages lần lượt dùng 6, 36 và 216 maps, và paper báo rằng ba convolution layers tốt hơn các cấu hình nông hơn trên dataset của họ; tác giả cũng kết luận performance phụ thuộc số training samples và patch size. fileciteturn0file2 Điều ta nên giữ là **local texture learning + hierarchical receptive field**, không phải số layer/filter hoặc SVM head cụ thể.

PatchCore cung cấp một bridge tự nhiên giữa paper Koulali và repo hiện tại: nó dùng pretrained deep patch features và một representative memory bank của nominal data để giải quyết industrial cold-start khi chỉ có normal examples. citeturn3academia24 Project hiện tại đã đi gần theo logic này; do đó nâng cấp từ current ResNet18 + FAISS sang **PatchCore-style coreset memory** ít rủi ro hơn rewrite anomaly branch.

### Ràng buộc và giả định phải khóa

| Hạng mục | Trạng thái | Giá trị dùng cho mô phỏng |
|---|---|---:|
| Fabric width | Specified | 1600 mm |
| Line speed | Specified | 35 m/min = 583.33 mm/s |
| Minimum defect | Specified | 2 mm |
| Fabric models | Specified | 8 |
| Defect taxonomy | Specified | 7 classes |
| Cameras | Architecture proposed by RTC | 4 × 4K line-scan |
| FOV/camera | Proposed | ~440 mm |
| Camera overlap | Proposed | ~20 mm |
| Resolution | Proposed | ~0.107 mm/px |
| Acquisition chunk | Proposed | ~4096×4096 / camera / ~750 ms |
| Vision process target | Proposed | ~500 ms/chunk |
| WD requirement | Conflict | ≤300 mm requirement vs 560 mm layout |
| Exact camera SKU | Unspecified | TBD |
| Sensor mono/RGB/bit depth | Unspecified | TBD |
| GPU SKU/VRAM | Unspecified | TBD |
| Encoder mm/pulse | Unspecified | TBD |
| Target underkill | Unspecified | must define with QA |
| Target overkill | Unspecified | must define with QA |
| Seven-class labeled dataset size | Unspecified | must collect |
| New-lot Good coverage | Insufficient/unspecified | must expand |

Các thông số machine, FOV, resolution, cycle và defect taxonomy ở trên đến từ RTC/Wanek. fileciteturn0file3

## Kiến trúc đề xuất PAH-CNN

### Dataflow tổng thể

```mermaid
flowchart TD
    A[Fabric Roll 1600 mm] --> B[Line Scan Cameras x4]
    E[Encoder + Trigger] --> B
    L[Line Light + Controller] --> B

    B --> C[Acquisition / Chunk Builder]
    C --> Q[Image Quality Gate]

    Q -->|Invalid| QF[INVALID_CAPTURE / Line Alert]
    Q -->|Valid| P[Fabric-aware Preprocessing]

    P --> V1[Texture View<br/>Luminance / normalized]
    P --> V2[Color View<br/>Calibrated RGB/Lab]

    V1 --> PE[Pattern Period Estimator]
    PE --> AP[Adaptive Patch / Tile Engine]
    V2 --> AP

    AP --> S[Supervised Segmentation Branch]
    AP --> U[Unsupervised Anomaly Branch]

    S --> MS1[Known class + mask + confidence]
    U --> MS2[Anomaly map + anomaly score]

    MS1 --> F[Fusion Engine]
    MS2 --> F

    F --> PP[Post-processing]
    PP --> CM[Pixel-to-Physical Mapper]
    CM --> D[Decision Layer]

    D --> G[GOOD]
    D --> R[NEEDS REVIEW]
    D --> N[BAD]

    R --> H[Operator Feedback]
    N --> H
    H --> CP[Candidate Good / Hard Defect Pools]
    CP --> RT[Offline Retraining + Acceptance Gate]

    D --> PLC[PLC / Marking]
```

Điểm mới quan trọng là **texture view và color view tách nhau**. Koulali dùng grayscale/histogram equalization vì họ tối ưu cho texture anomaly. fileciteturn0file1 Nhưng Wanek yêu cầu cả **sai màu**; histogram equalization hoặc mạnh tay normalize luminance có thể phá evidence màu cần cho class này. fileciteturn0file3 Vì vậy production pipeline phải có ít nhất hai representations: một view normalized cho texture và một view color-calibrated nhưng không histogram-equalize để giữ chromatic information.

### Machine Vision acquisition

Line-scan nên là production path chính vì target là roll chạy liên tục; proposal RTC cũng đã chọn 4 line-scan cameras, encoder, line light và overlap coverage. fileciteturn0file3 Area camera vẫn hữu ích cho demo/lab vì setup nhanh hơn.

| Tiêu chí | Line-scan | Area-scan | Khuyến nghị |
|---|---|---|---|
| Continuous roll | Rất phù hợp | Phải quản lý frames/overlap | **Line-scan production** |
| Encoder synchronization | Tự nhiên | Có thể nhưng phức tạp hơn | Line-scan |
| Motion distortion | Kiểm soát qua line trigger | Dễ blur nếu exposure/frame không đúng | Line-scan |
| Prototype nhanh | Khó hơn | Dễ hơn | Area cho Demo v2 |
| Full-width 1600 mm | Multi-camera lanes | Multi-camera/stitching | 4 lanes theo RTC |
| Pixel→roll coordinate | Tự nhiên | Cần frame tracking | Line-scan |
| Hardware complexity | Cao | Thấp hơn | Chấp nhận cho prototype production |

Với FOV dọc 440 mm và tốc độ 583.33 mm/s, thời gian đi qua 440 mm là khoảng **0.754 s**, gần như khớp con số 750 ms trong proposal RTC. Đây là consistency tốt của design scan chunk. fileciteturn0file3

### Image Quality Gate

Quality Gate phải chạy trước DL:

\[
Q(I)=
\{q_{\text{blur}},q_{\text{exposure}},q_{\text{line}},q_{\text{ROI}},q_{\text{sync}}\}.
\]

Nó kiểm tra tối thiểu:

```text
blur/focus
over-exposure
under-exposure
line dropout
invalid ROI
camera-lane seam
encoder/chunk mismatch
gross wrinkle/stretch
```

Nếu capture invalid:

```text
INVALID_CAPTURE
```

chứ không được biến thành:

```text
BAD_FABRIC
```

RTC cũng yêu cầu chống rung, hạn chế vải nhăn/dãn và cover ánh sáng ngoài vì các yếu tố này ảnh hưởng trực tiếp đến stability. fileciteturn0file3

Threshold Quality Gate nên calibrate bằng percentile trên Good production captures thay vì hard-code từ lab.

### Pattern Period Estimator

Theo Koulali:

\[
R(i)=\frac{1}{W}\sum_j I(i,j)
\]

\[
C(j)=\frac{1}{H}\sum_i I(i,j)
\]

sau đó:

\[
P_y=\operatorname{median}
\left(
\Delta\operatorname{peaks}
\left(
ACF(R)
\right)
\right)
\]

\[
P_x=\operatorname{median}
\left(
\Delta\operatorname{peaks}
\left(
ACF(C)
\right)
\right).
\]

Đây là core lý thuyết trực tiếp từ paper motif-based. fileciteturn0file1

Production implementation cần thêm:

\[
q_{period}=
f(\text{peak prominence},\text{peak consistency},\text{ACF SNR}).
\]

Nếu:

\[
q_{period}<T_q
\]

thì không ép fabric thành “patterned”; fallback:

```text
multi-scale fixed texture windows
```

Điều này tránh estimator tạo period giả trên vải plain, random texture hoặc wrinkle.

**Visual đề xuất cho paper/slides:** input fabric → row/column profiles → ACF curves → peak spacing → \(P_x,P_y\) → adaptive texture window. Đây chính là Figure-type phù hợp nhất để giải thích phần Koulali adaptation. fileciteturn0file1

### Adaptive Patch Engine

Cần phân biệt hai khái niệm:

**Outer GPU tile**: chia ảnh 4096² để inference có thể batch.

**Inner texture patch/receptive field**: motif window dùng trong anomaly representation.

Đề xuất baseline:

\[
Tile=1024\times1024
\]

\[
Overlap=128
\]

\[
Stride=896.
\]

Ở resolution 0.107 mm/px, một tile 1024 px phủ khoảng **109.6 mm**, overlap 128 px phủ khoảng **13.7 mm**. Với ảnh 4096², cấu hình này tạo khoảng 5×5 = 25 tiles/camera, tức khoảng 100 tiles cho bốn camera/chunk.

Texture window cho anomaly:

\[
p_{motif}
=
\operatorname{clip}
\left(
odd(\max(P_x,P_y)),
p_{min},
p_{max}
\right).
\]

Không iterate tất cả patch stride 1. Thay vào đó motif size ảnh hưởng pooling/receptive field hoặc sampling trên dense feature map.

```text
4096 x 4096 Camera Chunk
          │
          ├─ GPU Tile 1024
          │     ├─ motif RF ~ 21 px
          │     ├─ motif RF ~ 42 px
          │     └─ context RF ~ 84 px
          │
          └─ overlap 128
```

Đây là cách lấy **pattern-awareness** của Koulali mà vẫn có throughput production.

### Kiến trúc Deep Learning hai nhánh

```mermaid
flowchart LR
    T[Calibrated Tile] --> B[Shared / Independent Feature Stage]

    B --> S[Supervised Segmentation]
    B --> A[Anomaly Feature Encoder]

    S --> SM[Class Probabilities]
    S --> MK[Segmentation Mask]

    A --> F2[Layer 2 features]
    A --> F3[Layer 3 features]
    F2 --> MF[Multi-scale Fusion]
    F3 --> MF
    MF --> NN[FAISS / Normal Memory]
    NN --> AM[Anomaly Map]

    SM --> FU[Fusion]
    MK --> FU
    AM --> FU
```

Tôi **không khuyến nghị shared weights giữa hai nhánh ở version đầu**. Shared preprocessing được, nhưng supervised branch sẽ fine-tune theo NG labels trong khi anomaly branch cần embedding giữ geometry “normality”; cập nhật chung backbone có nguy cơ làm memory bank mất ổn định. Sau khi baseline ổn định mới benchmark partial-sharing.

### Gợi ý TikZ

Đối với paper Springer, nên tách thành ba hình TikZ thay vì nhồi một hình lớn:

```latex
% Fig. A: Acquisition architecture
Fabric Roll
 -> Encoder
 -> 4 Line-Scan Cameras
 -> Chunk Builder
 -> AI IPC

% Fig. B: Pattern-aware DL
Input
 -> Preprocessing
 -> Period Estimator
 -> Adaptive Tile Engine
 -> {Supervised Branch | Anomaly Branch}
 -> Fusion

% Fig. C: Production lifecycle
Inference
 -> Review
 -> Candidate Pools
 -> Retraining
 -> Locked Test
 -> Model Registry
 -> Deployment
```

Layout nên dùng `positioning`, `fit`, `arrows.meta`; group `Machine Vision`, `Deep Learning`, `Decision & MLOps` thành ba vùng bằng `fit`.

## Cấu hình mô hình và thuật toán

### Supervised CNN branch

Mục tiêu supervised branch là trả:

\[
\{
class,\ mask,\ confidence
\}
\]

thay vì chỉ `defect/no-defect`.

Biradar cho thấy CNN có thể học local texture connectivity tốt trên patterned và non-patterned fabrics, nhưng classifier của họ không cho localization chính xác theo pixel. fileciteturn0file2 Vì production Wanek cần tọa độ defect, supervised branch nên chuyển sang segmentation.

Ba lựa chọn nên benchmark:

| Model | Ưu điểm | Nhược điểm | Vai trò đề xuất |
|---|---|---|---|
| **YOLO-Seg** | Class + instance mask + bbox, runtime/deployment thuận tiện | Object-centric; stripe/global color shift có thể không tự nhiên như “instance” | Demo v3 / realtime baseline |
| **U-Net + ResNet18 encoder** | CNN thuần, dễ reuse backbone hiện tại, strong localization baseline | Context toàn cục hạn chế hơn Transformer | **Baseline chính đầu tiên** |
| **SegFormer-B0/B1** | Hierarchical multi-scale features, global/local context | Training/deployment phức tạp hơn, cần benchmark GPU | Candidate production nếu U-Net thiếu context |

U-Net dùng contracting path để capture context và expanding path cho precise localization. citeturn0academia50 SegFormer dùng hierarchical Transformer encoder sinh multi-scale features và lightweight MLP decoder để hợp nhất chúng. citeturn0search0 Ultralytics YOLO segmentation trả masks/contours cùng class và confidence, phù hợp rapid instance-segmentation baseline. citeturn3search5 Nếu dùng Ultralytics trực tiếp trong internal commercial production, cần review licensing vì tài liệu hiện phân biệt AGPL và enterprise licensing. citeturn3search0

**Khuyến nghị đầu tiên:**

```text
U-Net
Encoder = ResNet18 pretrained
Output = semantic mask, 8 channels:
    0 background
    1 stripe
    2 scratch
    3 missing_fabric
    4 color_mismatch
    5 wrinkle
    6 spot
    7 stain
```

Tuy nhiên `color_mismatch` nên có **auxiliary strip/image-level head** vì sai màu có thể là global shift không có biên defect rõ. Đây là một trường hợp không nên ép hoàn toàn vào segmentation.

Annotation nên lưu:

```json
{
  "image_id": "...",
  "fabric_id": "fabric_001",
  "lot_id": "LOT_2026_10",
  "roll_id": "ROLL_018",
  "camera_id": "CAM_2",
  "encoder_start": 18382201,
  "mask_path": "...",
  "defects": [
    {
      "class": "scratch",
      "polygon": []
    }
  ]
}
```

Mask có thể là 8-bit indexed PNG cho semantic segmentation; nếu benchmark YOLO-Seg thì convert cùng ground truth sang polygon/instance representation.

### Training baseline được khuyến nghị

Các giá trị dưới đây là **starting configuration cần được ablate**, không phải thông số đã được chứng minh tối ưu cho dataset công ty:

| Hyperparameter | Baseline đề xuất |
|---|---|
| Native GPU tile | 1024 × 1024 |
| Tile overlap | 128 px |
| Tile stride | 896 px |
| Training crop | 1024² nếu VRAM đủ; fallback 768² |
| Batch size | 4; benchmark 8 nếu VRAM cho phép |
| Encoder | pretrained ResNet18 |
| Optimizer | AdamW |
| Head/decoder LR | \(3\times10^{-4}\) |
| Encoder LR | \(3\times10^{-5}\) |
| Weight decay | \(10^{-4}\) |
| Epochs | 50–100 + early stopping |
| LR schedule | cosine |
| Warm-up | ~5 epochs |
| Main loss | CE + Dice |
| Initial loss weights | 0.4 CE + 0.6 Dice |
| Color auxiliary loss | 0.2 CE/BCE |
| Gradient clipping | 1.0 |
| Precision | AMP FP16 during train/infer |

Vì defect pixels có thể rất ít so với background, Dice/CE-style losses là lựa chọn hợp lý để benchmark trong class-imbalanced segmentation; các biến thể focal có thể được thêm nếu minor classes vẫn bị model bỏ qua. citeturn3academia25

Augmentation chỉ nên mô phỏng acquisition variation:

```text
brightness      ±5–10%
contrast        ±5–10%
gamma           0.9–1.1
sensor noise    small
Gaussian blur   low probability
translation     small
scale           small
```

Không dùng strong color jitter trên mọi sample vì **sai màu là một class cần detect**. Không xoay 90° nếu orientation của vải trên line là cố định. Đây là nơi industrial augmentation khác generic image classification.

### Unsupervised anomaly branch

Current repo nên được refactor thành:

```text
Good production tiles
        ↓
Feature Encoder
        ↓
layer2 + layer3
        ↓
Multi-scale embedding
        ↓
Quality / variance filtering
        ↓
Coreset selection
        ↓
Fabric/Lot Memory Bank
        ↓
FAISS Index
```

Inference:

\[
z=f_\theta(x)
\]

\[
A(z)
=
\min_{m\in\mathcal M_{good}}
d(z,m).
\]

PatchCore dùng representative memory bank của nominal patch features cho industrial anomaly detection và được thiết kế đúng cho cold-start normal-only scenario. citeturn3academia24

Memory hierarchy nên là:

```text
fabric_001
├── global_good_v7
├── lot_2026_10_good_v2
└── lot_2026_11_good_v1
```

và query:

\[
\mathcal M_{query}
=
\mathcal M_{fabric}
\cup
\mathcal M_{currentLot}.
\]

Không merge unrelated fabric textures vào một bank; chính public repo cũng giữ references riêng theo fabric type vì mixed textures làm anomaly scoring kém rõ hơn. citeturn1view0

### Coreset

Starting ablation:

```text
100% memory
25%
10%
5%
```

PatchCore’s core idea là giữ một representative nominal patch-memory thay vì toàn bộ embeddings. citeturn3academia24

Production baseline tôi chọn:

\[
r_{coreset}=0.10
\]

và chỉ tăng lên 0.25 nếu unknown-defect recall cải thiện có ý nghĩa.

### Distance metrics

| Metric | Ưu điểm | Nhược điểm | Khuyến nghị |
|---|---|---|---|
| L2 | Native FAISS, current pipeline phù hợp | Sensitive scale nếu embeddings không normalize | **Default baseline** |
| Cosine | Phù hợp direction similarity; dễ với normalized embeddings | Bỏ magnitude information | **Ablation bắt buộc** |
| L1 / Manhattan | Có cơ sở từ Koulali raw/motif comparison | Không phải đường tối ưu nhất của current FAISS pipeline | Research ablation |
| Mahalanobis | Có thể model feature covariance | Cần stable covariance, cost cao hơn | Later research |

Koulali dùng Manhattan distance giữa patch và learned normal features. fileciteturn0file1 Nhưng đó là distance trên representation của phương pháp họ; không có lý do lý thuyết để mặc định Manhattan vẫn tốt nhất trên ResNet embeddings. FAISS native path mạnh nhất cho L2/IP và cosine qua normalized inner product. citeturn2search0turn2search7 Vì vậy **L2 và cosine phải là production baseline; L1 là ablation**.

### Threshold calibration

Không dùng universal:

```text
anomaly_threshold = 0.5
```

cho mọi fabric.

Koulali lấy network response trên training Good sample rồi dùng maximum nearest-normal distance làm anomaly threshold; họ quan sát threshold quanh 0.5 phù hợp trong thí nghiệm dataset của họ. fileciteturn0file1 Điều này không thể chuyển trực tiếp sang factory embeddings.

Production nên dùng:

\[
T^{patch}_{review}
=
Q_{99.0}(D_{good,val})
\]

\[
T^{patch}_{high}
=
Q_{99.5\sim99.9}(D_{good,val})
\]

làm initialization, rồi sweep threshold trên defect validation set với ràng buộc underkill.

Image-level threshold:

\[
S_{img}
=
Q_{99.5}
\left(
A_{patch}
\right)
\]

hoặc top-\(k\) mean, vốn cũng gần với các aggregation strategies hiện có trong repo. fileciteturn0file0

### Multi-scale feature fusion

Current repo lấy ResNet18 `layer2 + layer3`, đây là nền tảng hợp lý cho anomaly representation. fileciteturn0file0 Koulali cũng lập luận rằng receptive field tăng qua deeper layers giúp capture anomalies ở nhiều scales. fileciteturn0file1

Đề xuất:

\[
F=
Norm(
Concat(
Pool(F_2),
Upsample(Pool(F_3))
)
).
\]

Ablation tiếp theo có thể thêm `layer1` nếu lỗi 2 mm bị mất spatial detail, nhưng memory/compute sẽ tăng.

### Fusion Engine

Version đầu **không nên train neural fusion**. Rule-based fusion dễ audit hơn.

```mermaid
flowchart TD
    Q{Capture valid?}
    Q -->|No| X[INVALID_CAPTURE]
    Q -->|Yes| C{Known class score >= Tc?}

    C -->|Yes| K[KNOWN DEFECT]
    C -->|No| A{Anomaly >= Thigh?}

    A -->|Yes| U[UNKNOWN DEFECT]
    A -->|No| R{Anomaly >= Treview?}

    R -->|Yes| NR[NEEDS REVIEW]
    R -->|No| G[GOOD]

    K --> Z[Size / Severity / Physical Rule]
    U --> Z
    NR --> Z
```

Pseudo-rule:

\[
Known=
S_{sup}\geq T_c
\]

\[
Unknown=
S_{sup}<T_c
\land
S_{anom}\geq T_{high}
\]

\[
Review=
S_{sup}<T_c
\land
T_{review}\leq S_{anom}<T_{high}
\]

\[
Good=
S_{sup}<T_c
\land
S_{anom}<T_{review}.
\]

Sau khi có đủ log production, fusion có thể chuyển thành:

\[
P(BAD)=
g(
S_{sup},
S_{anom},
A,
elongation,
colorScore,
fabricID
)
\]

với logistic regression, gradient boosting hoặc small MLP. Tôi không chọn learned fusion ngay vì lúc này chưa có đủ production evidence để justify thêm một model khó audit.

### Post-processing và physical unit

Pipeline:

```text
Probability / anomaly maps
          ↓
threshold
          ↓
morphology close/open
          ↓
connected components
          ↓
region merge
          ↓
cross-tile merge
          ↓
cross-camera seam merge
          ↓
physical area/length
```

Area:

\[
A_{mm^2}
=
N_{px}s_xs_y.
\]

Với \(s_x=s_y=0.107\):

\[
1px\approx0.011449mm^2.
\]

Đây là lý do không nên dùng `18 pixels` như acceptance rule cố định trên mọi camera/configuration.

### Pixel → Physical Coordinate Mapper

Với camera \(c\):

\[
X_{global}
=
X^{origin}_c
+
f_{calib}(x_{px}).
\]

Nếu distortion thấp:

\[
X_{global}
\approx
X^{origin}_c+x_{px}s_x.
\]

Với line-scan chunk bắt đầu tại encoder count \(E_0\):

\[
Y_{roll}
=
E_0k_e
+
y_{line}k_y
\]

trong đó:

- \(k_e\): mm / encoder count,
- \(k_y\): mm / acquired line.

Nếu camera line-trigger trực tiếp theo encoder thì hai đại lượng phải được calibration thành một mapping thống nhất.

Overlap 20 mm giữa camera lanes phải có seam deduplication:

```text
same physical region
+
similar class
+
centroid distance < threshold
        ↓
merge same defect
```

RTC yêu cầu output tọa độ `(x,y)` và gửi PLC để marking, nên mapper này là interface bắt buộc khi từ demo lên prototype. fileciteturn0file3

## Dataflow, huấn luyện và vận hành production

### Inference pseudo-code

```python
def inspect_chunk(chunk: InspectionChunk) -> InspectionResult:
    """
    One logical chunk may contain four synchronized camera lanes.
    No frame/chunk is silently dropped.
    """

    # 1. Validate machine-vision input
    quality = quality_gate.evaluate(chunk)

    if not quality.valid:
        return InspectionResult.invalid_capture(
            reasons=quality.reasons,
            encoder_position=chunk.encoder_start,
        )

    context = fabric_registry.resolve(
        fabric_id=chunk.fabric_id,
        lot_id=chunk.lot_id,
    )

    all_candidates = []

    for camera_frame in chunk.camera_frames:
        # 2. Fabric-specific preprocessing
        views = preprocessor.run(
            image=camera_frame.image,
            profile=context.preprocessing_profile,
        )

        texture_view = views.texture
        color_view = views.color

        # 3. Pattern estimation
        period_result = period_estimator.estimate(texture_view)

        # 4. Outer GPU tiling
        tiles = tile_engine.generate(
            image=color_view,
            texture_image=texture_view,
            tile_size=context.tile_size,      # baseline 1024
            overlap=context.tile_overlap,     # baseline 128
            motif_period=(
                period_result.period
                if period_result.confident
                else None
            ),
        )

        # 5. Two branches can be scheduled concurrently
        supervised_future = supervised_executor.submit(
            segmentation_model.predict_batch,
            tiles.color_batches,
        )

        anomaly_future = anomaly_executor.submit(
            anomaly_model.predict_batch,
            tiles.texture_batches,
            context.memory_bank,
        )

        supervised = supervised_future.result()
        anomaly = anomaly_future.result()

        # 6. Fuse model evidence
        candidates = fusion_engine.fuse(
            supervised=supervised,
            anomaly=anomaly,
            thresholds=context.threshold_profile,
        )

        # 7. Merge tile-level regions
        candidates = postprocessor.process(
            candidates,
            tile_metadata=tiles.metadata,
        )

        # 8. Camera-local pixels -> factory coordinates
        physical_candidates = coordinate_mapper.map(
            candidates=candidates,
            camera_id=camera_frame.camera_id,
            encoder_start=chunk.encoder_start,
            calibration=context.calibration,
        )

        all_candidates.extend(physical_candidates)

    # 9. Merge defects duplicated in camera overlap regions
    all_candidates = seam_merger.merge(all_candidates)

    # 10. Layer 3 decides QC status
    decision = decision_engine.evaluate(
        all_candidates,
        quality_rules=context.qc_rules,
    )

    return InspectionResult(
        decision=decision,
        defects=all_candidates,
        model_versions=context.model_versions,
    )
```

### Supervised training pseudo-code

```python
def train_supervised(train_lots, val_lots, config):
    train_set = FabricSegmentationDataset(
        lots=train_lots,
        annotations=config.annotation_manifest,
        preprocessing=config.train_preprocessing,
    )

    val_set = FabricSegmentationDataset(
        lots=val_lots,
        augment=False,
    )

    model = build_segmentation_model(
        architecture=config.architecture,
        encoder=config.encoder,
        num_classes=8,  # background + seven Wanek classes
    )

    optimizer = AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 3e-5},
            {"params": model.decoder.parameters(), "lr": 3e-4},
        ],
        weight_decay=1e-4,
    )

    for epoch in range(config.max_epochs):
        for image, mask, metadata in train_set:
            pred = model(image)

            loss_seg = (
                0.4 * cross_entropy(pred.mask, mask)
                + 0.6 * dice_loss(pred.mask, mask)
            )

            loss_color = color_aux_loss(
                pred.color_class,
                metadata.color_label,
            )

            loss = loss_seg + 0.2 * loss_color

            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        metrics = validate(model, val_set)

        checkpoint_if_best(
            model,
            metrics,
            key="macro_defect_recall",
        )

    return register_candidate_model(model, metrics)
```

### Anomaly memory-build pseudo-code

```python
def build_anomaly_reference(good_lots, context):
    embeddings = []

    for image in load_good_images(good_lots):
        quality = quality_gate.evaluate_offline(image)

        if not quality.valid:
            continue

        views = preprocessor.run(
            image,
            context.preprocessing_profile,
        )

        period = period_estimator.estimate(views.texture)

        tiles = tile_engine.generate(
            views.texture,
            tile_size=1024,
            overlap=128,
            motif_period=period.period if period.confident else None,
        )

        for batch in tiles.batches:
            features = encoder.extract_multiscale(
                batch,
                layers=("layer2", "layer3"),
            )

            features = normalize_and_fuse(features)

            features = remove_low_information_features(
                features,
                variance_threshold=context.variance_threshold,
            )

            embeddings.append(features)

    full_memory = concatenate(embeddings)

    core_memory = coreset_select(
        full_memory,
        ratio=context.coreset_ratio,
    )

    index = build_faiss_index(
        core_memory,
        metric=context.distance_metric,
    )

    thresholds = calibrate_on_good_validation_set(
        index=index,
        validation_good=context.good_validation,
    )

    return register_reference(
        index=index,
        memory=core_memory,
        thresholds=thresholds,
    )
```

### Dataset split

Không random split theo patches.

```text
TRAIN
├── Roll 001 / Lot A
├── Roll 002 / Lot A
├── Roll 003 / Lot B
└── Roll 004 / Lot C

VALIDATION
├── Roll 005 / Lot D
└── Roll 006 / Lot D

LOCKED TEST
├── Roll 007 / Lot E
└── Roll 008 / Lot F
```

Tốt hơn nữa:

```text
train       = known production days/cameras/lots
validation  = unseen rolls + unseen day
locked test = unseen roll + preferably unseen lot
```

Current project cũng đã nhận ra nhu cầu source-disjoint/locked evaluation; candidate references không được activate nếu không qua acceptance gate. fileciteturn0file0

### Model registry

Mỗi deployment profile nên immutable:

```yaml
deployment_id: fabric_001_prod_v7

fabric:
  fabric_id: fabric_001
  lot_policy: global_plus_current_lot

preprocessing:
  version: p3
  texture_profile: texture_v2
  color_profile: calibrated_rgb_v1

supervised:
  model: unet_resnet18_v4
  onnx_sha256: ...
  threshold_profile: sup_thr_v3

anomaly:
  encoder: resnet18_dense_v6
  memory_bank: fabric_001_good_v11
  coreset_ratio: 0.10
  metric: l2
  threshold_profile: anomaly_thr_v8

calibration:
  camera_geometry: calib_2026_10_01
  encoder_profile: encoder_v2
```

Một inspection phải trace được:

\[
Inspection
\rightarrow
Preprocessing
\rightarrow
Model
\rightarrow
Memory
\rightarrow
Threshold
\rightarrow
Calibration.
\]

### ONNX/TensorRT và runtime

Sau khi PyTorch baseline ổn:

```text
PyTorch
   ↓
ONNX
   ↓
TensorRT FP16
   ↓
benchmark
   ↓
production engine
```

TensorRT hỗ trợ import/benchmark ONNX và optimization profiles cho dynamic shapes. citeturn2search9turn2search14 Với project này tôi ưu tiên **fixed 1024 input** cho production engine nếu có thể; dynamic shape chỉ cần khi architecture thực sự yêu cầu.

Runtime scheduler:

```text
Acquisition thread
       ↓
Chunk Queue
       ↓
Preprocess workers
       ↓
Tile Batcher
       ↓
┌───────────────┬────────────────┐
│ Seg GPU stream│ Anomaly stream │
└───────┬───────┴────────┬───────┘
        └────── Fusion ──┘
                ↓
Postprocess
                ↓
PLC / UI / DB
```

TensorRT có batching/runtime mechanisms và có thể benchmark trực tiếp throughput/latency với `trtexec`; model export nên được đo trên **actual target GPU**, không suy ra từ benchmark của vendor. citeturn2search9turn2search15

Với 25 tiles/camera × 4 cameras ≈ 100 tiles/chunk và nominal 500 ms processing window, software cần xử lý xấp xỉ **200 tiles/s** nếu toàn bộ 100 tiles đều chạy qua cùng pipeline trong 500 ms. Đây là sizing estimate, không phải measured throughput. GPU SKU hiện unspecified, do đó chưa thể kết luận một GPU có đủ hay không.

Operating target ban đầu tôi đề xuất:

```text
GPU steady utilization     ~60–85%
GPU memory                 <85%
queue depth steady         <= 1 chunk
queue depth warning        >= 2 chunks
dropped inspection chunks  0
```

Không được có kiểu:

```text
AI slow
→ silently drop frame
```

vì bỏ một line-scan chunk nghĩa là tạo blind zone trên roll. Khi queue vượt giới hạn, hệ thống phải alarm hoặc phối hợp line control/backpressure.

### Feedback và retraining

```text
              NEEDS REVIEW
                    │
                    ▼
                 Operator
              ┌─────┴─────┐
              │           │
             GOOD        BAD
              │           │
              ▼           ▼
       Candidate Good   Hard Defect
             Pool          Pool
              │           │
              ▼           ▼
       Memory candidate  Annotation
              │           │
              │           ▼
              │      Supervised dataset
              │           │
              └─────┬─────┘
                    ▼
               Offline Build
                    ▼
                 Candidate
                    ▼
               Validation
                    ▼
               Locked Test
                    ▼
             Acceptance Gate
                    ▼
                 Registry
                    ▼
              Production
```

Một operator click **không được** update memory hoặc CNN weights trực tiếp. Current project đã có registry/reference versioning và fail-safe không activate artifact không đạt gate; đây là triết lý nên giữ. fileciteturn0file0

## Kế hoạch đánh giá và ma trận thí nghiệm

### Metric hierarchy

Không dùng Accuracy làm KPI chính. Biradar chủ yếu báo accuracy, nhưng chính paper thừa nhận supervised performance phụ thuộc training samples và patch size. fileciteturn0file2 Koulali dùng pixel-level recall, precision, false-positive/negative rates và F1, phù hợp hơn với localization. fileciteturn0file1

#### Known defects

\[
Recall_c=\frac{TP_c}{TP_c+FN_c}
\]

\[
Precision_c=\frac{TP_c}{TP_c+FP_c}
\]

\[
IoU_c=
\frac{|M_{pred}\cap M_{gt}|}
{|M_{pred}\cup M_{gt}|}.
\]

Report theo từng class, không chỉ macro average.

#### Unknown anomalies

- Image AUROC
- Pixel AUROC
- AUPRO/PRO
- Unknown-defect recall

PatchCore được đánh giá theo detection/localization AUROC trên industrial anomaly benchmarks. citeturn3academia24

#### Production metrics

\[
Underkill=
\frac{NG_{missed}}{NG_{total}}
\]

\[
Overkill=
\frac{Good_{rejected}}{Good_{total}}
\]

thêm:

\[
FalseAlarmsPer100m=
\frac{FalseAlarms}{InspectedLength_m}\times100
\]

\[
MissedDefectsPer100m=
\frac{MissedDefects}{InspectedLength_m}\times100.
\]

Đây là metrics tôi ưu tiên khi review với production/QA vì chúng quy về cost vận hành trực tiếp.

Current repo từng đặt internal gate `100% defect recall / zero FN / FPR ≤ 10%` cho từng fabric. fileciteturn0file0 Tôi không coi đây là customer production SLA; Wanek spec hiện chưa định nghĩa overkill/underkill target. fileciteturn0file3 Không nên tự bịa SLA trước khi QA xác nhận.

### Experiment matrix

| ID | Thí nghiệm | Baseline | Variant | Metric quyết định |
|---|---|---|---|---|
| E0 | Current MVP | ResNet18+FAISS | — | defect recall/FPR |
| E1 | Pattern awareness | fixed patch | period-aware RF | unknown recall, FA/100m |
| E2 | Distance | L2 | cosine / L1 | AUROC, recall |
| E3 | Memory size | 100% | 25/10/5% coreset | recall vs latency |
| E4 | Supervised architecture | U-Net | YOLO-Seg / SegFormer | per-class recall, IoU, latency |
| E5 | Input size | 768 | 1024 | small-defect recall |
| E6 | Overlap | 64 | 128 / 192 | border-defect recall |
| E7 | Fusion | supervised only | supervised + anomaly | unseen-defect recall |
| E8 | Memory hierarchy | fabric only | fabric + lot | FPR on new lot |
| E9 | Preprocessing | single normalized view | texture + color dual view | color + texture recall |
| E10 | Feature scale | layer3 | layer2+3 / 1+2+3 | 2 mm defect recall |
| E11 | Runtime | PyTorch FP32 | FP16 TensorRT | latency/throughput |
| E12 | Seam | no seam test | overlap-region test | duplicate/missed defects |

### Test set phải có ba nhóm

**Known test**

```text
scratch
stain
stripe
...
```

đã thấy trong train nhưng khác roll/lot.

**Unknown test**

Ít nhất một defect category hoàn toàn bị loại khỏi supervised train:

```text
train without class X
test class X
```

để chứng minh anomaly safety-net thật sự có tác dụng.

**Domain-shift test**

```text
new lot
new roll
new production date
camera lane changes
valid brightness variation
```

Đây mới là test quan trọng đối với Fabric A, vì current evidence cho thấy Good/Defect representation overlap khi domain thay đổi. fileciteturn0file0

### Ablation quan trọng nhất

Tôi sẽ ưu tiên năm experiment trước tất cả các experiment khác:

\[
\boxed{
\text{Fixed Patch vs Pattern-Aware}
}
\]

\[
\boxed{
\text{Supervised Only vs Hybrid}
}
\]

\[
\boxed{
\text{Fabric Memory vs Fabric+Lot Memory}
}
\]

\[
\boxed{
768\ vs\ 1024
}
\]

\[
\boxed{
L2\ vs\ Cosine
}
\]

Nếu năm ablation này không tạo improvement rõ ràng, chưa có lý do để tăng backbone size.

## Lộ trình triển khai và effort

### Demo v2 — Machine Vision simulation

**Mục tiêu:** bỏ tư duy “upload một ảnh → result” và mô phỏng inspection stream.

Architecture:

```text
Roll simulator / recorded stream
      ↓
4 virtual camera lanes
      ↓
chunk + encoder simulator
      ↓
Quality Gate
      ↓
Current ResNet18 + FAISS
      ↓
physical X/Y
      ↓
inspection timeline
```

Scope:

- `CameraSource` interface;
- `SimulatedLineScanSource`;
- `EncoderSource`;
- `SimulatedEncoder`;
- quality gate;
- tile abstraction;
- coordinate mapper;
- new runtime schemas;
- UI inspection timeline.

**Ước lượng CS/DL:** **2–3 person-weeks**.

Không cần train model mới ở phase này.

### Demo v3 — Hybrid Deep Learning

Thêm:

```text
U-Net / YOLO-Seg baseline
          +
current anomaly branch
          ↓
fusion
```

Scope:

- taxonomy 7 classes;
- annotation conversion;
- segmentation training;
- anomaly abstraction;
- hybrid result schema;
- fusion rules;
- per-class metrics.

**Ước lượng:** **5–7 person-weeks**, không tính thời gian annotation thủ công.

### Demo v4 — Pattern-aware intelligence

Thêm phần trực tiếp từ Koulali:

```text
Pattern Period Estimator
Adaptive texture RF
Variance filtering
Coreset
Fabric + Lot memory
Distance ablation
```

Scope:

- ACF estimator;
- pattern confidence;
- patterned/plain router;
- multiscale features;
- threshold calibration;
- hard-negative mining.

**Ước lượng:** **3–5 person-weeks**.

### Industrial prototype

Thay simulator bằng hardware:

```text
4 × line scan
+
real encoder
+
line light
+
calibration
+
TensorRT
+
PLC
```

Scope CS/DL:

- SDK integration;
- acquisition buffer;
- four-lane synchronization;
- camera calibration;
- seam merge;
- encoder coordinates;
- ONNX/TensorRT export;
- GPU scheduler;
- queue/backpressure;
- Modbus/PLC contract;
- profiling.

**Ước lượng software/AI:** **6–9 person-weeks**.

Không bao gồm mechanical fabrication, electrical wiring hoặc PLC program phía nhà máy.

### Pilot và acceptance

Scope:

- real Good data nhiều lot;
- seven-class NG capture;
- operator feedback;
- fresh locked test;
- per-100m metrics;
- model/reference registry;
- release gate;
- rollback;
- audit logs.

**Ước lượng:** **5–8 person-weeks**, cộng riêng **2–6+ person-weeks annotation/QA** tùy volume.

### Tổng effort

Cho phần **Computer Science + Deep Learning + AI runtime**:

\[
\boxed{
21\text{–}32\ person\text{-}weeks
}
\]

Đây là effort cộng dồn, không phải lịch calendar bắt buộc. Hai engineer có thể parallelize data/runtime và model work, nhưng camera integration và locked-test evaluation vẫn có dependencies tuần tự.

### Implementation checklist

| Hạng mục | Demo v2 | Demo v3 | Demo v4 | Prototype |
|---|---:|---:|---:|---:|
| Input/output contracts | ✓ | | | |
| Stream simulator | ✓ | | | |
| Quality Gate | ✓ | tune | tune | calibrate |
| Encoder abstraction | ✓ | | | hardware |
| Pixel→mm mapper | ✓ | | | calibrate |
| Current anomaly baseline | ✓ | ✓ | ✓ | ✓ |
| Supervised segmentation | | ✓ | tune | optimize |
| Pattern estimator | | | ✓ | ✓ |
| Adaptive patch/RF | | | ✓ | ✓ |
| Coreset memory | | | ✓ | ✓ |
| Fabric/lot memory | | | ✓ | ✓ |
| Fusion rules | | ✓ | tune | ✓ |
| Learned fusion | | | optional | later |
| Lot-based evaluation | | ✓ | ✓ | ✓ |
| ONNX | | optional | ✓ | ✓ |
| TensorRT FP16 | | | optional | ✓ |
| Multi-camera seam merge | | simulate | simulate | ✓ |
| Queue/backpressure | simulate | ✓ | ✓ | hardware |
| PLC/marking interface | mock | mock | mock | ✓ |
| Acceptance gate | | ✓ | ✓ | production |

### Kết luận kỹ thuật

Điểm quan trọng nhất là **không coi hai paper như hai model để lựa chọn**.

Koulali & Eskil cung cấp lý luận cho:

\[
\text{Pattern awareness}
+
\text{Normal-only learning}
+
\text{adaptive receptive field}.
\]

fileciteturn0file1

Biradar et al. cung cấp lý luận cho:

\[
\text{CNN local texture representation}
+
\text{hierarchical feature learning}
+
\text{supervised known-defect recognition}.
\]

fileciteturn0file2

Current AI Fabric Detect MVP đã có:

\[
\text{ResNet18 multi-level features}
+
\text{FAISS memory}
+
\text{fabric isolation}
+
\text{threshold calibration}
+
\text{fail-safe review}.
\]

fileciteturn0file0 citeturn1view0

Wanek/RTC cung cấp phần còn thiếu để biến AI thành industrial inspection:

\[
\text{line scan}
+
\text{encoder}
+
\text{controlled lighting}
+
\text{full-width FOV}
+
\text{physical coordinates}
+
\text{PLC}.
\]

fileciteturn0file3

Do đó kiến trúc nên chốt theo hướng:

\[
\boxed{
\begin{aligned}
&\text{Stable Machine Vision Input}\\
&\quad\downarrow\\
&\text{Pattern/Fabric-aware Representation}\\
&\quad\downarrow\\
&\left[
\text{Known Defect Segmentation}
+
\text{Unknown Anomaly Detection}
\right]\\
&\quad\downarrow\\
&\text{Evidence Fusion}\\
&\quad\downarrow\\
&\text{Physical Defect Localization}\\
&\quad\downarrow\\
&\text{QC / PLC / Human Feedback}
\end{aligned}
}
\]

Từ góc nhìn Senior Deep Learning + Machine Vision, **điểm yếu hiện tại không phải ResNet18 quá nhỏ**. Evidence của repo cho thấy vấn đề cấp thiết hơn là domain shift, Good-reference coverage, weak localization và threshold instability. fileciteturn0file0 Vì vậy thứ tự đầu tư nên là:

\[
\boxed{
\text{Acquisition stability}
\rightarrow
\text{lot-disjoint data}
\rightarrow
\text{segmentation branch}
\rightarrow
\text{hybrid fusion}
\rightarrow
\text{pattern-aware anomaly}
\rightarrow
\text{runtime optimization}
}
\]

chứ không phải:

\[
\text{ResNet18}
\rightarrow
\text{bigger backbone}
\]

ngay lập tức. Đây là hướng có xác suất cao hơn để giải quyết bài toán thật của nhà máy: **lỗi đã biết phải classify/localize được, lỗi chưa biết không được lọt qua, Good variation giữa lot không được gây overkill, và mọi defect phải cuối cùng ánh xạ được về tọa độ vật lý trên cuộn vải.**