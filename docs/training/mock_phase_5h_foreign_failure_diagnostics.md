# MOCK TRAINING PHASE 5H — Foreign-Fiber Spatial Failure Attribution

Ngày: 2026-10-20 (Asia/Bangkok). Diagnostic-only trên đúng 4 ảnh Mock TRAIN đã duyệt. **Không có biến training nào thay đổi; không có hyperparameter experiment mới; Phase 6 chưa bắt đầu.**

## 1. Kết luận và mức độ bằng chứng

Chọn hai nhãn:

- **B. FOREIGN FAILURE PRIMARILY DECODER REPRESENTATION-SEPARABILITY LIMITED** — bằng chứng quan sát **mạnh** về vị trí/biểu hiện thất bại ở representation hiện tại; không phải chứng minh nguyên nhân nhân quả duy nhất.
- **E. MIXED MECHANISM** — bằng chứng cơ chế **vừa**: hình học mảnh/rasterization là yếu tố dễ tổn thương; loss-gradient trên FN đã bão hòa về background rất yếu, trong khi gradient dùng chung từ phần nền khác đối kháng. Halo giải thích hình thái FP nhưng không giải thích cả component bị bỏ sót.

Phát hiện quyết định ở epoch 100:

1. **33 FN là toàn bộ component nguồn thứ nhất**, không phải mất lẻ tẻ vài endpoint; component nguồn thứ hai được phát hiện đủ **20/20 pixel**.
2. FN có feature khác 0 nhưng **giống nền**: centroid FN–TN = **0.237367**, TP–FN = **8.395322**; khoảng cách nearest observed feature FN→TN trung bình **0.139001**, FN→TP **5.499941**.
3. Cả **16 channel signed feature contributions trung bình của FN đều đẩy về background**. Mean margin FN = **−8.149727** = feature contribution **−7.819939** + bias **−0.329788**. Không phải chỉ head bias nhỏ chặn một cụm feature defect đã tách tốt.
4. Gradient FN đúng chiều, không bằng 0, nhưng mean |dL/dmargin| yếu hơn TP **55.30 lần**, pre-head RMS yếu hơn **114.08 lần**. Gradient head-weight từ tổng background có L2 **112.16 lần** FN và cosine **−0.99153**.
5. **Không được quy nhầm cho nền sát FN**: ring non-GT cách FN ≤2 pixel chỉ có head-weight gradient L2 bằng **0.339 lần** FN. Phần background lớn ở nơi khác mới chi phối phép so sánh tổng này.

Không xác nhận nguyên nhân duy nhất; không chứng minh mọi linear head khác đều bất lực, không thực hiện probe/refit để kiểm tra điều đó. Thí nghiệm vẫn **FAILED original overfit gate**; pooled Dice cao không mở Phase 6.

## 2. Replay fidelity — điều kiện tiên quyết đã đạt

**PASS, bitwise-equal**, không chỉ “gần bằng trong tolerance”:

| Hạng mục | Kiểm chứng |
| --- | --- |
| Toàn bộ epoch summaries | 101/101, gồm losses/metrics/checks/per-image/order/streak |
| TRAIN sampler/order | Exact ở 100 epoch có update |
| Epoch 0 + sáu standard snapshots | 0,10,25,50,75,100 |
| Raw logits | 24/24 FP32 NPY arrays bitwise-equal, max absolute error = 0 |
| Raw-logit statistics / snapshot rows | So sánh với actual Phase 5G captures trước khi cho phép diễn giải |
| Final confusion + Yarn/Crease/Foreign | Exact equality với approved Phase 5G |
| Epoch 86 | Summary khớp frozen trace; raw diagnostics mới chỉ là retrospective descriptive |
| Tolerance đã chốt trước replay | float atol=1e−6, rtol=1e−5; raw logits tương tự; ID/count/bool/null/argmax exact |

Có gate fail-closed: replay khác biệt đáng kể phải dừng **REPLAY MISMATCH — DIAGNOSTIC INVALID**, không cho chạy `inspect_spatial`. Lần thực tế đã đạt toàn bộ fidelity. Independent audit sau run kiểm tra lại 101 rows, final, 24 arrays và 21 gradient partitions.

Approved Phase 5G report SHA256: `22bf50f900df11e7bd8d11b58884eb32f6f56449c89b614b359bbb92b162ca39`.

Giữ nguyên: seed 42, input 256, B=1, eager FP32, final Identity, independent ResNet18 ImageNet1K_V1 + decoder 128/64/32/16/16 + head Conv1×1 hai kênh; AdamW encoder LR 3e−5, decoder/head LR 3e−4, wd=0.01; **0.25 unweighted CE + 0.75 foreground Dice**; no weights/augmentation/scheduler/focal/AMP/FP16/TF32; BN running statistics frozen; original argmax/gate và max 100 epoch. Không refit head, đổi bias, interpolation, skip hay normalization.

Chỉ **400 optimizer steps của exact replay**, **0 diagnostic optimizer updates**, **0 diagnostic backward() calls**. Bảy state_dict ở các snapshot chỉ giữ trong RAM để chẩn đoán **sau fidelity**, rồi hủy. **Không lưu checkpoint**, kể cả epoch 86.

## 3. Data / preprocessing contract

| Vai trò | Canonical TRAIN sample_id |
| --- | --- |
| Good | fabric_001_01c8405588fe8435ecc0 |
| Yarn | fabric_001_0ca688aa0f42449a856c |
| Crease | fabric_002_0ba5234adee2e8dfdbea |
| Foreign | fabric_001_53791037d53d03429a13 |

Canonical manifest SHA256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.

Immutable split v1 SHA256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

RGB float32 [0,1], ImageNet normalization **đúng một lần** trong inherited model; input [1,3,256,256], raw logits [1,2,256,256], pre-head [1,16,256,256]. Binary remap chỉ trong RAM. Mỗi ảnh **49,152 valid + 16,384 padding pixels**; padding bị loại khỏi loss, metrics và các region statistics.

Không score validation/test/Real_Wanek_Data. Toàn Mock_Data hash audit không phải held-out evaluation. Split 172/38/40 vẫn là Mock development; validation/test mỗi bên một connected lineage component, không phải independent production-generalization evidence. Foreign có chữ legacy `locked` trong filename nhưng canonical assignment là TRAIN, không trở thành fresh locked test. Không sửa mask nguồn hay provenance.

## 4. Epoch 100 — tách TP, FN, FP, TN

Không gộp TP và FN vào một GT statistic:

| Region | Pixels | Mean z_BG | Mean z_defect | Mean margin | Mean P(defect) | Feature L2 | Mean channel variance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP | 20 | -2.225225 | 2.165090 | 4.390315 | 0.937268817 | 17.638839 | 0.126907419 |
| FN | 33 | 4.604812 | -3.544915 | -8.149727 | 0.000303286 | 29.825221 | 0.006151737 |
| FP | 16 | -0.928013 | 1.342536 | 2.270549 | 0.853726644 | 11.614951 | 0.127700901 |
| TN | 49083 | 4.803268 | -3.675379 | -8.478648 | 0.000307009 | 1201.183781 | 0.019476350 |

Feature L2 là norm toàn bộ ma trận 16×N của region, không trực tiếp so sánh giữa vùng có N khác nhau như một chỉ số separation. JSON còn có distribution của per-pixel feature L2. Mọi region có đầy đủ raw-logit/probability count/mean/std/min/median/p05/p50/p95/max và 16-D channel mean/std/variance. Region rỗng = null, không điểm hoàn hảo giả.

| So sánh | Centroid distance | Khoảng cách song song head direction | Khoảng cách trực giao head direction |
| --- | --- | --- | --- |
| TP_vs_FN | 8.395322 | 8.211011 | 1.749495 |
| FN_vs_TN | 0.237367 | 0.215372 | 0.099790 |
| FP_vs_TP | 1.548494 | -1.387988 | 0.686529 |

FN feature magnitude không biến mất (L2=29.8252); vấn đề quan sát được là **thiếu tách biệt theo defect/background ở output decoder hiện tại**. Không có FN vector nào bitwise-identical với TN trong nearest-feature audit; vì vậy không được biến khoảng cách nhỏ thành “chứng minh không linear-separable”.

## 5. Phân rã head — không đổi hoặc refit head

Với từng pixel, `margin=(w_defect−w_BG)·h+(b_defect−b_BG)`. Dùng đúng FP32 parameters/features thực, chỉ accumulate thống kê float64. Reconstruction được kiểm tra với raw logits, không suy logits từ confidence.

| Region | Bias contribution | Mean feature contribution | Mean reconstructed margin | Channels giúp defect | Channels đẩy background |
| --- | --- | --- | --- | --- | --- |
| TP | -0.329788 | 4.720104 | 4.390315 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15 | 14 |
| FN | -0.329788 | -7.819939 | -8.149727 |  | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 |

Channel index bắt đầu từ 0. Tất cả 16 signed feature contributions của FN âm, **không có nghĩa mọi feature hoặc mọi head weight đều âm**.

| Channel | Δweight | FN feature mean | FN feature std | TP signed contribution mean | FN signed contribution mean |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.438167 | -1.730101 | 0.079057 | 0.206300 | -0.758074 |
| 1 | 0.478781 | -1.919668 | 0.093434 | 0.444441 | -0.919100 |
| 2 | -0.476843 | 1.377259 | 0.070353 | 0.664234 | -0.656737 |
| 3 | 0.223833 | -1.014451 | 0.069208 | 0.037092 | -0.227067 |
| 4 | -0.182651 | 0.460536 | 0.033616 | 0.151117 | -0.084117 |
| 5 | 0.198956 | -0.748307 | 0.081648 | 0.189071 | -0.148881 |
| 6 | -0.484174 | 1.479196 | 0.053144 | 0.645784 | -0.716188 |
| 7 | 0.253667 | -1.060442 | 0.081071 | 0.222038 | -0.268999 |
| 8 | -0.380907 | 1.080903 | 0.069164 | 0.533259 | -0.411723 |
| 9 | -0.043437 | 0.133365 | 0.045750 | 0.010571 | -0.005793 |
| 10 | -0.473495 | 1.314284 | 0.100386 | 0.244724 | -0.622307 |
| 11 | -0.380062 | 1.179368 | 0.076199 | 0.375815 | -0.448233 |
| 12 | -0.586987 | 1.806684 | 0.129104 | 0.999862 | -1.060500 |
| 13 | 0.402434 | -1.605862 | 0.081012 | 0.000377 | -0.646253 |
| 14 | 0.350927 | -1.372918 | 0.061713 | -0.105128 | -0.481795 |
| 15 | -0.341631 | 1.065979 | 0.081949 | 0.100547 | -0.364172 |

Trả lời câu hỏi A/B/C trong phần head attribution của yêu cầu:

- **A được hỗ trợ ở nghĩa có điều kiện:** useful defect-vs-background separation phần lớn vắng ở representation FN hiện tại, không phải vector h bằng 0.
- **B chưa được chứng minh:** không thấy một cụm feature defect đã tách rõ nhưng bị head bỏ qua; chưa được phép refit/probe để kiểm chứng head khác.
- **C (“cả hai”) chưa đủ bằng chứng.** Không loại trừ head là yếu tố phụ; không đổ lỗi duy nhất cho head hoặc bias.

## 6. Hình học nguồn và letterbox

Định nghĩa cố định: connected components 8-neighbor; bbox [x0,y0,x1,y1) exclusive; skeleton bằng deterministic raster thinning, length là tổng cạnh 8-neighbor (raster approximation, không phải chiều dài vật lý); EDT là khoảng cách Euclidean đến pixel nền, sampling=1 theo [SciPy EDT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html). Cấu trúc kết nối được truyền tường minh theo [SciPy label](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html).

“Thickness 2×EDT” dùng pixel-center convention: một raster line dày 1 pixel có 2×EDT=2. Vì vậy báo thêm proxy `max(1,2×EDT−1)`; không nhầm số 2 thành vật thể thực dày 2 pixel.

| Ảnh | Source HW | Area nguồn → training | Components nguồn → training | Approx skeleton length nguồn → training | Training raster-width proxy mean |
| --- | --- | --- | --- | --- | --- |
| Yarn | 960×1280 | 2110 → 85 | 1 → 1 | 257.308658 → 51.213203 | 1 |
| Crease | 960×1280 | 20480 → 1024 | 1 → 1 | 1263 → 251 | 1.992188 |
| Foreign | 960×1280 | 1298 → 53 | 2 → 5 | 278.497475 → 51.656854 | 1 |

Scale=0.2, source 960×1280 →192×256 rồi padding top/bottom32. Nearest mask resize khớp **pixel-for-pixel** với loader. Không morphologically post-process GT/prediction.

Foreign source components:

| Source component | Area / bbox nguồn | Retained training pixels | Mapped training components | TP / FN epoch100 |
| --- | --- | --- | --- | --- |
| 1 | 818 / 1037,63,1197,88 | 33 | 1 | 0 / 33 |
| 2 | 480 / 1061,773,1177,795 | 20 | 4 | 20 / 0 |

Không component nguồn nào bị xóa hoàn toàn. Component nguồn 2 bị rasterization chia thành bốn phần nhưng lại được detect đủ; component nguồn 1 vẫn connected nhưng bị miss toàn bộ.

Foreign nearest roundtrip nguồn→training→nguồn: **327 GT source pixels không được phủ lại**, **354 pixels nền được thêm**; các số này đo sai khác rasterization, **không phải số pixel training bị mất**, không chứng minh mất toàn bộ tín hiệu ảnh. Continuous scaled expected area=51.92 so với actual53.

Foreign training components:

| ID | Area | BBox xyxy exclusive | TP | FN | Recall |
| --- | --- | --- | --- | --- | --- |
| 1 | 33 | 207,45,239,49 | 0 | 33 | 0 |
| 2 | 5 | 230,187,235,188 | 5 | 0 | 1 |
| 3 | 6 | 223,188,229,189 | 6 | 0 | 1 |
| 4 | 6 | 216,189,222,190 | 6 | 0 | 1 |
| 5 | 3 | 212,190,215,191 | 3 | 0 | 1 |

Cả 53 Foreign pixels có inside EDT=1, đều boundary/skeleton theo định nghĩa đã chốt. Không có interior để so: interior rate = **null**. Trong 26 GT pixels cách skeleton endpoints ≤2, 20 TP/6 FN; ngoài endpoint neighborhood còn 27 FN. Do đó FN **không tập trung chủ yếu ở endpoints**; đây là cả component bị bỏ sót. TP/FN distance tới GT boundary/skeleton đều 0 do hình học một-pixel, không có sức phân biệt riêng.

JSON có đầy đủ bbox, component-size distributions, skeleton length/thickness, distance distributions TP/FN/FP và source-to-training component attribution cho ba NG controls ở mọi snapshot.

## 7. Multiscale support và representation

Conservative support dùng area coverage >0, không dùng nearest để làm biến mất GT ở stage coarse. TP/FN centroids được area-weighted; pure non-GT loại mọi cell giao GT. Cell coarse có thể chứa đồng thời TP/FN; số mixed được ghi rõ, không xem đó là hai observations độc lập. Đây là **geometric support mapping**, không phải receptive-field/semantic-information certificate.

Foreign epoch100:

| Stage / HW | GT cells | TP / FN cells | Mean GT coverage | Dist FN–nonGT | Dist TP–nonGT | Ratio FN/BG : TP/BG |
| --- | --- | --- | --- | --- | --- | --- |
| encoder.stem / 128×128 | 30 | 12 / 18 | 0.441667 | 0.436355 | 0.844057 | 0.516974 |
| encoder.layer1 / 64×64 | 17 | 7 / 10 | 0.194853 | 1.125840 | 1.985877 | 0.566923 |
| encoder.layer2 / 32×32 | 10 | 4 / 6 | 0.082813 | 1.778376 | 3.222617 | 0.551842 |
| encoder.layer3 / 16×16 | 6 | 2 / 4 | 0.034505 | 4.024351 | 3.435857 | 1.171280 |
| encoder.layer4 / 8×8 | 4 | 2 / 2 | 0.012939 | 61.052815 | 68.457193 | 0.891839 |
| decoder.0 / 16×16 | 6 | 2 / 4 | 0.034505 | 2.135999 | 4.449399 | 0.480065 |
| decoder.1 / 32×32 | 10 | 4 / 6 | 0.082813 | 0.690732 | 4.237607 | 0.163001 |
| decoder.2 / 64×64 | 17 | 7 / 10 | 0.194853 | 0.313696 | 4.058395 | 0.077295 |
| decoder.3 / 128×128 | 30 | 12 / 18 | 0.441667 | 0.153782 | 1.774185 | 0.086678 |
| decoder.4 / 256×256 | 53 | 20 / 33 | 1 | 0.235291 | 8.605965 | 0.027340 |

Ở layer4, Foreign có 4 GT-support cells (2 TP /2 FN), mean coverage **0.01293945**, nhưng FN centroid vẫn khác pure non-GT đáng kể trong thang đo của stage đó. Không đủ bằng chứng nói “encoder layer4 đã xóa sạch defect”.

Trong decoder, tách biệt **tương đối trong cùng stage** của FN với nền giảm: ratio FN–BG /TP–BG khoảng **0.480 ở decoder0 →0.163 →0.077 →0.087 →0.027 ở decoder4**. TP branch vẫn tách tốt. Không trực tiếp so các raw norm giữa stage có widths/GN/scales khác nhau.

Positive controls ở layer4 và head input, cùng định nghĩa:

| Ảnh | Layer4 GT cells / mean coverage | Layer4 FN–BG : TP–BG ratio | Head FN–BG | Head TP–BG | Per-NG Dice |
| --- | --- | --- | --- | --- | --- |
| Yarn | 2 / 0.041504 | 1.021187 | 5.229195 | 10.288955 | 0.907104 |
| Crease | 8 / 0.125000 | 0.763552 | 7.840652 | 14.015193 | 0.999511 |
| Foreign | 4 / 0.012939 | 0.891839 | 0.235291 | 8.605965 | 0.449438 |

Full primary centroid vectors và 210 temporal stage summaries nằm trong JSON report; đầy đủ mean/std/variance vectors từng stage còn ở 21 `spatial_observation.json` đã hash. Support thấp/thin có thể là vulnerability, nhưng Yarn cũng thin và fit tốt, nên không chọn A là nguyên nhân chính đã chứng minh.

## 8. Interpolation / halo — phân biệt phenotype với nguyên nhân

Prediction Foreign epoch100: **1 connected component, area36, GT overlap20, FP16**, bbox **[212,187,235,191)**; toàn bộ prediction nằm ở source component2. **16/16 FP cách GT đúng 1 pixel**, nối bốn GT fragments đã detect. Dilation-distance bins (0,1], (1,2], (2,3], (3,5], (5,10], (10,∞) lần lượt **16,0,0,0,0,0**.

Mean geometric GT-coverage proxy sau last unchanged bilinear upsample:

| Region | Mean support proxy |
| --- | --- |
| TP | 0.322656250 |
| FN | 0.367897727 |
| FP | 0.201171875 |
| TN | 0.000635403 |

Proxy ở FN còn lớn hơn TP; do đó “bilinear footprint không chạm FN” không giải thích component mất. Proxy là area-GT được quan sát qua cùng bilinear geometry, **không phải feature prediction**, không sửa mask hay hậu xử lý. Feature interpolation TV/input-output HW của cả năm decoder blocks cũng được ghi mà không thay interpolation.

Halo tồn tại rõ nhưng không chứng minh bilinear là thủ phạm: downstream conv/GN/head cũng tác động; Yarn có 15 FP gần GT tương tự. **D không được chọn như attribution nhân quả riêng**. Cả FN component1 nằm xa halo component2, không thể giải thích 33 FN chỉ bằng vài pixel boundary spreading.

## 9. Regional gradient attribution — cùng loss, không thêm updates

Lấy đúng `q=d(original loss)/dlogits`, detach q rồi dùng chain-rule theo output masks TP/FN/FP/TN. Đây là attribution first-order, **không phải loss training mới**. Tổng bốn regional gradients được kiểm lại với original autograd gradient; max absolute partition error ở 21 inspections **7.00355e−7** (atol1e−6,rtol1e−5). Không gọi backward hoặc optimizer.

Foreign epoch100, L2 / RMS; parameter gradients dùng toàn bộ target parameters, activation gradients dùng pixel region:

| Target | TP L2 / RMS | FN L2 / RMS |
| --- | --- | --- |
| prehead_identity | 6.88532e-3 / 3.84901e-4 | 7.75282e-5 / 3.37398e-6 |
| decoder.4 | 1.34936e+0 / 1.97414e-2 | 3.09900e-3 / 4.53388e-5 |
| decoder.3 | 2.42218e+0 / 1.90351e-2 | 3.68892e-3 / 2.89900e-5 |
| encoder.layer4.1 | 3.12879e-3 / 1.44004e-6 | 8.36915e-5 / 3.85195e-8 |
| head.weight | 2.80262e-2 / 4.95438e-3 | 2.10934e-3 / 3.72881e-4 |
| head.bias | 1.37106e-2 / 9.69484e-3 | 4.09094e-4 / 2.89273e-4 |

Final Identity truyền nguyên vẹn tensor/gradient; FN không bị ReLU chặn. Nhưng nonzero không đồng nghĩa corrective signal đủ mạnh.

| Region | Mean dL/dmargin | Weighted CE component | Weighted Dice component |
| --- | --- | --- | --- |
| TP | -4.84742e-4 | -3.19067e-7 | -4.84423e-4 |
| FN | -8.76584e-6 | -5.08472e-6 | -3.68112e-6 |
| FP | 3.06424e-4 | 4.34228e-6 | 3.02082e-4 |
| TN | 7.96659e-7 | 1.56153e-9 | 7.95097e-7 |

Derivative âm ở FN/TP là corrective theo hướng tăng defect margin. FN mean |gradient| yếu hơn TP 55.30×. Original Dice đã foreground-aware, **không bị background Dice=1 lấn át**; vấn đề đo được ở đây là qua softmax, p≈0.000303 cho `p(1−p)` nhỏ, trong khi CE unweighted chia cho N=49,152. Analytic derivative kiểm với actual autograd ở mọi region/snapshot: max mean error **6.27e−11**.

Ở shared head-weight gradients: background/FN L2=112.16, cosine−0.99153; decoder4 background/FN L2=487.91, cosine−0.47913. Đây là vector opposition tức thời, **không phải exact decomposition update của AdamW** (moments, weight decay và các ảnh khác vẫn ảnh hưởng).

### Kiểm tra nền thực sự xung quanh FN

Audit hậu nghiệm read-only từ saved FP32 logits/prehead, không model forward/refit/update mới; analytic regional norms đối chiếu với autograd: **204 comparisons**, max absolute norm error **8.40e−8**.

| Vùng | Pixels | Head-weight gradient L2 | Head-bias gradient L2 | Mean signed dL/dmargin |
| --- | --- | --- | --- | --- |
| FN | 33 | 2.10934e-3 | 4.09093e-4 | -8.76584e-6 |
| Non-GT cách FN ≤2 px | 136 | 7.15096e-4 | 1.36903e-4 | 7.11801e-7 |
| Non-GT cách FN >2 px | 48963 | 2.35865e-1 | 6.20958e-2 | 8.96767e-7 |

Near-FN head gradient đối hướng nhưng L2 chỉ **0.339× FN**, không lấn át FN. Far-background gradient L2≈111.82× FN. Không được gọi aggregate này là “surrounding-background domination”. Local ring chỉ đo head/pre-head; không đo local-ring upstream encoder/decoder gradients, nên không suy diễn điều đó từ toàn ảnh.

Positive controls gradient transmission: Yarn và Crease cũng nonzero/finitely transmitted; JSON chứa cùng TP/FN partition norms, background comparisons và signed derivatives cho cả ba NG, đủ bảy thời điểm. Good không có GT và không cần NG gradient attribution; Good FP guard vẫn được replay nguyên vẹn.

## 10. Temporal / epoch 86 descriptive

| Epoch | Foreign TP / FN / FP | Dice / IoU | FN mean margin | FN mean P | FN–TN centroid distance | Mean dL/dmargin FN |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 / 53 / 0 | 0 / 0 | -1.429524 | 0.205898888 | 0.503094 | -2.86868e-5 |
| 10 | 0 / 53 / 0 | 0 / 0 | -4.213063 | 0.015469566 | 0.144403 | -2.59388e-5 |
| 25 | 0 / 53 / 0 | 0 / 0 | -3.818108 | 0.029966114 | 0.804125 | -5.67169e-5 |
| 50 | 17 / 36 / 64 | 0.253731 / 0.145299 | -5.160381 | 0.037727342 | 0.763978 | -1.28962e-4 |
| 75 | 19 / 34 / 30 | 0.372549 / 0.228916 | -7.027441 | 0.011419734 | 0.333741 | -7.75099e-5 |
| 86 | 20 / 33 / 10 | 0.481928 / 0.317460 | -7.618279 | 0.000513212 | 0.273187 | -1.13334e-5 |
| 100 | 20 / 33 / 16 | 0.449438 / 0.289855 | -8.149727 | 0.000303286 | 0.237367 | -8.76584e-6 |

Epoch 86 Dice=0.4819277 so với epoch100=0.4494382 chủ yếu khác FP **10→16**; cùng TP20/FN33, component1 vẫn miss cả33. Không có dấu hiệu epoch86 đã cứu component bị bỏ sót. Điểm86 không thành selected checkpoint, tuning target hoặc success gate mới; không checkpoint nào được lưu.

Good FP guard và gate giữ đúng trace5G, gồm các violation epoch54/66. Không epoch nào đạt tất cả criteria, max streak=0. Phase5H không “pass gate” qua việc chọn best-looking snapshot.

## 11. Exactly ONE next intervention — CHỈ ĐỀ XUẤT

**Đổi riêng CE reduction sang per-image foreground/background balanced averaging.**

Với ảnh NG có cả hai vùng:

`CE_bal = 0.5 × mean(CE trên valid GT foreground) + 0.5 × mean(CE trên valid background)`

Khi một vùng rỗng (Good), lấy mean trên vùng còn lại. Giữ total `0.25 × CE_bal + 0.75 × SAME foreground Dice`.

Đây là **một thay đổi ở spatial reduction / implicit foreground-background weighting của CE**, không phải thay class taxonomy, head, resolution, outer loss ratio hoặc Dice formulation. Mục tiêu là kiểm tra trực tiếp cơ chế CE/N quá nhỏ cộng Dice-softmax saturation tại FN, thay vì giả định component đã bị resize xóa.

Nếu được duyệt sau này, giữ nguyên toàn bộ4 IDs, seed42,256,B1,FP32,Identity architecture/head/init, AdamW/LRs/wd, noaug/scheduler/AMP/FP16/TF32, argmax,100epochs và original gate/Good guard. Có rủi ro tăng Good FP/overkill hoặc giảm precision; không hứa pass, không gọi weighting tối ưu.

**Chưa triển khai loss này, chưa chạy intervention này, chưa bắt đầu phase tiếp theo. Không đề xuất hoặc thực hiện thêm intervention thứ hai. Cần user approval mới.**

## 12. Tests / full regression / smoke

Closure thực tế: **2,463 tests passed, 1 warning trong 740.17s**, không failure/skip; frontend TypeScript + Vite8.0.16 build PASS (22 modules, Vite586ms). Registered encoder forward/finite/L2-normalization/determinism PASS; **10 FAISS references** dimensions/vectors/self-query PASS,4 references tương thích current backbone score PASS. API GET routes, inactive fabric409, temporary synthetic GOOD/NEEDS_REVIEW/BAD201, persistence/images và fail-closed invalid inputs/artifacts đều PASS. Warning là FAISS/NumPy deprecation có sẵn; không đổi dependency.

Dedicated: **25 unit +4 integration =29 passed trong53.26s**, sau final source refinements trước bounded replay. Bao gồm fail-closed fidelity/destination, all-four-region masking, head algebra/channel stats, empty/null handling, conservative mixed-cell support, exact gradient partition/state preservation, skeleton/EDT/resize-loss fixtures, actual Mock loader/Identity model CPU, và **actual eager CUDA FP32** read-only integration. Không dùng TorchScript.

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_mock_foreign_failure_diagnostics.py tests/test_mock_foreign_failure_diagnostics_integration.py
.\.venv-gpu\Scripts\python.exe scripts/run_mock_foreign_failure_diagnostics.py --version 20261020_foreign_spatial_v1
.\.venv\Scripts\python.exe scripts/analyze_mock_foreign_failure_diagnostics.py --version 20261020_foreign_spatial_v1
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```

Replay và diagnostics chỉ dùng TRAIN; full project regression chạy software contracts/temporary fixtures, không biến chúng thành held-out production evidence.

## 13. Resource và warnings

GPU RTX3050 Laptop4GB, capability8.6; driver610.62, Python3.11.9, torch2.8.0+cu129, torchvision0.23.0+cu129, CUDA12.9; không thay environment/driver. Batch1/FP32 only, không suy khả năng batch2/4.

- Replay train/eval/snapshots: **171.9484299s**; diagnostic phase sau fidelity: **34.9108990s**. Không phải latency/SLA của pipeline.
- Replay peak allocated **283,432,448 bytes (270.30MiB)**; peak reserved **346,030,080 (330MiB)**.
- Diagnostics peak allocated **203,902,464 (194.46MiB)**; peak reserved **232,783,872 (222MiB)**.
- Cleanup allocated/reserved **33,554,432 (32MiB)**, về warm CUDA baseline; bảy CPU states đã hủy. Các số là PyTorch allocator, không phải toàn bộ driver/system memory.

Reuse logger Phase5G có cùng requires_grad-to-scalar UserWarning đã biết; source giữ nguyên, mọi state/RNG/finite checks pass. Đây không phải NaN/Inf hoặc optimizer failure. Các warning regression được ghi ở kết quả closure, không đổi dependency để che warning.

## 14. Immutability và release governance

Đối chiếu **sau toàn bộ regression/smoke**: **1,651/1,651 files bảo vệ không đổi** (565 Mock_Data,357 storage,713 development evidence Phase5–5G,16 reports cũ); không missing/added trong các scope này. **326/326 Python sources cũ không đổi**; current331 =326 cũ + đúng5 mới. Cả5 new files giữ frozen SHA256 trước replay; **203/203 Phase5H artifacts** giữ nguyên size/hash sau regression.

Ba môi trường **.venv/.venv-gpu/.venv-tensorrt** đều pip check PASS; distribution name/version/RECORD SHA256 inventories không đổi (54/17/25 packages). NVIDIA driver vẫn610.62. Registry đọc lại: fabric_001/fabric_002 **INACTIVE**, active_reference **null**, mỗi bên vẫn5 references cũ.

Không model9class/anomaly source change, không sửa FAISS/thresholds/model artifacts/registry/API/frontend runtime. Hai fabric phải giữ INACTIVE và active_reference null. FP16 vẫn REJECTED, không fallback; Phase17 probe không được promote.

Release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; production acceptance metrics/customer SLA/owner-approved criteria vẫn null/chưa có evidence. Không register/activate/save production candidate, không historical/postmortem data thành fresh locked test.

## 15. Deliverables và điểm dừng

New exclusive development directory:

`docs/training/development/mock_phase_5h/20261020_foreign_spatial_v1/`

**203 files /131,451,510 bytes**, gồm frozen run_config, replay_fidelity,101-row trace/result, bảy snapshot folders,28 raw-logit NPY,21 spatial observation NPZ+JSON,21 geometry JSON, geometry_analysis, curves/probability maps/overlays và scientific sheet. Không `.pt/.pth/.onnx/.engine`.

Full JSON report có raw-logit/probability/16-D feature distributions từng region, head contributions, geometry và multiscale support/centroids, tất cả regional gradients, analytic/local-ring audits và SHA256 manifest203 files. Các full stage mean/std/variance vectors nằm ở linked/hash-verified spatial observation artifacts. Sheet cho toàn bộ ảnh; zoom minh họa chỉ2/5 raster components, không bỏ component nào khỏi metrics.

- [JSON report](mock_phase_5h_foreign_failure_diagnostics.json)
- [Replay fidelity](development/mock_phase_5h/20261020_foreign_spatial_v1/replay_fidelity.json)
- [Actual run result](development/mock_phase_5h/20261020_foreign_spatial_v1/result.json)
- [Geometry analysis](development/mock_phase_5h/20261020_foreign_spatial_v1/geometry_analysis.json)
- [Foreign spatial sheet](development/mock_phase_5h/20261020_foreign_spatial_v1/foreign_epoch100_spatial_sheet.png)

Dừng review. Không Phase6, không intervention mới tự động.

```text
============================================================
MOCK TRAINING PHASE 5H DIAGNOSTICS COMPLETE
STATUS: WAITING FOR USER REVIEW
PHASE 6 HAS NOT BEEN STARTED
============================================================
```

