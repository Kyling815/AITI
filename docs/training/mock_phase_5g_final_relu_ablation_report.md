# MOCK TRAINING PHASE 5G — Controlled final-decoder-ReLU ablation

Ngày báo cáo: 2026-10-20 (Asia/Bangkok). Phạm vi: chẩn đoán binary trên đúng 4 ảnh TRAIN của Mock_Data. Không phải huấn luyện toàn bộ, model 9 lớp, candidate production hay đánh giá tổng quát hóa.

## 1. Kết luận

**B. FINAL RELU ABLATION REMOVED FEATURE/GRADIENT COLLAPSE BUT OVERFIT GATE STILL FAILED**

Thay riêng `decoder.4.layers.5: ReLU → Identity` đã loại bỏ zero-feature plateau và blockage gradient GT đo được tại activation cuối trên bộ nhỏ này. Tuy nhiên **original overfit gate vẫn FAILED** sau **100 epoch / 400 optimizer steps**. Không epoch nào thỏa toàn bộ gate; streak tối đa = **0**, epochs-to-success = **null**.

Epoch 100: pooled foreground Dice **0.971108**, IoU **0.943839**, nhưng Foreign chỉ Dice **0.449438**, recall **0.377358**; bỏ sót **33/53 pixel GT**. Không được dùng pooled Dice cao để coi thí nghiệm đã pass. Phase 6 **chưa bắt đầu**, không được mở tự động.

Đây là bằng chứng cho **đóng góp nhân quả của final ReLU vào collapse cục bộ đã quan sát**, không chứng minh ReLU là nguyên nhân gốc duy nhất. Identity không giải quyết toàn bộ bài toán localization trên 4 ảnh; cũng chưa thể quy lỗi chủ yếu cho multiclass discrimination.

## 2. Thay đổi duy nhất và controlled initialization

Module mới `backend/app/ai/mock_final_relu_ablation.py` tạo `IdentityBinaryUNet(BinaryDiagnosticUNet)`; chỉ thay activation cuối bằng `nn.Identity()`. Không áp dụng đề xuất LeakyReLU của Phase 5F vì yêu cầu Phase 5G chỉ cho phép Identity.

- Encoder/decoder/head weights **và buffers** bitwise-equal bản Phase 5E seed 42 trước update; đối chiếu thêm checkpoint **epoch 0 thực tế** của Phase 5F cũng bitwise-equal.
- Named-module diff duy nhất: `decoder.4.layers.5`, ReLU → Identity (khác tên lớp diagnostic gốc không tính là layer đổi).
- Parameter count giữ nguyên **12,460,898**; Identity không có tham số, không tiêu thụ RNG. Không sửa bias/head initialization.
- Không shared parameter storage với binary baseline 5E, model 9 lớp và **anomaly encoder thật** `SharedDenseResNet18` + adapter được đọc từ registry bằng private CPU instance. Không gọi cơ chế activation hay sửa cache/registry.
- Giữ nguyên toàn bộ earlier ReLU, widths, skips, interpolation, GroupNorm, preprocessing. Nguồn model 9 lớp đã duyệt không đổi.
- Dedicated test kiểm tra forward/optimizer/train implementation giữ contract cũ, chỉ đổi guard/factory dành riêng subclass. Guards của model cũ không bị nới lỏng và vẫn từ chối biến thể mới.

Khác biệt activation làm forward/gradient và quỹ đạo cập nhật sau khởi tạo thay đổi — đây là tác động cần đo, không phải khẳng định weights phải giống baseline sau training.

## 3. Dữ liệu, preprocessing và valid_pixels

| Ảnh | Canonical TRAIN sample_id | GT foreground pixels |
| --- | --- | --- |
| Good | `fabric_001_01c8405588fe8435ecc0` | 0 |
| Yarn | `fabric_001_0ca688aa0f42449a856c` | 85 |
| Crease | `fabric_002_0ba5234adee2e8dfdbea` | 1024 |
| Foreign | `fabric_001_53791037d53d03429a13` | 53 |

Cả bốn giữ nguyên sample identity và image/mask SHA256 đã chốt trong Phase 5E/5F (bản đầy đủ trong JSON). Tên file Foreign chứa chữ legacy `locked` nhưng canonical split v1 xác định là **TRAIN**; tuyệt đối không coi là fresh locked test.

| Artifact bất biến | SHA256 |
| --- | --- |
| mock_supervised_manifest_v1.csv | 4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b |
| mock_split_v1.json | ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb |
| Source inventory đã chốt | 8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7 |

Loader cũ đưa RGB float32 [0,1], shape **[1,3,256,256]**; ImageNet mean/std normalize **đúng một lần** bên trong inherited forward. Hook đối chiếu input thực của encoder với tensor normalize mong đợi. Output trainable model là **raw logits [1,2,256,256]**.

Binary remap chỉ trong RAM: lớp 0 → background; 1..8 → any_defect. Không ghi mask remap vào dataset; canonical taxonomy 9 lớp không đổi. Letterbox có 49,152 valid pixels + 16,384 padding pixels mỗi ảnh. Tổng **196,608 valid pixels**, foreground 1,162, background 195,446. Padding bị loại khỏi loss, metrics và các thống kê spatial diagnostics.

Good có mask all-background: CE vẫn giám sát; foreground soft Dice khi không có GT = graph-connected zero; hard Dice/IoU/recall khi GT/prediction đều rỗng = **null**, không tặng điểm 1.

Thí nghiệm 5G và phân tích chất lượng chỉ dùng bốn TRAIN samples, không score validation/test/Real_Wanek_Data. Hash toàn Mock_Data là audit read-only, không phải held-out evaluation. Split v1 (172/38/40) vẫn chỉ phục vụ Mock development: validation và test mỗi bên chỉ có **một connected lineage component**, không phải independent production-generalization evidence. Full regression vẫn chạy các software contract tests sẵn có trong vùng tạm, không tạo fresh acceptance evidence.

## 4. Cấu hình giữ nguyên

| Thuộc tính | Giá trị |
| --- | --- |
| Seed / input / batch / precision | 42 / 256×256 / 1 / eager CUDA FP32 |
| Encoder | Independent ResNet18 ImageNet1K_V1 |
| Decoder widths / head | 128,64,32,16,16 / 2-channel Conv1×1 |
| AdamW LR | encoder 3e-5; decoder/head 3e-4; weight_decay 0.01 (không khẳng định tối ưu) |
| Loss | 0.25 unweighted 2-class CrossEntropy + 0.75 foreground-aware Dice |
| BN running statistics | Frozen, xác nhận không đổi sau run |
| Class weights / augmentation / scheduler / focal | None / false / None / false |
| AMP / FP16 / TF32 | false / false / false |
| Decision | raw-logit argmax; tie chọn background; không threshold search |
| Epoch budget / order | max 100; sampler TRAIN seed=42+epoch; order khớp 5E ở cả 100 epoch |

Cấu hình, success gate và classification rule được ghi trong `run_config.json` **trước training**. Giữ early stop của Phase 5E: chỉ dừng sớm khi original gate đạt 3 epoch liên tiếp; tối đa 100. Run thực tế không dừng sớm, ghi đủ 0/10/25/50/75/100. Không có lần thử thứ hai hay thay đổi hyperparameter tiếp theo.

## 5. Original gate và kết quả thực tế

| Điều kiện | Ngưỡng giữ nguyên | Epoch 100 | Số epoch vi phạm / 100 |
| --- | --- | --- | --- |
| Pooled foreground Dice | ≥ 0.90 | 0.971108 | 47 |
| Pooled foreground IoU | ≥ 0.80 | 0.943839 | 43 |
| Từng NG Dice | ≥ 0.85 | FAIL: Foreign 0.449438 | 100 |
| Good FG fraction | ≤ 0.002 | 0 | 2 |
| Loss / logits / gradients | finite | PASS | 0 / 0 / 0 |
| Đồng thời tất cả, 3 epoch liên tiếp | 3 | max streak = 0 | Không epoch nào thỏa tất cả |

Good FP guard bị vượt **epoch 54: 332/49,152 = 0.0067545573** và **epoch 66: 259/49,152 = 0.0052693685**. Các mốc snapshot và epoch cuối Good = 0 không có nghĩa Good luôn pass cả run. Những vi phạm này được giữ nguyên trong trace.

Foreign chưa từng đạt Dice 0.85 ở bất kỳ epoch nào; max quan sát được **0.4819277108 tại epoch 86**. Đây chỉ là mô tả trace TRAIN, **không chọn best checkpoint/candidate hay tune bằng kết quả**. Thất bại không chỉ do dao động ở điều kiện 3 consecutive epochs.

## 6. So sánh trực tiếp Phase 5E/5F → Phase 5G

Baseline dùng kết quả approved Phase 5F (exact replay Phase 5E); raw logits/features/gradient lấy từ snapshot 5F thật. Một số hard/probability trace kế thừa 5E với kiểm chứng replay bitwise của 5F. Không tạo lại/chỉnh sửa evidence cũ.

Baseline report SHA256: `0d0ee7ad735f8739635b565058ed78f2dd30cdce3d01aa3ff951a7307304f897`.

### Pooled Dice / IoU và Good false-positive fraction tại sáu mốc

| Epoch | 5F Dice / IoU | 5G Dice / IoU | Good FP fraction 5F → 5G |
| --- | --- | --- | --- |
| 0 | 0 / 0 | 0 / 0 | 0 → 0.000061035 |
| 10 | 0 / 0 | 0.020391 / 0.010300 | 0 → 0 |
| 25 | 0 / 0 | 0.876969 / 0.780895 | 0 → 0 |
| 50 | 0 / 0 | 0.918519 / 0.849315 | 0 → 0 |
| 75 | 0 / 0 | 0.956077 / 0.915850 | 0 → 0 |
| 100 | 0 / 0 | 0.971108 / 0.943839 | 0 → 0 |

### Epoch 100: zero-feature, variance, margin và P(defect) trên GT

GT zero-feature fraction = phần pixel GT có **cả 16 pre-head channels đúng bằng 0**; không phải tỷ lệ từng phần tử feature bằng 0. Variance là spatial per-channel variance lấy trung bình, không phải Dice.

| NG | GT all-zero % 5F → 5G | Within-GT variance 5F → 5G | GT mean raw margin 5F → 5G | P(defect) inside GT 5F → 5G |
| --- | --- | --- | --- | --- |
| Yarn | 100 → 0 | 0 → 4.40324e-1 | -0.179671 → 6.385034 | 0.455203 → 0.948743 |
| Crease | 99.609375 → 0 | 3.02746e-5 → 1.32338e+0 | -0.180347 → 11.906448 | 0.455038 → 0.996958 |
| Foreign | 100 → 0 | 0 → 1.08674e+0 | -0.179671 → -3.417636 | 0.455203 → 0.353875 |

| NG | GT feature L2 5F → 5G | GT/non-GT centroid distance 5F → 5G | Non-GT variance 5F → 5G |
| --- | --- | --- | --- |
| Yarn | 0 → 55.771545 | 4.719529 → 10.166316 | 1.29460e-2 → 2.75497e-2 |
| Crease | 0.704871 → 339.182885 | 4.772825 → 14.007399 | 1.59025e-2 → 9.01848e-2 |
| Foreign | 0 → 34.650721 | 4.706988 → 3.379701 | 1.74013e-2 → 2.05672e-2 |

Foreign không cải thiện mọi đại lượng: GT mean margin âm hơn baseline, centroid distance nhỏ hơn; một phần GT đã được phát hiện nhưng nhiều pixel vẫn bị dự đoán background. Không gọi đây là cải thiện đồng đều hoặc đã học xong localization.

### Epoch 100: per-image hard spatial metrics

| Ảnh | TP / FP / FN 5F → 5G | Pred FG 5G | Dice 5F → 5G | IoU 5G | Recall 5G |
| --- | --- | --- | --- | --- | --- |
| Good | 0/0/0 → 0/0/0 | 0 | null → null | null | null |
| Yarn | 0/0/85 → 83/15/2 | 98 | 0 → 0.907104 | 0.830000 | 0.976471 |
| Crease | 0/0/1024 → 1023/0/1 | 1023 | 0 → 0.999511 | 0.999023 | 0.999023 |
| Foreign | 0/0/53 → 20/16/33 | 36 | 0 → 0.449438 | 0.289855 | 0.377358 |

Pooled confusion, hàng = GT [background, defect], cột = prediction [background, defect]:

```text
Phase 5E/5F: [[195446,  0], [1162,    0]]
Phase 5G:    [[195415, 31], [  36, 1126]]
```

Epochs-to-success: **null → null**; original gate FAILED ở cả hai. Crease chiếm **1024/1162 = 88.12%** foreground; Foreign chỉ **53/1162 = 4.56%**. Vì vậy pooled Dice không thay thế per-NG gate. Không dùng background accuracy hay mean có absent-class=1 để che thất bại.

## 7. Pre-head causal diagnostics tại tất cả mốc

Bảng dưới là **Identity / Phase 5G**; đủ paired 5F/5G, channel means/std và các regions có trong JSON companion.

| Epoch | NG | GT all-zero % | GT L2 | GT/non-GT centroid distance | Within-GT variance | Non-GT variance |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Yarn | 0 | 40.315400 | 0.600682 | 1.01526e-1 | 1.72906e-1 |
| 0 | Crease | 0 | 149.528916 | 1.009601 | 1.37693e-1 | 1.34740e-1 |
| 0 | Foreign | 0 | 29.456762 | 0.503094 | 1.85768e-1 | 1.66680e-1 |
| 10 | Yarn | 0 | 37.121438 | 0.528698 | 4.79735e-3 | 3.33683e-2 |
| 10 | Crease | 0 | 31.809788 | 4.254383 | 4.48273e-3 | 1.11084e-1 |
| 10 | Foreign | 0 | 33.709650 | 0.144403 | 1.10337e-2 | 3.31232e-2 |
| 25 | Yarn | 0 | 31.508453 | 4.780708 | 6.13088e-2 | 8.22398e-2 |
| 25 | Crease | 0 | 137.495980 | 6.432728 | 2.21338e-2 | 7.43276e-2 |
| 25 | Foreign | 0 | 28.650033 | 0.804125 | 7.18868e-2 | 5.92439e-2 |
| 50 | Yarn | 0 | 44.334852 | 8.577500 | 9.05702e-2 | 2.76685e-2 |
| 50 | Crease | 0 | 185.277623 | 9.129245 | 3.12385e-1 | 5.10950e-2 |
| 50 | Foreign | 0 | 30.051504 | 2.896993 | 6.95565e-1 | 2.42934e-2 |
| 75 | Yarn | 0 | 44.121196 | 8.852911 | 2.17748e-1 | 1.83144e-2 |
| 75 | Crease | 0 | 244.049850 | 11.106514 | 7.56676e-1 | 5.44347e-2 |
| 75 | Foreign | 0 | 32.801013 | 3.089530 | 9.16317e-1 | 1.52114e-2 |
| 100 | Yarn | 0 | 55.771545 | 10.166316 | 4.40324e-1 | 2.75497e-2 |
| 100 | Crease | 0 | 339.182885 | 14.007399 | 1.32338e+0 | 9.01848e-2 |
| 100 | Foreign | 0 | 34.650721 | 3.379701 | 1.08674e+0 | 2.05672e-2 |

Good không có GT: zero-feature GT, GT centroid/variance/L2 là **null**, không gán số 0 để giả lập đo lường. Good valid-region features vẫn được ghi ở từng snapshot.

## 8. Raw logits và foreground probability

Logits được lấy **trực tiếp từ output FP32 của model** và lưu `raw_logits_*.npy`. Không suy raw margin từ `2P−1`, inverse sigmoid hay confidence ảnh. JSON chứa count/mean/std/min/median/p05/p50/p95/max cho **z_background, z_defect và z_defect−z_background**, ở GT, valid non-GT và complete Good, cho **24 sample-snapshots**.

Epoch 100, mean raw logits:

| Ảnh / region | z_background | z_defect | defect − background |
| --- | --- | --- | --- |
| Good / complete_good_image | 4.797831 | -3.672554 | -8.470384 |
| Yarn / gt_foreground | -3.186724 | 3.198309 | 6.385034 |
| Yarn / valid_non_gt | 4.787754 | -3.664093 | -8.451848 |
| Crease / gt_foreground | -5.932695 | 5.973753 | 11.906448 |
| Crease / valid_non_gt | 4.569758 | -3.452493 | -8.022250 |
| Foreign / gt_foreground | 2.027440 | -1.390196 | -3.417636 |
| Foreign / valid_non_gt | 4.801401 | -3.673744 | -8.475145 |

Epoch 100, P(defect), thống kê chỉ trên valid pixels:

| Ảnh | Mean inside GT | Mean outside GT | Max |
| --- | --- | --- | --- |
| Good | null | 0.000232240 | 0.009830311 |
| Yarn | 0.948743403 | 0.000563590 | 0.999996901 |
| Crease | 0.996958435 | 0.000417942 | 1 |
| Foreign | 0.353875190 | 0.000585114 | 0.999095321 |

Đã độc lập đọc lại 24 raw-logit NPY: raw distribution max absolute difference **4.44e−15**, P(defect) roundtrip max difference **6.74e−8** (sai số làm tròn FP32, <1e−6). Không thay argmax/gate.

Mỗi snapshot có probability NPY/PNG, prediction overlay, contact sheet; thang absolute probability **0..1 cố định**, không normalize riêng từng ảnh. Đã xem contact sheet epoch 100 và curves; Foreign còn vùng GT bị bỏ sót. Không tự suy nguyên nhân sâu hơn từ ảnh minh họa.

## 9. Gradient transmission và không thêm updates

Trong Identity variant, output của GroupNorm cuối **chính là cùng tensor** với head input. Inspector xác nhận alias thực tế, derivative = **1**, chỉ yêu cầu activation gradient **một lần** bằng `autograd.grad` rồi ánh xạ cùng kết quả cho hai vị trí. Đây không phải hai phép đo độc lập giả tạo, cũng không cộng đôi gradient.

Ở **18/18 NG snapshot inspections**: GN/head-input gradient bitwise-equal, max transmission error = **0**, có gradient GT khác 0. Không còn chặn gradient qua activation cuối như 5F. Toàn bộ 24 observations xác nhận weights/buffers, existing `.grad`, CPU/CUDA RNG không đổi; **0 diagnostic optimizer updates**. Good rows không có GT được ghi gradient diagnostic = null, không tạo số giả.

Epoch 100, GT spatial gradient L2 tại GroupNorm → head input:

| NG | 5F GN L2 → head-input L2 | 5G GN L2 = head-input L2 | 5G GT RMS (hai vị trí) |
| --- | --- | --- | --- |
| Yarn | 0 → 1.14369e-2 | 4.23013e-3 | 1.14706e-4 |
| Crease | 2.27961e-4 → 7.11851e-3 | 2.83494e-4 | 2.21480e-6 |
| Foreign | 0 → 9.15804e-3 | 6.88575e-3 | 2.36458e-4 |

Tất cả snapshot 5G; cặp số mỗi ô = **L2 / RMS**. Activation norms dùng GT pixels; parameter norms dùng toàn bộ parameters (decoder block 4: 4,672; head: 34).

| Epoch | NG | GN = head-input GT | Final decoder parameters | Head parameters |
| --- | --- | --- | --- | --- |
| 0 | Yarn | 2.13191e-4 / 5.78096e-6 | 8.32107e-1 / 1.21738e-2 | 2.46314e-1 / 4.22424e-2 |
| 0 | Crease | 6.07659e-4 / 4.74734e-6 | 5.37941e-1 / 7.87016e-3 | 1.70619e-1 / 2.92608e-2 |
| 0 | Foreign | 1.86091e-4 / 6.39039e-6 | 8.38043e-1 / 1.22607e-2 | 2.49805e-1 / 4.28412e-2 |
| 10 | Yarn | 3.26603e-4 / 8.85626e-6 | 1.55591e-2 / 2.27632e-4 | 2.27731e-2 / 3.90555e-3 |
| 10 | Crease | 2.93507e-3 / 2.29303e-5 | 4.35423e-1 / 6.37029e-3 | 3.64782e-1 / 6.25595e-2 |
| 10 | Foreign | 1.77725e-4 / 6.10312e-6 | 1.79329e-2 / 2.62362e-4 | 2.44490e-2 / 4.19298e-3 |
| 25 | Yarn | 2.81183e-3 / 7.62465e-5 | 2.10892e-1 / 3.08538e-3 | 2.09971e-1 / 3.60097e-2 |
| 25 | Crease | 2.79031e-3 / 2.17993e-5 | 4.79631e-1 / 7.01707e-3 | 7.12881e-1 / 1.22258e-1 |
| 25 | Foreign | 5.16113e-4 / 1.77234e-5 | 2.01282e-2 / 2.94479e-4 | 2.14223e-2 / 3.67389e-3 |
| 50 | Yarn | 2.40349e-3 / 6.51737e-5 | 7.58398e-1 / 1.10955e-2 | 7.45680e-1 / 1.27883e-1 |
| 50 | Crease | 1.01894e-3 / 7.96043e-6 | 1.00928e+0 / 1.47659e-2 | 3.63491e-1 / 6.23382e-2 |
| 50 | Foreign | 3.63479e-3 / 1.24819e-4 | 3.22442e-1 / 4.71738e-3 | 3.32160e-1 / 5.69650e-2 |
| 75 | Yarn | 4.25110e-3 / 1.15274e-4 | 7.82370e-1 / 1.14462e-2 | 5.42136e-1 / 9.29756e-2 |
| 75 | Crease | 6.66905e-4 / 5.21019e-6 | 7.97849e-1 / 1.16726e-2 | 1.25421e-1 / 2.15094e-2 |
| 75 | Foreign | 5.00609e-3 / 1.71910e-4 | 3.34943e-1 / 4.90027e-3 | 3.53935e-1 / 6.06994e-2 |
| 100 | Yarn | 4.23013e-3 / 1.14706e-4 | 8.23274e-1 / 1.20446e-2 | 3.08251e-1 / 5.28646e-2 |
| 100 | Crease | 2.83494e-4 / 2.21480e-6 | 9.63999e-2 / 1.41034e-3 | 5.37321e-2 / 9.21498e-3 |
| 100 | Foreign | 6.88575e-3 / 2.36458e-4 | 4.27449e-1 / 6.25364e-3 | 2.50295e-1 / 4.29252e-2 |

Norm nhỏ ở ảnh đã fit tốt không được diễn giải tự động là collapse. Gradient khác 0 chỉ chứng minh đường truyền tại vị trí đo còn hoạt động, không đảm bảo tìm được nghiệm pass.

## 10. Resource / numerical verification

- Eager PyTorch **2.8.0+cu129**, torchvision **0.23.0+cu129**, Python **3.11.9**, CUDA runtime **12.9**.
- GPU **RTX 3050 Laptop 4 GB**, compute capability **8.6**, NVIDIA driver **610.62**, không thay driver/dependencies.
- B=1, 256×256, FP32. Không thử hay suy đoán B=2/4.
- 100 epoch / 400 steps; **92 parameter tensors có finite gradients mỗi step**. Không NaN/Inf loss/logits/gradients. BN running stats không đổi; final eval deterministic.
- Thời gian train/eval/log/snapshots/diagnostics: **233.3966403 s** (không bao gồm initialization/provenance audit/epoch-0 inspection). Không phải inference latency, full-hybrid factory latency hay SLA.
- VRAM sau experiment: allocated **185,526,272 bytes (176.93 MiB)**; reserved **346,030,080 bytes (330 MiB)**.
- Peak allocated **283,432,448 bytes (270.30 MiB)**; peak reserved **346,030,080 bytes (330 MiB)**.
- Cleanup allocated/reserved **33,554,432 bytes (32 MiB)**, trở lại warm CUDA baseline đã đo. Đây là PyTorch allocator accounting, không phải toàn bộ usage của driver/hệ thống.

**Warning được giữ minh bạch:** PyTorch 2.8 cảnh báo convert tensor requires_grad thành scalar tại dòng 266 của diagnostic probability logging. Đây là implicit scalar detach ở read-only inspection; các assertion chống mutation và finite checks đều pass. Không sửa source đã freeze giữa/ sau thí nghiệm để tránh làm lệch phiên bản evidence. Warning không phải lỗi optimizer hay license để thay đổi thí nghiệm.

## 11. Tests và regression

Kết quả closure thực tế: **2,434 tests passed, 1 warning trong 1001.82 s**, không failure/skip. Frontend `tsc -b && vite build` PASS (Vite 8.0.16, 22 modules, Vite build 111 ms). Registered encoder shape/finite/L2-normalization/deterministic smoke PASS; **10 FAISS references** dimensions/vector/self-query PASS, 4 references tương thích backbone hiện tại score PASS. API GET routes PASS; cả hai fabric INACTIVE trả HTTP 409; synthetic temporary GOOD/NEEDS_REVIEW/BAD, SQLite persistence, ảnh trả về và fail-closed invalid inputs/artifacts đều PASS.

Warning regression là FAISS loader dùng NumPy private namespace deprecated, không sửa dependency. Không có production activation trong smoke.

Dedicated command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_mock_final_relu_ablation.py tests/test_mock_final_relu_ablation_integration.py
```

**21 unit + 5 integration = 26 passed trong 64.92 s**, gồm actual Mock loader CPU training smoke và subprocess **eager CUDA FP32** trong `.venv-gpu`; không dùng TorchScript thay eager. Tests kiểm tra sole-layer change, initialization/state/storage independence với anomaly thật, exactly-once normalization, valid pixels, rejected wrong variants, frozen BN, state/.grad nonmutation, gradient alias/transmission, NaN-gradient fail-closed trước optimizer step.

Full suite command sau dedicated tests và bounded experiment:

```powershell
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```

Phần frontend/API smoke dùng temporary fixture artifacts/database; không activate production reference, không dùng kết quả fixture làm quality evidence.

## 12. Immutability / release governance

Đối chiếu SHA256 **sau toàn bộ regression/frontend/artifact/API smoke**: **1,531/1,531 file cũ không đổi** (565 Mock_Data, 357 storage, 595 development artifacts Phase 5–5F, 14 báo cáo cũ), không missing/added trong các scope bảo vệ. **322/322 Python files cũ không đổi**; current count 326 = 322 cũ + đúng 4 mới. Bốn file mới giữ đúng frozen hashes trước experiment; **118/118 Phase 5G artifacts** giữ nguyên hash/size.

Ba môi trường **.venv / .venv-gpu / .venv-tensorrt** đều `pip check` PASS sau regression; inventory tên/version/RECORD SHA256 không đổi (54 / 17 / 25 distributions). Registry đọc lại: fabric_001 và fabric_002 đều INACTIVE, active_reference null, mỗi fabric vẫn đúng 5 references cũ.

Release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Không tạo/save/register/activate production candidate; không checkpoint trọng số mới, ONNX/engine export hoặc sửa runtime. Cả `fabric_001`, `fabric_002` giữ **INACTIVE**, `active_reference = null`. FAISS, thresholds, anomaly encoder/artifacts, registry, model artifacts và API/frontend runtime source không đổi. FP16 vẫn **REJECTED**, không fallback; không promote Phase 17 research probe.

Production acceptance metrics, customer SLA và owner-approved acceptance criteria vẫn **null / chưa có bằng chứng**, không suy diễn từ overfit Mock. Historical/postmortem data không thành fresh locked test.

## 13. Deliverables và truy vết

Bốn source/test files mới, hash đã freeze trước bounded experiment:

| File | SHA256 |
| --- | --- |
| backend/app/ai/mock_final_relu_ablation.py | d263788704637dbad9692faed954ac9c69638b023f973f1b7533c330558aa84d |
| scripts/run_mock_final_relu_ablation.py | 2cda66d7c2aea10afdf3583c974e119eb6d349be245a2b8d47e26385175031ab |
| tests/test_mock_final_relu_ablation.py | 672d477c4558422bea8eef239bf9d1c0198f972e02bda4a29d9dd298f30a4afc |
| tests/test_mock_final_relu_ablation_integration.py | a91c6bae9273d3b93afa72b64c30a59d111ad9b6f45203ec50e4410001a57246 |

Development directory độc quyền:

`docs/training/development/mock_phase_5g/20261020_final_identity_v1/`

**118 files / 24,859,900 bytes**: run_config.json, result.json, epochs.jsonl, curves.png; sáu snapshot directories có probability maps/contact sheets/overlays/samples.json; 24 raw-logit NPY và sáu causal_diagnostics JSON. Không ghi đè Phase 5–5F. SHA256 manifest tất cả 118 files có trong JSON report.

Xem:

- [Machine-readable report](mock_phase_5g_final_relu_ablation_report.json)
- [Frozen run configuration](development/mock_phase_5g/20261020_final_identity_v1/run_config.json)
- [Actual run result](development/mock_phase_5g/20261020_final_identity_v1/result.json)
- [Curves](development/mock_phase_5g/20261020_final_identity_v1/curves.png)
- [Epoch-100 contact sheet](development/mock_phase_5g/20261020_final_identity_v1/epoch_100/contact_sheet.png)

JSON report chứa toàn bộ 24 causal rows và 24 paired 5F/5G rows, complete region raw-logit distributions, feature/gradient norms, per-image metrics, sampler/step audit, gate trace summary, resource measurements và immutable hashes.

## 14. Giới hạn và điểm dừng

Một seed, bốn TRAIN samples và diagnostic binary không xác nhận model 9 lớp, unknown-defect recall, factory overkill/underkill theo 100 m, fresh source/lot/roll/camera-disjoint quality hay full-hybrid deployment readiness.

Bằng chứng đủ để kết luận **collapse cục bộ tại final ReLU được loại bỏ trong thí nghiệm này**, nhưng **chưa đủ để pass overfit gate hoặc mở Phase 6**. Không có second change, tìm LR/loss/threshold mới, đề xuất được tự thực thi hay run bổ sung.

Dừng chờ người dùng review Phase 5G.

```text
============================================================
MOCK TRAINING PHASE 5G COMPLETE
STATUS: WAITING FOR USER REVIEW
PHASE 6 HAS NOT BEEN STARTED
============================================================
```

