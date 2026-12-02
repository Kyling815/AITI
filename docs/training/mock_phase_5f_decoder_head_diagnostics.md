# MOCK TRAINING PHASE 5F — Binary decoder / head / logit / gradient diagnostic replay

Ngày: 20/10/2026 (Asia/Bangkok). Version: `20261020_decoder_head_v1`.

## 1. Kết luận và phạm vi

Replay fidelity **PASS**: cả 101 epoch summaries và 24 bản đồ xác suất tại sáu snapshot khớp **bitwise** với Phase 5E; sai số cực đại bằng 0. Gate overfit vẫn **FAILED**, không đổi kết quả: hard Dice/IoU/recall = 0, TP = 0, FP = 0, FN = 1.162; Good FG fraction = 0.

Cơ chế được hỗ trợ mạnh nhất là **collapse feature/gradient cục bộ tại ReLU cuối + chênh lệch head bias (defect−background) âm trên mã feature bằng/gần 0**. Không chứng minh được nguyên nhân tối ưu hóa duy nhất, không chứng minh một code bug và không thực hiện training fix.

| Phân loại được chọn | Độ mạnh và giới hạn bằng chứng |
|---|---|
| **C. DECODER REPRESENTATION / SPATIAL BOTTLENECK SUPPORTED** | Mạnh tại ReLU cuối: GT features bị zero và gradient trực tiếp về pre-ReLU bị chặn. Không có nghĩa mọi representation của decoder đều không phân biệt được lỗi. |
| **A. HEAD BIAS / LOGIT-MARGIN BOTTLENECK SUPPORTED** | Mạnh trên bốn mẫu quan sát: bias difference âm bằng raw GT margin khi head input = 0. Không phải universal bound cho mọi input có thể có. |
| **B. CE-vs-DICE GRADIENT OPPOSITION SUPPORTED** | Vừa, chỉ từng thời điểm sớm; cuối epoch 100 tất cả nhóm đều đồng hướng. Không coi đây là cơ chế nghẽn cuối chi phối. |

Phần mềm: **PASS — dedicated tests, actual replay/diagnostics, full regression và frontend/artifact/API smoke**. Phase 6: **BLOCKED — NOT STARTED**. Production vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Không production candidate/registry activation; checkpoint mới chỉ phục vụ diagnostic.

## 2. Replay không đổi bất kỳ biến train nào

Dùng nguyên factory model, loss và train/eval functions đã duyệt của Phase 5E; chỉ bổ sung quan sát và lưu checkpoint.

| Hợp đồng | Giữ nguyên |
|---|---|
| TRAIN IDs, thứ tự canonical | Good `fabric_001_01c8405588fe8435ecc0`; yarn `fabric_001_0ca688aa0f42449a856c`; crease `fabric_002_0ba5234adee2e8dfdbea`; foreign `fabric_001_53791037d53d03429a13` |
| Binary task | 0 background / 1 any_defect, remap 1..8 → 1 chỉ trong RAM |
| Model | Independent ResNet18 ImageNet1K_V1 + decoder 128,64,32,16,16 + Conv head 2 kênh; không sửa mô hình 9 lớp |
| Seed / input / batch / precision | 42 / 256×256 / 1 / eager FP32 |
| Optimizer | AdamW, encoder LR 3e-5, decoder/head LR 3e-4, weight decay 0.01 |
| Loss | 0.25 unweighted CE + 0.75 GT-present foreground Dice |
| Không dùng | augmentation, class weighting, scheduler, focal, AMP, FP16, TF32 |
| BN / order | Encoder BN running stats frozen; TRAIN sampler generator seed = 42 + epoch |
| Ngân sách / quyết định | Max 100 epoch, raw two-logit argmax; ties → background; không threshold tuning |
| Gate | Pooled FG Dice ≥ .90, IoU ≥ .80; từng NG Dice ≥ .85; Good FG fraction ≤ .002; finite loss/logits/grads; tất cả liên tiếp 3 epoch |

Giữ hợp đồng RGB float32 [0,1] → ImageNet normalization đúng một lần trong model. Valid pixels = 49.152/ảnh; padding letterbox không đóng góp loss/metrics hoặc các thống kê GT/non-GT. Good không có GT defect; empty-region statistics là null, không được thưởng perfect Dice.

Không dùng validation/test/Real_Wanek để train, evaluate hoặc chọn mô hình trong Phase 5F. Loader vẫn thực hiện read-only source hashing theo hợp đồng cũ; đó không phải held-out scoring. Manifest/split/source identities kế thừa nguyên Phase 5E và được kiểm tra lại.

## 3. Replay fidelity trước mọi diễn giải

Tolerance được ghi trước chạy: `abs(actual-reference) <= 1e-6 + 1e-5 * abs(reference)`. IDs, sample order, counts, confusion, flags và nulls phải khớp chính xác.

- Source và 89 artifacts Phase 5E được xác thực từ report SHA256 anchor `f5ba98c947abde47cbf57c31ce95bba85d7a26fd9c1dd502368f3c01ceee75e4`.
- Epoch 0 và toàn bộ 100 epoch update: summaries khớp bitwise, bao gồm train/eval CE, Dice, total, per-image probabilities, confusion, sampler order và checks/streak.
- Snapshot 0,10,25,50,75,100: 4/4 probability maps khớp bitwise ở từng mốc, max abs error = 0.
- Final CE = 0.0094631919055; Dice loss = 0.523569688201; total theo đúng cùng objective = 0.395043072218.
- Chỉ sau khi cả 101 rows PASS mới đọc các checkpoint để inspect gradients. Mã fail-closed với **REPLAY MISMATCH** nếu phát hiện sai lệch; không nới tolerance sau quan sát.
- Checkpoint-restored outputs được so lại trước khi inspect từng snapshot. Encoder BN buffers không đổi.

Số optimizer updates: replay = **400**, diagnostic = **0**. Không có thêm training run, optimizer tuning hay can thiệp bias.

## 4. Raw logits thật — không suy từ xác suất

Mọi forward/loss/autograd đều FP32; các thống kê mô tả và norms được tính trên detached values bằng CPU float64, không phải training FP64.

Lưu 24 file `raw_logits.npy`, FP32 [1,2,256,256], trực tiếp từ model forward; padding giữ raw values nguyên bản trong file, không giả làm vùng đo. Thống kê GT, non-GT valid và complete Good valid region được mask riêng.

Với mỗi snapshot và cả bốn mẫu, JSON ghi đủ `z_background`, `z_defect`, `z_defect-z_background`: mean, population std, min, median, p05, p50, p95, max. Empty GT của Good có count = 0 và các giá trị null. Median = p50 theo linear quantile.

Đã tính lại từ 24 file raw, sai số tối đa so với log chỉ **3.66e-15** ở float64. Đây là xác thực dữ liệu raw, không phải inverse-softmax hay suy raw logits lịch sử.

Raw margin tại epoch 100:

| Mẫu / vùng | Mean | Std | Min | Median | p05 | p50 | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Good / non-GT valid | -5.760849 | 0.399522 | -7.255781 | -5.811750 | -6.141029 | -5.811750 | -5.275288 | -1.572755 |
| Yarn / GT | -0.179671 | 0.000000 | -0.179671 | -0.179671 | -0.179671 | -0.179671 | -0.179671 | -0.179671 |
| Yarn / non-GT valid | -5.764898 | 0.488781 | -9.300278 | -5.792436 | -6.149497 | -5.792436 | -5.391751 | -0.179671 |
| Crease / GT | -0.180347 | 0.013831 | -0.553191 | -0.179671 | -0.179671 | -0.179671 | -0.179671 | -0.179671 |
| Crease / non-GT valid | -5.828934 | 0.548870 | -9.904842 | -5.761208 | -6.734527 | -5.761208 | -5.490438 | -0.735973 |
| Foreign fiber / GT | -0.179671 | 0.000000 | -0.179671 | -0.179671 | -0.179671 | -0.179671 | -0.179671 | -0.179671 |
| Foreign fiber / non-GT valid | -5.750280 | 0.584325 | -9.573181 | -5.789654 | -6.140530 | -5.789654 | -5.384506 | -0.179671 |

Yarn/foreign GT có `z_background = 0.2173214406`, `z_defect = 0.0376504883`: chính là hai head biases vì toàn bộ feature vector = 0. Margin ≈ **-0.17967096**, tương ứng P(defect) ≈ **0.45520270**; không thể thắng argmax background ở trạng thái đó.

Crease có 1.020/1.024 GT pixels trên cùng zero-feature plateau, bốn pixel còn lại cũng có margin âm. Đây giải thích quyết định cuối quan sát được, không chứng minh bias là nguyên nhân tối ưu hóa độc lập với decoder.

## 5. Head input và collapse cục bộ

Tensor ngay trước head là [1,16,256,256]. Đã ghi channel-wise mean/std cho đủ 16 kênh, spatial variance, L2, finite status, GT/non-GT centroids, cosine và within/outside variance tại cả 24 observations.

Kết quả epoch 100:

| NG | GT pixels | GT feature L2 | Non-GT feature L2 | Khoảng cách centroid | Cosine centroid | Within-GT variance | Outside variance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yarn | 85 | 0.000000 | 1050.275906 | 4.719529 | null | 0.0000e+0 | 1.2946e-2 |
| Crease | 1024 | 0.704871 | 1053.023701 | 4.772825 | 0.640970 | 3.0275e-5 | 1.5902e-2 |
| Foreign fiber | 53 | 0.000000 | 1049.521063 | 4.706988 | null | 0.0000e+0 | 1.7401e-2 |

Không dùng cosine = 0 hay 1 khi một centroid bằng 0: giá trị đúng là null. L2 tổng phụ thuộc số pixel; bảng centroid/variance và RMS gradients giúp tránh so sánh tổng norm của vùng lớn/nhỏ như nhau.

Trước ReLU cuối, GT features **không bằng 0**, có within-GT variance 0.003944 / 0.029247 / 0.002352 và centroid khác background. Sau ReLU, chúng trở thành zero/near-zero code. Decoder vẫn mã hóa vị trí lỗi dưới dạng “thiếu activation background”; không được kết luận toàn bộ representation không có thông tin.

Diễn tiến zero feature vectors và gradient tại vùng GT:

| Epoch | NG | GT pixels có cả 16 features = 0 | Raw GT margin mean | Combined grad RMS sau ReLU | Combined grad RMS trước ReLU |
|---|---|---:|---:|---:|---:|
| 0 | Yarn | 0.000% | -1.583097 | 5.8693e-6 | 4.8541e-6 |
| 0 | Crease | 0.000% | -1.835507 | 4.7363e-6 | 3.8021e-6 |
| 0 | Foreign fiber | 0.000% | -1.432692 | 6.3738e-6 | 5.3464e-6 |
| 10 | Yarn | 0.000% | -2.593759 | 9.6525e-6 | 7.5906e-6 |
| 10 | Crease | 46.289% | -0.219852 | 1.8208e-5 | 7.6898e-6 |
| 10 | Foreign fiber | 0.000% | -2.975154 | 7.5556e-6 | 5.9416e-6 |
| 25 | Yarn | 23.529% | -0.395512 | 4.1793e-5 | 2.3740e-5 |
| 25 | Crease | 65.332% | -0.209927 | 2.4474e-5 | 8.5967e-6 |
| 25 | Foreign fiber | 0.000% | -2.431399 | 1.7948e-5 | 1.4499e-5 |
| 50 | Yarn | 91.765% | -0.226510 | 8.3461e-5 | 1.5640e-5 |
| 50 | Crease | 74.609% | -0.303589 | 3.3369e-5 | 1.2760e-5 |
| 50 | Foreign fiber | 77.358% | -0.270263 | 8.3014e-5 | 2.6144e-5 |
| 75 | Yarn | 100.000% | -0.211741 | 1.6001e-4 | 0.0000e+0 |
| 75 | Crease | 76.855% | -0.215489 | 4.5066e-5 | 6.8531e-6 |
| 75 | Foreign fiber | 100.000% | -0.211741 | 1.7181e-4 | 0.0000e+0 |
| 100 | Yarn | 100.000% | -0.179671 | 3.1013e-4 | 0.0000e+0 |
| 100 | Crease | 99.609% | -0.180347 | 5.5613e-5 | 1.7809e-6 |
| 100 | Foreign fiber | 100.000% | -0.179671 | 3.1449e-4 | 0.0000e+0 |

Yarn/foreign cuối run: gradient w.r.t. đầu ra ReLU vẫn nonzero, nhưng gradient w.r.t. đầu vào ReLU tại GT đúng bằng 0. Crease chỉ còn 0.048828% pre-ReLU GT gradient elements nonzero; combined L2 giảm từ 0.00711851 sau ReLU xuống 0.000227961 trước ReLU.

Mẫu giám sát không chỉ “gradient norm nhỏ toàn model”:

- Yarn: post-ReLU GT gradient RMS 3.1013e-4 so với non-GT 2.3121e-6; pre-ReLU GT = 0.
- Foreign: post-ReLU GT RMS 3.1449e-4 so với non-GT 1.7757e-6; pre-ReLU GT = 0.
- Crease: post-ReLU GT RMS 5.5613e-5, pre-ReLU GT 1.7809e-6; chỉ một phần rất nhỏ sống qua gate.

Theo nhóm A/B/C/D về spatial supervision của yêu cầu: **D — collapsing before the head** được hỗ trợ mạnh cho yarn/foreign và gần toàn bộ crease; tín hiệu vẫn đến head output/bias nhưng đường trực tiếp ngược qua ReLU cuối bị chặn. Không khẳng định mọi gradient encoder bằng 0: background và GroupNorm global coupling vẫn tạo gradient ở decoder/encoder.

## 6. Head parameter trajectory và margin

| Epoch | BG weight norm | Defect weight norm | BG bias | Defect bias | Bias difference D−BG | Weight difference norm |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.604807 | 0.559167 | 0.194488 | 0.060788 | -0.133699 | 0.866200 |
| 10 | 0.617927 | 0.569255 | 0.204436 | 0.050809 | -0.153627 | 0.897383 |
| 25 | 0.637494 | 0.588944 | 0.217601 | 0.037599 | -0.180003 | 0.948816 |
| 50 | 0.684424 | 0.629162 | 0.234255 | 0.020869 | -0.213386 | 1.059560 |
| 75 | 0.732708 | 0.687523 | 0.233395 | 0.021653 | -0.211741 | 1.188932 |
| 100 | 0.794309 | 0.765840 | 0.217321 | 0.037650 | -0.179671 | 1.352663 |

Bias difference luôn âm ở sáu snapshot. Trọng số head không bằng 0 và không bất biến. Ở cuối run có **7 positive / 9 nonpositive weight differences**: không đúng nếu tuyên bố mọi hệ số đều âm.

Cả bốn input cuối có các kênh mang positive weight difference không hoạt động (mean = 0, features không âm). Các kênh background đang hoạt động mang negative weight differences; quan sát dot-product contribution ≤ 0, GT yarn/foreign contribution = 0. Vì vậy margin đạt bias plateau ở các GT đó.

**Giới hạn quan trọng:** universal certificate “mọi h ≥ 0 thì margin ≤ bias difference” có `applicable=false` vì vẫn còn bảy hệ số dương. Chỉ có bằng chứng trên feature support của bốn input này, không phải giới hạn cho mọi ảnh chưa thấy. Không sửa/zero bias để thử nghiệm trong Phase 5F.

## 7. Gradient decomposition — từng NG, từng snapshot

Đã đo riêng 0.25 CE, 0.75 Dice và combined trên:

- head background channel, head defect channel: gộp weight+bias cho norm, signed bias gradient báo riêng;
- decoder.4, decoder.3;
- late encoder block `encoder.layer4.1`.

Đây là single-image gradients ở trạng thái checkpoint cuối epoch, không phải accumulated training gradient hay AdamW-preconditioned update; weight decay không bị gộp nhầm vào CE/Dice gradient. Không `.backward()` hoặc optimizer trong phần diagnostic; `autograd.grad` không thay `.grad`.

Kết quả cuối, mỗi ô norm là **L2 / RMS**:

| NG / nhóm | 0.25 CE | 0.75 Dice | Combined | Cosine CE–Dice | Đối hướng? |
|---|---:|---:|---:|---:|---|
| Yarn / last_decoder_block | 3.5022e-3 / 5.1238e-5 | 2.6097e-1 / 3.8180e-3 | 2.6444e-1 / 3.8688e-3 | 0.992224 | Không |
| Yarn / previous_decoder_block | 9.3016e-3 / 7.3098e-5 | 6.3970e-1 / 5.0272e-3 | 6.4899e-1 / 5.1002e-3 | 0.998563 | Không |
| Yarn / encoder_late_block | 5.5967e-5 / 2.5759e-8 | 3.8490e-3 / 1.7715e-6 | 3.9049e-3 / 1.7972e-6 | 0.999185 | Không |
| Yarn / head_background_channel | 3.9503e-3 / 9.5809e-4 | 3.2769e-1 / 7.9476e-2 | 3.3155e-1 / 8.0413e-2 | 0.977673 | Không |
| Yarn / head_defect_channel | 3.9503e-3 / 9.5810e-4 | 3.2769e-1 / 7.9476e-2 | 3.3155e-1 / 8.0413e-2 | 0.977673 | Không |
| Crease / last_decoder_block | 2.4263e-3 / 3.5497e-5 | 1.2021e-1 / 1.7587e-3 | 1.2264e-1 / 1.7942e-3 | 0.999716 | Không |
| Crease / previous_decoder_block | 2.3366e-3 / 1.8363e-5 | 1.1166e-1 / 8.7752e-4 | 1.1400e-1 / 8.9586e-4 | 0.998716 | Không |
| Crease / encoder_late_block | 1.7606e-5 / 8.1032e-9 | 8.4032e-4 / 3.8676e-7 | 8.5793e-4 / 3.9487e-7 | 0.999774 | Không |
| Crease / head_background_channel | 4.2148e-3 / 1.0222e-3 | 2.2345e-1 / 5.4194e-2 | 2.2765e-1 / 5.5212e-2 | 0.995788 | Không |
| Crease / head_defect_channel | 4.2148e-3 / 1.0222e-3 | 2.2345e-1 / 5.4194e-2 | 2.2765e-1 / 5.5212e-2 | 0.995788 | Không |
| Foreign fiber / last_decoder_block | 4.3392e-3 / 6.3484e-5 | 1.8153e-1 / 2.6558e-3 | 1.8584e-1 / 2.7188e-3 | 0.992990 | Không |
| Foreign fiber / previous_decoder_block | 1.2935e-2 / 1.0165e-4 | 5.1875e-1 / 4.0767e-3 | 5.3167e-1 / 4.1782e-3 | 0.998787 | Không |
| Foreign fiber / encoder_late_block | 1.2272e-4 / 5.6482e-8 | 5.4397e-3 / 2.5036e-6 | 5.5623e-3 / 2.5601e-6 | 0.999471 | Không |
| Foreign fiber / head_background_channel | 4.1085e-3 / 9.9645e-4 | 1.9383e-1 / 4.7011e-2 | 1.9779e-1 / 4.7971e-2 | 0.962680 | Không |
| Foreign fiber / head_defect_channel | 4.1085e-3 / 9.9645e-4 | 1.9383e-1 / 4.7011e-2 | 1.9779e-1 / 4.7971e-2 | 0.962680 | Không |

Signed gradients của **defect bias** và CE head-weight supervision:

| NG | 0.25 CE bias grad | 0.75 Dice bias grad | Combined bias grad | GT-only CE head-weight L2 | Non-GT CE head-weight L2 |
|---|---:|---:|---:|---:|---:|
| Yarn | 9.8444e-4 | 1.3153e-2 | 1.4138e-2 | 0.0000e+0 | 5.4104e-3 |
| Crease | -2.0174e-3 | -1.2449e-1 | -1.2651e-1 | 4.0322e-6 | 5.2360e-3 |
| Foreign fiber | 1.3703e-3 | 1.2781e-2 | 1.4151e-2 | 0.0000e+0 | 5.4776e-3 |

Background bias gradients có dấu ngược tương ứng; đầy đủ từng snapshot nằm trong JSON. CE GT/non-GT partition dùng cùng denominator là **toàn bộ valid pixels**, tổng hai vùng tái tạo unweighted CE gốc. Đây là phép phân rã quan sát, không phải class weighting mới.

Ở yarn/foreign, direct GT CE head-weight gradient bằng 0 do GT feature = 0, dù GT bias/logit gradients vẫn có tín hiệu. Non-GT head-weight gradient vẫn tồn tại: không thể suy “model không nhận được gradient” từ một norm toàn cục.

Tần suất CE/Dice cosine âm trên 18 NG-snapshot observations:

| Nhóm | Có opposition / 18 | Opposition cuối epoch 100 / 3 |
|---|---:|---:|
| head_background_channel | 3 / 18 | 0 / 3 |
| head_defect_channel | 3 / 18 | 0 / 3 |
| last_decoder_block | 5 / 18 | 0 / 3 |
| previous_decoder_block | 5 / 18 | 0 / 3 |
| encoder_late_block | 5 / 18 | 0 / 3 |

Do đó B có bằng chứng **transient**, nhưng cuối run các cosines đều dương ≥ 0.96268. Không quy thất bại cuối cho universal CE–Dice cancellation hay lấy Dice norm lớn hơn làm lý do tiếp tục tăng weight.

## 8. Structural audit — encoder → 256×256 logits

| Tensor/stage | Channels × H × W | Skip / phép biến đổi |
|---|---|---|
| RGB input | 3×256×256 | ImageNet normalization trong model |
| Encoder stem | 64×128×128 | Conv7 stride2 → frozen-running-stat BN → ReLU |
| Encoder layer1 | 64×64×64 | Stem maxpool stride2 → layer1 |
| Encoder layer2 | 128×32×32 | ResNet stage |
| Encoder layer3 | 256×16×16 | ResNet stage |
| Encoder layer4 | 512×8×8 | ResNet stage |
| Decoder.0 | 128×16×16 | Bilinear to layer3; concat skip 256 channels |
| Decoder.1 | 64×32×32 | Bilinear to layer2; concat skip 128 channels |
| Decoder.2 | 32×64×64 | Bilinear to layer1; concat skip 64 channels |
| Decoder.3 | 16×128×128 | Bilinear to stem; concat skip 64 channels |
| Decoder.4 / head input | 16×256×256 | Bilinear to original input size; không skip |
| Head logits | 2×256×256 | Conv1×1 trả raw logits trực tiếp |

Tất cả năm interpolation dùng bilinear, `align_corners=False`; target size lấy từ skip tensor, block cuối lấy từ input shape. Mỗi decoder block có Conv3×3 → GroupNorm(1,C) → ReLU → Conv3×3 → GroupNorm(1,C) → ReLU. Ngay trước head: `decoder.4.layers.4 = GroupNorm(1,16)`, `layers.5 = ReLU`.

Đã instrument 5 encoder feature maps, 5 decoder stages, pre-final-ReLU và head; ghi resolution/channels, mean/std, zero fraction, min/max, spatial variance, finite status và vùng GT/non-GT. Chi tiết channel arrays và đủ spatial gradient records nằm trong sáu per-epoch JSON.

Không thấy output-size mismatch, clamp/sigmoid trước logits, sai skip identity hay accidental parameter-storage sharing trong model. Source forward không detach skip; runtime skip tensors giữ requires_grad và autograd quan sát được gradient qua graph. Returned logits là chính output Conv head; linear algebra reconstruction khớp trong tolerance 1e-5.

ReLU-induced restriction là **hành vi thực và đo được**, không tự động là code bug. Không có bằng chứng về interpolation misalignment. Mask area coverage ở coarse stages chỉ mô tả thin-object support: ví dụ foreign có 4 GT-covered cells ở layer4, coverage trung bình khoảng 0.01294. Không đủ chứng minh resolution/upsampling là nguyên nhân, nên **không chọn D**. Không chọn E chỉ vì “không có code bug”: learned bottleneck vẫn hiện diện.

## 9. Checkpoints, VRAM và tính không biến đổi

Sáu checkpoint tại 0,10,25,50,75,100, mỗi file có:

```text
release_eligible = false
production_candidate = false
diagnostic_only = true
registered = false
resumable_training_checkpoint = false
```

Chỉ model state CPU + metadata, không optimizer state, không export model triển khai. Không register, không đặt trong production storage. Tất cả file mới nằm trong version directory exclusive, không overwrite Phase 5–5E.

| PyTorch allocator | Bytes | MiB |
|---|---:|---:|
| Replay allocated | 185919488 | 177.307 |
| Replay reserved | 352321536 | 336.000 |
| Replay peak allocated | 287102464 | 273.802 |
| Replay peak reserved | 352321536 | 336.000 |
| Diagnostic allocated (end window) | 83460096 | 79.594 |
| Diagnostic reserved | 486539264 | 464.000 |
| Diagnostic peak allocated | 375552000 | 358.154 |
| Diagnostic peak reserved | 486539264 | 464.000 |
| After cleanup | 33554432 | 32.000 |

Warm baseline = 32 MiB cuBLAS; cleanup trở về đúng mức này. Counter không đại diện toàn bộ driver/desktop VRAM; không suy batch 2/4 hay pipeline đầy đủ.

Replay train/eval/log/snapshots = **210.410 s**; diagnostic = **52.479 s**. Không dùng để so performance với Phase 5E hoặc làm production SLA/inference latency.

Ở 24 observations đã kiểm tra hash toàn weights/buffers và `.grad` trước/sau, RNG CPU/CUDA không đổi, hooks gỡ và mode được khôi phục. Unit/integration còn kiểm tra sentinel `.grad` có sẵn giữ nguyên và exception cleanup. Có 0 diagnostic optimizer update.

## 10. Tests và safety

| Hạng mục | Kết quả |
|---|---|
| Phase5F unit | 26 passed |
| Phase5F integration | 5 passed; actual Mock loader/model, CPU + eager CUDA FP32 |
| Dedicated combined | 31 passed / 80.71 s |
| Actual CUDA replay + diagnostics | PASS; 101-row fidelity, 24 observations, 18 NG gradient decompositions |
| Full regression | 2.408 passed, 1 cảnh báo FAISS/NumPy; 946.33 s |
| Frontend build | PASS — Vite 8.0.16, 22 modules, build 379 ms |
| Artifact / FAISS / API smoke | PASS — registered encoder, 10 FAISS references, API; hai inactive fabrics trả 409 |
| .venv / .venv-gpu / .venv-tensorrt pip check | Cả ba PASS; distributions/versions/RECORD không đổi (54 / 17 / 25 distributions) |
| Protected data/storage/Phase5–5E artifacts | 1.403/1.403 SHA256 không đổi: 565 Mock + 357 storage + 469 development cũ + 12 reports cũ |
| Existing Python sources | 318/318 không đổi; chỉ 4 Python files mới của Phase5F, frozen hashes không đổi |
| Registry / fabrics | fabric_001 và fabric_002 INACTIVE; active_reference = null; registry/FAISS SHA256 không đổi |

Full regression có các read-only data audits và disposable software fixtures của phase cũ; chúng không phải held-out evaluation/hyperparameter selection của Phase 5F. API smokes dùng temporary registry/storage, không kích hoạt fabric production.

Không đổi dependencies, NVIDIA driver, source images/masks, canonical manifest/split, registry, FAISS, runtime API/frontend hoặc các kết quả Phase 5–5E. FP16 vẫn REJECTED, không fallback; Phase17 research probe không được promote. Production acceptance metrics vẫn null. Không dùng dữ liệu historical/postmortem làm fresh locked test, không bịa SLA/threshold.

## 11. Artifacts và cách review

Thư mục exclusive: [development/mock_phase_5f/20261020_decoder_head_v1](development/mock_phase_5f/20261020_decoder_head_v1).

- [run_config.json](development/mock_phase_5f/20261020_decoder_head_v1/run_config.json), [replay_fidelity.json](development/mock_phase_5f/20261020_decoder_head_v1/replay_fidelity.json), [replay_result.json](development/mock_phase_5f/20261020_decoder_head_v1/replay_result.json), [epochs.jsonl](development/mock_phase_5f/20261020_decoder_head_v1/epochs.jsonl).
- [result.json](development/mock_phase_5f/20261020_decoder_head_v1/result.json): toàn bộ diagnostic details, cả channel arrays encoder/skip và spatial gradient observations.
- Mỗi `epoch_NNN`: `diagnostic_state.pt`, `decoder_head_diagnostics.json`, probability-map visuals đúng contract cũ, và raw logits NPY cho bốn samples.
- [Epoch 100 diagnostic details](development/mock_phase_5f/20261020_decoder_head_v1/epoch_100/decoder_head_diagnostics.json).
- [Báo cáo JSON tổng hợp](mock_phase_5f_decoder_head_diagnostics.json): requested raw-logit statistics, head channel means/std, stage summaries, head trajectory, gradient decomposition, classifications, SHA256/size inventory.
- Tổng **126 development files**, khoảng **335.46 MiB**, gồm đúng 6 diagnostic checkpoints và 24 raw-logit files. Không serialized remapped training masks.

Chỉ bốn MOCK TRAIN samples. Không generalization/real defect quality evidence; không trained production candidate. Bằng chứng cơ chế mạnh tại các trạng thái quan sát không thay thế causal intervention hay xác nhận fix.

## 12. Đề xuất đúng một can thiệp — chưa thực hiện

**Chỉ thay ReLU cuối `decoder.4.layers.5` bằng LeakyReLU(negative_slope=0.01) trong một diagnostic variant mới, sau phê duyệt riêng.**

Lý do: đây là điểm đo được rõ nhất nơi negative GT features trở thành zero và direct foreground gradient bị chặn. Negative branch cố định kiểm tra trực tiếp cơ chế này; không đồng thời đổi bias, head weights initialization, CE/Dice, LR, optimizer, resolution, threshold hoặc dữ liệu.

Giữ nguyên toàn bộ seed/weights ban đầu khác, bốn TRAIN IDs, sampler/order, input256, batch1, FP32, AdamW/LRs/weight decay, ratio0.25/0.75, no weighting/augmentation/scheduler/focal/AMP/FP16/TF32, frozen BN, max100 và gate gốc. Slope 0.01 là lựa chọn thí nghiệm cố định, **không phải giá trị tối ưu** và không sweep slope. Giả thuyết là phục hồi đường gradient/feature âm, không cam kết overfit sẽ pass.

**Chưa thay activation, chưa chạy can thiệp, chưa sửa kiến trúc đã duyệt. Phase 6 vẫn BLOCKED. STOP để chờ review.**

```text
============================================================
MOCK TRAINING PHASE 5F DIAGNOSTICS COMPLETE
STATUS: WAITING FOR USER REVIEW
PHASE 6 HAS NOT BEEN STARTED
============================================================
```

