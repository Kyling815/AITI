# Mock Training Phase 5D — Offline Threshold / Margin Diagnostic

OFFLINE MOCK / SYNTHETIC DEVELOPMENT DIAGNOSTIC — NOT PRODUCTION EVIDENCE

Ngày: 2026-10-19 — Asia/Bangkok.

## Kết luận

**B. LOCALIZATION SIGNAL PARTIAL — BOTH MARGIN AND SPATIAL QUALITY ARE ISSUES**

Có spatial localization signal bên dưới boundary 0.5, nhưng margin không phải vấn đề duy nhất. Threshold thấp hơn giúp khôi phục recall; yarn/foreign vẫn over-segment mạnh và Dice thấp. **Không threshold nào trong fixed grid đạt spatial reference của Phase 5C đồng thời trên cả ba NG images.**

**Phase 5C argmax / boundary 0.5 vẫn FAILED, không thay đổi.** Mọi threshold dưới 0.5 chỉ là diagnostic probes, không được approve làm runtime/production threshold. Không tạo model/candidate mới. **Phase 5E và Phase 6 chưa bắt đầu.**

## 1. Artifact integrity và phạm vi read-only

Nguồn model-output duy nhất: raw FP32 NPY maps trong `docs/training/development/mock_phase_5c/20261019_binary_v1/`. Không dùng PNG probability quantized để tính metrics; không forward model, không recompute weights.

Phase 5C report được pin SHA256 `5801435c36aedb642b12304af6e6dbc82e7e36ce877b324942098f092f2f98f5`. Trước sweep đã đối chiếu **89 Phase 5C artifacts**, gồm result, run_config và **24 NPY maps**. Result/config/report khớp, original overfit=false, 100 epoch/400 steps. Từng map đúng float32, 256×256, finite, [0,1], padding=0.

GT/image identities được kiểm tra bằng canonical manifest và selected SHA256 trong Phase 5C config. Chỉ mở pixels của đúng bốn TRAIN samples sau, không mở validation/test/Real_Wanek images:

- Good: `fabric_001_01c8405588fe8435ecc0`.
- Yarn, original class 1: `fabric_001_0ca688aa0f42449a856c` — 85 foreground pixels.
- Crease, original class 2: `fabric_002_0ba5234adee2e8dfdbea` — 1,024 foreground pixels.
- Foreign fiber, original class 3: `fabric_001_53791037d53d03429a13` — 53 foreground pixels.

Pillow/NumPy tái tạo đúng no-augmentation letterbox của các source identities đã pin: RGB bilinear, GT nearest; remap foreground trong RAM. Mỗi ảnh có 49,152 valid pixels; tổng valid=196,608, GT foreground=1,162. Valid-region/GT counts và confusion tại 0.5 khớp **tất cả 6 saved snapshots**. Padding bị loại khỏi mọi thống kê, confusion, metric và distribution; không đổi source masks/manifests.

Digest source inventory chỉ được đối chiếu giữa immutable metadata, **không re-audit toàn bộ dataset** trong experiment này. Manifest/split và các selected source SHA256 đầy đủ nằm trong JSON/run_config.

## 2. Protocol cố định, không training

- Fixed snapshots: 0,10,25,50,75,100; **epoch 100 là primary**, không thay bằng epoch khác.
- Fixed grid đầy đủ: 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.42,0.44,0.45,0.46,0.47,0.48,0.49,0.50.
- Prediction=`float64(stored FP32 P(defect)) > nominal threshold`; equality chọn background, đặc biệt 0.5 khớp original argmax. Float64 chỉ phục vụ offline comparison/statistics, không đổi dtype của source maps hoặc model.
- Pooled Dice=2TP/(2TP+FP+FN), IoU=TP/(TP+FP+FN); recall/precision theo valid binary confusion. Empty denominators=null, không thưởng Good foreground Dice=1.
- **96 threshold rows / 384 per-image observations**; không adaptive search hoặc thêm cutoff ngoài grid.
- Phase 5D process: **0 model instances, 0 backward calls, 0 optimizer instances, 0 optimizer steps**, không import tensor framework. Subprocess integration chặn imports torch/torchvision/onnx/faiss vẫn phân tích thành công.
- Runtime threshold, registry, FAISS, model source/artifacts không sửa.

Phân loại mô tả đã khai báo trong code/run_config trước sweep: A chỉ khi một shared fixed sub-0.5 point đạt pooled Dice≥0.90, IoU≥0.80, mỗi NG Dice≥0.85 và Good FP≤0.002 (mượn **spatial reference** của Phase 5C, **không phải original argmax/3-epoch gate**). B nếu A không đạt nhưng một shared fixed point có TP>0 trên cả ba NG, Good guard đạt và mean P inside GT > outside ở cả ba. C nếu không đủ các tín hiệu trên; D khi integrity/software evidence không đủ. Đây không phải production acceptance thresholds.

## 3. Full fixed threshold table — epoch 100

| t | TP | FP | TN | FN | Dice | IoU | Recall | Precision | Good FG | Good fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1162 | 1036 | 194410 | 0 | 0.691667 | 0.528662 | 1.000000 | 0.528662 | 92 | 0.001872 |
| 0.10 | 1162 | 879 | 194567 | 0 | 0.725570 | 0.569329 | 1.000000 | 0.569329 | 30 | 0.000610 |
| 0.15 | 1162 | 809 | 194637 | 0 | 0.741781 | 0.589548 | 1.000000 | 0.589548 | 9 | 0.000183 |
| 0.20 | 1162 | 755 | 194691 | 0 | 0.754791 | 0.606155 | 1.000000 | 0.606155 | 0 | 0.000000 |
| 0.25 | 1162 | 685 | 194761 | 0 | 0.772350 | 0.629128 | 1.000000 | 0.629128 | 0 | 0.000000 |
| 0.30 | 1162 | 530 | 194916 | 0 | 0.814296 | 0.686761 | 1.000000 | 0.686761 | 0 | 0.000000 |
| 0.35 | 1162 | 432 | 195014 | 0 | 0.843251 | 0.728984 | 1.000000 | 0.728984 | 0 | 0.000000 |
| 0.40 | 1161 | 387 | 195059 | 1 | 0.856827 | 0.749516 | 0.999139 | 0.750000 | 0 | 0.000000 |
| 0.42 | 1159 | 371 | 195075 | 3 | 0.861070 | 0.756034 | 0.997418 | 0.757516 | 0 | 0.000000 |
| 0.44 | 1036 | 352 | 195094 | 126 | 0.812549 | 0.684280 | 0.891566 | 0.746398 | 0 | 0.000000 |
| 0.45 | 907 | 332 | 195114 | 255 | 0.755519 | 0.607095 | 0.780551 | 0.732042 | 0 | 0.000000 |
| 0.46 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.47 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.48 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.49 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.50 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |

Good FP ở t=0.05/0.10/0.15 lần lượt **92 / 30 / 9 pixels**; từ t=0.20 trở lên bằng 0. Tất cả fixed points vẫn dưới hoặc bằng diagnostic Good fraction guard 0.002; không suy ra factory false-alarm rate từ một ảnh Good.

Tại t=0.40: recall gộp=0.999139, pooled Dice=0.856827, Good FP=0; nhưng minimum NG Dice chỉ 0.285714. Pooled Dice cao nhất trong grid tại t=0.42 là 0.861070, **không đồng nghĩa cả ba defect classes đều tốt**: GT crease chiếm 1,024/1,162 foreground pixels.

## 4. Full per-NG tables — epoch 100

### Yarn — GT foreground 85 pixels

| t | TP | FP | FN | Dice | IoU | Recall | Pred FG pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 85 | 248 | 0 | 0.406699 | 0.255255 | 1.000000 | 333 |
| 0.10 | 85 | 215 | 0 | 0.441558 | 0.283333 | 1.000000 | 300 |
| 0.15 | 85 | 196 | 0 | 0.464481 | 0.302491 | 1.000000 | 281 |
| 0.20 | 85 | 175 | 0 | 0.492754 | 0.326923 | 1.000000 | 260 |
| 0.25 | 85 | 163 | 0 | 0.510511 | 0.342742 | 1.000000 | 248 |
| 0.30 | 85 | 149 | 0 | 0.532915 | 0.363248 | 1.000000 | 234 |
| 0.35 | 85 | 134 | 0 | 0.559211 | 0.388128 | 1.000000 | 219 |
| 0.40 | 85 | 121 | 0 | 0.584192 | 0.412621 | 1.000000 | 206 |
| 0.42 | 85 | 116 | 0 | 0.594406 | 0.422886 | 1.000000 | 201 |
| 0.44 | 85 | 109 | 0 | 0.609319 | 0.438144 | 1.000000 | 194 |
| 0.45 | 85 | 102 | 0 | 0.625000 | 0.454545 | 1.000000 | 187 |
| 0.46 | 0 | 0 | 85 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.47 | 0 | 0 | 85 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.48 | 0 | 0 | 85 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.49 | 0 | 0 | 85 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.50 | 0 | 0 | 85 | 0.000000 | 0.000000 | 0.000000 | 0 |

### Crease — GT foreground 1,024 pixels

| t | TP | FP | FN | Dice | IoU | Recall | Pred FG pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1024 | 264 | 0 | 0.885813 | 0.795031 | 1.000000 | 1288 |
| 0.10 | 1024 | 259 | 0 | 0.887733 | 0.798129 | 1.000000 | 1283 |
| 0.15 | 1024 | 257 | 0 | 0.888503 | 0.799375 | 1.000000 | 1281 |
| 0.20 | 1024 | 255 | 0 | 0.889275 | 0.800625 | 1.000000 | 1279 |
| 0.25 | 1024 | 210 | 0 | 0.906997 | 0.829822 | 1.000000 | 1234 |
| 0.30 | 1024 | 83 | 0 | 0.961051 | 0.925023 | 1.000000 | 1107 |
| 0.35 | 1024 | 14 | 0 | 0.993210 | 0.986513 | 1.000000 | 1038 |
| 0.40 | 1023 | 1 | 1 | 0.999023 | 0.998049 | 0.999023 | 1024 |
| 0.42 | 1021 | 0 | 3 | 0.998533 | 0.997070 | 0.997070 | 1021 |
| 0.44 | 898 | 0 | 126 | 0.934443 | 0.876953 | 0.876953 | 898 |
| 0.45 | 769 | 0 | 255 | 0.857780 | 0.750977 | 0.750977 | 769 |
| 0.46 | 0 | 0 | 1024 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.47 | 0 | 0 | 1024 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.48 | 0 | 0 | 1024 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.49 | 0 | 0 | 1024 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.50 | 0 | 0 | 1024 | 0.000000 | 0.000000 | 0.000000 | 0 |

### Foreign fiber — GT foreground 53 pixels

| t | TP | FP | FN | Dice | IoU | Recall | Pred FG pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 53 | 432 | 0 | 0.197026 | 0.109278 | 1.000000 | 485 |
| 0.10 | 53 | 375 | 0 | 0.220374 | 0.123832 | 1.000000 | 428 |
| 0.15 | 53 | 347 | 0 | 0.233996 | 0.132500 | 1.000000 | 400 |
| 0.20 | 53 | 325 | 0 | 0.245940 | 0.140212 | 1.000000 | 378 |
| 0.25 | 53 | 312 | 0 | 0.253589 | 0.145205 | 1.000000 | 365 |
| 0.30 | 53 | 298 | 0 | 0.262376 | 0.150997 | 1.000000 | 351 |
| 0.35 | 53 | 284 | 0 | 0.271795 | 0.157270 | 1.000000 | 337 |
| 0.40 | 53 | 265 | 0 | 0.285714 | 0.166667 | 1.000000 | 318 |
| 0.42 | 53 | 255 | 0 | 0.293629 | 0.172078 | 1.000000 | 308 |
| 0.44 | 53 | 243 | 0 | 0.303725 | 0.179054 | 1.000000 | 296 |
| 0.45 | 53 | 230 | 0 | 0.315476 | 0.187279 | 1.000000 | 283 |
| 0.46 | 0 | 0 | 53 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.47 | 0 | 0 | 53 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.48 | 0 | 0 | 53 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.49 | 0 | 0 | 53 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 0.50 | 0 | 0 | 53 | 0.000000 | 0.000000 | 0.000000 | 0 |

Good TP/FN=0 theo định nghĩa, TN=49,152−Good predicted FG; Good counts/fractions ở bảng pooled đầy đủ phía trên. Good Dice/IoU/recall absent-in-both là null trong JSON, không tạo điểm perfect.

## 5. Diagnostic questions — trả lời trực tiếp

1. **Có threshold <0.5 cho Dice/IoU cao trên cả ba NG không?** Không theo spatial reference đã duyệt. Highest observed Dice trên đúng fixed grid: yarn=0.625, crease=0.999023, foreign=0.315476. Threshold shift không tự sửa được yarn/foreign spatial quality.
2. **Có vùng recall/Dice tăng mạnh, Good FP thấp không?** Có ở các fixed points 0.30/0.35/0.40/0.42: pooled Dice≈0.814–0.861, recall≈0.997–1, Good FP=0. Tuy nhiên minimum NG Dice≈0.262–0.294. Đây là một tập discrete probes, không phải continuous interval đã được validate.
3. **Một common threshold hay cần threshold khác hẳn theo defect?** Common fixed points 0.05..0.45 đều có TP trên cả ba; individual highest observed Dice ở 0.45 cho yarn/foreign, 0.40 cho crease — không phải các cutoff rất xa nhau. Nhưng ngay cả individual descriptive maxima cũng không làm yarn/foreign đạt reference.
4. **FP bắt đầu lan background ở đâu?** Khi giảm từ 0.50 trong grid: yarn/foreign xuất hiện background FP ở 0.45, crease ở 0.40; Good ở 0.15. Chỉ mô tả onset trên grid đã cho, không nội suy onset giữa các điểm. Ở 0.45: yarn TP85/FP102, foreign TP53/FP230.
5. **Probability field thuộc dạng nào?** Có localization signal nhưng over-expanded quanh các defect mảnh, kèm sample-dependent spatial quality; không phải essentially non-localizing. Margin âm tại boundary 0.5 là vấn đề thật, nhưng không thể chỉ gọi đây là under-confidence. Chưa đo statistical calibration độc lập.

**Best descriptive threshold = 0.45**, theo rule đã khai báo: trong fixed sub-0.5 points đạt Good guard, maximize minimum NG Dice, tie dùng pooled Dice rồi higher threshold. Đây chỉ là một mô tả của grid trên TRAIN, **không phải threshold được validate/approve**. Ở điểm này pooled Dice=0.755519, minimum NG Dice=0.315476, Good FP=0. Việc chọn theo pooled Dice đơn thuần sẽ cho một điểm khác và che khuất hai ảnh lỗi nhỏ; toàn bộ bảng được giữ để tránh cherry picking.

## 6. Snapshot evolution

Đối chiếu cùng một fixed point t=0.40 để không thay cutoff theo từng epoch:

| Saved epoch | Pooled Dice @0.40 | IoU | Recall | Min NG Dice | Good fraction | Best descriptive t của grid epoch đó |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.003990 | 0.001999 | 0.003442 | 0.000000 | 0.003906 | 0.42 |
| 10 | 0.600302 | 0.428879 | 0.856282 | 0.000000 | 0.000285 | 0.46 |
| 25 | 0.914471 | 0.842419 | 0.851119 | 0.000000 | 0.000000 | 0.42 |
| 50 | 0.843403 | 0.729211 | 0.882960 | 0.192090 | 0.000000 | 0.44 |
| 75 | 0.797237 | 0.662837 | 0.993115 | 0.221719 | 0.000000 | 0.44 |
| 100 | 0.856827 | 0.749516 | 0.999139 | 0.285714 | 0.000000 | 0.45 |

Epoch 25 có pooled Dice≈0.914 nhưng minimum NG Dice=0; không được dùng nó làm success hoặc thay primary epoch 100. Original t=0.50 có TP=FP=0, FN=1,162 tại toàn bộ snapshots.

Full 16-point pooled tables cho các snapshots trước epoch 100 nằm trong Appendix; **mọi per-image count/metric cho cả 96 points** có nguyên vẹn trong JSON và raw analysis result. Không chọn lại epoch, không recompute weights.

## 7. Probability / margin distributions — epoch 100

Phân bố P(defect) chỉ trên valid pixels:

| Region | n | Mean | Median | p05 | p50 | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| gt_defect | 1162 | 0.448532 | 0.451225 | 0.436983 | 0.451225 | 0.451225 | 0.451225 |
| nondefect_all_valid | 195446 | 0.006490 | 0.004851 | 0.003031 | 0.004851 | 0.006614 | 0.451225 |
| good_image | 49152 | 0.005270 | 0.004956 | 0.003257 | 0.004956 | 0.006805 | 0.188544 |

Derived normalized complementary probability margin `m=2*P(defect)-1`:

| Region | n | Mean | Median | p05 | p50 | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| gt_defect | 1162 | -0.102935 | -0.097551 | -0.126034 | -0.097551 | -0.097551 | -0.097551 |
| nondefect_all_valid | 195446 | -0.987019 | -0.990298 | -0.993939 | -0.990298 | -0.986772 | -0.097551 |
| good_image | 49152 | -0.989459 | -0.990087 | -0.993486 | -0.990087 | -0.986390 | -0.622911 |

`nondefect_all_valid` bao gồm Good, nên Good là subgroup, không phải nhóm disjoint thứ ba. Per-image GT/nondefect distributions đầy đủ cũng có trong JSON; percentiles dùng NumPy linear quantile, phân tích float64.

P(background) gốc không được lưu độc lập, raw logits cũng không được lưu. Vì vậy margin ở đây chỉ suy ra bằng analytic complement của **stored FP32 P(defect)**, phân tích float64; **không khẳng định bit-exact reconstruction của original GPU P(background) hay raw-logit margin**. Raw logit margin=null; không fabricate logits.

GT foreground và một phần nondefect của yarn/foreign cùng đạt P≈0.451225, margin≈−0.097551. Đó là bằng chứng cả hard margin lẫn khả năng phân tách vùng predicted blob/GT đều đáng lưu ý. Không kết luận bất kỳ threshold ngoài fixed grid đã được thử hoặc sẽ giải quyết vấn đề.

## 8. Visual examples

Mỗi figure chứa đủ **input / GT / raw probability map / thresholded prediction / overlay**, cho toàn bộ bốn samples; probability grayscale cố định [0,1], padding gray, GT green và prediction magenta.

- [t=0.30](development/mock_phase_5d/20261019_threshold_v1/threshold_0p30.png).
- [t=0.40](development/mock_phase_5d/20261019_threshold_v1/threshold_0p40.png).
- [t=0.45](development/mock_phase_5d/20261019_threshold_v1/threshold_0p45.png).
- [t=0.50](development/mock_phase_5d/20261019_threshold_v1/threshold_0p50.png).

Cả bốn figure đã được kiểm tra trực quan; ở t=0.40/0.45: crease rõ, nhưng predicted yarn/foreign dày hơn GT mảnh; t=0.50 không có predicted foreground. Không ghi annotation dataset mới, không dùng các figures làm mask training hoặc candidate evidence.

## 9. Exactly ONE next controlled experiment — chưa thực hiện

**Đề xuất duy nhất:** giữ binary Phase 5C setup, chỉ đổi **CE/Dice outer ratio 0.5/0.5 → 0.25/0.75**.

Lý do: margin âm làm original argmax miss toàn bộ, nhưng threshold recovery lại lộ over-segmentation (ở t=0.45: FP102 so với TP85 yarn; FP230 so với TP53 foreign). Thử tăng foreground-overlap supervision là một hypothesis để kiểm tra probability contrast và compactness, thay vì promote một cutoff thấp hơn.

Giữ nguyên bốn TRAIN IDs, seed42, 256/batch1/FP32, binary head2, encoder độc lập, AdamW LRs3e-5/3e-4, weight_decay0.01, unweighted CE, no augmentation/scheduler/focal/AMP/FP16; max100 epochs và original Phase5C criteria/3-epoch rule tại **fixed argmax0.5**. Không validation/test/Real data, không production candidate.

**Đây là hypothesis, không phải kết luận CE gradient dominance hay bảo đảm fix thành công; ratio không được gọi là optimal. Không implement, không chạy; cần user approval riêng.** Không đề xuất thêm intervention thứ hai.

## 10. Tests và bảo toàn

- Dedicated unit suite **23 passed**; integration **5 passed**; tổng **28 passed / 1.80 s**. Tests gồm exact fixed grid, valid-only counts, strict tie/decimal comparison, dtype/shape/NaN/Inf/range/padding rejection, null empty-class metrics, distributions, report/map/GT hash poisoning, no-overwrite, và actual four-TRAIN/saved-map integration.
- Child integration chặn imports torch/torchvision/onnx/faiss vẫn phân tích được actual maps; AST tests không thấy training imports hoặc backward/optimizer-step calls. Actual offline experiment xác nhận tensor framework không import và operation counts đều 0.
- Full project regression **2,326 passed, 0 failed, 1 warning**, pytest **675.56 s**; warning FAISS/NumPy private namespace deprecation có sẵn.
- Frontend build PASS: 22 modules, Vite 221 ms. Registered CPU encoder + **10 existing FAISS references** + API smoke PASS; cả hai actual INACTIVE fabrics trả HTTP 409.
- **748/748 protected files SHA256 unchanged**: selected images4 + GT masks3 + manifest/split2; storage357; artifacts Phase5=33, 5A=218, 5B=34, 5C=89; old reports8. Source inventory digest chỉ đối chiếu immutable metadata, không đọc/audit held-out pixels trong Phase5D experiment.
- **310 existing Python source/test files không đổi**, bốn new Phase5D source/test files khớp frozen hashes qua full regression.
- `.venv`, `.venv-gpu`, `.venv-tensorrt`: `pip check` PASS; inventories package versions/RECORD không đổi (54/17/25 distributions). Không thay dependency hoặc driver.
- Registry, FAISS, thresholds, anomaly/model artifacts và source masks/manifests không sửa. `fabric_001`, `fabric_002` vẫn **INACTIVE**, `active_reference=null`.
- **Phân biệt phạm vi:** full regression hiện hữu có disposable CPU/CUDA training/forward/backward fixtures của các phase trước và temporary software storage/database, cùng legacy read-only data audits. Chúng không phải training/recompute weights/model selection của Phase5D. Phase5D process riêng chỉ đọc probability maps + selected GT/image pixels, không dùng validation/test/Real_Wanek. Không gọi regression fixtures hoặc threshold sweep này là fresh locked-test/production evidence.

Lệnh kiểm thử đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_threshold_diagnostic.py tests/test_mock_threshold_diagnostic_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```


## Files, reproducibility và stop

NEW development directory: `docs/training/development/mock_phase_5d/20261019_threshold_v1/`.

- [Pinned run_config / integrity](development/mock_phase_5d/20261019_threshold_v1/run_config.json).
- [Full saved-map analysis: 96 threshold rows, 384 per-image observations](development/mock_phase_5d/20261019_threshold_v1/result.json).
- [Machine-readable report](mock_phase_5d_threshold_diagnostic_report.json).

Module: `backend/app/ai/mock_threshold_diagnostic.py`; runner: `scripts/analyze_mock_threshold_diagnostic.py`; unit/integration tests `tests/test_mock_threshold_diagnostic*.py`. Offline duration including integrity, sweeps and visuals: 0.888 s; không phải model inference benchmark.

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_mock_threshold_diagnostic.py --version 20261019_threshold_v1
```

Existing version bị từ chối, không overwrite. Phase 5C FAILED và evidence các phase trước giữ nguyên. Không threshold runtime mới, không fix, không training, không register/activate candidate. Release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; hai fabrics INACTIVE, FP16 REJECTED/no fallback; Phase 17 probe không promote. Không tạo fresh locked-test evidence từ historical/postmortem data hoặc thay acceptance metrics/SLA.

**STOP — chờ user review. Phase 5E và Phase 6 chưa bắt đầu.**

## Appendix — complete earlier-snapshot pooled grids

### Saved epoch 0

| t | TP | FP | TN | FN | Dice | IoU | Recall | Precision | Good FG | Good fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1162 | 195400 | 46 | 0 | 0.011754 | 0.005912 | 1.000000 | 0.005912 | 49132 | 0.999593 |
| 0.10 | 902 | 187898 | 7548 | 260 | 0.009497 | 0.004771 | 0.776248 | 0.004778 | 47528 | 0.966960 |
| 0.15 | 548 | 142889 | 52557 | 614 | 0.007580 | 0.003804 | 0.471601 | 0.003820 | 35156 | 0.715251 |
| 0.20 | 230 | 79060 | 116386 | 932 | 0.005718 | 0.002867 | 0.197935 | 0.002901 | 18840 | 0.383301 |
| 0.25 | 71 | 32476 | 162970 | 1091 | 0.004213 | 0.002111 | 0.061102 | 0.002181 | 7516 | 0.152913 |
| 0.30 | 28 | 10139 | 185307 | 1134 | 0.004943 | 0.002478 | 0.024096 | 0.002754 | 2160 | 0.043945 |
| 0.35 | 9 | 2891 | 192555 | 1153 | 0.004431 | 0.002221 | 0.007745 | 0.003103 | 590 | 0.012004 |
| 0.40 | 4 | 839 | 194607 | 1158 | 0.003990 | 0.001999 | 0.003442 | 0.004745 | 192 | 0.003906 |
| 0.42 | 1 | 366 | 195080 | 1161 | 0.001308 | 0.000654 | 0.000861 | 0.002725 | 87 | 0.001770 |
| 0.44 | 0 | 80 | 195366 | 1162 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 20 | 0.000407 |
| 0.45 | 0 | 28 | 195418 | 1162 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 7 | 0.000142 |
| 0.46 | 0 | 15 | 195431 | 1162 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 3 | 0.000061 |
| 0.47 | 0 | 6 | 195440 | 1162 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0.000000 |
| 0.48 | 0 | 1 | 195445 | 1162 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0.000000 |
| 0.49 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.50 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |

### Saved epoch 10

| t | TP | FP | TN | FN | Dice | IoU | Recall | Precision | Good FG | Good fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1123 | 62858 | 132588 | 39 | 0.034478 | 0.017541 | 0.966437 | 0.017552 | 17220 | 0.350342 |
| 0.10 | 1024 | 10784 | 184662 | 138 | 0.157903 | 0.085719 | 0.881239 | 0.086721 | 1829 | 0.037211 |
| 0.15 | 1024 | 6743 | 188703 | 138 | 0.229365 | 0.129538 | 0.881239 | 0.131840 | 775 | 0.015767 |
| 0.20 | 1024 | 4908 | 190538 | 138 | 0.288695 | 0.168699 | 0.881239 | 0.172623 | 514 | 0.010457 |
| 0.25 | 1024 | 3628 | 191818 | 138 | 0.352253 | 0.213779 | 0.881239 | 0.220120 | 372 | 0.007568 |
| 0.30 | 1015 | 2627 | 192819 | 147 | 0.422565 | 0.267881 | 0.873494 | 0.278693 | 236 | 0.004801 |
| 0.35 | 1002 | 1731 | 193715 | 160 | 0.514506 | 0.346353 | 0.862306 | 0.366630 | 81 | 0.001648 |
| 0.40 | 995 | 1158 | 194288 | 167 | 0.600302 | 0.428879 | 0.856282 | 0.462146 | 14 | 0.000285 |
| 0.42 | 992 | 973 | 194473 | 170 | 0.634474 | 0.464637 | 0.853701 | 0.504835 | 9 | 0.000183 |
| 0.44 | 988 | 736 | 194710 | 174 | 0.684685 | 0.520548 | 0.850258 | 0.573086 | 1 | 0.000020 |
| 0.45 | 979 | 647 | 194799 | 183 | 0.702296 | 0.541183 | 0.842513 | 0.602091 | 0 | 0.000000 |
| 0.46 | 963 | 478 | 194968 | 199 | 0.739915 | 0.587195 | 0.828744 | 0.668286 | 0 | 0.000000 |
| 0.47 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.48 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.49 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.50 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |

### Saved epoch 25

| t | TP | FP | TN | FN | Dice | IoU | Recall | Precision | Good FG | Good fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1117 | 12109 | 183337 | 45 | 0.155268 | 0.084168 | 0.961274 | 0.084455 | 3059 | 0.062236 |
| 0.10 | 1031 | 1650 | 193796 | 131 | 0.536560 | 0.366643 | 0.887263 | 0.384558 | 80 | 0.001628 |
| 0.15 | 1024 | 1036 | 194410 | 138 | 0.635630 | 0.465878 | 0.881239 | 0.497087 | 12 | 0.000244 |
| 0.20 | 1024 | 753 | 194693 | 138 | 0.696836 | 0.534726 | 0.881239 | 0.576252 | 0 | 0.000000 |
| 0.25 | 1022 | 519 | 194927 | 140 | 0.756197 | 0.607971 | 0.879518 | 0.663206 | 0 | 0.000000 |
| 0.30 | 1016 | 449 | 194997 | 146 | 0.773506 | 0.630664 | 0.874355 | 0.693515 | 0 | 0.000000 |
| 0.35 | 1004 | 240 | 195206 | 158 | 0.834580 | 0.716120 | 0.864028 | 0.807074 | 0 | 0.000000 |
| 0.40 | 989 | 12 | 195434 | 173 | 0.914471 | 0.842419 | 0.851119 | 0.988012 | 0 | 0.000000 |
| 0.42 | 986 | 1 | 195445 | 176 | 0.917636 | 0.847807 | 0.848537 | 0.998987 | 0 | 0.000000 |
| 0.44 | 979 | 0 | 195446 | 183 | 0.914526 | 0.842513 | 0.842513 | 1.000000 | 0 | 0.000000 |
| 0.45 | 928 | 0 | 195446 | 234 | 0.888038 | 0.798623 | 0.798623 | 1.000000 | 0 | 0.000000 |
| 0.46 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.47 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.48 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.49 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.50 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |

### Saved epoch 50

| t | TP | FP | TN | FN | Dice | IoU | Recall | Precision | Good FG | Good fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1129 | 1587 | 193859 | 33 | 0.582259 | 0.410695 | 0.971601 | 0.415685 | 97 | 0.001973 |
| 0.10 | 1129 | 1126 | 194320 | 33 | 0.660814 | 0.493444 | 0.971601 | 0.500665 | 18 | 0.000366 |
| 0.15 | 1129 | 736 | 194710 | 33 | 0.745953 | 0.594837 | 0.971601 | 0.605362 | 6 | 0.000122 |
| 0.20 | 1128 | 447 | 194999 | 34 | 0.824260 | 0.701057 | 0.970740 | 0.716190 | 0 | 0.000000 |
| 0.25 | 1127 | 390 | 195056 | 35 | 0.841359 | 0.726160 | 0.969880 | 0.742914 | 0 | 0.000000 |
| 0.30 | 1127 | 341 | 195105 | 35 | 0.857034 | 0.749834 | 0.969880 | 0.767711 | 0 | 0.000000 |
| 0.35 | 1121 | 297 | 195149 | 41 | 0.868992 | 0.768334 | 0.964716 | 0.790550 | 0 | 0.000000 |
| 0.40 | 1026 | 245 | 195201 | 136 | 0.843403 | 0.729211 | 0.882960 | 0.807238 | 0 | 0.000000 |
| 0.42 | 909 | 218 | 195228 | 253 | 0.794233 | 0.658696 | 0.782272 | 0.806566 | 0 | 0.000000 |
| 0.44 | 851 | 196 | 195250 | 311 | 0.770484 | 0.626657 | 0.732358 | 0.812798 | 0 | 0.000000 |
| 0.45 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.46 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.47 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.48 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.49 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.50 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |

### Saved epoch 75

| t | TP | FP | TN | FN | Dice | IoU | Recall | Precision | Good FG | Good fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 1162 | 1751 | 193695 | 0 | 0.570307 | 0.398901 | 1.000000 | 0.398901 | 14 | 0.000285 |
| 0.10 | 1162 | 1195 | 194251 | 0 | 0.660415 | 0.493000 | 1.000000 | 0.493000 | 0 | 0.000000 |
| 0.15 | 1162 | 895 | 194551 | 0 | 0.721963 | 0.564900 | 1.000000 | 0.564900 | 0 | 0.000000 |
| 0.20 | 1161 | 791 | 194655 | 1 | 0.745665 | 0.594470 | 0.999139 | 0.594775 | 0 | 0.000000 |
| 0.25 | 1160 | 724 | 194722 | 2 | 0.761655 | 0.615058 | 0.998279 | 0.615711 | 0 | 0.000000 |
| 0.30 | 1159 | 678 | 194768 | 3 | 0.772924 | 0.629891 | 0.997418 | 0.630920 | 0 | 0.000000 |
| 0.35 | 1158 | 626 | 194820 | 4 | 0.786151 | 0.647651 | 0.996558 | 0.649103 | 0 | 0.000000 |
| 0.40 | 1154 | 579 | 194867 | 8 | 0.797237 | 0.662837 | 0.993115 | 0.665897 | 0 | 0.000000 |
| 0.42 | 1153 | 558 | 194888 | 9 | 0.802645 | 0.670349 | 0.992255 | 0.673875 | 0 | 0.000000 |
| 0.44 | 1149 | 530 | 194916 | 13 | 0.808870 | 0.679078 | 0.988812 | 0.684336 | 0 | 0.000000 |
| 0.45 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.46 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.47 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.48 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.49 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |
| 0.50 | 0 | 0 | 195446 | 1162 | 0.000000 | 0.000000 | 0.000000 | null | 0 | 0.000000 |


