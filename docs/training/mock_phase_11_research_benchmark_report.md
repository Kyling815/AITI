# MOCK MVP PHASE 11 — Same-data research baseline benchmark

`POST-TEST DEVELOPMENT` · `mock_only=true` · `production_eligible=false`

## 1. Research question, conclusion and verification scope

Proposed whole-image512 có detection/localization tốt và đầy đủ hơn hai baseline nghiên cứu trên cùng Mock_Data không? Đây là comparison, KHÔNG optimization.

B. PROPOSED MODEL SHOWS PARTIAL ADVANTAGE WITH TRADE-OFFS

Chọn B — PROPOSED MODEL SHOWS PARTIAL ADVANTAGE WITH TRADE-OFFS. Trên cùng VALIDATION38 và binary any-defect metric, proposed có pixel Dice mean0.849190466/SD(ddof0)0.005902380 so với A deterministic0.003392706 và B mean0.011925594/SD0.001137007; image F1 mean0.922222222/SD0.007856742 so với A0.083333333 và B0.754098361 ở cả ba seed. Đây là lợi thế của các implementation cục bộ đã đóng băng, KHÔNG là so raw paper percentages hoặc macro8 Dice với binary Dice.

Trade-offs ngăn kết luận thắng mọi tiêu chí: A precision1 và0 FP Good nhưng bỏ sót22/23 ảnh NG; B image recall1 nhưng báo defect cả15/15 Good ở mọi seed, nên F1.754 không đồng nghĩa detection đáng tin cậy. Proposed vẫn bỏ sót1/1/2 ảnh NG và báo FP3/3/1 ảnh Good (seed42/1337/2026), image recall thấp hơn B. A TRAIN-max threshold có underkill cực lớn; B patch32 rasterization có overkill cực lớn. Không sửa hai baseline sau kết quả, không tune rule/threshold để làm comparison đẹp hơn.

Proposed bổ sung taxonomy8 lớp và multiclass pixel segmentation nhưng A đã có binary localization, B có coarse localization. Frozen macro8 Dice vẫn mean0.695710896/SD0.019237414, range0.678756243–0.722614344; Yarn/Foreign/Scratch/Stain còn trade-offs và coverage8/8 không đảm bảo mọi instance được bắt. Cùng data không đồng nghĩa cùng supervision, capacity hay training budget; các baseline inspired/adapted không chứng minh source papers yếu. Kết luận chỉ là development validation evidence, không unbiased holdout/statistical significance/production acceptance. Không retrain proposed, không chọn representative best seed, không dùng canonical TEST hoặc Real_Wanek.

**Software verification theo Option 2 — STRICT NO CANONICAL TEST:** đã collect toàn bộ **2.685 test**, lượt cuối **2.611 PASS / 74 SKIPPED / 0 FAIL / 0 ERROR**, không deselect hoặc xóa test (423.99s). Cả **21 test riêng Phase11 PASS** trong lượt này; CPU/eager CUDA FP32, frontend build/API/anomaly/FAISS synthetic smoke và restricted integrity PASS. Đây là regression có giới hạn được công khai, KHÔNG phải toàn bộ test không giới hạn đều PASS. [Chi tiết từng test và coverage gap](development/mock_phase_11/comparison/regression_no_test_20261021_v2/closure.md).

Phase10 classification B được giữ nguyên. Phase9/10 whole512 là **MOCK RESEARCH DEVELOPMENT BASELINE**, không phải production candidate; không chọn seed42/best-of-three đại diện.

## 2. Baseline definitions and exact-vs-inspired status

**2023_PAPER_INSPIRED_BASELINE — NOT EXACT.** Normal-only motif template reference. [Koulali & Eskil, 2023](https://arxiv.org/html/2312.00224v1), §§3–4: ACF-based periodicity, defect-free feature discovery và Manhattan anomaly scoring. Paper dùng training-normal response để lấy threshold; local implementation giữ nguyên nguyên tắc TRAIN-only nhưng không tái tạo đầy đủ thuật toán.

Adaptations được đóng băng trước fit: tất cả95 TRAIN Good theo fabric; grayscale histogram equalization/per-image z-score; median ACF peak spacing từng axis, max TRAIN axis medians, odd kernel5–31/fallback15;32 candidate/image trên stride4; canonical order deterministic; cosine `(cos+1)/2` threshold.7, supporter running mean, tối đa256 filters (cap hits ghi JSON). Nearest mean-L1, reflect context, bilinear dense valid raster; KHÔNG gọi score là probability; không Gaussian/2D maximum entropy. Per-fabric threshold=max dense score của95 TRAIN Good, strict `>`; self-reference optimism và sensitivity với outlier cần được thừa nhận.

**2021_PAPER_INSPIRED_DCNN_SVM_BASELINE — NOT EXACT.** [Biradar et al., 2021, publisher](https://link.springer.com/article/10.3103/S1060992X21030024) xác nhận three-layer DCNN/patch representation. Full text không có quyền truy cập; 6/36/216 maps + linear SVM lấy từ deep-research-report.md đã cung cấp, không khẳng định independently verified exact architecture.

Compatibility choices cố định trước fit: grayscale[0,1],32×32 nonoverlap patches; Conv3×3 same→ReLU→MaxPool2 ba tầng6/36/216; feature3456. CNN binary head học unweighted CE, FINAL30 epochs/Adam lr.001/B64, không augmentation/scheduler/AMP. TRAIN pool996 patches:498 positive (any GT foreground) +498 negatives theo SHA-order, mọi172 ảnh đóng góp; cùng pool ở3 seed. TRAIN-only StandardScaler→LinearSVC C1/dual=false/tol1e-4/max_iter10000; threshold0, không calibration/search. Patch margin lặp32×32 tạo coarse binary mask, KHÔNG pixel-trained segmentation hoặc 8-class taxonomy. Các lựa chọn này là fixed compatibility/computation budget, không phải optimum và không tuyên bố training-budget parity với proposed100 epochs.

## 3. Data, thresholds, seeds and proposed inference approval

Immutable manifest/split v1: TRAIN172=95 Good+77 NG; VALIDATION38=15 Good+23 NG. Không resplit/sửa masks/ảnh, không Real_Wanek, không canonical TEST model input. Cùng RGB512 isotropic letterbox512×384+pad64. Baselines bỏ padding khi trích patches/metrics; proposed giữ valid_pixels. A không đọc NG để fit; B chỉ fit TRAIN/labels, scaler cũng TRAIN-only. VAL chỉ để comparison, không chọn lại tham số/threshold/seed.

A deterministic, không giả ba replications; B giữ cả seeds42/1337/2026. Proposed không retrain: frozen BEST epochs100/100/99. Người dùng duyệt một inference-only pass/seed/VALIDATION38 để bổ sung image-level metrics. Raw9-class argmax, normalization ImageNet đúng một lần; không backward/optimizer, không threshold tuning/checkpoint reselection. Full pixel confusion khớp chính xác frozen metrics, state không đổi; binary pixel metrics chỉ là collapse của cùng frozen matrix.

**Rule khai báo trước inference:** DEFECT iff at least one valid pixel has predicted foreground; raw argmax1..8 for proposed, score>TRAIN-frozen threshold for baselines; no minimum area or morphology.

Exact IDs/hashes/configs/preprocessing/threshold policy trong [protocol](development/mock_phase_11/comparison/protocol.json); candidate positions, TRAIN patch indices, calibrations và resource measurements trong các directory baseline.

## 4. Primary comparison — incompatible macro metrics are N/A

Mean ± descriptive population SD(ddof0), không CI/significance. Foreground Recall dưới đây là binary any-defect; Macro8 là 8-class segmentation.

| Method | Training type | Output type | Input resolution | Supervision | Macro Dice8 | Macro IoU8 | Binary FG recall | Image F1 | Per-class output | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
|2023-inspired|normal-only deterministic|anomaly score/binary raster|whole512; motif17/stride4|95 Good|N/A|N/A|0.001699235|0.083333333|N/A|TRAIN-max conservative|
|2021-inspired DCNN+SVM|supervised,3 seeds|binary patch/coarse raster|whole512; patches32|TRAIN binary labels|N/A|N/A|0.531370499 ± 0.038917008|0.754098361 ± 0.000000000|N/A|fixed FINAL30|
|Proposed512 ResNet18-U-Net|frozen supervised,3 seeds|raw9-class pixel segmentation|whole512|TRAIN8-class masks|0.695710896 ± 0.019237414|0.567136269 ± 0.020756577|0.810818465 ± 0.023898543|0.922222222 ± 0.007856742|8 foreground classes|no retrain/no seed selection|

## 5. Proposed headline — all3 frozen BEST, mean/SD/min/max


### Proposed macro/micro metrics (multiclass)

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| macro_foreground_dice | 0.722614344 | 0.678756243 | 0.685762103 | 0.695710896 | 0.019237414 | 0.678756243 | 0.722614344 | 3 |
| macro_foreground_iou | 0.596344533 | 0.555064178 | 0.550000096 | 0.567136269 | 0.020756577 | 0.550000096 | 0.596344533 | 3 |
| macro_foreground_precision | 0.758356213 | 0.731562763 | 0.760509352 | 0.750142776 | 0.013167426 | 0.731562763 | 0.760509352 | 3 |
| macro_foreground_recall | 0.719766676 | 0.676219345 | 0.671475112 | 0.689153711 | 0.021733111 | 0.671475112 | 0.719766676 | 3 |
| macro_foreground_f1 | 0.722614344 | 0.678756243 | 0.685762103 | 0.695710896 | 0.019237414 | 0.678756243 | 0.722614344 | 3 |
| micro_foreground_dice | 0.824906848 | 0.806238856 | 0.796891953 | 0.809345886 | 0.011646138 | 0.796891953 | 0.824906848 | 3 |
| micro_foreground_iou | 0.701992728 | 0.675377030 | 0.662361087 | 0.679910282 | 0.016494030 | 0.662361087 | 0.701992728 | 3 |

Multiclass micro Dice phạt nhầm giữa các defect classes. Binary any-defect dưới đây tính các foreground-to-foreground confusions là TP; không trộn hai định nghĩa.

## 6. Compatible binary same-data comparison

| Method/seed | Dice | IoU | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A deterministic | 0.003392706 | 0.001699235 | 1.000000000 | 0.001699235 | 0.003392706 | 52 | 0 | 30550 | 7440502 |
| B seed42 | 0.010810043 | 0.005434395 | 0.005464980 | 0.492647539 | 0.010810043 | 15076 | 2743580 | 15526 | 4696922 |
| B seed1337 | 0.013486283 | 0.006788920 | 0.006821829 | 0.584602314 | 0.013486283 | 17890 | 2604574 | 12712 | 4835928 |
| B seed2026 | 0.011480454 | 0.005773367 | 0.005804693 | 0.516861643 | 0.011480454 | 15817 | 2709047 | 14785 | 4731455 |
| proposed seed42 | 0.854086280 | 0.745332100 | 0.865829500 | 0.842657343 | 0.854086280 | 25787 | 3996 | 4815 | 7436506 |
| proposed seed1337 | 0.852597504 | 0.743067499 | 0.906534143 | 0.804718646 | 0.852597504 | 24626 | 2539 | 5976 | 7437963 |
| proposed seed2026 | 0.840887613 | 0.725458224 | 0.905237378 | 0.785079407 | 0.840887613 | 24025 | 2515 | 6577 | 7437987 |

### B binary pixels

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.005464980 | 0.006821829 | 0.005804693 | 0.006030501 | 0.000576484 | 0.005464980 | 0.006821829 | 3 |
| recall | 0.492647539 | 0.584602314 | 0.516861643 | 0.531370499 | 0.038917008 | 0.492647539 | 0.584602314 | 3 |
| f1 | 0.010810043 | 0.013486283 | 0.011480454 | 0.011925594 | 0.001137007 | 0.010810043 | 0.013486283 | 3 |
| dice | 0.010810043 | 0.013486283 | 0.011480454 | 0.011925594 | 0.001137007 | 0.010810043 | 0.013486283 | 3 |
| iou | 0.005434395 | 0.006788920 | 0.005773367 | 0.005998894 | 0.000575518 | 0.005434395 | 0.006788920 | 3 |
| tp | 15076 | 17890 | 15817 | 16261.000000000 | 1190.938285555 | 15076 | 17890 | 3 |
| fp | 2743580 | 2604574 | 2709047 | 2685733.666666667 | 59094.842653333 | 2604574 | 2743580 | 3 |
| fn | 15526 | 12712 | 14785 | 14341.000000000 | 1190.938285555 | 12712 | 15526 | 3 |
| tn | 4696922 | 4835928 | 4731455 | 4754768.333333333 | 59094.842653333 | 4696922 | 4835928 | 3 |

### Proposed binary pixels

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.865829500 | 0.906534143 | 0.905237378 | 0.892533674 | 0.018890122 | 0.865829500 | 0.906534143 | 3 |
| recall | 0.842657343 | 0.804718646 | 0.785079407 | 0.810818465 | 0.023898543 | 0.785079407 | 0.842657343 | 3 |
| f1 | 0.854086280 | 0.852597504 | 0.840887613 | 0.849190466 | 0.005902380 | 0.840887613 | 0.854086280 | 3 |
| dice | 0.854086280 | 0.852597504 | 0.840887613 | 0.849190466 | 0.005902380 | 0.840887613 | 0.854086280 | 3 |
| iou | 0.745332100 | 0.743067499 | 0.725458224 | 0.737952608 | 0.008883105 | 0.725458224 | 0.745332100 | 3 |
| tp | 25787 | 24626 | 24025 | 24812.666666667 | 731.343208684 | 24025 | 25787 | 3 |
| fp | 3996 | 2539 | 2515 | 3016.666666667 | 692.562552329 | 2515 | 3996 | 3 |
| fn | 4815 | 5976 | 6577 | 5789.333333333 | 731.343208684 | 4815 | 6577 | 3 |
| tn | 7436506 | 7437963 | 7437987 | 7437485.333333333 | 692.562552329 | 7436506 | 7437987 | 3 |

## 7. Image-level decisions — full38 validation images

| Method/seed | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| A deterministic | 1.000000000 | 0.043478261 | 0.083333333 | 1 | 0 | 22 | 15 |
| B seed42 | 0.605263158 | 1.000000000 | 0.754098361 | 23 | 15 | 0 | 0 |
| B seed1337 | 0.605263158 | 1.000000000 | 0.754098361 | 23 | 15 | 0 | 0 |
| B seed2026 | 0.605263158 | 1.000000000 | 0.754098361 | 23 | 15 | 0 | 0 |
| proposed seed42 | 0.880000000 | 0.956521739 | 0.916666667 | 22 | 3 | 1 | 12 |
| proposed seed1337 | 0.880000000 | 0.956521739 | 0.916666667 | 22 | 3 | 1 | 12 |
| proposed seed2026 | 0.954545455 | 0.913043478 | 0.933333333 | 21 | 1 | 2 | 14 |

### B image-level

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.605263158 | 0.605263158 | 0.605263158 | 0.605263158 | 0.000000000 | 0.605263158 | 0.605263158 | 3 |
| recall | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 | 0.000000000 | 1.000000000 | 1.000000000 | 3 |
| f1 | 0.754098361 | 0.754098361 | 0.754098361 | 0.754098361 | 0.000000000 | 0.754098361 | 0.754098361 | 3 |
| dice | 0.754098361 | 0.754098361 | 0.754098361 | 0.754098361 | 0.000000000 | 0.754098361 | 0.754098361 | 3 |
| iou | 0.605263158 | 0.605263158 | 0.605263158 | 0.605263158 | 0.000000000 | 0.605263158 | 0.605263158 | 3 |
| tp | 23 | 23 | 23 | 23.000000000 | 0.000000000 | 23 | 23 | 3 |
| fp | 15 | 15 | 15 | 15.000000000 | 0.000000000 | 15 | 15 | 3 |
| fn | 0 | 0 | 0 | 0.000000000 | 0.000000000 | 0 | 0 | 3 |
| tn | 0 | 0 | 0 | 0.000000000 | 0.000000000 | 0 | 0 | 3 |

### Proposed image-level

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.880000000 | 0.880000000 | 0.954545455 | 0.904848485 | 0.035141064 | 0.880000000 | 0.954545455 | 3 |
| recall | 0.956521739 | 0.956521739 | 0.913043478 | 0.942028986 | 0.020495849 | 0.913043478 | 0.956521739 | 3 |
| f1 | 0.916666667 | 0.916666667 | 0.933333333 | 0.922222222 | 0.007856742 | 0.916666667 | 0.933333333 | 3 |
| dice | 0.916666667 | 0.916666667 | 0.933333333 | 0.922222222 | 0.007856742 | 0.916666667 | 0.933333333 | 3 |
| iou | 0.846153846 | 0.846153846 | 0.875000000 | 0.855769231 | 0.013598207 | 0.846153846 | 0.875000000 | 3 |
| tp | 22 | 22 | 21 | 21.666666667 | 0.471404521 | 21 | 22 | 3 |
| fp | 3 | 3 | 1 | 2.333333333 | 0.942809042 | 1 | 3 | 3 |
| fn | 1 | 1 | 2 | 1.333333333 | 0.471404521 | 1 | 2 | 3 |
| tn | 12 | 12 | 14 | 12.666666667 | 0.942809042 | 12 | 14 | 3 |

## 8. All8-class proposed analysis — no fabricated baseline classes


### broken_or_loose_yarn

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.542234332 | 0.334272300 | 0.263358779 | 0.379955137 | 0.118344370 | 0.263358779 | 0.542234332 | 3 |
| recall | 0.618012422 | 0.552795031 | 0.642857143 | 0.604554865 | 0.037979164 | 0.552795031 | 0.642857143 | 3 |
| f1 | 0.577648766 | 0.416617905 | 0.373646209 | 0.455970960 | 0.087809483 | 0.373646209 | 0.577648766 | 3 |
| dice | 0.577648766 | 0.416617905 | 0.373646209 | 0.455970960 | 0.087809483 | 0.373646209 | 0.577648766 | 3 |
| iou | 0.406122449 | 0.263118995 | 0.229744728 | 0.299662057 | 0.076501946 | 0.229744728 | 0.406122449 | 3 |
| tp | 398 | 356 | 414 | 389.333333333 | 24.458581770 | 356 | 414 | 3 |
| fp | 336 | 709 | 1158 | 734.333333333 | 336.057865388 | 336 | 1158 | 3 |
| fn | 246 | 288 | 230 | 254.666666667 | 24.458581770 | 230 | 288 | 3 |
| support | 644 | 644 | 644 | 644.000000000 | 0.000000000 | 644 | 644 | 3 |
| predicted_pixels | 734 | 1065 | 1572 | 1123.666666667 | 344.617984957 | 734 | 1572 | 3 |

### crease_or_pressure_line

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.622563073 | 0.828385523 | 0.924075276 | 0.791674624 | 0.125799231 | 0.622563073 | 0.924075276 | 3 |
| recall | 0.942491319 | 0.884114583 | 0.618055556 | 0.814887153 | 0.141206631 | 0.618055556 | 0.942491319 | 3 |
| f1 | 0.749827348 | 0.855343271 | 0.740702211 | 0.781957610 | 0.052025048 | 0.740702211 | 0.855343271 | 3 |
| dice | 0.749827348 | 0.855343271 | 0.740702211 | 0.781957610 | 0.052025048 | 0.740702211 | 0.855343271 | 3 |
| iou | 0.599779036 | 0.747248716 | 0.588186700 | 0.645071484 | 0.072405044 | 0.588186700 | 0.747248716 | 3 |
| tp | 4343 | 4074 | 2848 | 3755.000000000 | 650.680156964 | 2848 | 4343 | 3 |
| fp | 2633 | 844 | 234 | 1237.000000000 | 1018.049442152 | 234 | 2633 | 3 |
| fn | 265 | 534 | 1760 | 853.000000000 | 650.680156964 | 265 | 1760 | 3 |
| support | 4608 | 4608 | 4608 | 4608.000000000 | 0.000000000 | 4608 | 4608 | 3 |
| predicted_pixels | 6976 | 4918 | 3082 | 4992.000000000 | 1590.579768512 | 3082 | 6976 | 3 |

### foreign_fiber

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.491954023 | 0.371034483 | 0.725490196 | 0.529492901 | 0.147120333 | 0.371034483 | 0.725490196 | 3 |
| recall | 0.338607595 | 0.425632911 | 0.409810127 | 0.391350211 | 0.037849948 | 0.338607595 | 0.425632911 | 3 |
| f1 | 0.401124649 | 0.396462786 | 0.523761375 | 0.440449603 | 0.058941054 | 0.396462786 | 0.523761375 | 3 |
| dice | 0.401124649 | 0.396462786 | 0.523761375 | 0.440449603 | 0.058941054 | 0.396462786 | 0.523761375 | 3 |
| iou | 0.250879250 | 0.247242647 | 0.354794521 | 0.284305472 | 0.049865390 | 0.247242647 | 0.354794521 | 3 |
| tp | 214 | 269 | 259 | 247.333333333 | 23.921166824 | 214 | 269 | 3 |
| fp | 221 | 456 | 98 | 258.333333333 | 148.517862749 | 98 | 456 | 3 |
| fn | 418 | 363 | 373 | 384.666666667 | 23.921166824 | 363 | 418 | 3 |
| support | 632 | 632 | 632 | 632.000000000 | 0.000000000 | 632 | 632 | 3 |
| predicted_pixels | 435 | 725 | 357 | 505.666666667 | 158.327368309 | 357 | 725 | 3 |

### hole_or_cut

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.842896175 | 0.821396598 | 0.714944295 | 0.793079023 | 0.055942439 | 0.714944295 | 0.842896175 | 3 |
| recall | 0.977296727 | 0.968848997 | 0.982576558 | 0.976240760 | 0.005653776 | 0.968848997 | 0.982576558 | 3 |
| f1 | 0.905134474 | 0.889050388 | 0.827662886 | 0.873949249 | 0.033381582 | 0.827662886 | 0.905134474 | 3 |
| dice | 0.905134474 | 0.889050388 | 0.827662886 | 0.873949249 | 0.033381582 | 0.827662886 | 0.905134474 | 3 |
| iou | 0.826708352 | 0.800261666 | 0.705993930 | 0.777654649 | 0.051809271 | 0.705993930 | 0.826708352 | 3 |
| tp | 1851 | 1835 | 1861 | 1849.000000000 | 10.708252269 | 1835 | 1861 | 3 |
| fp | 345 | 399 | 742 | 495.333333333 | 175.807344051 | 345 | 742 | 3 |
| fn | 43 | 59 | 33 | 45.000000000 | 10.708252269 | 33 | 59 | 3 |
| support | 1894 | 1894 | 1894 | 1894.000000000 | 0.000000000 | 1894 | 1894 | 3 |
| predicted_pixels | 2196 | 2234 | 2603 | 2344.333333333 | 183.561675981 | 2196 | 2603 | 3 |

### missing_structure_or_loop

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.944580777 | 0.969322118 | 0.912080825 | 0.941994573 | 0.023440104 | 0.912080825 | 0.969322118 | 3 |
| recall | 0.856957328 | 0.726901670 | 0.787198516 | 0.790352505 | 0.053141819 | 0.726901670 | 0.856957328 | 3 |
| f1 | 0.898638132 | 0.830788804 | 0.845050787 | 0.858159241 | 0.029209091 | 0.830788804 | 0.898638132 | 3 |
| dice | 0.898638132 | 0.830788804 | 0.845050787 | 0.858159241 | 0.029209091 | 0.830788804 | 0.898638132 | 3 |
| iou | 0.815933581 | 0.710554951 | 0.731677875 | 0.752722136 | 0.045521494 | 0.710554951 | 0.815933581 | 3 |
| tp | 4619 | 3918 | 4243 | 4260.000000000 | 286.434402031 | 3918 | 4619 | 3 |
| fp | 271 | 124 | 409 | 268.000000000 | 116.370099252 | 124 | 409 | 3 |
| fn | 771 | 1472 | 1147 | 1130.000000000 | 286.434402031 | 771 | 1472 | 3 |
| support | 5390 | 5390 | 5390 | 5390.000000000 | 0.000000000 | 5390 | 5390 | 3 |
| predicted_pixels | 4890 | 4042 | 4652 | 4528.000000000 | 357.125561486 | 4042 | 4890 | 3 |

### scratch_or_abrasion

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.927856767 | 0.898073836 | 0.827956989 | 0.884629197 | 0.041877282 | 0.827956989 | 0.927856767 | 3 |
| recall | 0.479325354 | 0.304406964 | 0.481773667 | 0.421835328 | 0.083040408 | 0.304406964 | 0.481773667 | 3 |
| f1 | 0.632107623 | 0.454693214 | 0.609114359 | 0.565305066 | 0.078775668 | 0.454693214 | 0.632107623 | 3 |
| dice | 0.632107623 | 0.454693214 | 0.609114359 | 0.565305066 | 0.078775668 | 0.454693214 | 0.632107623 | 3 |
| iou | 0.462103331 | 0.294241388 | 0.437932740 | 0.398092486 | 0.074093825 | 0.294241388 | 0.462103331 | 3 |
| tp | 1762 | 1119 | 1771 | 1550.666666667 | 305.256540561 | 1119 | 1771 | 3 |
| fp | 137 | 127 | 368 | 210.666666667 | 111.326347086 | 127 | 368 | 3 |
| fn | 1914 | 2557 | 1905 | 2125.333333333 | 305.256540561 | 1905 | 2557 | 3 |
| support | 3676 | 3676 | 3676 | 3676.000000000 | 0.000000000 | 3676 | 3676 | 3 |
| predicted_pixels | 1899 | 1246 | 2139 | 1761.333333333 | 377.338339189 | 1246 | 2139 | 3 |

### stain_or_oil

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.702142364 | 0.634442027 | 0.727959698 | 0.688181363 | 0.039434087 | 0.634442027 | 0.727959698 | 3 |
| recall | 0.622167789 | 0.624923454 | 0.530924679 | 0.592671974 | 0.043676422 | 0.530924679 | 0.624923454 | 3 |
| f1 | 0.659740260 | 0.629646768 | 0.614022663 | 0.634469897 | 0.018973167 | 0.614022663 | 0.659740260 | 3 |
| dice | 0.659740260 | 0.629646768 | 0.614022663 | 0.634469897 | 0.018973167 | 0.614022663 | 0.659740260 | 3 |
| iou | 0.492248062 | 0.459477713 | 0.443025038 | 0.464916938 | 0.020459967 | 0.443025038 | 0.492248062 | 3 |
| tp | 2032 | 2041 | 1734 | 1935.666666667 | 142.647194933 | 1734 | 2041 | 3 |
| fp | 862 | 1176 | 648 | 895.333333333 | 216.839930722 | 648 | 1176 | 3 |
| fn | 1234 | 1225 | 1532 | 1330.333333333 | 142.647194933 | 1225 | 1532 | 3 |
| support | 3266 | 3266 | 3266 | 3266.000000000 | 0.000000000 | 3266 | 3266 | 3 |
| predicted_pixels | 2894 | 3217 | 2382 | 2831.000000000 | 343.785786016 | 2382 | 3217 | 3 |

### texture_distortion

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| precision | 0.992622195 | 0.995575221 | 0.988208756 | 0.992135391 | 0.003026983 | 0.988208756 | 0.995575221 | 3 |
| recall | 0.923274876 | 0.922131148 | 0.918604651 | 0.921336892 | 0.001987609 | 0.918604651 | 0.923274876 | 3 |
| f1 | 0.956693497 | 0.957446809 | 0.952136330 | 0.955425545 | 0.002346071 | 0.952136330 | 0.957446809 | 3 |
| dice | 0.956693497 | 0.957446809 | 0.952136330 | 0.955425545 | 0.002346071 | 0.952136330 | 0.957446809 | 3 |
| iou | 0.916982204 | 0.918367347 | 0.908645234 | 0.914664928 | 0.004293964 | 0.908645234 | 0.918367347 | 3 |
| tp | 9687 | 9675 | 9638 | 9666.666666667 | 20.853989759 | 9638 | 9687 | 3 |
| fp | 72 | 43 | 115 | 76.666666667 | 29.578520735 | 43 | 115 | 3 |
| fn | 805 | 817 | 854 | 825.333333333 | 20.853989759 | 805 | 854 | 3 |
| support | 10492 | 10492 | 10492 | 10492.000000000 | 0.000000000 | 10492 | 10492 | 3 |
| predicted_pixels | 9759 | 9718 | 9753 | 9743.333333333 | 18.080068830 | 9718 | 9759 | 3 |

Yarn/Foreign recovery vẫn có8/8 coverage nhưng seed-sensitive; Scratch/Stain còn underkill. Hole/Missing/Crease có precision/recall trade-offs; Texture có Dice cao hơn các lớp khó trong ba run này. 8/8 coverage không chứng minh mọi ảnh/defect đều được phát hiện. A có binary localization, B coarse localization; proposed thêm taxonomy và multiclass pixel segmentation, không phải phương pháp duy nhất có localization.

## 9. Paper results vs local results — separate evidence

| Method | Paper-reported result | Our inspired baseline on Mock_Data |
|---|---|---|
|2023|Patterned Fabrics Box pixel F1.60; Star F1.77, Tables1–2|binary pixel F1 0.003392706; different data/implementation|
|2021|In-house accuracy98.33%/90.39%; TILDA99.06%, publisher abstract|binary pixel F1 0.011925594 ± 0.001137007; image F1 0.754098361 ± 0.000000000; NOT paper accuracy|

Không so raw percentages khác dataset để tuyên bố superiority. Kết luận chỉ nói về các implementation cục bộ này trên cùng VALIDATION38 và metric tương thích.

## 10. Compute/resource observations — not production benchmarks

| Method/seed | Parameters | Fit/train seconds | Evaluation/features seconds | Peak allocated MiB | Peak reserved MiB |
|---|---|---|---|---:|---:|
|A deterministic|0 gradient-trained; 89590 reference scalars|fit+TRAIN I/O 17.077; calibration 3.404|scoring only 1.260|29.028|38.000|
|B seed42|train CNN79154; inference CNN72240+SVM3457|CNN 5.437; CPU SVM incl feature loading 54.233|TRAIN+VAL features 0.371; VAL SVM 0.739|95.279|138.000|
|B seed1337|train CNN79154; inference CNN72240+SVM3457|CNN 4.700; CPU SVM incl feature loading 22.967|TRAIN+VAL features 0.379; VAL SVM 0.628|95.279|138.000|
|B seed2026|train CNN79154; inference CNN72240+SVM3457|CNN 4.483; CPU SVM incl feature loading 92.604|TRAIN+VAL features 0.352; VAL SVM 0.542|95.279|138.000|
|proposed seed42|12461017|N/A—not retrained|VAL incl loader/hash 7.769|215.867|272.000|
|proposed seed1337|12461017|N/A—not retrained|VAL incl loader/hash 8.825|215.867|272.000|
|proposed seed2026|12461017|N/A—not retrained|VAL incl loader/hash 9.890|215.867|272.000|

GPU workers eager FP32 RTX3050/.venv-gpu; SVM/scaler CPU .venv. Timing boundaries/environment khác nhau: KHÔNG rank exact speed hoặc gọi factory latency/throughput/SLA. Full allocated/reserved/peaks/environment và historical proposed training durations trong artifacts/Phase9–10, không chạy lại.

## 11. Verification, provenance and governance

21 dedicated tests PASS; actual TRAIN/VAL loader + CPU forward/backward/save-load + eager CUDA FP32 baseline smokes; frontend/API/anomaly/FAISS synthetic smoke PASS. Regression collect đầy đủ 2.685 test, thực thi có giới hạn: **2.611 PASS, 74 SKIPPED, 0 FAIL, 0 ERROR, 0 deselected**. Không sửa test gốc; marker SKIP được thêm trước setup cùng lý do phụ thuộc trực tiếp/gián tiếp. Không đếm test chưa chạy là PASS, không dùng kết quả Phase10 làm evidence mới.

Lượt đầu được giữ nguyên: **2.611 PASS / 73 SKIP / 1 FAIL**. Test `test_explicit_manual_cli_uses_only_temp_fixture_registry` gọi subprocess làm mất TEMP-root monkeypatch; `legacy_exposure_tokens()` vì thế thử hash ảnh Company chứa canonical TEST. Guard chặn open **trước khi đọc nội dung**, không có TEST payload được đọc. Lượt mới thêm đúng một SKIP có lý do này; không sửa model, runtime hay test để né lỗi. [Log lỗi gốc](development/mock_phase_11/comparison/regression_no_test_20261021_v1/regression.log) · [Lịch sử hai lượt](development/mock_phase_11/comparison/regression_no_test_20261021_v2/attempt_history.json).

Trong lượt cuối: **0 forbidden-open attempt, 0 unguarded Python-child attempt, 0 Data path ngoài phạm vi được phép**. Metadata manifest/split chỉ dùng xác định/chặn canonical TEST, không đọc/hash/decode/forward ảnh, mask hoặc source TEST trong closure này. Guard tự kiểm thử PASS bằng file TEMP trong .venv/.venv-gpu; audit hook/NumPy/OpenCV được truyền tới Python worker qua môi trường tạm. Đây là bảo vệ chẩn đoán cấp process, **không phải OS/native-code sandbox**. [Guard summary](development/mock_phase_11/comparison/regression_no_test_20261021_v2/guard_summary.json).

**Coverage còn thiếu:** 74 test gồm legacy full-corpus loader/audit/split; một số test CPU/CUDA TRAIN/VAL cũ có fixture quét toàn bộ250 ảnh; canonical TEST40 source/forward contract; và subprocess manual-activation CLI nói trên. Các test synthetic/TEMP và adapter TRAIN/VAL an toàn vẫn chạy. TEMP split tên `test` không phải canonical TEST. Không suy ra line/branch coverage từ tỷ lệ test-case. [Từng node ID, outcome và lý do SKIP](development/mock_phase_11/comparison/regression_no_test_20261021_v2/results.json) · [JUnit](development/mock_phase_11/comparison/regression_no_test_20261021_v2/junit.xml) · [Raw log lượt cuối](development/mock_phase_11/comparison/regression_no_test_20261021_v2/regression.log).

[Artifact audit](development/mock_phase_11/comparison/artifact_audit.json) tính lại binary confusion/metrics từ saved maps độc lập, kiểm tra threshold,172 TRAIN provenance,996 fixed patches, 3 independent CNN initializations và proposed fixed-BEST parity. Không inference trong audit.

**Restricted integrity mới PASS:** kiểm tra lại **3.032 entry** trong inventory lịch sử, **386 Python source files** và **54 artifact Phase11 gốc** không đổi; **560 entry được bỏ qua rõ ràng**, gồm156 TEST/known-alias entries và404 dữ liệu khác ngoài phạm vi payload TRAIN/VAL. Không hash TEST để chứng minh fingerprint, không tuyên bố vừa xác minh lại toàn bộ dataset. [Inventory đã kiểm tra/bỏ qua](development/mock_phase_11/comparison/regression_no_test_20261021_v2/restricted_integrity.json). .venv/.venv-gpu/.venv-tensorrt pip check PASS, dependency inventories/RECORD fingerprints không đổi. Hai fabric vẫn INACTIVE, active_reference=null; registry/FAISS/reference/anomaly và code runtime không đổi. Không register/activate/FP16/TensorRT export; production metrics vẫn null; release BLOCKED BY DATA / TRAINED CANDIDATE.

Audit toàn bộ3592 file trong bản report trước Option2 là **evidence lịch sử**, có raw-byte integrity hashing, không phải model evaluation; không chạy lại audit đó dưới lệnh cấm mới. Bản report và manifest trước amendment được giữ trong [original evidence](development/mock_phase_11/comparison/regression_no_test_20261021_v2/original_evidence/). Toàn bộ quality metrics, classification, frozen checkpoints, threshold và hyperparameters giữ nguyên. Dùng [manifest revision hiện tại](development/mock_phase_11/artifact_manifest_no_test_regression_v2.json) cho report đã bổ sung; manifest gốc giữ nguyên và mô tả report gốc đã snapshot.

## 12. Scientific limitations and stop state

Canonical TEST đã consumed từ Phase7; không có Phase11 checkpoint inference hoặc quality/tuning/selection trên TEST. Closure theo Option2 không đọc/hash/decode/forward canonical TEST payload; một attempt của test cũ đã bị chặn trước I/O và được công khai. Việc dừng truy cập không khôi phục TEST thành untouched holdout. Không dùng Real_Wanek làm model input. VAL một connected lineage component và đã dùng chọn proposed BEST; đây là **development validation evidence**, không unbiased holdout. Cùng dataset không đồng nghĩa cùng supervision/capacity/training budget: A Good-only, B binary patches, proposed dense8-class labels. Fixed inspired baseline adaptations có thể yếu, không chứng minh source papers yếu hoặc exact paper superiority. Không CI/significance từ3 seeds; any-pixel image rule nhạy với FP và giữ nguyên sau kết quả. So sánh unbiased cuối cùng cần untouched holdout mới hoặc Wanek với real labels/provenance và owner-approved criteria. Phase12 chưa bắt đầu.

```
============================================================
MOCK MVP PHASE 11 COMPLETE
STATUS: WAITING FOR USER REVIEW

RESEARCH BENCHMARK ONLY
CANONICAL MOCK TEST WAS NOT RE-EVALUATED
NO PRODUCTION CLAIMS
============================================================
```
