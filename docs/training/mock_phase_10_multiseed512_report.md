# MOCK MVP PHASE 10 — 512 multi-seed stability replication

`post_test_development=true` · `mock_only=true` · `production_eligible=false`

**POST-TEST DEVELOPMENT.** Canonical TEST consumed ở Phase7 và không được đánh giá lại. Chỉ TRAIN172 / VALIDATION38; không Real_Wanek. Không phải unbiased holdout/production evidence.

## 1. Kết luận

B. 512 BASELINE IS GENERALLY EFFECTIVE BUT SEED-SENSITIVE

Chọn B — 512 BASELINE IS GENERALLY EFFECTIVE BUT SEED-SENSITIVE. Cả ba seed đều đạt 8/8 lớp có Recall>0 và Dice>0 tại BEST và FINAL; Yarn/Foreign đều khác zero ở các checkpoint này. Vì vậy recovery không chỉ có ở seed42, nhưng không đủ cơ sở gọi toàn bộ hành vi là ổn định: BEST macro Dice lần lượt 0.722614344 / 0.678756243 / 0.685762103 (seed42/1337/2026), mean 0.695710896, population SD(ddof0) 0.019237414. Yarn Dice giảm từ 0.577648766 xuống 0.416617905 / 0.373646209; precision giảm 0.542234332 -> 0.334272300 / 0.263358779 dù recall seed2026 đạt 0.642857143. Foreign Dice 0.401124649 / 0.396462786 / 0.523761375 cho thấy seed2026 tốt hơn seed42 ở lớp này, không phải mọi cải thiện đều do seed42. Trong trajectory, Foreign có zero TP trở lại tại epoch36 của seed1337 và epoch22–23 của seed2026 sau lần đầu có TP; không được diễn giải thành never-collapse. Good median=0 ở cả ba BEST, mean raw foreground fraction 0.000016276 / 0.000021701 / 0.000001017; quan sát foreground nhỏ nhưng magnitude và p95/max vẫn phụ thuộc seed, không suy thành SLA hay ngưỡng chấp nhận. Seed2026 BEST epoch99 khác FINAL100 (macro Dice 0.680112410), cả hai được giữ và báo cáo. Các nhận định này là mô tả ba run trên cùng Mock validation set, không là kiểm định thống kê, production acceptance hoặc chọn best-of-three; chưa bắt đầu Phase11.

Phase9 seed42 được nhận làm **Mock DEVELOPMENT baseline về cấu hình**, không phải production candidate. Không chọn seed có score cao nhất làm “the model”. Tất cả ba seed là bằng chứng, kể cả seed xấu. Phase11 chưa bắt đầu.

## 2. Cấu hình đóng băng và seed policy

Lần chạy lại theo yêu cầu người dùng: run cũ bị ngắt, giữ nguyên mọi artifact/log/checkpoint và không tính run dở dang là seed độc lập thứ tư. Hai seed mới bắt đầu fresh epoch0, không resume. Chi tiết trong JSON rerun_provenance.

Whole-image512, isotropic letterbox512×384+pad64; image bilinear/mask nearest; RGBfloat32[0,1], ImageNet normalization đúng một lần trong model; valid_pixels loại padding khỏi loss/metrics. Không patch/tile/crop/sliding window/multi-scale.

ResNet18 ImageNet1K_V1 độc lập anomaly encoder; decoder128/64/32/16/16 final Identity, Conv1×1 16→9 raw logits; 12.461.017 tham số. Không sửa source Phase6–9.

.5 unweighted mean CE trên valid pixels + .5 GT-present FG Dice1..8; BG excluded, Good Dice graph-connected0; không class weights/balanced CE/focal/Tversky. AdamW encoder3e-5, decoder/head3e-4, wd.01; B1 FP32; BN running stats frozen; không scheduler/AMP/FP16/TF32. Đúng100 epoch/seed, không early stopping hoặc search.

Seed1337/2026 được áp dụng vào fresh decoder/head và Python/NumPy/Torch CPU/CUDA RNG, TRAIN shuffle/augmentation. Encoder pretrained giữ cùng ImageNet weights. Cùng augmentation distributions/config như Phase9, chỉ seed thay đổi; tensor VALIDATION không đổi. Không warm-start từ Phase9/6/8 hoặc seed khác. Seed42 chỉ dùng evidence đã có, không chạy lại training/evaluation.

BEST chọn độc lập trong mỗi run theo VAL macro FG Dice→FG F1→lower loss; tie giữ epoch đầu. Epoch0 monitoring only. Không dùng TEST/visual/Good thresholds hoặc chọn seed để thay rule.

## 3. Kết quả riêng từng seed

| Seed | Evidence | BEST epoch | FINAL epoch | BEST Dice | FINAL Dice | BEST IoU | BEST micro Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | IMMUTABLE Phase9; NOT rerun | 100 | 100 | 0.722614344 | 0.722614344 | 0.596344533 | 0.824906848 |
| 1337 | NEW fresh independent replication | 100 | 100 | 0.678756243 | 0.678756243 | 0.555064178 | 0.806238856 |
| 2026 | NEW fresh independent replication | 99 | 100 | 0.685762103 | 0.680112410 | 0.550000096 | 0.796891953 |

## 4. Ba seed — aggregate mean/std/min/max

SD là **population descriptive SD, ddof0** trên các quan sát đã có, không phải confidence interval hoặc kiểm định ý nghĩa thống kê. Null/undefined không thay bằng0; n_defined được ghi. Chỉ ba run trên cùng validation set: không suy ra ổn định toàn bộ phân phối seed hoặc generalization.

### BEST

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| macro_foreground_dice | 0.722614344 | 0.678756243 | 0.685762103 | 0.695710896 | 0.019237414 | 0.678756243 | 0.722614344 | 3 |
| macro_foreground_iou | 0.596344533 | 0.555064178 | 0.550000096 | 0.567136269 | 0.020756577 | 0.550000096 | 0.596344533 | 3 |
| macro_foreground_precision | 0.758356213 | 0.731562763 | 0.760509352 | 0.750142776 | 0.013167426 | 0.731562763 | 0.760509352 | 3 |
| macro_foreground_recall | 0.719766676 | 0.676219345 | 0.671475112 | 0.689153711 | 0.021733111 | 0.671475112 | 0.719766676 | 3 |
| macro_foreground_f1 | 0.722614344 | 0.678756243 | 0.685762103 | 0.695710896 | 0.019237414 | 0.678756243 | 0.722614344 | 3 |
| micro_foreground_dice | 0.824906848 | 0.806238856 | 0.796891953 | 0.809345886 | 0.011646138 | 0.796891953 | 0.824906848 | 3 |
| micro_foreground_iou | 0.701992728 | 0.675377030 | 0.662361087 | 0.679910282 | 0.016494030 | 0.662361087 | 0.701992728 | 3 |

### FINAL

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| macro_foreground_dice | 0.722614344 | 0.678756243 | 0.680112410 | 0.693827666 | 0.020362783 | 0.678756243 | 0.722614344 | 3 |
| macro_foreground_iou | 0.596344533 | 0.555064178 | 0.547563988 | 0.566324233 | 0.021447253 | 0.547563988 | 0.596344533 | 3 |
| macro_foreground_precision | 0.758356213 | 0.731562763 | 0.765199912 | 0.751706296 | 0.014515061 | 0.731562763 | 0.765199912 | 3 |
| macro_foreground_recall | 0.719766676 | 0.676219345 | 0.647968890 | 0.681318304 | 0.029532243 | 0.647968890 | 0.719766676 | 3 |
| macro_foreground_f1 | 0.722614344 | 0.678756243 | 0.680112410 | 0.693827666 | 0.020362783 | 0.678756243 | 0.722614344 | 3 |
| micro_foreground_dice | 0.824906848 | 0.806238856 | 0.803324980 | 0.811490228 | 0.009561274 | 0.803324980 | 0.824906848 | 3 |
| micro_foreground_iou | 0.701992728 | 0.675377030 | 0.671297525 | 0.682889095 | 0.013610589 | 0.671297525 | 0.701992728 | 3 |

## 5. Per-class stability — đầy đủ, không chọn lớp tốt

BEST và FINAL đều có P/R/F1/Dice/IoU/TP/FP/FN/support/predicted pixels. Tất cả seed dùng cùng native512 valid raster; không so raw counts với raster256.

### BEST

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| broken_or_loose_yarn / precision | 0.542234332 | 0.334272300 | 0.263358779 | 0.379955137 | 0.118344370 | 0.263358779 | 0.542234332 | 3 |
| broken_or_loose_yarn / recall | 0.618012422 | 0.552795031 | 0.642857143 | 0.604554865 | 0.037979164 | 0.552795031 | 0.642857143 | 3 |
| broken_or_loose_yarn / f1 | 0.577648766 | 0.416617905 | 0.373646209 | 0.455970960 | 0.087809483 | 0.373646209 | 0.577648766 | 3 |
| broken_or_loose_yarn / dice | 0.577648766 | 0.416617905 | 0.373646209 | 0.455970960 | 0.087809483 | 0.373646209 | 0.577648766 | 3 |
| broken_or_loose_yarn / iou | 0.406122449 | 0.263118995 | 0.229744728 | 0.299662057 | 0.076501946 | 0.229744728 | 0.406122449 | 3 |
| broken_or_loose_yarn / tp | 398 | 356 | 414 | 389.333333333 | 24.458581770 | 356 | 414 | 3 |
| broken_or_loose_yarn / fp | 336 | 709 | 1158 | 734.333333333 | 336.057865388 | 336 | 1158 | 3 |
| broken_or_loose_yarn / fn | 246 | 288 | 230 | 254.666666667 | 24.458581770 | 230 | 288 | 3 |
| broken_or_loose_yarn / support | 644 | 644 | 644 | 644.000000000 | 0.000000000 | 644 | 644 | 3 |
| broken_or_loose_yarn / predicted_pixels | 734 | 1065 | 1572 | 1123.666666667 | 344.617984957 | 734 | 1572 | 3 |
| crease_or_pressure_line / precision | 0.622563073 | 0.828385523 | 0.924075276 | 0.791674624 | 0.125799231 | 0.622563073 | 0.924075276 | 3 |
| crease_or_pressure_line / recall | 0.942491319 | 0.884114583 | 0.618055556 | 0.814887153 | 0.141206631 | 0.618055556 | 0.942491319 | 3 |
| crease_or_pressure_line / f1 | 0.749827348 | 0.855343271 | 0.740702211 | 0.781957610 | 0.052025048 | 0.740702211 | 0.855343271 | 3 |
| crease_or_pressure_line / dice | 0.749827348 | 0.855343271 | 0.740702211 | 0.781957610 | 0.052025048 | 0.740702211 | 0.855343271 | 3 |
| crease_or_pressure_line / iou | 0.599779036 | 0.747248716 | 0.588186700 | 0.645071484 | 0.072405044 | 0.588186700 | 0.747248716 | 3 |
| crease_or_pressure_line / tp | 4343 | 4074 | 2848 | 3755.000000000 | 650.680156964 | 2848 | 4343 | 3 |
| crease_or_pressure_line / fp | 2633 | 844 | 234 | 1237.000000000 | 1018.049442152 | 234 | 2633 | 3 |
| crease_or_pressure_line / fn | 265 | 534 | 1760 | 853.000000000 | 650.680156964 | 265 | 1760 | 3 |
| crease_or_pressure_line / support | 4608 | 4608 | 4608 | 4608.000000000 | 0.000000000 | 4608 | 4608 | 3 |
| crease_or_pressure_line / predicted_pixels | 6976 | 4918 | 3082 | 4992.000000000 | 1590.579768512 | 3082 | 6976 | 3 |
| foreign_fiber / precision | 0.491954023 | 0.371034483 | 0.725490196 | 0.529492901 | 0.147120333 | 0.371034483 | 0.725490196 | 3 |
| foreign_fiber / recall | 0.338607595 | 0.425632911 | 0.409810127 | 0.391350211 | 0.037849948 | 0.338607595 | 0.425632911 | 3 |
| foreign_fiber / f1 | 0.401124649 | 0.396462786 | 0.523761375 | 0.440449603 | 0.058941054 | 0.396462786 | 0.523761375 | 3 |
| foreign_fiber / dice | 0.401124649 | 0.396462786 | 0.523761375 | 0.440449603 | 0.058941054 | 0.396462786 | 0.523761375 | 3 |
| foreign_fiber / iou | 0.250879250 | 0.247242647 | 0.354794521 | 0.284305472 | 0.049865390 | 0.247242647 | 0.354794521 | 3 |
| foreign_fiber / tp | 214 | 269 | 259 | 247.333333333 | 23.921166824 | 214 | 269 | 3 |
| foreign_fiber / fp | 221 | 456 | 98 | 258.333333333 | 148.517862749 | 98 | 456 | 3 |
| foreign_fiber / fn | 418 | 363 | 373 | 384.666666667 | 23.921166824 | 363 | 418 | 3 |
| foreign_fiber / support | 632 | 632 | 632 | 632.000000000 | 0.000000000 | 632 | 632 | 3 |
| foreign_fiber / predicted_pixels | 435 | 725 | 357 | 505.666666667 | 158.327368309 | 357 | 725 | 3 |
| hole_or_cut / precision | 0.842896175 | 0.821396598 | 0.714944295 | 0.793079023 | 0.055942439 | 0.714944295 | 0.842896175 | 3 |
| hole_or_cut / recall | 0.977296727 | 0.968848997 | 0.982576558 | 0.976240760 | 0.005653776 | 0.968848997 | 0.982576558 | 3 |
| hole_or_cut / f1 | 0.905134474 | 0.889050388 | 0.827662886 | 0.873949249 | 0.033381582 | 0.827662886 | 0.905134474 | 3 |
| hole_or_cut / dice | 0.905134474 | 0.889050388 | 0.827662886 | 0.873949249 | 0.033381582 | 0.827662886 | 0.905134474 | 3 |
| hole_or_cut / iou | 0.826708352 | 0.800261666 | 0.705993930 | 0.777654649 | 0.051809271 | 0.705993930 | 0.826708352 | 3 |
| hole_or_cut / tp | 1851 | 1835 | 1861 | 1849.000000000 | 10.708252269 | 1835 | 1861 | 3 |
| hole_or_cut / fp | 345 | 399 | 742 | 495.333333333 | 175.807344051 | 345 | 742 | 3 |
| hole_or_cut / fn | 43 | 59 | 33 | 45.000000000 | 10.708252269 | 33 | 59 | 3 |
| hole_or_cut / support | 1894 | 1894 | 1894 | 1894.000000000 | 0.000000000 | 1894 | 1894 | 3 |
| hole_or_cut / predicted_pixels | 2196 | 2234 | 2603 | 2344.333333333 | 183.561675981 | 2196 | 2603 | 3 |
| missing_structure_or_loop / precision | 0.944580777 | 0.969322118 | 0.912080825 | 0.941994573 | 0.023440104 | 0.912080825 | 0.969322118 | 3 |
| missing_structure_or_loop / recall | 0.856957328 | 0.726901670 | 0.787198516 | 0.790352505 | 0.053141819 | 0.726901670 | 0.856957328 | 3 |
| missing_structure_or_loop / f1 | 0.898638132 | 0.830788804 | 0.845050787 | 0.858159241 | 0.029209091 | 0.830788804 | 0.898638132 | 3 |
| missing_structure_or_loop / dice | 0.898638132 | 0.830788804 | 0.845050787 | 0.858159241 | 0.029209091 | 0.830788804 | 0.898638132 | 3 |
| missing_structure_or_loop / iou | 0.815933581 | 0.710554951 | 0.731677875 | 0.752722136 | 0.045521494 | 0.710554951 | 0.815933581 | 3 |
| missing_structure_or_loop / tp | 4619 | 3918 | 4243 | 4260.000000000 | 286.434402031 | 3918 | 4619 | 3 |
| missing_structure_or_loop / fp | 271 | 124 | 409 | 268.000000000 | 116.370099252 | 124 | 409 | 3 |
| missing_structure_or_loop / fn | 771 | 1472 | 1147 | 1130.000000000 | 286.434402031 | 771 | 1472 | 3 |
| missing_structure_or_loop / support | 5390 | 5390 | 5390 | 5390.000000000 | 0.000000000 | 5390 | 5390 | 3 |
| missing_structure_or_loop / predicted_pixels | 4890 | 4042 | 4652 | 4528.000000000 | 357.125561486 | 4042 | 4890 | 3 |
| scratch_or_abrasion / precision | 0.927856767 | 0.898073836 | 0.827956989 | 0.884629197 | 0.041877282 | 0.827956989 | 0.927856767 | 3 |
| scratch_or_abrasion / recall | 0.479325354 | 0.304406964 | 0.481773667 | 0.421835328 | 0.083040408 | 0.304406964 | 0.481773667 | 3 |
| scratch_or_abrasion / f1 | 0.632107623 | 0.454693214 | 0.609114359 | 0.565305066 | 0.078775668 | 0.454693214 | 0.632107623 | 3 |
| scratch_or_abrasion / dice | 0.632107623 | 0.454693214 | 0.609114359 | 0.565305066 | 0.078775668 | 0.454693214 | 0.632107623 | 3 |
| scratch_or_abrasion / iou | 0.462103331 | 0.294241388 | 0.437932740 | 0.398092486 | 0.074093825 | 0.294241388 | 0.462103331 | 3 |
| scratch_or_abrasion / tp | 1762 | 1119 | 1771 | 1550.666666667 | 305.256540561 | 1119 | 1771 | 3 |
| scratch_or_abrasion / fp | 137 | 127 | 368 | 210.666666667 | 111.326347086 | 127 | 368 | 3 |
| scratch_or_abrasion / fn | 1914 | 2557 | 1905 | 2125.333333333 | 305.256540561 | 1905 | 2557 | 3 |
| scratch_or_abrasion / support | 3676 | 3676 | 3676 | 3676.000000000 | 0.000000000 | 3676 | 3676 | 3 |
| scratch_or_abrasion / predicted_pixels | 1899 | 1246 | 2139 | 1761.333333333 | 377.338339189 | 1246 | 2139 | 3 |
| stain_or_oil / precision | 0.702142364 | 0.634442027 | 0.727959698 | 0.688181363 | 0.039434087 | 0.634442027 | 0.727959698 | 3 |
| stain_or_oil / recall | 0.622167789 | 0.624923454 | 0.530924679 | 0.592671974 | 0.043676422 | 0.530924679 | 0.624923454 | 3 |
| stain_or_oil / f1 | 0.659740260 | 0.629646768 | 0.614022663 | 0.634469897 | 0.018973167 | 0.614022663 | 0.659740260 | 3 |
| stain_or_oil / dice | 0.659740260 | 0.629646768 | 0.614022663 | 0.634469897 | 0.018973167 | 0.614022663 | 0.659740260 | 3 |
| stain_or_oil / iou | 0.492248062 | 0.459477713 | 0.443025038 | 0.464916938 | 0.020459967 | 0.443025038 | 0.492248062 | 3 |
| stain_or_oil / tp | 2032 | 2041 | 1734 | 1935.666666667 | 142.647194933 | 1734 | 2041 | 3 |
| stain_or_oil / fp | 862 | 1176 | 648 | 895.333333333 | 216.839930722 | 648 | 1176 | 3 |
| stain_or_oil / fn | 1234 | 1225 | 1532 | 1330.333333333 | 142.647194933 | 1225 | 1532 | 3 |
| stain_or_oil / support | 3266 | 3266 | 3266 | 3266.000000000 | 0.000000000 | 3266 | 3266 | 3 |
| stain_or_oil / predicted_pixels | 2894 | 3217 | 2382 | 2831.000000000 | 343.785786016 | 2382 | 3217 | 3 |
| texture_distortion / precision | 0.992622195 | 0.995575221 | 0.988208756 | 0.992135391 | 0.003026983 | 0.988208756 | 0.995575221 | 3 |
| texture_distortion / recall | 0.923274876 | 0.922131148 | 0.918604651 | 0.921336892 | 0.001987609 | 0.918604651 | 0.923274876 | 3 |
| texture_distortion / f1 | 0.956693497 | 0.957446809 | 0.952136330 | 0.955425545 | 0.002346071 | 0.952136330 | 0.957446809 | 3 |
| texture_distortion / dice | 0.956693497 | 0.957446809 | 0.952136330 | 0.955425545 | 0.002346071 | 0.952136330 | 0.957446809 | 3 |
| texture_distortion / iou | 0.916982204 | 0.918367347 | 0.908645234 | 0.914664928 | 0.004293964 | 0.908645234 | 0.918367347 | 3 |
| texture_distortion / tp | 9687 | 9675 | 9638 | 9666.666666667 | 20.853989759 | 9638 | 9687 | 3 |
| texture_distortion / fp | 72 | 43 | 115 | 76.666666667 | 29.578520735 | 43 | 115 | 3 |
| texture_distortion / fn | 805 | 817 | 854 | 825.333333333 | 20.853989759 | 805 | 854 | 3 |
| texture_distortion / support | 10492 | 10492 | 10492 | 10492.000000000 | 0.000000000 | 10492 | 10492 | 3 |
| texture_distortion / predicted_pixels | 9759 | 9718 | 9753 | 9743.333333333 | 18.080068830 | 9718 | 9759 | 3 |

### FINAL

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| broken_or_loose_yarn / precision | 0.542234332 | 0.334272300 | 0.334777898 | 0.403761510 | 0.097915289 | 0.334272300 | 0.542234332 | 3 |
| broken_or_loose_yarn / recall | 0.618012422 | 0.552795031 | 0.479813665 | 0.550207039 | 0.056449077 | 0.479813665 | 0.618012422 | 3 |
| broken_or_loose_yarn / f1 | 0.577648766 | 0.416617905 | 0.394384174 | 0.462883615 | 0.081657270 | 0.394384174 | 0.577648766 | 3 |
| broken_or_loose_yarn / dice | 0.577648766 | 0.416617905 | 0.394384174 | 0.462883615 | 0.081657270 | 0.394384174 | 0.577648766 | 3 |
| broken_or_loose_yarn / iou | 0.406122449 | 0.263118995 | 0.245627981 | 0.304956475 | 0.071890656 | 0.245627981 | 0.406122449 | 3 |
| broken_or_loose_yarn / tp | 398 | 356 | 309 | 354.333333333 | 36.353205575 | 309 | 398 | 3 |
| broken_or_loose_yarn / fp | 336 | 709 | 614 | 553.000000000 | 158.267705697 | 336 | 709 | 3 |
| broken_or_loose_yarn / fn | 246 | 288 | 335 | 289.666666667 | 36.353205575 | 246 | 335 | 3 |
| broken_or_loose_yarn / support | 644 | 644 | 644 | 644.000000000 | 0.000000000 | 644 | 644 | 3 |
| broken_or_loose_yarn / predicted_pixels | 734 | 1065 | 923 | 907.333333333 | 135.583512600 | 734 | 1065 | 3 |
| crease_or_pressure_line / precision | 0.622563073 | 0.828385523 | 0.800000000 | 0.750316199 | 0.091075354 | 0.622563073 | 0.828385523 | 3 |
| crease_or_pressure_line / recall | 0.942491319 | 0.884114583 | 0.917534722 | 0.914713542 | 0.023915548 | 0.884114583 | 0.942491319 | 3 |
| crease_or_pressure_line / f1 | 0.749827348 | 0.855343271 | 0.854745780 | 0.819972133 | 0.049600453 | 0.749827348 | 0.855343271 | 3 |
| crease_or_pressure_line / dice | 0.749827348 | 0.855343271 | 0.854745780 | 0.819972133 | 0.049600453 | 0.749827348 | 0.855343271 | 3 |
| crease_or_pressure_line / iou | 0.599779036 | 0.747248716 | 0.746337158 | 0.697788303 | 0.069304017 | 0.599779036 | 0.747248716 | 3 |
| crease_or_pressure_line / tp | 4343 | 4074 | 4228 | 4215.000000000 | 110.202843279 | 4074 | 4343 | 3 |
| crease_or_pressure_line / fp | 2633 | 844 | 1057 | 1511.333333333 | 797.890691483 | 844 | 2633 | 3 |
| crease_or_pressure_line / fn | 265 | 534 | 380 | 393.000000000 | 110.202843279 | 265 | 534 | 3 |
| crease_or_pressure_line / support | 4608 | 4608 | 4608 | 4608.000000000 | 0.000000000 | 4608 | 4608 | 3 |
| crease_or_pressure_line / predicted_pixels | 6976 | 4918 | 5285 | 5726.333333333 | 896.259758974 | 4918 | 6976 | 3 |
| foreign_fiber / precision | 0.491954023 | 0.371034483 | 0.588082902 | 0.483690469 | 0.088802097 | 0.371034483 | 0.588082902 | 3 |
| foreign_fiber / recall | 0.338607595 | 0.425632911 | 0.359177215 | 0.374472574 | 0.037137694 | 0.338607595 | 0.425632911 | 3 |
| foreign_fiber / f1 | 0.401124649 | 0.396462786 | 0.445972495 | 0.414519976 | 0.022321573 | 0.396462786 | 0.445972495 | 3 |
| foreign_fiber / dice | 0.401124649 | 0.396462786 | 0.445972495 | 0.414519976 | 0.022321573 | 0.396462786 | 0.445972495 | 3 |
| foreign_fiber / iou | 0.250879250 | 0.247242647 | 0.286978508 | 0.261700135 | 0.017936059 | 0.247242647 | 0.286978508 | 3 |
| foreign_fiber / tp | 214 | 269 | 227 | 236.666666667 | 23.471022323 | 214 | 269 | 3 |
| foreign_fiber / fp | 221 | 456 | 159 | 278.666666667 | 127.922719726 | 159 | 456 | 3 |
| foreign_fiber / fn | 418 | 363 | 405 | 395.333333333 | 23.471022323 | 363 | 418 | 3 |
| foreign_fiber / support | 632 | 632 | 632 | 632.000000000 | 0.000000000 | 632 | 632 | 3 |
| foreign_fiber / predicted_pixels | 435 | 725 | 386 | 515.333333333 | 149.600207962 | 386 | 725 | 3 |
| hole_or_cut / precision | 0.842896175 | 0.821396598 | 0.762904637 | 0.809065803 | 0.033800374 | 0.762904637 | 0.842896175 | 3 |
| hole_or_cut / recall | 0.977296727 | 0.968848997 | 0.920802534 | 0.955649419 | 0.024880649 | 0.920802534 | 0.977296727 | 3 |
| hole_or_cut / f1 | 0.905134474 | 0.889050388 | 0.834449761 | 0.876211541 | 0.030251272 | 0.834449761 | 0.905134474 | 3 |
| hole_or_cut / dice | 0.905134474 | 0.889050388 | 0.834449761 | 0.876211541 | 0.030251272 | 0.834449761 | 0.905134474 | 3 |
| hole_or_cut / iou | 0.826708352 | 0.800261666 | 0.715927750 | 0.780965923 | 0.047239318 | 0.715927750 | 0.826708352 | 3 |
| hole_or_cut / tp | 1851 | 1835 | 1744 | 1810.000000000 | 47.123950033 | 1744 | 1851 | 3 |
| hole_or_cut / fp | 345 | 399 | 542 | 428.666666667 | 83.115715856 | 345 | 542 | 3 |
| hole_or_cut / fn | 43 | 59 | 150 | 84.000000000 | 47.123950033 | 43 | 150 | 3 |
| hole_or_cut / support | 1894 | 1894 | 1894 | 1894.000000000 | 0.000000000 | 1894 | 1894 | 3 |
| hole_or_cut / predicted_pixels | 2196 | 2234 | 2286 | 2238.666666667 | 36.890227553 | 2196 | 2286 | 3 |
| missing_structure_or_loop / precision | 0.944580777 | 0.969322118 | 0.953494282 | 0.955799059 | 0.010231242 | 0.944580777 | 0.969322118 | 3 |
| missing_structure_or_loop / recall | 0.856957328 | 0.726901670 | 0.696103896 | 0.759987631 | 0.069711153 | 0.696103896 | 0.856957328 | 3 |
| missing_structure_or_loop / f1 | 0.898638132 | 0.830788804 | 0.804718499 | 0.844715145 | 0.039586880 | 0.804718499 | 0.898638132 | 3 |
| missing_structure_or_loop / dice | 0.898638132 | 0.830788804 | 0.804718499 | 0.844715145 | 0.039586880 | 0.804718499 | 0.898638132 | 3 |
| missing_structure_or_loop / iou | 0.815933581 | 0.710554951 | 0.673246008 | 0.733244846 | 0.060421075 | 0.673246008 | 0.815933581 | 3 |
| missing_structure_or_loop / tp | 4619 | 3918 | 3752 | 4096.333333333 | 375.743115558 | 3752 | 4619 | 3 |
| missing_structure_or_loop / fp | 271 | 124 | 183 | 192.666666667 | 60.400515082 | 124 | 271 | 3 |
| missing_structure_or_loop / fn | 771 | 1472 | 1638 | 1293.666666667 | 375.743115558 | 771 | 1638 | 3 |
| missing_structure_or_loop / support | 5390 | 5390 | 5390 | 5390.000000000 | 0.000000000 | 5390 | 5390 | 3 |
| missing_structure_or_loop / predicted_pixels | 4890 | 4042 | 3935 | 4289.000000000 | 427.210330712 | 3935 | 4890 | 3 |
| scratch_or_abrasion / precision | 0.927856767 | 0.898073836 | 0.940936864 | 0.922289156 | 0.017936155 | 0.898073836 | 0.940936864 | 3 |
| scratch_or_abrasion / recall | 0.479325354 | 0.304406964 | 0.377040261 | 0.386924193 | 0.071751329 | 0.304406964 | 0.479325354 | 3 |
| scratch_or_abrasion / f1 | 0.632107623 | 0.454693214 | 0.538356963 | 0.541719267 | 0.072468140 | 0.454693214 | 0.632107623 | 3 |
| scratch_or_abrasion / dice | 0.632107623 | 0.454693214 | 0.538356963 | 0.541719267 | 0.072468140 | 0.454693214 | 0.632107623 | 3 |
| scratch_or_abrasion / iou | 0.462103331 | 0.294241388 | 0.368323146 | 0.374889289 | 0.068686455 | 0.294241388 | 0.462103331 | 3 |
| scratch_or_abrasion / tp | 1762 | 1119 | 1386 | 1422.333333333 | 263.757885611 | 1119 | 1762 | 3 |
| scratch_or_abrasion / fp | 137 | 127 | 87 | 117.000000000 | 21.602468995 | 87 | 137 | 3 |
| scratch_or_abrasion / fn | 1914 | 2557 | 2290 | 2253.666666667 | 263.757885611 | 1914 | 2557 | 3 |
| scratch_or_abrasion / support | 3676 | 3676 | 3676 | 3676.000000000 | 0.000000000 | 3676 | 3676 | 3 |
| scratch_or_abrasion / predicted_pixels | 1899 | 1246 | 1473 | 1539.333333333 | 270.681034101 | 1246 | 1899 | 3 |
| stain_or_oil / precision | 0.702142364 | 0.634442027 | 0.747892074 | 0.694825488 | 0.046603868 | 0.634442027 | 0.747892074 | 3 |
| stain_or_oil / recall | 0.622167789 | 0.624923454 | 0.543172076 | 0.596754440 | 0.037905151 | 0.543172076 | 0.624923454 | 3 |
| stain_or_oil / f1 | 0.659740260 | 0.629646768 | 0.629301171 | 0.639562733 | 0.014268364 | 0.629301171 | 0.659740260 | 3 |
| stain_or_oil / dice | 0.659740260 | 0.629646768 | 0.629301171 | 0.639562733 | 0.014268364 | 0.629301171 | 0.659740260 | 3 |
| stain_or_oil / iou | 0.492248062 | 0.459477713 | 0.459109731 | 0.470278502 | 0.015535551 | 0.459109731 | 0.492248062 | 3 |
| stain_or_oil / tp | 2032 | 2041 | 1774 | 1949.000000000 | 123.798222927 | 1774 | 2041 | 3 |
| stain_or_oil / fp | 862 | 1176 | 598 | 878.666666667 | 236.261625228 | 598 | 1176 | 3 |
| stain_or_oil / fn | 1234 | 1225 | 1492 | 1317.000000000 | 123.798222927 | 1225 | 1492 | 3 |
| stain_or_oil / support | 3266 | 3266 | 3266 | 3266.000000000 | 0.000000000 | 3266 | 3266 | 3 |
| stain_or_oil / predicted_pixels | 2894 | 3217 | 2372 | 2827.666666667 | 348.143967666 | 2372 | 3217 | 3 |
| texture_distortion / precision | 0.992622195 | 0.995575221 | 0.993510638 | 0.993902685 | 0.001237030 | 0.992622195 | 0.995575221 | 3 |
| texture_distortion / recall | 0.923274876 | 0.922131148 | 0.890106748 | 0.911837591 | 0.015373119 | 0.890106748 | 0.923274876 | 3 |
| texture_distortion / f1 | 0.956693497 | 0.957446809 | 0.938970440 | 0.951036915 | 0.008537827 | 0.938970440 | 0.957446809 | 3 |
| texture_distortion / dice | 0.956693497 | 0.957446809 | 0.938970440 | 0.951036915 | 0.008537827 | 0.938970440 | 0.957446809 | 3 |
| texture_distortion / iou | 0.916982204 | 0.918367347 | 0.884961622 | 0.906770391 | 0.015431493 | 0.884961622 | 0.918367347 | 3 |
| texture_distortion / tp | 9687 | 9675 | 9339 | 9567.000000000 | 161.294761229 | 9339 | 9687 | 3 |
| texture_distortion / fp | 72 | 43 | 61 | 58.666666667 | 11.953614051 | 43 | 72 | 3 |
| texture_distortion / fn | 805 | 817 | 1153 | 925.000000000 | 161.294761229 | 805 | 1153 | 3 |
| texture_distortion / support | 10492 | 10492 | 10492 | 10492.000000000 | 0.000000000 | 10492 | 10492 | 3 |
| texture_distortion / predicted_pixels | 9759 | 9718 | 9400 | 9625.666666667 | 160.445906426 | 9400 | 9759 | 3 |

## 6. Yarn/Foreign và class coverage

Phase9 seed42 reference: Yarn Dice.577648766/Recall.618012422/Precision.542234332; Foreign Dice.401124649/Recall.338607595/Precision.491954023. Không yêu cầu exact equality, không đặt production acceptance thresholds. TP>0/Dice>0 chỉ là coverage, không chứng minh chất lượng đủ dùng.

| Seed/checkpoint | GT-supported | Recall>0 | Dice>0 | Rare classes zero |
|---|---:|---:|---:|---|
| 42 / best | 8 | 8 | 8 | none |
| 1337 / best | 8 | 8 | 8 | none |
| 2026 / best | 8 | 8 | 8 | none |
| 42 / final | 8 | 8 | 8 | none |
| 1337 / final | 8 | 8 | 8 | none |
| 2026 / final | 8 | 8 | 8 | none |

### Zero-TP recurrence trong quá trình training

Phân biệt các epoch đầu chưa học được lớp với việc quay lại zero TP SAU khi đã có TP. Đây chỉ là mô tả trajectory, không đổi checkpoint selection hoặc acceptance criteria.

| Seed/class | First TP epoch | Epochs with TP /100 | Later epochs with zero TP |
|---|---:|---:|---|
| 42 / broken_or_loose_yarn | 45 | 56 | none |
| 42 / foreign_fiber | 48 | 53 | none |
| 1337 / broken_or_loose_yarn | 32 | 69 | none |
| 1337 / foreign_fiber | 28 | 72 | [36] |
| 2026 / broken_or_loose_yarn | 21 | 80 | none |
| 2026 / foreign_fiber | 21 | 78 | [22, 23] |

## 7. Good-image stability

Raw argmax valid-pixel foreground fractions, không threshold/morphology cleanup; không đổi sang alarms/100m/SLA. Per-image 15 Good và dominant predicted class đầy đủ trong JSON/epochs cho từng seed.

### BEST

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean | 0.000016276 | 0.000021701 | 0.000001017 | 0.000012998 | 0.000008757 | 0.000001017 | 0.000021701 | 3 |
| median | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 3 |
| p95 | 0.000090027 | 0.000112406 | 0.000004578 | 0.000069004 | 0.000046463 | 0.000004578 | 0.000112406 | 3 |
| maximum | 0.000157674 | 0.000244141 | 0.000015259 | 0.000139025 | 0.000094367 | 0.000015259 | 0.000244141 | 3 |

### FINAL

| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean | 0.000016276 | 0.000021701 | 0.000008477 | 0.000015485 | 0.000005428 | 0.000008477 | 0.000021701 | 3 |
| median | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 3 |
| p95 | 0.000090027 | 0.000112406 | 0.000038147 | 0.000080193 | 0.000031103 | 0.000038147 | 0.000112406 | 3 |
| maximum | 0.000157674 | 0.000244141 | 0.000127157 | 0.000176324 | 0.000049546 | 0.000127157 | 0.000244141 | 3 |

## 8. Resources và artifacts

Hai run mới tuần tự trên RTX3050, không giữ hai model CUDA đồng thời. 100 epoch / 17.200 optimizer updates cho mỗi seed; seed42 historical không chạy lại. Memory là allocator của từng process, không suy diễn B2/B4 hoặc factory pipeline throughput.

| New seed | TRAIN+VAL seconds | Peak allocated MiB | Peak reserved MiB | Cleanup to warm baseline |
|---|---:|---:|---:|---|
| 1337 | 10368.546243000 | 507.971 | 544.000 | True |
| 2026 | 9258.737185800 | 509.966 | 550.000 | True |

- Seed42: [curves](development/mock_phase_9/20261021_resolution512_v1/curves.png), [confusion](development/mock_phase_9/20261021_resolution512_v1/confusion_matrix_validation.png), [per-class CSV](development/mock_phase_9/20261021_resolution512_v1/per_class_metrics.csv), [contact sheet](development/mock_phase_9/20261021_resolution512_v1/visualizations/contact_sheet.png).
- Seed1337: [curves](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed1337/curves.png), [confusion](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed1337/confusion_matrix_validation.png), [per-class CSV](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed1337/per_class_metrics.csv), [contact sheet](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed1337/visualizations/contact_sheet.png).
- Seed2026: [curves](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed2026/curves.png), [confusion](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed2026/confusion_matrix_validation.png), [per-class CSV](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed2026/per_class_metrics.csv), [contact sheet](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed2026/visualizations/contact_sheet.png).

Run configs, environment, every epoch TRAIN/VAL, BEST/FINAL/recovery states và SHA256 manifest được giữ riêng từng seed; mọi checkpoint mock_only/post_test_development, production_eligible=false. Không register/activate.

## 9. Software và integrity

Dedicated tests trước training:23 PASS/74.67s, gồm actual CPU training/38-VAL/save-load và eagerCUDA FP32 B1. AST test chứng minh epoch body nguyên Phase9, chỉ loader-seed guard đổi. Full historical regression sau CẢ HAI run: **2664 PASS**, 1 warning(s),1108.99s; frontend build/API/anomaly/FAISS smoke PASS.

Approved old loader/preprocessing/untrained TEST contracts only; NO Phase10 trained weights/TEST inference or quality/tuning/selection.

3284 protected files và 381 Python baseline không thay đổi, gồm Phase6–9/seed42 và ledger TEST. .venv/.venv-gpu/.venv-tensorrt pip check PASS, dependency/RECORD fingerprints không đổi. Artifact audits/selection replay/GT native512/partition membership/finite checkpoint states PASS.

Hai fabric vẫn INACTIVE, active_reference=null. Registry/FAISS/anomaly/model artifacts production/thresholds/API behavior không đổi. FP16 vẫn REJECTED không fallback. Acceptance production metrics chưa có vẫn null; release **BLOCKED BY DATA / TRAINED CANDIDATE**.

## 10. Giới hạn và trạng thái khoa học

Canonical Mock TEST đã consumed ở Phase7; KHÔNG đánh giá bất kỳ Phase10 checkpoint nào trên TEST. Không chọn best-of-three rồi báo TEST quality. Không Real_Wanek. VAL và historical TEST mỗi partition chỉ một connected lineage component: đây là kiểm tra seed stability trên Mock, không phải production-generalization evidence.

Unbiased final evidence cần holdout mới untouched hoặc incoming Wanek phù hợp, real labels/provenance và owner-approved criteria/manual approval. Không tái dùng historical/postmortem/test cũ làm fresh locked test. Không tự đặt ngưỡng production từ ba seed. Không improvement mới hoặc Phase11.

```
============================================================
MOCK MVP PHASE 10 COMPLETE
STATUS: WAITING FOR USER REVIEW

512 CONFIGURATION REPLICATION ONLY
CANONICAL MOCK TEST WAS NOT RE-EVALUATED
NO NEW MODEL IMPROVEMENT WAS INTRODUCED
============================================================
```
