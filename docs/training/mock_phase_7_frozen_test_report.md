# MOCK MVP Phase 7 — Frozen Held-out Mock TEST Evaluation

## 1. Kết luận duy nhất

**B. MOCK MVP RUNS PARTIALLY WELL ON HELD-OUT MOCK DATA**

Đã đánh giá **40/40 canonical TEST samples trong đúng một lượt** bằng Phase-6 BEST epoch 74 đã đóng băng. Kết quả headline: macro foreground Dice **0.416460**, IoU **0.299462**, Recall **0.434362**, F1 **0.416460**.

Có khả năng segmentation quan sát được ở nhiều lớp: hole/cut Dice 0.733096, texture 0.730122, missing-structure 0.624561. Tuy nhiên yarn và foreign không được dự đoán; scratch/stain/crease còn yếu. Không đủ điều kiện chọn A do thiếu lớp lớn; có foreground learning hữu ích nên không chọn C/D. Đây là diễn giải định tính từ toàn bộ evidence, **không dùng production criteria hoặc ngưỡng tự đặt**.

Phase-6 classification giữ nguyên **B. PARTIAL MOCK MVP LEARNING EVIDENCE** như đã được duyệt. Phase 7 không sửa hay thay thế kết luận lịch sử của Phase 6.

**RESEARCH / MOCK MVP ONLY.** Không phải Wanek validation, factory generalization, production acceptance hoặc release evaluation. Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; không register/activate model.

## 2. Frozen checkpoint identity

- Chỉ dùng **Phase 6 BEST — epoch 74**, không dùng FINAL epoch 100, không so sánh nhiều checkpoint trên TEST.
- Path: `docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_checkpoint.pt`.
- SHA256 trước khi load và sau đánh giá: `d3c72c8f7219642cdb8265c33eb5bb92a652ecaeb40fa587fbd48ecc22fdbfc8`.
- Architecture: `research_mock_resnet18_unet9_identity_v1`, final activation **Identity**, taxonomy 9 lớp.
- Metadata: mock_only=true, production_eligible=false, registered=false, wanek_validated=false.
- Kiến trúc/loss/thresholds/preprocessing/weights không thay đổi. Không lưu trained checkpoint mới.
- Model eval, mọi parameter requires_grad=false, gradients=None; toàn bộ weights/buffers state digest trước/sau bằng nhau:
  `af5512b5958b9f90da14017dc8d7848855f154001d8d555d8704b7504eb9bb6f`.

Các trường “test_evaluated=false” nằm trong metadata Phase-6 checkpoint là snapshot lịch sử trước Phase 7 và được giữ nguyên; trạng thái hiện tại là **TEST ĐÃ TIÊU THỤ**.

## 3. TEST dataset identity

Chỉ dùng canonical TEST của `Data/Mock_Data`:

- **40 ảnh: 20 Good / 20 NG**, mỗi fabric có 20 ảnh.
- Manifest `Data/Mock_Data/metadata/mock_supervised_manifest_v1.csv`, SHA256 `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.
- Split `Data/Mock_Data/metadata/mock_split_v1.json`, SHA256 `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.
- 8 foreground classes đều có GT support. Số ảnh NG theo class: yarn 2, crease 2, foreign 2, hole 4, missing 2, scratch 4, stain 2, texture 2.
- Manifest/split khớp Phase 6. Không resplit, đổi nhãn, sửa mask hoặc dùng Real_Wanek_Data cho model evaluation.
- Đường đánh giá canonical không chạy TRAIN/VALIDATION hoặc fitting/tuning. So sánh validation dùng payload đã lưu trong metadata BEST, không chạy lại validation.
- TEST gồm **một connected lineage component**, tương tự validation chỉ một component; không phải evidence source/lot/camera-disjoint hay independent production generalization.
- `sample_order` trong [test_metrics.json](development/mock_phase_7/20261020_frozen_mock_test_v1/test_metrics.json) liệt kê đủ 40 IDs canonical, không trùng/missing.

## 4. Exactly-once và evaluation contract

Ledger [test_consumption_v1.json](development/mock_phase_7/test_consumption_v1.json) được tạo exclusive trước lượt forward canonical đầu tiên, lúc **20/10/2026 21:42:05 (Asia/Bangkok)**. Không được xóa/reset. Nếu chạy lại CLI, ledger làm chương trình từ chối; thất bại giữa chừng cũng không cho automatic repeat.

- Chỉ một pass 40 samples, batch 1, eager CUDA FP32.
- `model.eval()` + `torch.no_grad()`; kiểm tra eval/no-gradient trước và sau forward; không optimizer/scheduler/loss trong đường evaluation.
- Không backward, checkpoint selection, fine-tuning, recalibration, test-time adaptation hoặc threshold search.
- RGB float32 [0,1], isotropic letterbox 256×256, image bilinear, mask nearest, ImageNet mean/std đúng một lần trong model.
- Không augmentation; giữ valid_pixels. Input/handoff hash và encoder normalization hook dùng để kiểm tra contract.
- Decision duy nhất: raw 9-class logits → argmax. Không probability threshold, morphology, connected-component filter, minimum-area filter hoặc sửa dự đoán sau xem hình.
- Kiểm tra hash source ảnh/mask/original trước/sau, invalid mask IDs/valid pixels, NaN/Inf logits, train-mode và checkpoint/manifest/split mismatch đều fail closed.
- TEST model state trước/sau giống hệt; optimizer_steps=0; không có `.pt` mới trong thư mục Phase 7.

Software tests dùng 40 **temporary fixture images** riêng, không thực hiện inference trên canonical TEST. Lượt TEST thực chỉ chạy sau khi 29 dedicated tests đã qua.

## 5. Complete aggregate TEST metrics

| Metric foreground IDs 1..8 | TEST |
| --- | ---: |
| macro_foreground_dice | 0.416460 |
| macro_foreground_iou | 0.299462 |
| macro_foreground_recall | 0.434362 |
| macro_foreground_f1 | 0.416460 |
| macro_foreground_precision | 0.643632 |
| micro_foreground_dice | 0.535627 |
| micro_foreground_iou | 0.365773 |

Metric chính là macro foreground Dice/IoU/Recall/F1, không phải pixel accuracy.

**Pixel accuracy phụ trợ:** 0.997928 trên 1,966,080 valid pixels. GT background chiếm 99.6983%; chỉ số này bị background chi phối, không chứng minh chất lượng defect detection.

Policy **giữ nguyên Phase 6**:

- Absent trong cả GT/prediction: null, không thưởng Dice=1.
- FP-only: Dice/IoU/F1=0, recall=null.
- GT present nhưng không dự đoán: Dice/IoU/F1/recall=0, precision=null.
- Yarn/foreign có GT nên **vẫn nằm trong macro Dice/F1/Recall/IoU**.
- Macro precision chỉ lấy 6 lớp có denominator xác định; các foreground macro còn lại lấy đủ 8 lớp. Precision không bị âm thầm thay null thành perfect/zero theo policy khác.
- F1 và Dice cùng công thức trong implementation này; không phải hai bằng chứng độc lập.
- Micro là **multiclass foreground micro**, nhầm class foreground tạo cả FP và FN, không gộp thành binary any-defect metric.
- Chỉ valid pixels; padding bị loại khỏi confusion và mọi metric.

## 6. Complete per-class results

GT/predicted support là pixel counts, không phải số defect instances.

| ID / class | GT pixels | Pred pixels | TP | FP | FN | Precision | Recall | F1 | Dice | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 background | 1960148 | 1961725 | 1959252 | 2473 | 896 | 0.998739 | 0.999543 | 0.999141 | 0.999141 | 0.998283 |
| 1 broken_or_loose_yarn | 90 | 0 | 0 | 0 | 90 | null | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 2 crease_or_pressure_line | 768 | 770 | 365 | 405 | 403 | 0.474026 | 0.475260 | 0.474642 | 0.474642 | 0.311168 |
| 3 foreign_fiber | 124 | 0 | 0 | 0 | 124 | null | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 4 hole_or_cut | 310 | 533 | 309 | 224 | 1 | 0.579737 | 0.996774 | 0.733096 | 0.733096 | 0.578652 |
| 5 missing_structure_or_loop | 804 | 621 | 445 | 176 | 359 | 0.716586 | 0.553483 | 0.624561 | 0.624561 | 0.454082 |
| 6 scratch_or_abrasion | 2168 | 479 | 475 | 4 | 1693 | 0.991649 | 0.219096 | 0.358897 | 0.358897 | 0.218692 |
| 7 stain_or_oil | 564 | 440 | 206 | 234 | 358 | 0.468182 | 0.365248 | 0.410359 | 0.410359 | 0.258145 |
| 8 texture_distortion | 1104 | 1512 | 955 | 557 | 149 | 0.631614 | 0.865036 | 0.730122 | 0.730122 | 0.574955 |

Các điểm phải nêu rõ:

- **Dice=0 và never predicted:** yarn/foreign. Cả 90 yarn và 124 foreign GT pixels đều thành background.
- **Recall cao nhưng precision thấp hơn nhiều:** hole recall 0.996774, precision 0.579737 (224 FP, 1 FN). Texture recall 0.865036, precision 0.631614 (557 FP).
- **Precision cao nhưng recall thấp:** scratch precision 0.991649, recall 0.219096; 1.693/2.168 GT pixels bị bỏ sót.
- Crease và stain còn nhiều FP/FN. Missing-structure tốt hơn trên TEST so với validation nhưng vẫn có 359 FN.
- Đây là pixel-level development metrics; không được đổi tên thành factory underkill/overkill, per-instance recall, unknown-defect recall hoặc lỗi/100m.

[CSV đầy đủ](development/mock_phase_7/20261020_frozen_mock_test_v1/per_class_test_metrics.csv).

## 7. Confusion matrix 9×9

Hàng=GT, cột=prediction; thứ tự taxonomy ID như bảng trên; chỉ valid pixels.

| GT \\ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1959252 | 0 | 405 | 0 | 192 | 163 | 4 | 90 | 42 |
| 1 | 90 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 403 | 0 | 365 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 124 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 1 | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 0 |
| 5 | 183 | 0 | 0 | 0 | 32 | 445 | 0 | 144 | 0 |
| 6 | 1166 | 0 | 0 | 0 | 0 | 12 | 475 | 0 | 515 |
| 7 | 358 | 0 | 0 | 0 | 0 | 0 | 0 | 206 | 0 |
| 8 | 148 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 955 |

Đáng chú ý: 1.166 scratch pixels → background và 515 → texture; missing có 144 pixel → stain, 32 → hole; crease có 403 → background và 405 background pixels → crease. Những class confusions này không bị che bởi background accuracy.

![Frozen TEST confusion](development/mock_phase_7/20261020_frozen_mock_test_v1/confusion_matrix_test.png)

## 8. Good-image TEST behavior

20 Good TEST samples. Foreground fractions dưới đây là số 0..1, **không phải phần trăm**.

| Aggregate | TEST |
| --- | ---: |
| Mean | 0.000039673 |
| Median | 0.000000000 |
| P95 | 0.000178019 |
| Maximum | 0.000467936 |

Có 5/20 Good ảnh xuất hiện foreground, tổng 39 pixel; dominant false foreground đều crease. Đây chỉ là raw any-pixel behavior của baseline; không phải một quy tắc báo alarm production hoặc false alarms/100m. Không tự đặt minimum-area/threshold để loại các pixel này.

| TEST Good sample_id | Valid pixels | Pred FG pixels | FG fraction | Dominant false foreground |
| --- | ---: | ---: | ---: | --- |
| fabric_001_2fae2357dc50eb891f13 | 49152 | 2 | 0.000040690 | crease_or_pressure_line |
| fabric_001_4372f3d06b0fa4cbab2d | 49152 | 5 | 0.000101725 | crease_or_pressure_line |
| fabric_001_56dda2f6cb86b086bb49 | 49152 | 0 | 0.000000000 | null |
| fabric_001_761a2f89dfd3edc3f363 | 49152 | 0 | 0.000000000 | null |
| fabric_001_784afd2ec7e83afba5d0 | 49152 | 0 | 0.000000000 | null |
| fabric_001_8cdea62b7f3637fae1a8 | 49152 | 1 | 0.000020345 | crease_or_pressure_line |
| fabric_001_a7cd1a4e7d822715523e | 49152 | 0 | 0.000000000 | null |
| fabric_001_abcf2c3ce8400df5d398 | 49152 | 8 | 0.000162760 | crease_or_pressure_line |
| fabric_001_ac3de2ea39464a8586dd | 49152 | 0 | 0.000000000 | null |
| fabric_001_e3da57510f7c30e71947 | 49152 | 23 | 0.000467936 | crease_or_pressure_line |
| fabric_002_0b311a90f2b0cd52b650 | 49152 | 0 | 0.000000000 | null |
| fabric_002_1e098101b2e7b053590f | 49152 | 0 | 0.000000000 | null |
| fabric_002_3e62d1893b034ad6586e | 49152 | 0 | 0.000000000 | null |
| fabric_002_5378fd8105a320171e70 | 49152 | 0 | 0.000000000 | null |
| fabric_002_6ad9ed06631e06cb66a6 | 49152 | 0 | 0.000000000 | null |
| fabric_002_6f39e1399cc3f476c779 | 49152 | 0 | 0.000000000 | null |
| fabric_002_7092fb7fcecaa4ef84c4 | 49152 | 0 | 0.000000000 | null |
| fabric_002_7f39b8a4dfeb5654df6f | 49152 | 0 | 0.000000000 | null |
| fabric_002_c25453f85bb458cdde23 | 49152 | 0 | 0.000000000 | null |
| fabric_002_d6caa00e5263b21b7227 | 49152 | 0 | 0.000000000 | null |

P95 mô tả trên 20 ảnh, không phải SLA. Không có production false-alarm threshold.

## 9. Collapse analysis

- Predicted histogram IDs 0..8: `[1961725,0,770,0,533,621,479,440,1512]`.
- Foreground classes predicted: **6**, IDs **2,4,5,6,7,8**.
- GT-present foreground classes: **8**, IDs 1..8.
- Recall>0 classes: **6**, IDs 2,4,5,6,7,8.
- Dice>0 classes: **6**, cùng IDs.
- Flag: **PARTIAL_CLASS_COLLAPSE**. Không all-background, không single-foreground-class collapse.

Định nghĩa giống Phase 6: cờ dựa trên coverage/recovered classes, không có tỷ lệ thống trị hoặc ngưỡng mới. Hai lớp không phục hồi không bị bỏ khỏi metric headline.

## 10. Phase-6 BEST validation vs Phase-7 TEST

Chỉ mô tả, không fit/tune hoặc tính statistical significance. Validation được dùng để chọn BEST qua 100 epoch, còn TEST có class/pixel support khác; không coi chênh lệch là ước lượng production generalization.

| Aggregate | Validation BEST | Frozen TEST | TEST − VAL |
| --- | ---: | ---: | ---: |
| macro_foreground_dice | 0.433460 | 0.416460 | -0.017000 |
| macro_foreground_iou | 0.316935 | 0.299462 | -0.017473 |
| macro_foreground_recall | 0.409463 | 0.434362 | 0.024899 |
| macro_foreground_precision | 0.757804 | 0.643632 | -0.114171 |
| macro_foreground_f1 | 0.433460 | 0.416460 | -0.017000 |
| micro_foreground_dice | 0.635199 | 0.535627 | -0.099572 |
| micro_foreground_iou | 0.465415 | 0.365773 | -0.099642 |

| ID / class | Dice VAL | Dice TEST | Δ Dice | Recall VAL | Recall TEST | Δ Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 background | 0.998921 | 0.999141 | 0.000220 | 0.999557 | 0.999543 | -0.000014 |
| 1 broken_or_loose_yarn | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 2 crease_or_pressure_line | 0.596962 | 0.474642 | -0.122319 | 0.579861 | 0.475260 | -0.104601 |
| 3 foreign_fiber | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 4 hole_or_cut | 0.630042 | 0.733096 | 0.103054 | 0.972103 | 0.996774 | 0.024671 |
| 5 missing_structure_or_loop | 0.446448 | 0.624561 | 0.178114 | 0.311852 | 0.553483 | 0.241631 |
| 6 scratch_or_abrasion | 0.503401 | 0.358897 | -0.144504 | 0.343299 | 0.219096 | -0.124203 |
| 7 stain_or_oil | 0.434405 | 0.410359 | -0.024046 | 0.303398 | 0.365248 | 0.061850 |
| 8 texture_distortion | 0.856423 | 0.730122 | -0.126301 | 0.765191 | 0.865036 | 0.099845 |

| Good FG fraction | Validation (15 Good) | TEST (20 Good) | TEST − VAL |
| --- | ---: | ---: | ---: |
| mean | 0.000136990 | 0.000039673 | -0.000097317 |
| median | 0.000000000 | 0.000000000 | 0.000000000 |
| p95 | 0.000746663 | 0.000178019 | -0.000568644 |
| maximum | 0.001159668 | 0.000467936 | -0.000691732 |

Macro Dice giảm khoảng 0,0170, nhưng micro Dice giảm khoảng 0,0996. Không diễn giải hai số như đồng nghĩa: TEST có 2.168 scratch GT pixels (VAL 970), texture chỉ 1.104 (VAL 2.666); micro chịu ảnh hưởng pixel-support distribution. Hole/missing tốt hơn, scratch/crease/texture Dice thấp hơn; không suy ra significance hay quan hệ nhân quả từ một split.

[Comparison JSON](development/mock_phase_7/20261020_frozen_mock_test_v1/validation_vs_test.json) giữ toàn bộ số liệu, kể cả precision/IoU/support per class.

## 11. Deterministic TEST visuals

11 ví dụ, không cherry-pick:

1. First canonical TEST sample_id có GT support cho từng foreground class.
2. First 3 canonical Good TEST.
3. First 3 canonical TEST có bất kỳ valid-pixel prediction mismatch.
4. Deduplicate; không chọn theo “đẹp nhất” hay mức lỗi lớn nhất.

Do thứ tự ID, 11 ví dụ này đều fabric_001; bộ hình không cân bằng hai fabric, dù aggregate TEST chứa 20 ảnh mỗi fabric.

Mỗi ví dụ lưu input, GT/predicted masks, overlay, error map, valid mask, full 9-channel probabilities, probability map cho mọi GT class (kể cả background trên Good) và sum foreground probability. Fixed scale 0..1; padding xám/NPY0; không min–max remap hay hậu xử lý. Predicted class blend; GT edge trắng; error map đỏ ở mọi mismatch.

| Sample / overlay | Roles | Mismatch pixels | Pred FG pixels | Summed FG probability |
| --- | --- | ---: | ---: | --- |
| [fabric_001_0dc4d3cafe4ff939511c](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_0dc4d3cafe4ff939511c/overlay.png) | first_class_5, canonical_failure | 299 | 305 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_0dc4d3cafe4ff939511c/foreground_probability_sum.png) |
| [fabric_001_2fae2357dc50eb891f13](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_2fae2357dc50eb891f13/overlay.png) | canonical_good, canonical_failure | 2 | 2 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_2fae2357dc50eb891f13/foreground_probability_sum.png) |
| [fabric_001_42d98c2de346ddf88612](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_42d98c2de346ddf88612/overlay.png) | first_class_8, canonical_failure | 102 | 506 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_42d98c2de346ddf88612/foreground_probability_sum.png) |
| [fabric_001_4372f3d06b0fa4cbab2d](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_4372f3d06b0fa4cbab2d/overlay.png) | canonical_good | 5 | 5 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_4372f3d06b0fa4cbab2d/foreground_probability_sum.png) |
| [fabric_001_56dda2f6cb86b086bb49](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_56dda2f6cb86b086bb49/overlay.png) | canonical_good | 0 | 0 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_56dda2f6cb86b086bb49/foreground_probability_sum.png) |
| [fabric_001_93685ac964cefe80d881](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_93685ac964cefe80d881/overlay.png) | first_class_4 | 44 | 130 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_93685ac964cefe80d881/foreground_probability_sum.png) |
| [fabric_001_9a306cb2c0db5e30ee39](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_9a306cb2c0db5e30ee39/overlay.png) | first_class_3 | 67 | 5 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_9a306cb2c0db5e30ee39/foreground_probability_sum.png) |
| [fabric_001_bb864b9d6cd1622b113c](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_bb864b9d6cd1622b113c/overlay.png) | first_class_6 | 786 | 141 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_bb864b9d6cd1622b113c/foreground_probability_sum.png) |
| [fabric_001_d36aed8a91db7e0ac47c](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_d36aed8a91db7e0ac47c/overlay.png) | first_class_1 | 45 | 0 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_d36aed8a91db7e0ac47c/foreground_probability_sum.png) |
| [fabric_001_ede9479ba5100b8f1085](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_ede9479ba5100b8f1085/overlay.png) | first_class_7 | 282 | 0 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_ede9479ba5100b8f1085/foreground_probability_sum.png) |
| [fabric_001_ffb0aa94dca801f4519c](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_ffb0aa94dca801f4519c/overlay.png) | first_class_2 | 378 | 80 | [maps](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/fabric_001_ffb0aa94dca801f4519c/foreground_probability_sum.png) |

Đã xem trực quan confusion/contact sheet, scratch overlay và foreign-class probability map. Có localization ở hole/texture; missing example có nhầm class, scratch example có vùng dự đoán thành texture; yarn và stain đầu tiên toàn background. Hai Good đầu có vài spurious pixels, Good thứ ba không có. Đây là các ca thất bại được giữ lại, không được “sửa” theo hình.

[Contact sheet](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/contact_sheet.png) — [Selection metadata](development/mock_phase_7/20261020_frozen_mock_test_v1/visualizations/representative_examples.json).

## 12. Software verification và artifact integrity

Dedicated trước canonical TEST: **29 passed, 63.81s**. Bao gồm frozen checkpoint identity (hash trước load), TEST-only metadata adapter không decode canonical pixels trong tests, eval/no-grad/no-optimizer/no-backward, CPU/CUDA temporary fixtures, deterministic output, Phase-6 metric equivalence, valid_pixels masking, invalid-mode/logit/source/normalization guards và no mutation.

Full project regression / frontend / API / anomaly-FAISS: **PASS — 2.563 passed, 0 failed, 1 warning, 1.141,33 giây (19:01); frontend build, API và anomaly/FAISS smoke đều PASS; exit code 0**.

Lệnh: `.venv/Scripts/python.exe scripts/check_phase0_baseline.py --regression --frontend`. Warning duy nhất là FAISS/NumPy deprecation, không thay dependency để xử lý ngoài scope. Smoke xác minh 10 reference/memory-bank pairs, registered encoder, API routes, synthetic GOOD/NEEDS_REVIEW/BAD, persistence và fail-closed cases; hai fabric INACTIVE trả HTTP 409.

Các regression tests lịch sử có thể thực thi training-loop software smoke trên model tạm; đó không phải retraining/tuning frozen Phase-6 BEST hoặc canonical TEST model-quality pass. Không có checkpoint candidate mới được tạo từ các smoke tests.

[Regression log](development/mock_phase_7_verification/20261020_frozen_mock_test_v1_regression.log).

Sau full regression: **2.047 file protected không đổi SHA256**, gồm Mock_Data, storage và các bằng chứng/báo cáo cũ (kể cả toàn bộ Phase 6). **348 Python source files không đổi** so với preflight đã khóa. Ba môi trường giữ nguyên inventory/RECORD SHA (54 / 17 / 25 distributions), cả ba `pip check` PASS. Không cài dependency hoặc chỉnh driver.

Đã kiểm tra **168 artifact + manifest**, không hash/size mismatch; Phase-6 BEST vẫn đúng SHA dự kiến. Model state, ledger consumption và canonical order 40/40 khớp; không có `.pt` mới. Registry cuối vẫn INACTIVE/active_reference=null cho hai fabric, 5 reference mỗi fabric.

[Closure verification](development/mock_phase_7_verification/20261020_frozen_mock_test_v1_closure.json) lưu toàn bộ xác nhận. Không sửa Phase-6 historical reports để thay trạng thái TEST của quá khứ.

Software tests chỉ là software evidence, không thay cho kết quả model-quality trên canonical TEST. Không có lần canonical TEST forward thứ hai để kiểm tra deterministic output.

## 13. Reproducibility và artifact index

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, CUDA 12.9; torch 2.8.0+cu129; torchvision 0.23.0+cu129; Python 3.11.9.
- Eager FP32, batch 1, deterministic algorithms, TF32/AMP/FP16 off.
- Thời gian instrumented một pass + capture/checks: 11.604 giây. Không phải production latency, throughput SLA hay full-hybrid benchmark.
- Model/checkpoint/manifest/split identity được lưu ở [run_config.json](development/mock_phase_7/20261020_frozen_mock_test_v1/run_config.json), môi trường ở [environment.json](development/mock_phase_7/20261020_frozen_mock_test_v1/environment.json).
- [Complete TEST metrics](development/mock_phase_7/20261020_frozen_mock_test_v1/test_metrics.json), [per-class CSV](development/mock_phase_7/20261020_frozen_mock_test_v1/per_class_test_metrics.csv), [confusion](development/mock_phase_7/20261020_frozen_mock_test_v1/confusion_matrix_test.png).
- [Validation vs TEST](development/mock_phase_7/20261020_frozen_mock_test_v1/validation_vs_test.json), [full result](development/mock_phase_7/20261020_frozen_mock_test_v1/result.json).
- [Artifact manifest](development/mock_phase_7/20261020_frozen_mock_test_v1/artifact_manifest_sha256.json): 168 artifact được hash; manifest tự loại mình để tránh recursive hash. SHA256: `cf5ca9700c4ffe716ffc73caf116dad3310d33de0cb6217987e03317dfcc4fa6`.
- [Machine-readable report](mock_phase_7_frozen_test_report.json), [preflight](development/mock_phase_7_preflight/20261020_frozen_mock_test_v1.json).
- Ledger consumption SHA256: `de18a2910a4068c563a09ce5d25c70ef396af8ed92ef111f35d6b21ddf255a80`.

Không lưu candidate/checkpoint mới; frozen Phase-6 BEST vẫn là model artifact duy nhất của evaluation này.

## 14. Scientific limitations và TEST consumption policy

**TEST ĐÃ ĐƯỢC TIÊU THỤ.** Những kết quả này là frozen baseline evaluation và phải được giữ nguyên.

Nếu sau này phát triển architecture/loss/sampling hoặc bất kỳ model cải tiến nào sau khi đã biết TEST results, model đó phải được ghi rõ là **developed after exposure to TEST results**. Không tune rồi re-report trên cùng TEST như unbiased final evidence. Cần một holdout mới thực sự chưa được sử dụng nếu muốn một phép đo cuối độc lập sau cải tiến.

Các giới hạn khác:

- Chỉ Mock/synthetic dataset, 20 NG và số ảnh mỗi defect class ít; yarn/foreign có support nhỏ nhưng không được miễn trừ.
- TEST/validation mỗi split một connected lineage component, metadata lot/camera không đủ để khẳng định independence.
- Không statistical significance, confidence interval hoặc production acceptance criteria.
- Không unknown-defect evidence, real Wanek quality, defect-instance recall, missed defects/false alarms per 100m hoặc full-hybrid runtime.
- Không morphology/threshold “cleanup” cho Good; các false foreground còn nguyên.
- Không có review/tuning vòng thứ hai trên TEST trong Phase 7.

Không triển khai architecture/loss improvement experiment nào. Mọi bước tiếp theo cần người dùng phê duyệt riêng.

## 15. Governance và dừng

Giữ nguyên registry/FAISS/memory banks/thresholds/anomaly/API/frontend runtime source và toàn bộ Phase-5/6 evidence. fabric_001/fabric_002 vẫn INACTIVE, active_reference=null. Không register/activate research candidate, không export TensorRT hoặc enable FP16. Production acceptance metrics/thresholds không được điền từ Mock TEST.

**Verdict duy nhất: B. MOCK MVP RUNS PARTIALLY WELL ON HELD-OUT MOCK DATA.** Dừng, chờ review.

============================================================
MOCK MVP PHASE 7 COMPLETE
STATUS: WAITING FOR USER REVIEW

FROZEN CHECKPOINT:
PHASE 6 BEST — EPOCH 74
SHA256:
d3c72c8f7219642cdb8265c33eb5bb92a652ecaeb40fa587fbd48ecc22fdbfc8

MOCK TEST EVALUATED:
40 / 40

NO RETRAINING OR TEST-TIME TUNING PERFORMED
PRODUCTION REMAINS OUT OF SCOPE
============================================================
