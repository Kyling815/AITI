# MOCK MVP PHASE 8 — Controlled foreground/background-balanced CE

`post_test_development=true` · `mock_only=true` · `production_eligible=false`

**POST-TEST DEVELOPMENT EXPERIMENT.** TRAIN/VALIDATION evidence only. Canonical Mock TEST was consumed in Phase 7 and was **NOT re-evaluated by Phase 8**. No new unbiased held-out TEST result; no Wanek/factory/production claim.

## 1. Kết luận

E. BALANCED CE HURTS THE MOCK MVP

Chọn E theo tiêu chí suy giảm validation trên diện rộng, không đặt ngưỡng production mới. BEST55: macro FG Dice 0.302943169 so với 0.433460026 (delta -0.130516857); micro FG Dice 0.333373431 so với 0.635199024. Coverage tăng 6/8→8/8 chỉ chứng minh có TP: Yarn 35 TP/1148 FP (precision 0.029585799, Dice 0.052122115); Foreign 34 TP/3633 FP (precision 0.009271884, Dice 0.017796388). Đây là tín hiệu yếu, false-positive-dominated, chưa phải hồi phục phân đoạn đáng tin cậy. Năm trong sáu lớp đã học giảm Dice; Scratch giảm 0.503401361→0.045625 và recall 0.343298969→0.075257732. Hole là ngoại lệ tích cực: Dice 0.630041725→0.802228412 và precision 0.466049383→0.707037643; Texture Dice giảm 0.856423174→0.780569514. Good mean false foreground tăng 16.54 lần (0.000136990→0.002266439). FINAL100 không sửa được trade-off (macro Dice 0.262388654; Foreign Dice 0.005020921). Đường TRAIN loss giảm nhưng VALIDATION loss/foreground CE tăng về cuối phù hợp với overfitting/kém khái quát trên partition development này; đây là diễn giải quan sát, không xác nhận nguyên nhân cơ chế hay production-generalization. Giữ nguyên Phase6 làm baseline nghiên cứu đóng băng; không promote Phase8, không tự thay đổi kiến trúc/loss/hyperparameter, không mở phase tiếp theo.

Hoàn tất 100/100 epoch, 17.200 cập nhật AdamW. BEST epoch **55**; FINAL epoch **100**. Không early stopping, không search/tuning, không đổi threshold/morphology. STOP chờ review; chưa bắt đầu phase tiếp theo.

## 2. Thay đổi duy nhất và cấu hình

NG: `CE_balanced = 0.5 mean(CE | valid GT1..8) + 0.5 mean(CE | valid GT0)`. Good: `CE_balanced = mean(CE | valid GT0)`, không nhân thêm 0.5.

`total = 0.5 CE_balanced + 0.5 Dice_loss`. Dice được gọi nguyên bản Phase 4: chỉ GT-present IDs 1..8; loại background; Good graph-connected zero; padding không tham gia loss/metrics; không thưởng lớp vắng mặt Dice=1. NG không có valid background bị fail closed để tránh CE_bg không xác định; đã kiểm tra TRAIN/VAL trước run.

Chẩn đoán CE_foreground lấy trung bình trên ảnh NG (null nếu không có NG), CE_background trên mọi ảnh; total/CE_balanced/Dice là trung bình theo ảnh, batch=1. Loss Phase 6/8 có reduction khác nhau nên không dùng chênh lệch total loss giữa hai phase như cùng một thước đo chất lượng.

- Kiến trúc nguyên Phase 6: độc lập ResNet18 ImageNet1K_V1 + U-Net decoder 128/64/32/16/16, final Identity, Conv1×1 16→9 raw logits; 12.461.017 tham số. Không chia sẻ storage với anomaly encoder.
- Khởi tạo MỚI seed42 + ImageNet; decoder/head cùng quy trình Phase 6. Không nạp BEST/FINAL Phase 6 hoặc state Phase 7.
- RGB float32 [0,1], 256 letterbox bilinear/nearest; ImageNet mean/std đúng một lần bên trong model. TRAIN augmentation Phase 2 nguyên bản theo sample/epoch; VAL không augmentation.
- AdamW encoder 3e-5, decoder/head 3e-4, weight decay .01; BN running stats frozen; B1 FP32. Không scheduler/AMP/FP16/TF32, class weights/focal/Tversky/hard mining/boundary loss.
- TRAIN172, VALIDATION38; manifest/split v1 bất biến. TEST không nằm trong data adapter/loader Phase 8. Không Real_Wanek_Data.
- Chọn BEST đúng quy tắc Phase 6: VAL macro FG Dice → FG F1 → total loss thấp hơn; tie giữ epoch đầu. Epoch0 chỉ giám sát, không đủ điều kiện BEST. Dice và F1 tương đương về đại số ở đây.

Manifest SHA256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`

Split SHA256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`

Cấu hình đầy đủ, optimizer defaults, SHA source code và fingerprint khởi tạo được lưu trong `run_config.json` và báo cáo JSON.

Kiểm chứng thêm với lịch sử Phase6 bất biến: epoch0 validation metrics/Good/Dice loss khớp chính xác; cả 100 thứ tự TRAIN và class-count GT sau augmentation khớp chính xác, cũng như GT validation. Đây là kiểm soát khởi tạo/dữ liệu, không phải trained-weight equality hay TEST evaluation.

## 3. Phase 6 BEST74 so với Phase 8 BEST — VALIDATION

| Metric | Phase 6 | Phase 8 | Delta |
|---|---:|---:|---:|
| macro_foreground_dice | 0.433460026 | 0.302943169 | -0.130516857 |
| macro_foreground_iou | 0.316934999 | 0.223495739 | -0.093439260 |
| macro_foreground_recall | 0.409463037 | 0.420742659 | 0.011279623 |
| macro_foreground_precision | 0.757803638 | 0.255119420 | -0.502684218 |
| macro_foreground_f1 | 0.433460026 | 0.302943169 | -0.130516857 |
| micro_foreground_dice | 0.635199024 | 0.333373431 | -0.301825593 |
| micro_foreground_iou | 0.465415130 | 0.200028871 | -0.265386259 |

Macro bỏ denominator không xác định theo từng metric; số lớp có precision xác định có thể khác nhau. Xem `macro_defined_class_counts` trong JSON. Pixel accuracy chỉ là chỉ số phụ, không dùng để tuyên bố thành công.

## 4. So sánh đủ 8 lớp

| Class | Dice P6→P8 | Recall P6→P8 | Precision P6→P8 | Pred pixels P6→P8 |
|---|---:|---:|---:|---:|
| 1 broken_or_loose_yarn | 0.000000000 → 0.052122115 | 0.000000000 → 0.218750000 | null → 0.029585799 | 0 → 1183 |
| 2 crease_or_pressure_line | 0.596961573 → 0.242990654 | 0.579861111 → 0.338541667 | 0.615101289 → 0.189504373 | 1086 → 2058 |
| 3 foreign_fiber | 0.000000000 → 0.017796388 | 0.000000000 → 0.220779221 | null → 0.009271884 | 0 → 3667 |
| 4 hole_or_cut | 0.630041725 → 0.802228412 | 0.972103004 → 0.927038627 | 0.466049383 → 0.707037643 | 972 → 611 |
| 5 missing_structure_or_loop | 0.446447508 → 0.335380255 | 0.311851852 → 0.525925926 | 0.785447761 → 0.246185853 | 536 → 2884 |
| 6 scratch_or_abrasion | 0.503401361 → 0.045625000 | 0.343298969 → 0.075257732 | 0.943342776 → 0.032735426 | 353 → 2230 |
| 7 stain_or_oil | 0.434404865 → 0.146833013 | 0.303398058 → 0.185679612 | 0.764525994 → 0.121428571 | 327 → 1260 |
| 8 texture_distortion | 0.856423174 → 0.780569514 | 0.765191298 → 0.873968492 | 0.972354623 → 0.705205811 | 2098 → 3304 |

## 5. BEST và FINAL — toàn bộ foreground metrics

| Metric | BEST | FINAL100 |
|---|---:|---:|
| macro_foreground_dice | 0.302943169 | 0.262388654 |
| macro_foreground_iou | 0.223495739 | 0.183673903 |
| macro_foreground_recall | 0.420742659 | 0.307742812 |
| macro_foreground_precision | 0.255119420 | 0.254117549 |
| macro_foreground_f1 | 0.302943169 | 0.262388654 |
| micro_foreground_dice | 0.333373431 | 0.335167427 |
| micro_foreground_iou | 0.200028871 | 0.201322002 |

| Class | BEST support / pred | BEST P / R | BEST Dice / IoU | FINAL P / R | FINAL Dice / IoU |
|---|---:|---:|---:|---:|---:|
| broken_or_loose_yarn | 160 / 1183 | 0.029585799 / 0.218750000 | 0.052122115 / 0.026758410 | 0.042603550 / 0.225000000 | 0.071641791 / 0.037151703 |
| crease_or_pressure_line | 1152 / 2058 | 0.189504373 / 0.338541667 | 0.242990654 / 0.138297872 | 0.144750795 / 0.236979167 | 0.179723502 / 0.098734177 |
| foreign_fiber | 154 / 3667 | 0.009271884 / 0.220779221 | 0.017796388 / 0.008978083 | 0.002683363 / 0.038961039 | 0.005020921 / 0.002516779 |
| hole_or_cut | 466 / 611 | 0.707037643 / 0.927038627 | 0.802228412 / 0.669767442 | 0.484375000 / 0.665236052 | 0.560578662 / 0.389447236 |
| missing_structure_or_loop | 1350 / 2884 | 0.246185853 / 0.525925926 | 0.335380255 / 0.201475596 | 0.188636364 / 0.122962963 | 0.148878924 / 0.080426357 |
| scratch_or_abrasion | 970 / 2230 | 0.032735426 / 0.075257732 | 0.045625000 / 0.023345059 | 0.179968701 / 0.118556701 | 0.142945929 / 0.076974565 |
| stain_or_oil | 824 / 1260 | 0.121428571 / 0.185679612 | 0.146833013 / 0.079233558 | 0.126914661 / 0.281553398 | 0.174962293 / 0.095867769 |
| texture_distortion | 2666 / 3304 | 0.705205811 / 0.873968492 | 0.780569514 / 0.640109890 | 0.863007960 / 0.772693173 | 0.815357214 / 0.688272636 |

Secondary pixel accuracy BEST=0.992037054, FINAL=0.994302850. Confusion matrix 9×9 (valid pixels) và per-class background/F1/full counts nằm trong JSON/CSV và hình.

## 6. Yarn / Foreign và các trade-off trọng điểm

| Class / checkpoint | TP | FP | FN | Dice | Recall | P(correct trên GT) | P(bg trên GT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| broken_or_loose_yarn BEST | 35 | 1148 | 125 | 0.052122115 | 0.218750000 | 0.142144378 | 0.739715606 |
| broken_or_loose_yarn FINAL | 36 | 809 | 124 | 0.071641791 | 0.225000000 | 0.194538025 | 0.767900817 |

broken_or_loose_yarn: epoch đầu có TP=15; có TP tại 72/100 validation epochs. Đây là class coverage, không phải ngưỡng acceptance hay bằng chứng khả năng tổng quát độc lập.

| Class / checkpoint | TP | FP | FN | Dice | Recall | P(correct trên GT) | P(bg trên GT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| foreign_fiber BEST | 34 | 3633 | 120 | 0.017796388 | 0.220779221 | 0.141254871 | 0.765561497 |
| foreign_fiber FINAL | 6 | 2230 | 148 | 0.005020921 | 0.038961039 | 0.090377804 | 0.765353955 |

foreign_fiber: epoch đầu có TP=22; có TP tại 74/100 validation epochs. Đây là class coverage, không phải ngưỡng acceptance hay bằng chứng khả năng tổng quát độc lập.

Scratch recall, Hole precision và Texture Dice (không ẩn trade-off):

- scratch_or_abrasion recall: 0.343298969 → 0.075257732; delta -0.268041237.
- hole_or_cut precision: 0.466049383 → 0.707037643; delta 0.240988260.
- texture_distortion dice: 0.856423174 → 0.780569514; delta -0.075853660.

## 7. Good false foreground

| Statistic | Phase6 BEST | Phase8 BEST | Delta | Phase8 FINAL |
|---|---:|---:|---:|---:|
| mean | 0.000136990 | 0.002266439 | 0.002129449 | 0.001496039 |
| median | 0.000000000 | 0.002380371 | 0.002380371 | 0.001363118 |
| p95 | 0.000746663 | 0.005621338 | 0.004874674 | 0.004514567 |
| maximum | 0.001159668 | 0.006062826 | 0.004903158 | 0.004842122 |

Fraction dùng valid pixels, raw argmax; không threshold tuning, không morphology. `epochs.jsonl` ghi từng Good sample: valid pixels, FG pixels/fraction, dominant false class và histogram ở mọi epoch; JSON báo cáo chứa BEST/FINAL. Đây không phải false alarms/100m hay SLA factory.

## 8. Coverage và collapse

Số lớp có Recall/Dice>0: Phase6 6/8; BEST Phase8 8/8; FINAL 8/8. Không đồng nghĩa hồi phục chất lượng đáng tin cậy.

Số epoch theo số lớp có Dice/Recall>0: `{1: 12, 2: 2, 3: 6, 4: 2, 5: 4, 6: 4, 7: 9, 8: 61}`.

Collapse flags trên 100 epoch: `{'SINGLE_CLASS_COLLAPSE': 12, 'PARTIAL_CLASS_COLLAPSE': 27}`. Không có flag không đồng nghĩa đủ chất lượng; chỉ có TP ở đủ lớp. BEST dự đoán 8 lớp foreground; FINAL 8.

## 9. Curves và visual chọn xác định

![Training curves](development/mock_phase_8/20261020_balanced_ce_v1/curves.png)

![CE, rare-class probabilities, Good curves](development/mock_phase_8/20261020_balanced_ce_v1/ce_rare_good_curves.png)

![BEST validation confusion](development/mock_phase_8/20261020_balanced_ce_v1/confusion_matrix_validation.png)

[Contact sheet](development/mock_phase_8/20261020_balanced_ce_v1/visualizations/contact_sheet.png)

Chọn sample_id đầu tiên theo thứ tự canonical cho từng GT-supported FG class; 3 Good đầu; 3 mẫu đầu có bất kỳ pixel mismatch (không xếp hạng đẹp/xấu); deduplicate. Ghi input, GT, raw argmax, overlay, error, valid mask, GT-class Pmap và sum P1..8; NPZ xác suất chứa flag post-test. PNG chứa metadata `post_test_development=true`; maps scale cố định 0..1, padding không tính.

Đã chọn 11 mẫu. Danh sách, roles và full probability maps xem `visualizations/representative_examples.json`.

Đã kiểm tra trực quan curves, confusion, contact sheet và Pmap của Yarn/Foreign canonical đầu tiên: có miss, sai lớp và foreground giả trên Good; giữ nguyên mọi ví dụ, không chọn lại theo chất lượng. Audit 148 artifact xác nhận SHA/flag post-test, toàn bộ epoch chỉ TRAIN/VALIDATION, 11 visual samples thuộc VALIDATION, checkpoint metadata/finite state hợp lệ mà không inference TEST.

## 10. Tài nguyên, fail-closed và kiểm thử phần mềm

GPU: NVIDIA GeForce RTX 3050 Laptop GPU; torch 2.8.0+cu129; torchvision 0.23.0+cu129; CUDA runtime 12.9. B1 FP32, không suy diễn B2/B4.

Thời gian TRAIN+VAL có instrumentation/checkpoint: 8714.06s; mean recorded epoch 86.11s. Không phải full-hybrid factory latency/throughput.

| PyTorch CUDA allocator | Bytes | MiB |
|---|---:|---:|
| allocated_bytes | 185054720 | 176.482 |
| reserved_bytes | 356515840 | 340.000 |
| peak_allocated_bytes | 286784000 | 273.499 |
| peak_reserved_bytes | 356515840 | 340.000 |

Cleanup về warm allocated baseline: True. Đây là PyTorch allocator, không phải tổng VRAM toàn máy.

- Trước update kiểm tra finite logits/loss/gradients, GT/valid/norm, partition ID, SHA manifest/split/source và BN running stats. Không fallback khi lỗi.
- Dedicated trước full run: **40 passed, 35.36s**, CPU + eager CUDA actual loader. Tests là kiểm chứng phần mềm, không phải chất lượng model.
- Full regression sau training: **2603 passed**, 1 warning(s), 1175.32s; frontend build + API/anomaly/FAISS smoke PASS.
- Warning nếu có: FAISS dùng private NumPy deprecated API; không đổi dependency để che warning.
- Phạm vi regression: Explicit user approval: run all historical software regression, including canonical TEST loader/preprocessing/untrained-forward contract checks. They are software-contract evidence only, NOT Phase8 evaluation, no Phase8 BEST/FINAL weights on TEST, no Phase8 TEST quality metrics, no tuning/selection/quality comparison/model changes from regression.

## 11. Integrity và governance

2945 file cũ được bảo vệ; 355 Python baseline; không thay đổi file được bảo vệ. Pip check cả .venv/.venv-gpu/.venv-tensorrt PASS; dependency/RECORD fingerprint giữ nguyên.

- Phase6/Phase7 artifacts và ledger TEST bất biến; không nạp trained baseline để khởi tạo; không đăng ký/promote model; hai fabric INACTIVE, active_reference=null.
- Không đổi anomaly/FAISS/runtime/API/threshold/reference; không TensorRT export; FP16 vẫn REJECTED, không fallback; không dùng Real_Wanek_Data.
- Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Checkpoint này là Mock research post-test, không phải candidate production; metric acceptance production vẫn null.
- TRAIN/VAL/test là split Mock development; VAL và TEST mỗi partition chỉ có một connected lineage component. Không dùng chúng để khẳng định production-generalization hoặc statistical significance từ một run.

Artifact SHA manifest: `857017cfa6798b002a8dd2fa5961fe1fe7f0c10b19ae414debb50f4cea567702`. 148 file được kê + manifest tự loại trừ checksum để tránh đệ quy; JSON báo cáo hash manifest riêng.

## 12. Bước tiếp theo — chưa được triển khai

Chờ người dùng review kết quả và trade-off. Nếu cần đánh giá cuối độc lập, phải có Mock holdout mới chưa từng đụng tới hoặc dataset Wanek mới phù hợp câu hỏi nghiên cứu; không tái sử dụng canonical TEST hoặc historical/postmortem thành fresh locked test. Không tự động bắt đầu phase sau.

```
============================================================
MOCK MVP PHASE 8 COMPLETE
STATUS: WAITING FOR USER REVIEW

POST-TEST DEVELOPMENT EXPERIMENT
CANONICAL MOCK TEST WAS NOT RE-EVALUATED
NO PRODUCTION CLAIMS
============================================================
```
