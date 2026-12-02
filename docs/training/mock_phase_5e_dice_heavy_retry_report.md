# MOCK TRAINING PHASE 5E — Controlled CE/Dice ratio retry

Ngày: 20/10/2026 (Asia/Bangkok). Phiên bản: `20261020_dice_heavy_v1`.

## 1. Kết luận

**D. INCONCLUSIVE**

Cổng overfit: **FAILED**. Hoàn tất đúng 100 epoch / 400 optimizer steps, không lỗi phần mềm trong lượt chạy. Cả 101 lần quan sát (epoch 0–100) đều có hard foreground Dice/IoU/recall = 0; Good FP fraction = 0. Bỏ sót toàn bộ 1.162 pixel foreground hợp lệ. Không epoch nào đạt gate; epochs-to-success = null, streak cao nhất = 0.

Tỷ lệ Dice lớn hơn tạo cải thiện nhẹ về xác suất/soft overlap, nhưng không tạo cải thiện hard segmentation ở argmax. Theo quy tắc phân loại ghi trước khi train, B đòi hỏi hard Dice/IoU tăng, C đòi hỏi suy giảm hard metrics hoặc vi phạm Good guard; cả hai không xảy ra, nên D. “Inconclusive” ở đây là chưa chứng minh được cải thiện chất lượng quyết định, **không phải thiếu log hay lỗi môi trường**. Thất bại gate là kết luận rõ ràng.

Phần mềm: **PASS — dedicated tests, full regression và frontend/artifact/API smoke**. Phase 6: **BLOCKED — NOT STARTED**. Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Không có production candidate, checkpoint, đăng ký hay kích hoạt reference.

## 2. Đối chứng và thay đổi duy nhất

| Thành phần | Phase 5C | Phase 5E |
|---|---|---|
| Unweighted two-class CE | 0.50 | **0.25** |
| Foreground-aware soft Dice | 0.50 | **0.75** |
| Seed / input / batch / precision | 42 / 256×256 / 1 / FP32 | Giữ nguyên |
| Encoder | Independent ResNet18 ImageNet1K_V1 | Giữ nguyên |
| Decoder widths / head | 128,64,32,16,16 / 2 kênh | Giữ nguyên |
| Optimizer / encoder LR / decoder-head LR | AdamW / 3e-5 / 3e-4 | Giữ nguyên |
| Weight decay | 0.01 | Giữ nguyên |
| Augmentation / weighting / scheduler / focal | false / None / None / false | Giữ nguyên |
| AMP / FP16 / TF32 | false / false / false | Giữ nguyên |
| BatchNorm running stats | Frozen | Giữ nguyên |
| Sampler | TRAIN shuffle, generator seed = 42 + epoch | Giữ nguyên |
| Quyết định / ngân sách | Raw-logit argmax, tie → background / tối đa 100 epoch | Giữ nguyên |

Không gọi LR hoặc tỷ lệ loss là tối ưu. Giả thuyết là tăng overlap supervision có thể cải thiện margin, độ tập trung xác suất, yarn/foreign mà không làm Good FP tăng. Đây không phải tìm kiếm tỷ lệ, không dùng ngưỡng 0.45 của Phase 5D.

Bằng chứng kiểm soát:

- Dùng lại factory binary/model/optimizer/normalization/remap/metrics/gate của Phase 5C; không sửa các nguồn đã duyệt hoặc mô hình 9 lớp.
- CE và Dice thành phần bằng nhau trong unit test; chỉ outer weighted sum và gradient tương ứng thay đổi.
- Vòng train khớp nguồn Phase 5C sau khi bỏ phần ghi thêm sample order và đổi tên criterion; guard exact-type của Phase 5C không bị nới.
- Bốn bản đồ xác suất FP32 epoch 0 khớp **bitwise** với Phase 5C trên toàn valid region, trước optimizer update.
- 32 khóa cấu hình/provenance/môi trường được đối chiếu trực tiếp với bản đã duyệt.
- Cả 100 sample-order trace khớp sampler cố định. Phase 5C không lưu trace thứ tự từng epoch: bằng chứng lịch sử là cùng mã sampler/config bất biến, không dựng lại log lịch sử giả.
- Encoder/decoder ban đầu bằng mô hình 9 lớp cùng seed ở phần không phải head; parameter storage độc lập. Giữ nguyên encoder supervised độc lập anomaly.
- Binary model có **12.460.898 parameters**, 92 trainable parameter tensors; frozen BN state không đổi, final eval lặp lại hoàn toàn xác định.

## 3. Dữ liệu, preprocessing và valid region

Chỉ đúng bốn mẫu **canonical TRAIN**, không augmentation:

| Sample ID | Loại nguồn | Foreground valid pixels |
|---|---|---:|
| `fabric_001_01c8405588fe8435ecc0` | Good | 0 |
| `fabric_001_0ca688aa0f42449a856c` | Yarn | 85 |
| `fabric_002_0ba5234adee2e8dfdbea` | Crease | 1024 |
| `fabric_001_53791037d53d03429a13` | Foreign fiber | 53 |

Binary mapping chỉ trong RAM: 0 → background; 1..8 → any defect. Không ghi lại binary training mask.

Ảnh 1280×960 được letterbox thành 256×192, padding trên/dưới 32 pixel; mỗi ảnh có 49.152 valid pixels và 16.384 padding pixels. Tổng valid = 196.608, FG = 1.162, BG = 195.446.

Loader giữ RGB float32 [0,1]; ImageNet mean/std diễn ra đúng một lần trong forward gốc và được kiểm tra tại đầu vào encoder. Padding không đóng góp CE/Dice/confusion/precision/recall/F1/IoU. Dice loại background khỏi overlap; ảnh không có GT foreground có soft Dice loss = graph-connected zero, không được thưởng Dice = 1. Với hard metrics, foreground vắng ở cả GT và prediction là null.

Không inference/evaluation/model selection trên validation, test hay Real_Wanek trong thí nghiệm này. MockDatasetSource vẫn thực hiện kiểm tra SHA256 toàn nguồn Mock theo hợp đồng cũ: đó là audit toàn vẹn read-only, không phải chấm điểm held-out.

Manifest SHA256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.

Split SHA256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

Source inventory SHA256: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.

Validation/test Mock mỗi bên chỉ có một connected lineage component, không phải bằng chứng generalization production. Không dùng dữ liệu lịch sử/postmortem làm fresh locked test.

## 4. Gate khai báo trước training — không thay đổi

| Điều kiện | Ngưỡng gốc Phase 5C | Kết quả cuối | Đạt |
|---|---:|---:|---|
| Pooled foreground Dice | ≥ 0.90 | 0 | Không |
| Pooled foreground IoU | ≥ 0.80 | 0 | Không |
| Từng NG Dice | ≥ 0.85 | 0 / 0 / 0 | Không |
| Good predicted FG fraction | ≤ 0.002 | 0 | Có |
| Loss / logits / gradients finite | Tất cả finite | Có | Có |
| Toàn bộ điều kiện liên tiếp | 3 epoch | 0 | Không |

Epoch 0 không được tính vào success streak. Không có gate “loss giảm” hoặc gate gain Dice thay thế. Không hạ ngưỡng, không kéo dài epoch.

Confusion cuối, hàng = GT, cột = prediction, thứ tự background/defect:

```text
[[195446, 0],
 [  1162, 0]]
```

Background metrics cao không được dùng để che foreground recall = 0.

## 5. So sánh trực tiếp Phase 5C → Phase 5E

| Chỉ số | Phase 5C | Phase 5E |
|---|---:|---:|
| Pooled hard foreground Dice | 0 | 0 |
| Pooled hard foreground IoU | 0 | 0 |
| Pooled foreground recall | 0 | 0 |
| Good FP fraction | 0 | 0 |
| Epochs-to-success | null | null |
| Epochs / optimizer steps | 100 / 400 | 100 / 400 |

| Mẫu | Hard Dice 5C → 5E | FP pixels 5C → 5E | FN pixels 5C → 5E | Predicted FG pixels 5C → 5E |
|---|---|---|---|---|
| Good | null → null | 0 → 0 | 0 → 0 | 0 → 0 |
| Yarn | 0 → 0 | 0 → 0 | 85 → 85 | 0 → 0 |
| Crease | 0 → 0 | 0 → 0 | 1024 → 1024 | 0 → 0 |
| Foreign fiber | 0 → 0 | 0 → 0 | 53 → 53 | 0 → 0 |

Từng NG hard IoU và recall cũng đều 0 ở cả hai run. Good foreground Dice/IoU/recall = null vì không có GT foreground, không phải perfect segmentation.

### Xác suất và margin

Cùng saved FP32 NPY epoch 100, cùng valid mask; tổng hợp bằng NumPy float64 cho cả hai run. Có thể lệch vài chữ số cuối so với GPU mean logging do thứ tự reduction, không do đổi ảnh hay preprocessing.

| Mẫu | Mean P(defect) trong GT 5C → 5E | Mean ngoài GT 5C → 5E | Max trên valid region 5C → 5E |
|---|---|---|---|
| Good | null → null | 0.005270 → 0.003664 | 0.188544 → 0.171824 |
| Yarn | 0.451225 → 0.455203 | 0.006577 → 0.004888 | 0.451225 → 0.455203 |
| Crease | 0.448170 → 0.455038 | 0.006124 → 0.003354 | 0.451225 → 0.455203 |
| Foreign fiber | 0.451225 → 0.455203 | 0.007984 → 0.006075 | 0.451225 → 0.455203 |

Max P(defect) của cả ba NG chỉ tăng từ 0.4512247145 lên 0.4552026987, vẫn thấp hơn 0.5. Derived complementary probability margin cực đại `2P(defect)-1` tăng từ **-0.0975505710** lên **-0.0895946026**, vẫn âm. Mean margin trong GT được lưu theo mẫu trong JSON.

Đây **không phải raw-logit margin**: Phase 5C không lưu raw logits/P(background). Không bịa raw-logit evidence lịch sử. Gate vẫn dùng raw-logit argmax thực tế, không thay bằng threshold tuning trên bản đồ đã lưu.

| NG | Soft Dice tại GT 5C → 5E | Tổng xác suất foreground trong valid region 5C → 5E |
|---|---|---|
| Yarn | 0.171962 → 0.212858 | 361.077673 → 278.549349 |
| Crease | 0.516321 → 0.564333 | 753.674902 → 627.364434 |
| Foreign fiber | 0.102000 → 0.128531 | 415.921278 → 322.408744 |

Xác suất ngoài GT và tổng probability mass giảm, soft overlap tăng nhẹ: có tín hiệu tập trung xác suất tốt hơn. Tuy nhiên prediction vẫn rỗng, nên chưa có bằng chứng hard spatial compactness/segmentation tốt hơn tại ranh giới đã duyệt. Chưa chứng minh CE gradient dominance hay rằng thay tỷ lệ loss đủ để giải quyết vấn đề.

### Loss và log

**Không so tổng loss giữa 5C và 5E như cùng một objective.** Đường loss mới chỉ mô tả run 0.25/0.75. Unweighted CE/Dice thành phần giữ nguyên định nghĩa.

Loss 5E: initial total = 0.612710, final total = 0.395043; final CE = 0.009463, final foreground Dice loss = 0.523570. Đây là trung bình theo bốn ảnh, gồm Good với Dice term = 0; không phải pooled hard Dice.

| Epoch snapshot | CE (5E) | Dice loss (5E) | Hard Dice | IoU | Recall | Good FG fraction |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.226119 | 0.741573 | 0 | 0 | 0 | 0 |
| 10 | 0.060335 | 0.693965 | 0 | 0 | 0 | 0 |
| 25 | 0.042333 | 0.667510 | 0 | 0 | 0 | 0 |
| 50 | 0.026095 | 0.634051 | 0 | 0 | 0 | 0 |
| 75 | 0.014852 | 0.580686 | 0 | 0 | 0 | 0 |
| 100 | 0.009463 | 0.523570 | 0 | 0 | 0 | 0 |

Đã đối chiếu 101 epoch rows và 404 per-image rows với result.json; đủ TP/FP/FN, Dice/IoU/recall, predicted FG pixels, P trong/ngoài GT và max P ở từng mẫu. Mỗi bước train kiểm tra đủ 92 gradient tensors finite, đủ 400 steps.

## 6. CUDA FP32, VRAM và thời gian

RTX 3050 Laptop 4 GB, driver 610.62, torch 2.8.0+cu129, torchvision 0.23.0+cu129, CUDA runtime 12.9. Eager PyTorch, không TorchScript/AMP/FP16/TF32; batch = 1.

| PyTorch allocator | Bytes | MiB |
|---|---:|---:|
| Allocated | 185919488 | 177.307 |
| Reserved | 352321536 | 336.000 |
| Peak allocated | 287102464 | 273.802 |
| Peak reserved | 352321536 | 336.000 |
| Warm baseline | 33554432 | 32.000 |
| Sau cleanup | 33554432 | 32.000 |

Đã giải phóng toàn bộ model/optimizer tensor references; allocated và reserved sau cleanup về **32 MiB warm baseline** của cuBLAS. Workspace này tồn tại tới process exit, không phải model leak. Counter PyTorch không đại diện toàn bộ VRAM mà driver/desktop dùng. Không suy luận batch 2/4 hay full hybrid factory-pipeline capacity.

Thời gian train + eval + log + snapshots: **245.452 giây**. Không gồm setup/audit/khởi tạo, epoch 0, final deterministic repeat và curve rendering. Không dùng làm inference latency/production SLA benchmark hoặc so tốc độ hai run.

## 7. Kiểm thử và toàn vẹn

| Hạng mục | Kết quả |
|---|---|
| Dedicated unit | 43 passed |
| Dedicated integration | 8 passed; actual Mock TRAIN loader/model, CPU + eager CUDA FP32 |
| Dedicated combined | 51 passed / 87.44 s |
| Unit recheck sau hardening preflight runner | 43 passed / 9.54 s |
| Full project regression | 2.377 passed, 1 cảnh báo FAISS/NumPy; 955.77 s |
| Frontend build | PASS — Vite 8.0.16, 22 modules, build 417 ms |
| Artifact / FAISS / API smoke | PASS — registered encoder, 10 FAISS references, API; cả hai inactive fabric trả 409 |
| pip check: .venv / .venv-gpu / .venv-tensorrt | Cả ba PASS; versions/RECORD không đổi (54 / 17 / 25 distributions) |
| Protected dataset/storage/Phase5–5D files | 1.312/1.312 SHA256 không đổi: 565 Mock + 357 storage + 380 development cũ + 10 báo cáo cũ |
| Existing Python source files | 314/314 không đổi; đúng 4 Python files mới của Phase5E |
| New Phase5E code/tests | 4 files frozen trước experiment/full regression |
| Production registry | fabric_001 và fabric_002 INACTIVE; active_reference = null; byte/hash không đổi |

Các integration fixtures kiểm tra normalization, valid_pixels, raw logits finite, seed/storage independence, BN frozen, state_dict roundtrip **RAM-only**, deterministic eval, optimizer/gradient fail-closed và sampler order. NaN gradient bị chặn trước optimizer.step. Unit tests kiểm tra padding, Good/absent-class semantics, nonfinite logits, tiêu chí/streak chính xác, phân loại và exclusive output.

Full regression theo chính sách dự án có thể chạy audit dữ liệu read-only cũ cùng các software fixtures training/validation/test tạm của các phase trước. Những fixture đó không phải thêm một run Phase5E, không chọn hyperparameter/candidate, không tạo acceptance evidence. API smoke dùng registry/storage tạm biệt lập; không kích hoạt reference production.

Không sửa dependency/driver hoặc môi trường TensorRT. Chi tiết kiểm kê distributions, versions/RECORD và SHA256 nguồn/artifacts nằm trong báo cáo JSON.

## 8. Artifacts và giới hạn

Thư mục mới exclusive: [development/mock_phase_5e/20261020_dice_heavy_v1](development/mock_phase_5e/20261020_dice_heavy_v1).

- [run_config.json](development/mock_phase_5e/20261020_dice_heavy_v1/run_config.json): hypothesis, criteria và classification rule ghi **trước** training.
- [result.json](development/mock_phase_5e/20261020_dice_heavy_v1/result.json): kết quả và history.
- [epochs.jsonl](development/mock_phase_5e/20261020_dice_heavy_v1/epochs.jsonl), [sample_diagnostics.jsonl](development/mock_phase_5e/20261020_dice_heavy_v1/sample_diagnostics.jsonl): toàn bộ trace.
- [curves.png](development/mock_phase_5e/20261020_dice_heavy_v1/curves.png), [epoch 100 contact sheet](development/mock_phase_5e/20261020_dice_heavy_v1/epoch_100/contact_sheet.png).
- Sáu snapshot epoch 0,10,25,50,75,100, cùng visualization contract Phase 5C: NPY FP32 + PNG fixed [0,1], overlay, contact sheet; padding gray/ignored, NPY padding = 0.
- Tổng **89 development files**, 24 raw probability maps, không .pt/.pth/.onnx/.engine, không serialized binary training masks. SHA256/size đầy đủ trong [JSON report](mock_phase_5e_dice_heavy_retry_report.json).
- Đã xem contact sheet epoch 50/100 và curve để xác nhận visualization không tự scale xác suất gây hiểu nhầm; prediction argmax trống đúng số liệu.

Chỉ bốn ảnh MOCK TRAIN: không phải chất lượng mô hình vải đã train để triển khai, không phải production generalization, không thay thế real reviewed labels/fresh disjoint locked test/full-hybrid evidence. Production acceptance metrics vẫn null; không bịa SLA hoặc ngưỡng khách hàng.

FP16 vẫn REJECTED, không fallback; Phase17 research probe không được promote. Registry/FAISS/runtime không thay đổi; cả hai fabric vẫn INACTIVE.

## 9. Sau review

**Dừng tại Phase 5E. Phase 6 vẫn BLOCKED.** Nếu có phê duyệt riêng, hướng điều tra hợp lý là kiểm tra activation và gradient tại decoder/head trên vùng GT/background để hiểu vì sao ba NG có cùng trần xác suất dưới 0.5. Đây chỉ là đề xuất, chưa triển khai, không tự đổi architecture/LR/loss/threshold hay mở thêm training.

```text
============================================================
MOCK TRAINING PHASE 5E COMPLETE
STATUS: WAITING FOR USER REVIEW
PHASE 6 HAS NOT BEEN STARTED
============================================================
```

