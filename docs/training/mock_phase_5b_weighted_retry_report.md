# Mock Training Phase 5B — Controlled Class-Weight Retry

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT — NOT PRODUCTION EVIDENCE

Ngày: 2026-10-19 — Asia/Bangkok.

## Kết luận

**WEIGHTING HURT**

Implementation hoàn tất; thí nghiệm hợp lệ nhưng **overfit gate FAILED** sau đúng 100 epoch / 400 optimizer steps. Không có epoch đạt toàn bộ tiêu chí, criteria streak lớn nhất = 0, epochs-to-success = null. **Phase 6 BLOCKED, chưa bắt đầu**; dừng chờ user review.

Foreground mean hard Dice giảm từ 0.264605 (Phase 5) xuống 0.002386; IoU giảm từ 0.219373 xuống 0.001197. Trọng số này không được tự động đưa thành cấu hình mặc định. Đây là kết luận cho đúng tiny subset, seed và budget đã duyệt, không phải kết luận rằng mọi class weighting đều thất bại.

## Phạm vi và cấu hình đã khóa

Thay đổi training DUY NHẤT: `CE.class_weights=None` → vector cố định đã tính từ toàn bộ TRAIN trong Phase 4:

```json
[
  0.01729969623427854,
  1.8744360125837394,
  0.6342052266370052,
  2.030285582420303,
  1.1104014672660407,
  0.9680444823002233,
  0.8005810330083503,
  0.8780640453205766,
  0.6866824542294838
]
```

Nguồn: `docs/training/mock_phase_4_training_loop_report.json`, property `train_only_prevalence.candidate_schemes_not_enabled.inverse_sqrt_frequency_mean_normalized`. Đối chiếu exact vector trước khi chạy; không tính lại từ tiny outcomes, validation hoặc test.

| Setting | Phase 5B, giữ nguyên Phase 5 trừ CE weights |
|---|---|
| Model | ResNet18 ImageNet1K_V1 độc lập anomaly encoder + U-Net-like decoder + 9 raw logits |
| Seed | 42, cùng factory initialization và loader order |
| Input / batch | RGB float32 [0,1], 256×256 / batch=1 |
| Normalization | ImageNet mean/std đúng một lần trong model; conv1 hook xác minh qua approved _forward |
| Precision | Eager CUDA FP32; AMP/TF32/FP16 tắt |
| Optimizer | AdamW, encoder LR=3e-5; decoder/head LR=3e-4; weight_decay=0.01 |
| Objective | 0.5 weighted CE + 0.5 foreground-aware Dice |
| Augmentation / scheduler / focal | false / none / false |
| Budget / early stop | Tối đa 100 epoch; toàn bộ criteria phải đạt liên tiếp 3 epoch |
| BatchNorm | Frozen encoder running statistics như Phase 5; affine vẫn trainable |
| Checkpoint / candidate | Không lưu weights; không tạo/register/activate candidate |

Không sửa approved Phase 2/3/4/5/5A modules. Module Phase 5B riêng tái sử dụng Phase 4 training step, optimizer và Dice; guard unweighted của Phase 5 vẫn nguyên vẹn.

## Dữ liệu cố định và tính đối chứng

Chỉ đúng bốn TRAIN IDs, cùng thứ tự định danh của run gốc:

- Good: `fabric_001_01c8405588fe8435ecc0`.
- Class 1 yarn: `fabric_001_0ca688aa0f42449a856c` — 85 GT foreground pixels.
- Class 2 crease: `fabric_002_0ba5234adee2e8dfdbea` — 1,024 GT foreground pixels.
- Class 3 foreign fiber: `fabric_001_53791037d53d03429a13` — 53 GT foreground pixels.

Mỗi ảnh có 49,152 valid pixels, 16,384 padding pixels; tổng 196,608 valid / 1,162 foreground. Source image/mask hashes, sample IDs, canonical manifest, split và original code hashes được xác minh trước chạy.

Epoch 0 hard metrics, per-image summaries và Dice loss khớp run Phase 5; loss CE thay đổi đúng theo weighting. Final evaluation lặp lại deterministic; BN running state unchanged. Không tuyên bố so sánh toàn bộ original Phase 5 parameter bits vì run gốc không lưu weights.

- Manifest SHA256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.
- Split SHA256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.
- Source inventory SHA256: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.

Manifest v1 và split v1 không thay đổi. Validation và test mỗi bên chỉ có **một connected lineage component**: chỉ phục vụ MOCK development, không phải bằng chứng production-generalization độc lập.

## Diễn giải loss và masking

Relative loss reduction luôn tính với **weighted epoch 0 của Phase 5B**: `1 - loss_epoch / loss_5B_epoch0`. Không đối chiếu raw total/CE weighted với raw loss Phase 5 như cùng một objective.

| Weighted objective của riêng Phase 5B | Epoch 0 | Epoch 100 |
|---|---:|---:|
| Total | 1.216447 | 0.539912 |
| Weighted CE | 1.691185 | 0.405729 |
| Foreground Dice loss | 0.741709 | 0.674095 |

Giảm weighted total loss 55.6157% — chưa đạt 65%.

CE dùng standard weighted mean của PyTorch: `sum(w[target] * NLL) / sum(w[target])` trên valid pixels của mỗi ảnh, rồi epoch eval lấy mean đều bốn ảnh như Phase 5. Với ảnh toàn background, hệ số background triệt tiêu về mặt toán học trong weighted mean (ngoại trừ FP roundoff); không phải giảm toàn bộ đóng góp ảnh Good theo hệ số 0.0173.

Weights chỉ tác động CE. Dice giữ nguyên: background loại khỏi mean, chỉ GT-present foreground classes active; absent classes không được thưởng Dice=1. Good-only Dice loss bằng graph-connected zero, hard foreground Dice/IoU null nếu cả GT/prediction đều không có foreground.

`valid_pixels` lọc CE, Dice và confusion; mọi hard precision/recall/F1/IoU/Dice suy ra từ confusion chỉ trên valid region. Padding không góp loss/metric/gradient. Hard macro chỉ lấy foreground và bỏ undefined denominators: absent ở cả GT lẫn prediction là null; false-positive-only class có Dice/IoU/F1=0, recall=null. Logits và gradients không hữu hạn bị fail closed trước optimizer step.

## Direct comparison: cùng hard-metric contract

Giá trị cuối epoch 100 của hai run; không dùng best epoch thay kết quả cuối.

| Metric | Phase 5 unweighted | Phase 5B inverse-sqrt weighted |
|---|---:|---:|
| foreground_dice | 0.264605 | 0.002386 |
| foreground_iou | 0.219373 | 0.001197 |
| yarn_to_crease_pixels | 80.000000 | 85.000000 |
| foreign_to_background_pixels | 53.000000 | 53.000000 |
| good_foreground_fraction | 0.000000 | 0.000000 |
| class1_dice | 0.000000 | 0.000000 |
| class1_recall | 0.000000 | 0.000000 |
| class2_dice | 0.793814 | 0.007158 |
| class2_recall | 0.751953 | 0.004883 |
| class3_dice | 0.000000 | 0.000000 |
| class3_recall | 0.000000 | 0.000000 |
| epochs_to_success | null — FAILED | null — FAILED |

Yarn→crease: 80/85 → 85/85; foreign→background: 53/53 → 53/53. Class 2 pooled Dice tính cả false-positive crease predictions trên các ảnh khác, nên khác own-image Dice ở bảng dưới.

Classification rule đã khai báo trước run trong `run_config.json`: HELPED cần macro hard Dice và IoU cùng tăng, cả hai target confusion không tăng, Good FP guard đạt; thêm unchanged three-epoch gate mới là HELPED AND PASSED. HURT nếu cả hai macro metrics giảm hoặc Good guard cuối không đạt; tradeoffs/software failure là INCONCLUSIVE. Rule mô tả này không thay success criteria.

## Final per-NG diagnostics

Hard Dice/IoU ở bảng này là foreground multiclass macro trên từng ảnh, cùng định nghĩa Phase 5.

| GT class | GT FG pixels | Pred FG pixels, mọi FG class | Hard Dice | IoU | GT-class recall | Soft GT-class Dice |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 85 | 249 | 0.000000 | 0.000000 | 0.000000 | 0.036700 |
| 2 | 1024 | 5 | 0.009718 | 0.004883 | 0.004883 | 0.253119 |
| 3 | 53 | 119 | 0.000000 | 0.000000 | 0.000000 | 0.013802 |

| GT class | Mean P(correct) inside GT | Mean P(BG) inside GT | Strongest wrong FG: class / mean P | Mean P(correct) outside GT | Enrichment inside/outside |
|---|---:|---:|---|---:|---:|
| 1 | 0.116222 | 0.114568 | 2: 0.156449 | 0.009038 | 12.858910x |
| 2 | 0.250076 | 0.389567 | 5: 0.134193 | 0.015444 | 16.192253x |
| 3 | 0.210318 | 0.502613 | 6: 0.084242 | 0.031592 | 6.657335x |

Strongest wrong FG được chọn theo mean probability trong GT region, loại BG và GT class. Enrichment = mean P(correct class) inside / outside GT, trên valid pixels; null nếu không xác định. Không đồng nhất enrichment với recall hoặc calibrated confidence.

So với Phase 5/5A exact replay:

| Class | Soft Dice cũ → mới | P(correct) inside cũ → mới | P(BG) inside cũ → mới | Enrichment cũ → mới |
|---|---|---|---|---|
| 1 | 0.042822 → 0.036700 | 0.107228 → 0.116222 | 0.124958 → 0.114568 | 15.867744x → 12.858910x |
| 2 | 0.193089 → 0.253119 | 0.149987 → 0.250076 | 0.130168 → 0.389567 | 17.467585x → 16.192253x |
| 3 | 0.002405 → 0.013802 | 0.033145 → 0.210318 | 0.856094 → 0.502613 | 1.157601x → 6.657335x |

Class 3 có soft signal tốt hơn và BG probability thấp hơn, nhưng BG vẫn thắng argmax ở toàn bộ 53 GT pixels. Yarn vẫn nhầm crease, nặng hơn trước. Class 2 có mean P(correct) tăng nhưng P(BG) inside GT tăng cao hơn và hard recall sụt mạnh. Vì vậy cải thiện soft probabilities không đủ để tuyên bố overfit thành công hoặc xác định unique root cause.

Final confusion của GT classes 1/2/3, pooled bốn ảnh; hàng=GT, cột=prediction. Các prediction classes 4..8 đều bằng 0 ở ba hàng này.

| GT | Pred BG (0) | Pred yarn (1) | Pred crease (2) | Pred foreign (3) |
|---|---:|---:|---:|---:|
| Yarn, 85 pixels | 0 | 0 | 85 | 0 |
| Crease, 1,024 pixels | 1,019 | 0 | 5 | 0 |
| Foreign, 53 pixels | 53 | 0 | 0 | 0 |

Full 9×9 confusion, numerator/denominator soft Dice, probabilities từng class và logits statistics nằm trong result/sample logs.

## Success criteria: không nới lỏng

| Tiêu chí | Yêu cầu | Epoch 100 |
|---|---|---|
| Loss relative reduction, own weighted epoch 0 | ≥65% | 55.6157% — FAIL |
| Foreground mean hard Dice | ≥0.85 | 0.002386 — FAIL |
| Dice gain, own epoch 0 | ≥0.50 | 0.001458 — FAIL |
| Mean foreground IoU | ≥0.75 | 0.001197 — FAIL |
| Mỗi NG image hard Dice | ≥0.75 | 0 / 0.009718 / 0 — FAIL |
| Mỗi GT-present FG class Dice | ≥0.75 | 0 / 0.007158 / 0 — FAIL |
| Good foreground fraction | ≤0.002 | 0/49,152 = 0 — PASS cuối run |
| Loss/logits/gradients finite | Mọi optimizer step | PASS, 92 parameter tensors / step |
| Sustained all criteria | 3 epoch liên tiếp | 0 — FAIL |

Good guard vượt tại epochs `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19`; epoch 0 là cùng untrained initialization của cả hai run, không quy lỗi weighting cho epoch 0. Maximum sau khi bắt đầu cập nhật = 1.3550%. Phase 5 cũ cũng vượt guard ở epochs 1..11; không tuyên bố mọi transient FP đều do weighting. Cuối run Good đạt guard.

Best observed Dice chỉ để mô tả trajectory: epoch 49, Dice 0.292851, IoU 0.261137; vẫn không đạt gate. Không chọn epoch này, không save/promote checkpoint, không kéo dài budget. Curve cho thấy late hard-metric collapse dù weighted loss giảm tổng thể.

## CUDA FP32 / VRAM

RTX 3050 Laptop 4 GB, compute capability 8.6; driver 610.62. Dùng môi trường GPU đã duyệt, torch 2.8.0+cu129, torchvision 0.23.0+cu129, CUDA runtime 12.9; không cài/chỉnh dependency hoặc driver.

Batch=1, input 256×256, FP32; allocator counters tại cuối bounded train/eval/logging window:

| CUDA allocator metric | MiB |
|---|---:|
| Allocated | 176.4336 |
| Reserved | 334.0000 |
| Peak allocated | 273.3037 |
| Peak reserved | 334.0000 |

Model/optimizer references released; cleanup allocated/reserved=32/32 MiB, bằng explicit cuBLAS warm baseline. Đây không phải memory leak; process exit giải phóng CUDA context. Counters không đại diện toàn bộ driver/context/ứng dụng khác. Không suy ra batch=2/4 capacity.

Train/eval/logging window 129.104 s, không gồm setup/initial eval/final render. Không dùng thời gian này để tuyên bố throughput, deployment latency, production SLA hay so benchmark công bằng với Phase 5.

## Kiểm thử và bảo toàn

- Phase 5B unit suite: **26 passed**; integration suite: **4 passed**, gồm actual Mock loader/model CPU và subprocess eager CUDA FP32 trong `.venv-gpu`. Combined dedicated invocation: **30 passed / 54.24 s**.
- Dedicated tests kiểm tra exact vector/provenance, standard weighted CE, Dice không đổi, masked gradients/metrics, Good/absent classes, NaN/Inf rejection, guard không nới lỏng, own-epoch0 loss reduction, classification và output-directory exclusive. Actual CPU/CUDA tests xác minh bốn steps/epoch, 92 gradient tensors hữu hạn; final in-sample eval deterministic.
- Một assertion test ban đầu cần detach tensor trước `pytest.approx`; sửa trước bounded experiment, không đổi training hoặc chạy lại experiment.
- Full project regression: **2,257 passed, 0 failed, 1 warning**, pytest **485.49 s**. Warning FAISS/NumPy private namespace deprecation có sẵn, không phải loss/gradient failure.
- Frontend build PASS: 22 modules, Vite build 434 ms. Registered CPU encoder, 10 existing FAISS references và API smoke PASS; cả hai actual INACTIVE fabrics trả HTTP 409.
- `.venv`, `.venv-gpu`, `.venv-tensorrt`: `pip check` PASS; inventories version + distribution RECORD không đổi (54 / 17 / 25 distributions). Không cài dependency/driver.
- **1,177/1,177 protected files khớp SHA256 trước/sau**, không thêm/xóa/đổi trong các nhóm: Mock_Data 565; storage 357; original Phase 5 artifacts 33; Phase 5A artifacts 218; old reports 4. Canonical manifest/split/source fingerprints giữ nguyên. Sáu approved Phase 5/5A source files và bốn new Phase 5B source/test files đều không đổi qua full regression.
- `fabric_001` và `fabric_002` vẫn **INACTIVE**, `active_reference=null`. Registry, FAISS, thresholds, anomaly artifacts, API/frontend source không sửa; frontend chỉ tạo ignored build output.
- Trace validation PASS: 101 epoch rows, 404 sample rows, 400 optimizer steps, constant LRs, toàn bộ finite checks đạt, 0 all-met epochs.
- Disposable CPU/CUDA software smoke tests và temporary regression fixtures không phải thêm bounded retries, hyperparameter search hay production candidates. Regression giữ legacy read-only data audits/partition-forward contracts; không dùng weighted model để đánh giá/tune validation/test, không gọi đó là fresh locked-test evidence.

Lệnh kiểm thử đã chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_tiny_weighted_retry.py tests/test_mock_tiny_weighted_retry_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```


## Artifacts và cách tái lập

NEW directory: `docs/training/development/mock_phase_5b/20261019_weighted_v1/` — 34 files, 3,355,970 bytes; không có model checkpoint.

- [Predeclared config](development/mock_phase_5b/20261019_weighted_v1/run_config.json).
- [Result](development/mock_phase_5b/20261019_weighted_v1/result.json).
- [101 epoch records](development/mock_phase_5b/20261019_weighted_v1/epochs.jsonl).
- [404 sample diagnostic records](development/mock_phase_5b/20261019_weighted_v1/sample_diagnostics.jsonl).
- [Curves](development/mock_phase_5b/20261019_weighted_v1/curves.png).
- [Final contact sheet](development/mock_phase_5b/20261019_weighted_v1/contact_sheet.png).
- [Machine-readable report](mock_phase_5b_weighted_retry_report.json), gồm code/data/artifact SHA256 và đầy đủ final per-class metrics.

Contact sheet đã được kiểm tra trực quan: padding hiển thị gray, Good không có FG cuối run, yarn có prediction crease sai lớp; ảnh foreign có false-positive crease ngoài GT trong khi toàn bộ GT foreign bị BG; crease GT gần như mất. Derived GT copies/prediction visualizations chỉ phục vụ chẩn đoán Mock, không phải masks nguồn mới hay human-reviewed annotations.

Implementation: `backend/app/ai/mock_tiny_weighted_retry.py`; runner: `scripts/run_mock_tiny_weighted_retry.py`; hai test suites cùng tên `test_mock_tiny_weighted_retry*.py`.

Lệnh đã chạy một lần cho bounded experiment:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/run_mock_tiny_weighted_retry.py --version 20261019_weighted_v1
```

Directory đã tồn tại sẽ bị từ chối, không ghi đè. Lệnh được ghi cho reproducibility, không phải chỉ thị chạy lại/tune khi chưa được user duyệt.

## Stop và giới hạn kết luận

Phase 5 gốc vẫn là FAILED experiment; Phase 5A artifacts giữ nguyên. Phase 5B cũng FAILED và **WEIGHTING HURT**. Chưa full-dataset training, không validation/test tuning, không Real_Wanek supervised training, không architecture phase mới.

Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Hai fabrics INACTIVE; FP16 REJECTED, không fallback; Phase 17 research probe không được promote. Không dùng dữ liệu historical/postmortem làm fresh locked test, không thêm production metrics, customer SLA hoặc acceptance thresholds.

Dừng chờ user review. Không tự retry weighting khác, chọn best epoch, đổi loss/LR/model, hoặc bắt đầu Phase 6.

