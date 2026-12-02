# Mock Training Phase 4 — Loss, Metrics, Optimizer and Training Loop

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE

Ngày: 2026-10-18 — Asia/Bangkok.

**Recommendation: SAFE TO APPROVE — Phase 4 software scope only.** Không phải trained-model/production approval.

## Goal

Triển khai hạ tầng loss/metrics/AdamW/train–validate cho model đã approve ở Phase 3. Chỉ smoke một batch ở mỗi model instance, không chạy full epoch/50 epochs, không lưu trained candidate, không bắt đầu Phase 5.

## Dataset inspected

Giữ nguyên canonical manifest v1 và split v1. Canonical Mock có 250 ảnh (130 Good / 120 NG), 120 defect masks, hai fabric. Train: 172 ảnh = 95 Good + 77 NG; validation: 38 ảnh = 15 Good + 23 NG. Không dùng test để tính prevalence, loss, metrics Phase 4, chọn optimizer, chọn checkpoint hoặc điều chỉnh tham số.

Verified source khởi tạo bằng bộ audit Phase 1/2 hiện hữu: kiểm tra inventory/hash/leakage toàn nguồn là integrity check, không phải model evaluation trên held-out test.

## Implementation

Bốn file source/test mới, hoàn toàn offline; không wire vào API/frontend, không thay legacy loss/trainer/metrics hay anomaly runtime.

### Approved architecture and normalization

Giữ nguyên `ResNet18UNet`: independent ResNet18 ImageNet1K_V1 + U-Net-like decoder (128,64,32,16,16) + 9-class head, tổng 12,461,017 parameters. Encoder lấy trusted local cache SHA256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`; không lấy từ serving anomaly cache. Encoder BatchNorm running statistics vẫn frozen theo approved architecture, affine parameters vẫn nhận gradient.

RGB FP32 [1,3,256,256] trong [0,1] → raw FP32 logits [1,9,256,256]. Normalization ImageNet chỉ xảy ra một lần trong model; checked loader handoff bảo toàn/checksum image, mask, valid_pixels. Conv1 pre-hook kiểm tra giá trị normalized thực tế và số invocation. Model không thêm softmax/argmax; softmax chỉ nằm trong loss và argmax chỉ nằm trong metric.

Checksum handoff không thể suy ra lịch sử normalization của tensor tùy ý đã bị thay trước lúc seal; bắt buộc dùng actual trusted loader boundary.

### Masked loss and empty classes

`total_loss = 0.5 * CrossEntropy + 0.5 * foreground-aware Dice loss`.

Chọn pixel theo `valid_pixels` TRƯỚC CrossEntropy, softmax, one-hot và confusion matrix. Padding/affine fill không đóng góp CE, Dice, IoU, precision, recall, F1; analytical test xác nhận gradient tại padding bằng 0. Nonfinite logits kể cả ở padding vẫn bị reject theo fail-closed policy.

Soft Dice của lớp c là `2*sum_valid(p_c*y_c)/(sum_valid(p_c)+sum_valid(y_c))`. Lấy mean chỉ trên **foreground IDs 1..8 có ground truth trong batch**; không tính background. Class không có GT bị skip trong Dice loss, không được cho điểm 1. CE vẫn phạt dự đoán sai sang lớp vắng mặt.

Good-only batch: không có active foreground class; Dice loss là zero nối computational graph, KHÔNG phải báo Dice score=1. CE vẫn có gradient và phạt false positives. Absent foreground metric giữ null nếu cả GT lẫn prediction đều vắng.

Không bật focal loss, AMP, GradScaler, FP16, scheduler hoặc hyperparameter search.

### Train-only pixel prevalence, BEFORE augmentation

Thống kê toàn bộ 172 TRAIN images qua actual loader với augmentation=False, 256×256 letterbox. Original 1280×960 → 256×192, mỗi ảnh có 49,152 valid pixels; padding 16,384 pixels/ảnh bị loại. Đây là prevalence ở training resolution trước augmentation, không phải native-resolution hoặc augmented-epoch prevalence.

Tổng valid pixels **8,454,144**; foreground **24,898**, tương đương **0.294506%**; background **99.705494%**.

| ID | Class | Valid pixels | Frequency / all valid TRAIN pixels |
|---|---|---:|---:|
| 0 | background | 8,429,246 | 99.705494% |
| 1 | broken_or_loose_yarn | 718 | 0.008493% |
| 2 | crease_or_pressure_line | 6,272 | 0.074188% |
| 3 | foreign_fiber | 612 | 0.007239% |
| 4 | hole_or_cut | 2,046 | 0.024201% |
| 5 | missing_structure_or_loop | 2,692 | 0.031842% |
| 6 | scratch_or_abrasion | 3,936 | 0.046557% |
| 7 | stain_or_oil | 3,272 | 0.038703% |
| 8 | texture_distortion | 5,350 | 0.063283% |

Không tính prevalence validation/test. Không dùng validation/test để suy ra class weights.

Candidate schemes, **chưa bật/chưa chọn**:

- Uniform: CE không trọng số, tương đương weights đều 1 — baseline hiện tại.
- Inverse frequency: `w_c=(1/f_c)/mean_present(1/f)`; rất mạnh với lớp nhỏ, có nguy cơ khuếch đại noise và overkill.
- Inverse square root: `w_c=(1/sqrt(f_c))/mean_present(1/sqrt(f))`; nhẹ hơn nhưng vẫn cần thử nghiệm được approve.
- Nếu class có zero TRAIN support, candidate weight là null: cần review, không tự gán trọng số giả.

Các vector tính từ TRAIN duy nhất nằm trong JSON report; không phải optimal weights hay customer criteria. `MockMaskedLoss(class_weights=...)` cho phép CE weights explicit, kiểm tra 9 số finite >0. Default `class_weights=None`. Dice term không bị thay đổi bởi CE weights.

### Metrics

Dùng lại legacy confusion implementation SAU khi lọc valid pixels. Trả per-class recall, precision, F1, IoU, Dice, target/predicted pixel supports; background được báo riêng.

Headline macro recall/precision/F1/mean IoU/mean Dice chỉ tính foreground IDs 1..8, skip denominator undefined cho từng metric. Do đó tập lớp góp vào macro precision có thể khác macro recall; phải đọc cùng per-class supports, không suy ra năng lực các lớp vắng mặt.

- GT và prediction cùng vắng: null, loại khỏi mean.
- GT vắng nhưng có prediction: IoU/Dice/F1=0, precision=0, recall=null.
- Có GT nhưng không prediction: recall/IoU/Dice/F1=0, precision=null.
- Hard segmentation F1 và Dice per class bằng nhau theo công thức 2TP/(2TP+FP+FN).
- Đây là **pixel/segmentation development metrics**, không có image-level QC threshold/SLA được suy diễn.

Legacy `mean_iou_present/mean_dice_present` all-class cũng được giữ dưới metric payload để compatibility, nhưng **không dùng làm headline foreground means**; `mean_iou/mean_dice` mới loại background.

### Optimizer and loops

AdamW có hai nhóm độc lập và coverage đúng một lần:

| Group | Initial LR | Weight decay |
|---|---:|---:|
| encoder | 3e-5 | 0.01 |
| decoder + head | 3e-4 | 0.01 |

Đây là initial baseline values, **không phải optimal values**. `MockOptimizerConfig` cho phép cấu hình explicit. AdamW dùng defaults betas=(0.9,0.999), eps=1e-8.

`train_one_epoch()`: zero_grad(set_to_none=True) → checked raw forward → masked loss → backward → finite gradient checks → optimizer.step. Kiểm tra model/optimizer state hữu hạn trước/sau step; validate parameter-group identities. Loss/logits/gradient NaN/Inf và missing gradients bị reject trước step. finally dọn gradient, tháo hook, restore train/eval mode.

`validate_one_epoch()`: chỉ validation actual Mock loader, no_grad, không optimizer step; deterministic eval lặp lại và model state không đổi. Epoch loss là mean batch losses, metrics tích lũy confusion valid pixels; không nhầm epoch loss với pooled pixel CE.

Loop APIs hỗ trợ epoch infrastructure nhưng Phase 4 chỉ gọi max_batches=1. CLI không có epochs/full-training/output-checkpoint/test flags. Required baseline chỉ B=1, input256, FP32; AMP active bị reject. Loader guards chặn sai partition, size, batch và drop_last.

### One-batch CPU / eager CUDA

Standalone CPU và CUDA smoke chọn **một NG TRAIN sample theo manifest label**, không chọn theo model performance, để thực sự chạy Dice foreground backward; giữ actual Phase 2 dataset/collation/augmentation. Đây là sampler chỉ dành cho smoke, không đổi approved split hay full-training sampler. Actual Good validation mask cũng được kiểm tra riêng.

Cả CPU/CUDA đều có 194 valid foreground pixels trong smoke train batch và 92 parameter tensors có finite gradients. Encoder conv1 và head đều thay đổi sau đúng một optimizer step trong RAM; validation không thay state. Model/AdamW tensors được release sau smoke. Không serialize bất kỳ state nào.

| Software check, not model quality | CPU .venv | CUDA .venv-gpu |
|---|---:|---:|
| One train batch loss, pre-step logits | 1.2538317441940308 | 1.2538316249847412 |
| One validation batch loss, post-step model | 1.1624586582183838 | 1.1624586582183838 |
| Optimizer steps / instance | 1 | 1 |
| Input / raw output | [1,3,256,256] / [1,9,256,256] | [1,3,256,256] / [1,9,256,256] |
| Finite gradients, encoder/head update | PASS | PASS |

Hai loss chỉ chứng minh numerical plumbing; không là training curve, full validation, accuracy, model acceptance hoặc CPU/CUDA training parity benchmark.

CPU torch2.5.1+cpu/torchvision0.20.1+cpu; GPU torch2.8.0+cu129/torchvision0.23.0+cu129, CUDA runtime12.9; Python3.11.9, RTX3050 Laptop4GB, compute8.6, NVIDIA driver610.62. Không cài/nâng/downgrade dependency hoặc driver.

### Training VRAM, B=1, 256×256, FP32

Đo ngay sau train step, trước validation. Allocated/reserved live được đo sau finally.zero_grad; peak bao gồm forward/loss/backward/AdamW và warm cuBLAS workspace, không trừ workspace.

| CUDA allocator counter | Bytes | MiB |
|---|---:|---:|
| Allocated | 185527808 | 176.93 |
| Reserved | 312475648 | 298.00 |
| Peak allocated | 274978304 | 262.24 |
| Peak reserved | 312475648 | 298.00 |

Cold allocator 0; warm cuBLAS baseline32MiB. Sau release + gc + empty_cache, weakrefs model/optimizer tensors chết và allocated/reserved trở về32MiB. Workspace/context được giải phóng hết khi process thoát; không dùng private cleanup API.

Allocator không bao gồm toàn bộ driver/context/process khác. Đây không phải maximum factory VRAM/full-hybrid measurement. Không test batch2/4, không suy ra batch2 capability từ batch1, không chạy hai production models đồng thời.

## Files created

- `backend/app/ai/mock_training_loop.py`
- `scripts/check_mock_training_loop.py`
- `tests/test_mock_training_loop.py`
- `tests/test_mock_training_loop_integration.py`
- `docs/training/mock_phase_4_training_loop_report.md`
- `docs/training/mock_phase_4_training_loop_report.json`

## Files modified

Không sửa file source/config/model/dataset/registry/dependency đã tồn tại. Các dirty changes có từ trước được giữ nguyên, không stage/commit/push. Frontend regression có thể tái tạo ignored build/cache, không sửa frontend source. Lần triển khai này không rewrite historical phase reports.

## Data used

TRAIN-only deterministic pixel prevalence toàn bộ172 ảnh; một NG TRAIN batch / disposable smoke model; một validation batch / smoke model; validation Good mask case. Analytical tensors trong unit tests là software fixtures, không phải nhãn mới hay evaluation evidence.

## Data excluded

Không đưa test vào Phase 4 prevalence/loss/metrics/optimizer/smoke selection. Không dùng Real_Wanek images/labels, contact sheets, legacy duplicates hay historical/postmortem datasets làm training/validation/fresh locked evidence. Real_Wanek/storage chỉ được hash read-only để xác nhận không đổi.

**Full-project regression scope note:** suite giữ nguyên các test Phase 1–3 cũ, gồm integrity checks và Phase 3 read-only loader/forward contract checks trên split test. Đây không phải Phase 4 test-scoring hoặc tuning; không thể tuyên bố toàn bộ process regression không đọc byte nào của test. Không thêm test-partition evaluation trong Phase 4 implementation; không xuất held-out test quality metrics.

## Split / leakage checks

Giữ immutable manifest SHA256 `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b` và split SHA256 `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

Approved source inventory fingerprint `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7` được verifier hiện hữu xác nhận trong source construction. Split không regenerate/reassign, không split sau augmentation.

62 source groups/8 connected components, train6; **validation và test mỗi bên chỉ có một connected lineage component, KHÔNG là independent production-generalization evidence**. Không có verified acquisition lot/roll/camera provenance để gọi đây là fresh disjoint production locked test.

Đối chiếu SHA256 trước/sau toàn bộ **1,000 protected files**: Mock565, Real_Wanek78, storage357; không thêm/xóa/thay byte nào. Ba dependency inventories (54/17/25 distributions và hashes RECORD) không đổi, Python3.11.9 cả ba môi trường. Bốn file code/test Phase4 có hashes giống nhau trước/sau final regression; registry, FAISS, thresholds, model artifacts và sources giữ nguyên.

## Tests executed

| Test | Result |
|---|---|
| Phase4 dedicated unit | PASS — 25 tests |
| Phase4 dedicated integration, actual loader/model CPU + required eager CUDA subprocess | PASS — 15 tests |
| Standalone CPU NG one-batch training + validation + TRAIN-only prevalence | PASS |
| Standalone .venv-gpu eager CUDA FP32 NG training + validation + VRAM + cleanup | PASS |
| Masking, Good-only, absent/false-positive-only class policies | PASS |
| NaN/Inf loss, gradients, invalid logits; zero optimizer calls on rejection | PASS |
| Exactly-once normalization, frozen BN, independent anomaly storage/state | PASS |
| CPU AMP rejection, invalid partition/batch-limit rejection | PASS |
| pip check .venv / .venv-gpu / .venv-tensorrt | PASS / PASS / PASS |
| Full project regression + frontend + existing artifact/API smoke | PASS — 2,174 pytest tests, 1 warning; frontend/API/artifact smoke PASS |

Reproduce from repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_training_loop.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_training_loop_integration.py -q
.\.venv\Scripts\python.exe scripts/check_mock_training_loop.py --device cpu --prevalence
.\.venv-gpu\Scripts\python.exe scripts/check_mock_training_loop.py --device cuda
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```

Mỗi invocation smoke tạo disposable model mới, một step rồi hủy; không nối các step thành training run. Không dùng TorchScript thay eager CUDA.

## Full regression result

Actual result: **2,174 passed, 1 warning in 415.84s**, exit code0. Cảnh báo duy nhất là FAISS loader dùng deprecated NumPy internal namespace; không đổi dependency để che warning.

Frontend TypeScript/Vite build PASS:22 modules,107ms. Existing registered anomaly encoder forward/normalization/determinism, 10 references FAISS/memory dimension/self-query checks, API routes và temporary synthetic GOOD/REVIEW/BAD fixtures đều PASS. Hai fabric INACTIVE tiếp tục bị inspect từ chối HTTP409. Smoke fixtures/DB/storage dùng temporary isolation, không thay runtime artifacts thật.

Implementation/test source đã freeze trước final regression; không sửa code trong khi suite chạy. Dedicated test counts là actual counts, không cộng nested GPU smoke thành pytest test count khác.

## Metrics

**MOCK/SYNTHETIC:** train-only class pixel prevalence và one-batch software losses/segmentation confusion ở JSON, gắn nhãn software-only, không quality/acceptance evidence.

**REAL:** không đo; defect recall, precision/F1/IoU/Dice, unknown recall, underkill/overkill, false alarms/100m, missed defects/100m và acceptance metrics vẫn null.

**NOT MEASURED:** full train/validation epoch metrics, held-out Mock test metrics, trained-model quality, training curves, convergence, best epoch, full-hybrid latency P50/P95, throughput, production SLA. Không tạo ngưỡng chấp nhận hay suy ra production readiness.

## Known limitations

Severe pixel imbalance; sampling một NG không đại diện 172 training images. Head/decoder chỉ được khởi tạo random rồi optimizer smoke trong RAM, không có trained candidate được giữ lại. Soft Dice skip GT-absent classes nên CE chịu trách nhiệm phạt FP của lớp đó, đặc biệt Good-only batches.

No real labels, no fresh source/lot/roll/camera-disjoint locked test, no owner-approved real acceptance criteria. Metric macro dùng per-metric denominator; luôn cần xem supports. Chưa chạy full epoch, chưa xác nhận convergence/long-run memory/performance.

## Risks

High background accuracy có thể che missed defects: không dùng background-dominated accuracy làm acceptance. Class weighting mạnh có thể tạo overkill; chưa bật. Resizing256 có thể làm lỗi rất nhỏ khó học dù class-preservation guard tồn tại. One-component validation/test yếu về generalization; mock scores không thể chuyển thành factory/customer claims.

Full regression bao gồm historical software fixture workflows, không được tái diễn giải thành trained-candidate/fresh locked acceptance evidence.

## Manual verification

Review formula/empty-class policy, prevalence table và quyết định có cần thử CE weighting ở phase được approve sau hay không. Review JSON smoke/VRAM và isolation fingerprints. Không bật AMP/FP16, không đổi registry/FAISS, không tự chạy Phase5 sau khi đọc report.

Production release tiếp tục **BLOCKED BY DATA / TRAINED CANDIDATE**; fabric_001/fabric_002 INACTIVE, active_reference null. FP16 **REJECTED**, không fallback. Phase17 research probe không được đăng ký/promote. Acceptance metrics null cho tới genuine trained-candidate evaluation và independent manual approval.

## Tiến độ so với yêu cầu

Phase4 software scope: masked loss, foreground metrics, TRAIN-only prevalence, configurable AdamW groups, train/validate loops, finite guards, CPU/CUDA B1 smoke, measured training VRAM, dedicated tests và full regression đã triển khai/kiểm tra.

Chưa thực hiện và không được tự động approve: full training, checkpoint/candidate creation, full validation/model selection, held-out Mock test evaluation, production acceptance hoặc Phase5. Tiến độ software Phase4 không đồng nghĩa tiến độ chất lượng mô hình.

## Recommendation

**SAFE TO APPROVE MOCK TRAINING PHASE 4** — chỉ loss/metrics/optimizer/loop software và disposable one-batch CPU/eager CUDA FP32 verification. Chưa approve full training hay Phase5; release production vẫn BLOCKED BY DATA / TRAINED CANDIDATE. Dừng để user review.

============================================================
MOCK TRAINING PHASE 4 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================

