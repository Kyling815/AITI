# Mock Training Phase 5C — Binary Overfit Diagnostic

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT — NOT PRODUCTION EVIDENCE

Ngày: 2026-10-19 — Asia/Bangkok.

## Recommendation

**BINARY OVERFIT FAILED — DEEPER TRAINING ISSUE**

Một bounded experiment hoàn tất đúng **100 epoch / 400 AdamW steps**. Binary foreground Dice=0, IoU=0, recall=0; toàn bộ **1,162 GT defect pixels bị background**. Good FP=0 nhưng riêng điều đó không chứng minh overfit. Không có epoch đạt đủ criteria; streak tối đa=0, epochs-to-success=null.

Theo interpretation rule đã duyệt: vấn đề **rộng hơn cạnh tranh giữa defect classes**, vì task nhị phân cũng chưa qua hard overfit gate. **Phase 6 vẫn BLOCKED, chưa bắt đầu**; cần user review trước mọi điều tra hoặc thay đổi tiếp theo.

Có soft spatial signal trong probability maps, nhưng không đồng nghĩa hard localization đã đạt yêu cầu. Không kết luận rằng localization về bản chất không thể học; cũng chưa xác định unique root cause.

## Controlled diagnostic và kiến trúc

Approved 9-class model source không sửa. Module diagnostic mới dùng subclass riêng của nguyên `ResNet18UNet`, với taxonomy hai lớp/head hai kênh:

- 0 = background.
- 1 = any defect, từ original classes 1..8.

Encoder/decoder initial state khớp **tất cả tensors ngoài head** của baseline 9 lớp seed 42; parameter storage giữa hai model không giao nhau. Factory tạo encoder độc lập, không gọi anomaly cache/factory. Existing nine-class training guard vẫn từ chối binary diagnostic model.

| Cấu hình | Giá trị cố định |
|---|---|
| Encoder / decoder | ResNet18 ImageNet1K_V1 / original U-Net-like decoder widths 128,64,32,16,16 |
| Head | 2 raw-logit channels; softmax/argmax chỉ ngoài trainable forward |
| Seed | 42, cùng initialization và TRAIN loader ordering |
| Input / batch / precision | RGB float32 [0,1], 256×256 / 1 / eager FP32 |
| Normalization | ImageNet mean/std đúng một lần trong inherited forward; conv1 hook xác minh mỗi pass |
| Optimizer | AdamW; encoder LR=3e-5, decoder/head LR=3e-4; weight_decay=0.01 |
| AdamW defaults | betas=(0.9,0.999), eps=1e-8; parameter groups encoder và decoder/head |
| Loss | 0.5 unweighted two-class CrossEntropy + 0.5 foreground-aware Dice |
| Weighting / augmentation / scheduler / focal | None / false / none / false |
| AMP / FP16 / TF32 | Disabled / disabled / disabled |
| Budget | Max 100 epoch; dừng sớm chỉ khi đủ criteria 3 epoch liên tiếp |
| Decision | Argmax raw two-channel logits; tie chọn background; không threshold search |
| Encoder BN | Running statistics frozen như baseline; affine parameters trainable |

Tổng parameters **12,460,898**: encoder 11,176,512, decoder 1,284,352, head 34. Có 92 trainable parameter tensors. Chỉ task/head diagnostic khác baseline; LR không được coi là optimal.

## Dữ liệu và in-memory label mapping

Đúng bốn TRAIN IDs của Phase 5/5A/5B, không reselect theo kết quả:

- Good: `fabric_001_01c8405588fe8435ecc0`.
- Original class 1 yarn: `fabric_001_0ca688aa0f42449a856c` — 85 defect pixels.
- Original class 2 crease: `fabric_002_0ba5234adee2e8dfdbea` — 1,024 defect pixels.
- Original class 3 foreign: `fabric_001_53791037d53d03429a13` — 53 defect pixels.

Giữ nguyên actual Mock loader/preprocessing, letterbox 256, no augmentation. Mỗi ảnh 49,152 valid pixels và 16,384 padding pixels; bốn ảnh có 196,608 valid pixels, 1,162 foreground. Chỉ ba NG synthetic và ba source defect classes được kiểm tra; không suy ra unknown-defect recall hoặc generalization cho các lớp/camera/lot khác.

Loader handoff seal xác minh image, original 0..8 mask và valid_pixels trước; `(mask > 0).long()` tạo tensor mới trong RAM, không mutate source/sealed target. **Không ghi binary training masks hoặc binary target tensors ra disk.** Contact sheet chỉ minh họa GT outline trong RAM, không phải annotation/mask dataset mới.

`valid_pixels` loại padding khỏi CE, Dice, confusion và mọi precision/recall/IoU/Dice. CE unweighted mean trên valid pixels. Dice chỉ foreground khi GT-present; Good-only Dice loss là graph-connected zero. Hard FG metrics absent ở cả GT/prediction=null, không thưởng Dice=1.

Foreground Dice/IoU headline lấy **pooled binary confusion của cả bốn ảnh**, không trung bình background, không mean image Dice. Guard từng NG ≥0.85 ngăn ảnh lỗi lớn che khuất hai ảnh lỗi nhỏ. Good FP cũng góp vào pooled FP.

- Canonical manifest SHA256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.
- Split SHA256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.
- Source inventory SHA256: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.

Canonical manifest v1/split v1 và source masks không đổi. Không dùng validation/test để train, score, tune hoặc chọn epoch. Validation và test mỗi bên chỉ có một connected lineage component: MOCK development, không independent production-generalization evidence.

## Predeclared criteria và kết quả cuối

Criteria được ghi vào `run_config.json` trước model initialization/training. Không thêm điều kiện loss-relative-reduction từ các phase trước; không nới threshold sau khi xem kết quả.

| Criterion | Yêu cầu | Epoch 100 |
|---|---|---|
| Foreground Dice | ≥0.90 | 0 — FAIL |
| Foreground IoU | ≥0.80 | 0 — FAIL |
| Mỗi NG image Dice | ≥0.85 | 0 / 0 / 0 — FAIL |
| Good predicted foreground fraction | ≤0.002 | 0 / 49,152 = 0 — PASS |
| Loss/logits finite | Mọi pass/step | PASS |
| Gradients finite | Trước mỗi AdamW step | PASS, 92 tensors / step |
| Criteria sustained | 3 epoch liên tiếp | 0 — FAIL |

Epoch 0 không góp streak vì chưa có gradient check của training step. Cả 100 training epochs đều Dice/IoU=0; không tồn tại best epoch đạt gate. Không hạ threshold, không extend budget, không chạy lại experiment.

## Per-image metrics và binary confusion

| Source label | GT defect pixels | Pred defect pixels | Dice | IoU | Recall | Mean P(defect) inside GT | Max P(defect), valid image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Good | 0 | 0 | null | null | null | null | 0.188544 |
| 1 → any defect | 85 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.451225 | 0.451225 |
| 2 → any defect | 1024 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.448170 | 0.451225 |
| 3 → any defect | 53 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.451225 | 0.451225 |

Good không có GT defect region, nên inside mean, FG recall và Dice/IoU absent-in-both là null; Good guard kiểm tra bằng predicted foreground fraction=0.

Final pooled confusion, hàng=GT, cột=prediction:

| GT / prediction | Background | Any defect |
|---|---:|---:|
| Background | 195,446 | 0 |
| Any defect | 1,162 | 0 |

FN theo ba ảnh NG: 85/85, 1,024/1,024, 53/53; TP=0, FP=0. Confusion này giống epoch 0, dù soft probabilities thay đổi đáng kể.

| Loss riêng task binary | Epoch 0 | Epoch 100 |
|---|---:|---:|
| Total | 0.483846 | 0.282018 |
| Unweighted CE | 0.226119 | 0.011606 |
| Foreground Dice loss, mean 4 ảnh | 0.741573 | 0.552429 |

Không so raw binary loss với 9-class losses như cùng objective; binary pooled Dice cũng không phải macro Dice của taxonomy 9 lớp.

## Probability maps: soft signal không phải hard pass

| Original class | Soft foreground Dice | Mean P(defect) inside GT | Mean P(defect) outside GT | Inside/outside enrichment |
|---|---:|---:|---:|---:|
| 1 | 0.171962 | 0.451225 | 0.006577 | 68.604365x |
| 2 | 0.516321 | 0.448170 | 0.006124 | 73.179192x |
| 3 | 0.102000 | 0.451225 | 0.007984 | 56.516126x |

Các maps có spatial signal trùng/gần GT defect regions; tuy vậy P(defect) tối đa trên mỗi NG image chỉ khoảng **0.451225**, dưới điểm crossing 0.5 của argmax hai lớp. Vì vậy model vẫn trả background ở mọi pixel. Enrichment/soft Dice không được dùng thay hard criteria và không phải calibrated QC confidence.

Lưu **24 raw FP32 foreground probability maps** tại epochs **0,10,25,50,75,100**, cùng PNG và prediction overlays/contact sheets. NPY có shape 256×256, padding đặt 0 và phải bỏ qua; PNG grayscale cố định [0,1], padding gray=100, không auto-contrast. Không lưu model weights/checkpoint hoặc remapped training masks.

Contact sheet epoch 100 đã được kiểm tra trực quan: GT outline còn rõ, probability map có vùng nổi lên, không có prediction outline foreground vì argmax toàn background.

- [Final contact sheet](development/mock_phase_5c/20261019_binary_v1/epoch_100/contact_sheet.png).
- [Snapshot sample metrics](development/mock_phase_5c/20261019_binary_v1/epoch_100/samples.json).

Đây là failure của fixed hard-overfit protocol, không phải bằng chứng “model không nhận được tín hiệu không gian nào”. Cần điều tra sâu hơn model/head/logit behavior, loss/gradient balance và preprocessing/valid-region interaction nếu được user duyệt; phase này không thực hiện thêm thử nghiệm đó, không thử cutoff khác.

## CUDA FP32, VRAM và duration

RTX 3050 Laptop 4 GB, compute capability 8.6, driver 610.62; torch 2.8.0+cu129, torchvision 0.23.0+cu129, CUDA runtime 12.9. Không sửa driver hoặc dependencies.

Batch=1, input=256, FP32; allocator measurements tại cuối training/eval/logging/snapshot window:

| Metric | MiB |
|---|---:|
| Allocated | 177.3066 |
| Reserved | 336.0000 |
| Peak allocated | 273.8022 |
| Peak reserved | 336.0000 |

Model/optimizer references đã release; allocated/reserved sau cleanup=32/32 MiB, khớp cuBLAS warm baseline. Process exit giải phóng CUDA context. Allocator counters không bao gồm toàn bộ driver/context hay ứng dụng khác; không suy ra batch=2/4 capacity.

Duration **209.772 s**, gồm bounded train + eval + logging + scheduled snapshots; không gồm setup/initial snapshot/final verification. Không phải inference benchmark, full hybrid pipeline latency hoặc production SLA.

## Kiểm thử và integrity

- Dedicated unit suite: **35 passed**; integration suite: **6 passed**, gồm actual loader/model CPU forward + backward/AdamW, eager CUDA FP32 subprocess trong `.venv-gpu`, state_dict round-trip trong RAM, frozen BN và deterministic eval. Tổng **41 passed / 81.04 s**.
- Unit/integration xác minh remap không mutate/share storage với target gốc, exact unweighted CE/Dice, valid-only loss/metrics/padding gradients, Good/absent-class policy, exact criteria/boundaries/3-consecutive reset, failure recommendations và exclusive artifact directory. NaN gradient injection chặn optimizer.step trước khi cập nhật. NaN/Inf logits bị từ chối.
- Full project regression: **2,298 passed, 0 failed, 1 warning**, pytest **913.54 s**. Warning deprecation FAISS/NumPy private namespace có sẵn, không phải training failure.
- Frontend build PASS: 22 modules, Vite 486 ms. Registered CPU encoder + **10 existing FAISS references** + API smoke PASS. Cả hai actual INACTIVE fabrics trả HTTP 409 đúng guard.
- **1,213/1,213 protected files SHA256 unchanged**: Mock_Data 565, storage 357, original Phase 5 development 33, Phase 5A development 218, Phase 5B development 34, old reports 6. Không thay source images/masks, manifest hoặc split.
- **306 existing Python source/test files không đổi**; bốn new Phase 5C source/test files khớp hashes đã freeze trước training/regression. Approved 9-class model, anomaly code và runtime không sửa.
- `.venv`, `.venv-gpu`, `.venv-tensorrt`: `pip check` PASS; inventories version + distribution RECORD không đổi (54 / 17 / 25 distributions). Không thay dependency hoặc driver.
- Registry/FAISS/thresholds/model artifacts cũ không đổi. `fabric_001` và `fabric_002` vẫn **INACTIVE**, `active_reference=null`.
- Trace validation PASS: **101 epoch rows, 404 per-image rows, 400 finite-gradient steps**, fixed learning rates, max streak=0, max hard Dice=0, max Good FP=0. Tất cả 24 probability NPY maps finite FP32, shape đúng, padding ignored.
- Full regression giữ temporary software fixtures và legacy read-only data-audit/partition-forward contracts. Đó không phải validation/test scoring hoặc model selection của binary model, không phải fresh locked-test evidence; không tạo/register production candidate.

Lệnh kiểm thử:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_binary_diagnostic.py tests/test_mock_binary_diagnostic_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```


## Files và reproducibility

NEW development directory: `docs/training/development/mock_phase_5c/20261019_binary_v1/` — 89 files, 11,442,478 bytes.

- [Predeclared config](development/mock_phase_5c/20261019_binary_v1/run_config.json).
- [Result](development/mock_phase_5c/20261019_binary_v1/result.json).
- [101 epoch records](development/mock_phase_5c/20261019_binary_v1/epochs.jsonl).
- [404 per-image records](development/mock_phase_5c/20261019_binary_v1/sample_diagnostics.jsonl).
- [Curves](development/mock_phase_5c/20261019_binary_v1/curves.png).
- [JSON report](mock_phase_5c_binary_overfit_report.json), gồm provenance, source/test/artifact hashes, final metrics và probability-map statistics.

Source mới: `backend/app/ai/mock_binary_diagnostic.py`; runner `scripts/run_mock_binary_diagnostic.py`; dedicated unit/integration suites `tests/test_mock_binary_diagnostic*.py`.

Lệnh bounded experiment đã chạy đúng một lần:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/run_mock_binary_diagnostic.py --version 20261019_binary_v1
```

Existing version bị từ chối, không overwrite. Lệnh được ghi cho reproducibility, không phải chỉ thị retry khi chưa được duyệt. Disposable software training smokes trong test suite không phải thêm bounded experiments/hyperparameter search.

## Stop

Phase 5B được user chấp thuận như valid failed controlled experiment; bằng chứng Phase 5/5A/5B giữ nguyên. Phase 5C cũng là **valid failed diagnostic**, không phải trained production candidate.

Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Không đăng ký/activate candidate; fabric_001/fabric_002 vẫn INACTIVE; FP16 REJECTED, không fallback, Phase 17 probe không promote. Không đưa historical/postmortem data thành fresh locked test, không fabricate acceptance metrics/SLA/thresholds.

**Dừng chờ user review. Phase 6 chưa bắt đầu và vẫn BLOCKED.**

