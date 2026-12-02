# Mock Training Phase 3 — Model Baseline — Final Report

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE

Ngày: 2026-10-18, Asia/Bangkok. GPU environment/eager checkpoint đã được user approve; báo cáo này đóng phần dedicated tests và full regression còn lại, không thực hiện Phase 4.

**Recommendation: SAFE TO APPROVE**

**SAFE TO APPROVE MOCK TRAINING PHASE 3** — chỉ software/model-baseline scope; không trained-model approval, production readiness hoặc approval Phase 4.

## Goal

Xác nhận independent ResNet18 pretrained encoder + U-Net-like decoder hiện hữu chạy đúng audited Mock taxonomy 9 lớp, loader/model contract, eager CPU/CUDA FP32, serialization và isolation. Không triển khai loss/optimizer, không backward/train model của workstream này, không tạo trained candidate.

## Dataset inspected

Scoped verifier re-audit canonical Mock manifest/split v1. Dataset vẫn có 250 canonical images (130 Good / 120 defect), 120 binary defect masks, ảnh/mask 1280×960; fabric_001 có 121 ảnh, fabric_002 có 129 ảnh. 563 file nguồn + canonical CSV + split JSON = 565 physical Mock files; không ghi file mới vào dataset.

| Partition | Ảnh | Good | Defect | Fabric 001 | Fabric 002 | Connected components |
|---|---:|---:|---:|---:|---:|---:|
| Train | 172 | 95 | 77 | 83 | 89 | 6 |
| Validation | 38 | 15 | 23 | 18 | 20 | 1 |
| Test | 40 | 20 | 20 | 20 | 20 | 1 |

62 original-source groups tạo thành 8 source/content/mask components. **Validation và test mỗi bên chỉ có MỘT connected lineage component: KHÔNG phải independent production-generalization evidence.** Đây vẫn là mock development split, không phải fresh production locked test.

Không thay taxonomy: 0 background; 1 broken_or_loose_yarn; 2 crease_or_pressure_line; 3 foreign_fiber; 4 hole_or_cut; 5 missing_structure_or_loop; 6 scratch_or_abrasion; 7 stain_or_oil; 8 texture_distortion.

## Implementation

Reuse nguyên `ResNet18UNet` hiện có với `MockSegmentationTaxonomy`, không sửa production/anomaly architecture hoặc API. Pretrained encoder lấy từ trusted local ImageNet1K_V1 cache; decoder/head **RANDOM / UNTRAINED**. Model này chưa phải trained fabric-defect model.

Model có 12.461.017 parameters: encoder 11.176.512, decoder 1.284.352, head 153; parameter storage 49.844.068 bytes, buffers 38.584 bytes. Tất cả parameters còn trainable cho phase sau, nhưng Phase 3 chỉ eval + inference_mode, grads null và state/buffers không thay đổi.

Dedicated test additions ở lượt closure: CPU pytest suite và actual-loader integration; GPU stdlib unittest suite chạy bằng `.venv-gpu`, được pytest integration gọi như child process. Không cài thêm dependency hoặc sửa môi trường đã duyệt. Test CUDA required trên máy này fail closed nếu thiếu reviewed GPU environment, không silently skip hoặc dùng TorchScript thay thế.

### Input / raw output / normalization

Required baseline chỉ batch=1: RGB float32 `[1,3,256,256]` trong [0,1] → raw finite logits `[1,9,256,256]`. Kiểm tra output chính là tensor của Conv2d head, không qua predict/softmax/argmax.

Phase 2 loader chỉ chia 255; ImageNet mean (0.485,0.456,0.406), std (0.229,0.224,0.225) áp dụng đúng một lần bên trong model. Conv1 pre-hook xác nhận giá trị thực khớp (raw-mean)/std, đúng một invocation trên mỗi forward. Guard cũng phát hiện thêm normalization ngay trước conv1 và luôn gỡ hook kể cả khi gặp lỗi.

Checked handoff seal checksum ảnh/mask/valid_pixels ngay sau actual loader. Negative tests chặn NaN/Inf, sai shape/dtype/range, sai mask IDs/valid region, mutation in-range, khai báo normalization/preprocessing sai và double normalization. Có counterexample normalize rồi vẫn trong [0,1]: range check không đủ nhưng checksum post-loader phát hiện thay đổi. Không tuyên bố suy ra normalization history của một tensor tùy ý được tự seal lại; caller phải giữ trusted loader handoff.

`valid_pixels` bool và mask int64 được bảo toàn, không silently discard; chưa có loss/metric implementation. Padding không được tự tính thành bằng chứng quality ở phase sau.

### Isolation / serialization / determinism

CPU unit và actual CUDA integration so sánh toàn bộ parameter/buffer storage với isolated CPU instance của anomaly class: không chia sẻ địa chỉ lưu trữ, anomaly state không đổi; không truy cập serving anomaly cache. Supervised factory tạo encoder instance mới, không lấy encoder của anomaly pipeline.

CPU và eager CUDA eval lặp lại bitwise equal. Strict state_dict save/load sử dụng weights_only=True trong temporary directory, reload vào model instance mới và cho logits bitwise bằng nhau; không lưu checkpoint/candidate lâu dài. GPU roundtrip offload model cũ về CPU trước khi đưa model mới lên GPU.

Official V1 cached weights cũ không chứa một số `num_batches_tracked`; PyTorch strict loader bổ sung zero bookkeeping counters. Lần unit đầu có 1 assertion fail vì giả định mọi key đều có trong cache; đã sửa test để xác nhận các learned tensors/running statistics từ official cache và counter bằng zero. Không thay model/weights hoặc bỏ guard.

### CPU / eager CUDA evidence

`.venv`: PyTorch 2.5.1+cpu. `.venv-gpu`: Python 3.11.9, torch 2.8.0+cu129, torchvision 0.23.0+cu129, RTX 3050 Laptop 4 GB / compute capability 8.6. Môi trường đã được duyệt tại [GPU checkpoint report](mock_phase_3_gpu_environment_report.md); closure không đổi dependency.

CPU/GPU actual-loader forwards chạy đại diện từ cả train/validation/test. Actual validation loader còn kiểm tra đủ bốn tổ hợp fabric_001/fabric_002 × Good/Defect. Test labels ở đây chỉ xác nhận tensor/mask contract, không model scoring, checkpoint selection hay threshold tuning.

GPU five-case suite: partition forwards CPU/CUDA; hai fabric/Good–Defect; deterministic/raw-head/normalization guards; strict CUDA state roundtrip; toàn bộ anomaly storage independence. Các case dùng no-backward/no-optimizer guards và kiểm tra state hash/grads.

Numerical CPU↔CUDA software tolerance định trước: atol=rtol=1e-4. Observed max abs differences:
- Train representative: 0.000006318092346191406.
- Validation representative: 0.000004410743713378906.
- Test representative: 0.000005662441253662109.

Đây là numeric contract checks của model untrained, không phải quality/acceptance threshold.

### Memory / cleanup

Dedicated CUDA suite batch=1 FP32: allocator allocated cuối lượt **79.59 MiB**, reserved **136.00 MiB**, peak allocated **120.23 MiB**, peak reserved **136.00 MiB**. Đây là số đo mới của closure suite, khác workload checkpoint đơn trước đó; không trộn hai kết quả.

Cold allocator baseline 0; library-warmed baseline 32 MiB cuBLAS workspace với :4096:8. Sau test release, weakrefs toàn bộ model parameter/buffer đều chết; gc + empty_cache đưa allocated/reserved về đúng 32 MiB warm baseline. Không gọi private clearing API, không tắt workspace, không trừ workspace khỏi peak. Driver/context/library và process khác không nằm đầy đủ trong các allocator counters này.

Không đo training VRAM, không suy ra batch=2/4 fit, không benchmark latency/throughput hoặc full hybrid pipeline. Optional batch=2 không thực hiện; batch=4 không thực hiện. Điều này không làm fail Phase 3.

## Files created

### Trong lượt closure này

- `tests/mock_model_baseline_fixtures.py`
- `tests/test_mock_model_baseline.py`
- `tests/mock_model_cuda_suite.py`
- `tests/test_mock_model_baseline_integration.py`
- `docs/training/mock_phase_3_final_report.md`
- `docs/training/mock_phase_3_final_report.json`

### Các file Phase 3 đã có ở approved checkpoint

- `backend/app/ai/mock_model_baseline.py`
- `scripts/check_mock_model_baseline.py`
- `scripts/check_mock_gpu_environment.py`
- `config/gpu_phase3/torch_requirements.txt`
- `config/gpu_phase3/app_requirements.txt`
- `config/gpu_phase3/environment_lock.txt`
- `docs/training/mock_phase_3_gpu_environment_report.md`
- `docs/training/mock_phase_3_gpu_environment_report.json`
- Ignored environment `.venv-gpu/`.

Checkpoint reports giữ nguyên tính lịch sử: status pending trong đó được supersede bởi FINAL report này, không rewrite quá khứ.

## Files modified

Không sửa file đã tồn tại trong lượt closure; chỉ thêm tests và FINAL reports. Trong toàn Phase 3, `.gitignore` đã được thêm `.venv-gpu/` ở checkpoint được approve. Giữ nguyên dirty changes có từ trước; không stage/commit/push. Full regression có thể tái tạo ignored dist/cache, không sửa API/frontend source.

## Data used

Chỉ actual canonical Mock loader samples cho shape/math/contract inference, cùng analytical RAM fixtures cho unit/negative tests. Không dùng bất kỳ output random nào làm fabric-defect performance metric.

## Data excluded

Không train/evaluate/tune bằng Real_Wanek_Data, real factory NG/Good ngoài Mock, test_image, historical/postmortem hoặc dữ liệu Phase 18. Không load contact sheets/original/legacy synthetic packages thành canonical samples mới. Original/metadata Mock chỉ phục vụ lineage/audit. Outside-data hashes chỉ là integrity checks.

## Split / leakage checks

- Canonical CSV SHA: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.
- Immutable split v1 SHA: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.
- Source inventory fingerprint: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.
- Verify-existing re-audit/recompute pass; không resplit/augmentation-before-split hoặc thay source grouping.
- Known source/content/mask lineage vẫn disjoint theo Phase 1; không claim lot/roll/camera disjoint vì provenance thực chưa được xác minh.

Đối chiếu SHA-256 sau full regression: **1.000/1.000 file Data/storage giữ nguyên**, gồm 565 Mock, 78 Real_Wanek, 357 storage; không thêm/mất/đổi file. Canonical CSV, split JSON, source pixels/masks, FAISS/reference/registry/threshold artifacts không đổi.

Dependency versions và distribution RECORD SHA không đổi ở cả ba môi trường: .venv 54 distributions, .venv-gpu 17, .venv-tensorrt 25. pip check cuối lượt đều pass. Pretrained cache SHA cũng giữ nguyên: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

Registry xác nhận fabric_001/fabric_002 INACTIVE, active_reference=null; historical reference artifact statuses được giữ nguyên. Driver vẫn 610.62. Sau khi subprocess tests kết thúc không còn Python process; nvidia-smi tại thời điểm kiểm tra có 1676 MiB global used do các ứng dụng khác (Brave và process fczf/PID 23236), không gán số này cho model Phase 3 hoặc ép GPU về zero. Không can thiệp process khác.

## Tests executed

| Suite/check | Result |
|---|---|
| Dedicated Phase 3 unit — `tests/test_mock_model_baseline.py` | PASS — 45 tests, 8.96 s |
| Dedicated Phase 3 integration — `tests/test_mock_model_baseline_integration.py` | PASS — 8 tests, 85.72 s |
| Required eager CUDA nested suite — `tests/mock_model_cuda_suite.py` | PASS — 5 unittest cases, 0 errors/failures/skips |
| pip check .venv / .venv-gpu / .venv-tensorrt | PASS — cả ba No broken requirements found |
| Immutable split verify-existing | PASS — 172/38/40, manifest/source fingerprint unchanged |
| Full pytest regression | PASS — 2.134 tests, 1 warning, 699.63 s |
| Frontend TypeScript/Vite build | PASS — 22 modules, Vite build 511 ms |
| Existing API/FAISS smoke | PASS — temporary DB/storage fixtures |
| Post-regression Data/storage + dependency integrity | PASS — all protected fingerprints unchanged |

**Không cộng 5 nested GPU cases vào 8 pytest integration tests hoặc full pytest count**: chúng được thực thi bên trong một integration wrapper. CUDA suite còn được chạy standalone thành công ở lượt dedicated verification.

Unit suite xác nhận cached pretraining, counts, RNG/seed, no fallback/download, finite raw head output, exactly-once normalization, dtype/shape/range/valid/mask guards, tamper checks, hook cleanup, strict state roundtrip, model/anomaly isolation và state không thay đổi. Không có dedicated test nào thực hiện optimizer/backward/training.

Source/test code đã freeze trước final dedicated runs/full regression; chỉ soạn FINAL documentation sau đó.

## Full regression result

Chạy sau dedicated suites pass: **2.134 passed, 0 failed, 1 warning, 699.63 s (11 phút 39 giây)**, exit 0. Đây là số thực tế của lần chạy Phase 3 closure, không tái sử dụng số phase trước. GPU integration wrapper trong full suite cũng pass.

Warning là deprecation FAISS/NumPy đã có, không đổi dependency để sửa ngoài scope. TypeScript/Vite build pass (22 modules, 511 ms Vite build). API/FAISS smoke pass: registry/reference load, finite/deterministic encoder embeddings, existing FAISS vectors/dimensions/self-query, API schema/routes/persistence/error paths, inactive fabric inspect HTTP 409. Build/test duration không phải inference latency hoặc SLA.

Full project suite hiện hữu có các synthetic fixture sanity tests cũ (bao gồm temporary optimizer/backward/training artifacts). Chạy nguyên suite theo yêu cầu regression, với DB/storage tạm; không train Phase 3 model hoặc tạo trained candidate của workstream Mock_Data. Các fixture checks cũ không biến thành model-quality evidence.

## Metrics

- **MOCK/SYNTHETIC:** software contract, determinism, numerical agreement, parameter count và inference allocator counters.
- **REAL:** không evaluate.
- **NOT MEASURED:** defect recall, precision, F1, IoU/Dice, unknown-defect recall, underkill/overkill, per-100 m rates, training fit/memory, P50/P95, throughput hoặc customer SLA. Model/acceptance quality fields vẫn null.
- Decoder/head untrained; không thể coi finite logits hay software tests như accuracy. Không fabric-defect quality thresholds được tạo/suy ra.

## Known limitations

Dataset nhỏ, mock-only; mỗi holdout chỉ một lineage component, không independent production-generalization evidence. Input 256 có thể mất chi tiết lỗi nhỏ; Phase 3 không giải quyết annotation/data diversity hoặc đánh giá morphology/quality.

Chỉ GPU inference batch=1 FP32 được chứng minh. Không có loss/optimizer/backward, training stability/VRAM, calibration, ONNX/TensorRT hay hybrid runtime evidence cho actual model này.

GPU integration wrapper hiện cần reviewed Windows `.venv-gpu`/RTX 3050 và fail closed khi thiếu, không âm thầm skip. CPU-only/cross-platform CI cần tách GPU job/gating theo quy trình được owner review; không tuyên bố portability chưa test.

## Risks

Giữ FP16 REJECTED, không fallback. Không promote Phase 17 research probe, không register/activate model/reference, không sửa FAISS, thresholds, anomaly serving cache, API/frontend runtime.

Hai fabric vẫn INACTIVE, active_reference null; release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Phê duyệt Phase 3 chỉ là phê duyệt software/model baseline, không phê duyệt trained model, production/customer acceptance hoặc bắt đầu Phase 4.

## Tiến độ so với yêu cầu

Phase 0/1/2 và Phase 3 GPU checkpoint đã được user approve. Dedicated Phase 3 CPU/unit/actual-loader integration/eager CUDA và full regression được ghi nhận ở FINAL report này. Phase 4 và các training workstream phases sau **chưa bắt đầu**.

## Manual verification

PowerShell tại project root, không đổi environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_model_baseline.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_model_baseline_integration.py -q
.\.venv-gpu\Scripts\python.exe tests/mock_model_cuda_suite.py
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
.\.venv\Scripts\python.exe scripts/prepare_mock_split.py --verify-existing --summary
.\.venv\Scripts\python.exe -m pip check
.\.venv-gpu\Scripts\python.exe -m pip check
.\.venv-tensorrt\Scripts\python.exe -m pip check
Get-FileHash -LiteralPath Data/Mock_Data/metadata/mock_supervised_manifest_v1.csv,Data/Mock_Data/metadata/mock_split_v1.json -Algorithm SHA256
```

Nested GPU suite phải exit 0, tests_run=5, passed=True, skipped=0, eager_pytorch/float32/batch=1, state roundtrip/determinism/isolation/cleanup True. Đây không phải training command; không có --train trong CLI Phase 3.

## Recommendation

**SAFE TO APPROVE**.

**SAFE TO APPROVE MOCK TRAINING PHASE 3** vì dedicated unit, actual-loader integration, required eager CUDA suite, full regression, ba pip checks và protected integrity đều pass. Khuyến nghị chỉ cho Phase 3 software/model baseline trên môi trường đã kiểm tra. Chờ user review; không bắt đầu Phase 4, không tự suy ra quyền train hay activate production candidate.

============================================================
MOCK TRAINING PHASE 3 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================
