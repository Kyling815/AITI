# Mock Training Phase 3 — GPU Environment / Eager CUDA Review Checkpoint

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE

Ngày: 2026-10-18, Asia/Bangkok.

**Đây là checkpoint môi trường theo chỉ thị mới nhất: setup + actual eager CUDA verification, sau đó STOP để review. Chưa tuyên bố hoàn tất toàn bộ Phase 3.** Chưa chạy dedicated Phase 3 unit/integration suites hoặc full regression của lần thay đổi này; không lấy số test của Phase 2 làm kết quả Phase 3.

## Goal

Tạo `.venv-gpu` độc lập để dùng eager PyTorch CUDA/torchvision/ResNet18 và hỗ trợ workstream supervised sau khi được phê duyệt. Không dùng TorchScript thay thế eager CUDA; không sửa `.venv`, `.venv-tensorrt`, driver, dataset, registry hay model artifacts. Chỉ FP32, batch=1; không loss/optimizer/backward/training/Phase 4.

## Dataset inspected

Mock source verifier re-audit và xác nhận immutable canonical manifest v1 / split v1. 565 physical Mock files, gồm 563 nguồn + 2 metadata; 250 canonical images (130 Good, 120 defect), 120 masks, hai fabric và 9 class đã audit.

Split không đổi: train 172, validation 38, test 40. Fabric 001 có 121 ảnh (61 Good/60 defect), Fabric 002 có 129 ảnh (69 Good/60 defect). Chỉ lấy một batch validation từ actual Mock loader để kiểm tra software forward; không đánh giá quality metrics hay tune trên test.

**Validation và test mỗi bên chỉ có MỘT connected lineage component. Chúng KHÔNG phải independent production-generalization evidence hoặc fresh production locked-test evidence.**

## Implementation

### Compatibility xác minh TRƯỚC cài package

| Thành phần | Giá trị / kết luận |
|---|---|
| Windows Python | CPython 3.11.9 x86_64 |
| GPU / capability | RTX 3050 Laptop GPU, 4 GB, compute capability 8.6 |
| NVIDIA driver | 610.62, giữ nguyên |
| Official matched pair | torch 2.8.0+cu129 / torchvision 0.23.0+cu129 |
| Runtime build | CUDA 12.9; không cài CUDA Toolkit / đổi system PATH |
| Native architecture | sm_86 có trong wheel; actual eager execution pass |
| New environment | .venv-gpu, include-system-site-packages=false |

Cặp 2.8.0/0.23.0 với cu129 được công bố cho Windows/Linux trong [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/). Python 3.11 nằm trong dải Python 3.9–3.13 của cặp 2.8/0.23 ở [torchvision compatibility matrix](https://github.com/pytorch/vision/blob/main/README.md). Đã xác minh có Windows cp311 wheels trên official [torch index](https://download.pytorch.org/whl/cu129/torch/) và [torchvision index](https://download.pytorch.org/whl/cu129/torchvision/).

Driver Windows CUDA 12.9 GA baseline là 576.02; 610.62 cao hơn mốc đó. Driver mới tương thích ngược với runtime cũ, theo [NVIDIA CUDA 12.9 release notes](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html). Con số CUDA UMD 13.3 từ nvidia-smi mô tả khả năng driver, không có nghĩa wheel đang dùng runtime 13.3; actual torch.version.cuda là 12.9.

Package torch/vision và dependency của chúng lấy từ official PyTorch cu129 index. NumPy 2.2.1/Pillow 11.0.0/Pydantic 2.10.4 khớp phiên bản data stack hiện hữu; Pydantic được cài từ PyPI official. Đây là bộ tối thiểu cho loader/model, không phải xác nhận toàn bộ future training stack/VRAM.

Lần pip đầu gặp ConnectionResetError; sử dụng `--use-feature=truststore` với OS trust store đã kết nối được. Không tắt TLS, không dùng trusted-host hoặc wheel không chính thức. Wheel torch tải khoảng 3,57 GB; pip cài duy nhất vào `.venv-gpu`.

### Actual model, normalization và isolation

Reuse nguyên `ResNet18UNet` hiện hữu: ResNet18 ImageNet1K_V1 encoder + U-Net-like decoder, audited `MockSegmentationTaxonomy`, output 9 channels. Encoder cached weights SHA-256: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Không download/sửa model weights; decoder/head vẫn **RANDOM / UNTRAINED**, không phải trained fabric-defect model.

Tham số: tổng **12.461.017** = encoder 11.176.512 + decoder 1.284.352 + head 153. Parameter bytes 49.844.068; buffers 38.584 bytes. Đây là tensor storage footprint, không phải tổng CPU process RAM hoặc VRAM training.

Model forward trả raw logits, không gọi predict/softmax/argmax. Chỉ eval + inference_mode; mọi gradient null, parameter/buffer state không đổi.

New checked handoff lấy RGB float32 [0,1], mask và valid_pixels trực tiếp từ Phase 2 loader; seal checksum của cả ba tensor. Model tự ImageNet-normalize một lần. Conv1 pre-hook so sánh input thực với (raw-mean)/std và kiểm tra đúng một invocation; không đưa expected tensor đã normalize vào model.

Đã reject: normalize lại ảnh actual loader; khai báo external normalization; và analytical counterexample mà ảnh đã normalize vẫn nằm trong [0,1]. Trường hợp cuối bị checksum guard chặn, không chỉ range check. **Không thể suy ra lịch sử normalization của một tensor tùy ý chỉ từ giá trị nếu vẫn trong [0,1]**: phải dùng trusted loader handoff/checksum, không tự seal lại một tensor đã biến đổi rồi coi là raw. Bare legacy forward vẫn là API tensor-level theo contract của nó.

Giữ nguyên mask int64 và valid_pixels bool ở output adapter, 49.152 valid pixels cho sample này; chưa implement loss/metrics. Storage của tất cả parameters/buffers không chia sẻ với một isolated CPU instance của anomaly class; instance đó không thay đổi. Không truy cập serving anomaly cache/registry và không sửa anomaly model.

### Eager CUDA / cleanup

torch và torchvision import thành công; torch.cuda.is_available=True; đúng RTX 3050/8.6/sm_86. Plain torchvision ResNet18 (weights=None, chỉ software smoke) được chuyển sang CUDA, eager forward [1,3,256,256] → [1,1000], finite.

Actual Phase 3 model, không phải probe Phase 17: **eager CUDA FP32 [1,3,256,256] → [1,9,256,256]**, finite raw logits. Eval lặp lại bitwise bằng nhau. CPU/GPU numerical software check có tolerance định trước atol=rtol=1e-4; observed max abs difference **0.000004410743713378906**. Đây không phải tolerance/acceptance threshold chất lượng model/customer.

Không TorchScript, ONNX, TensorRT, AMP hoặc FP16. Chỉ batch=1; chưa thử batch=2/4.

## Files created

- `backend/app/ai/mock_model_baseline.py`
- `scripts/check_mock_model_baseline.py`
- `scripts/check_mock_gpu_environment.py`
- `config/gpu_phase3/torch_requirements.txt`
- `config/gpu_phase3/app_requirements.txt`
- `config/gpu_phase3/environment_lock.txt`
- `docs/training/mock_phase_3_gpu_environment_report.md`
- `docs/training/mock_phase_3_gpu_environment_report.json`

Ngoài ra tạo directory `.venv-gpu/` (ignored), chứa package môi trường, không chứa trained candidate. Environment lock ghi actual installed distributions.

## Files modified

Chỉ `.gitignore`: thêm `.venv-gpu/` để tránh commit môi trường. Những local changes có sẵn ở README, Training_Instructions, executable, data archive và các phase trước được giữ nguyên. Không stage/commit/push.

## Data used

Chỉ actual Mock loader validation sample `fabric_001_0316d7c0c554c66a5e36` cho shape/math checks; một analytical RAM fixture cho negative normalization check. Không huấn luyện, tính recall/F1/IoU/Dice hoặc chọn hyperparameters bằng các output random này.

## Data excluded

Real_Wanek_Data, real factory NG/Good ngoài mock, historical/postmortem data và Phase 18 fresh-lock evidence không được dùng để evaluate/tune/train. Original copies/metadata Mock chỉ dùng scoped audit/lineage. Hash ngoài Mock chỉ là integrity check.

## Split / leakage checks

Canonical CSV SHA: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.

Split v1 SHA: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

Snapshot trước/sau: **1.000/1.000 Data/storage files giữ nguyên**, không thêm, mất hoặc đổi byte (565 Mock, 78 Real_Wanek, 357 storage). Bao gồm canonical CSV/split JSON, ảnh/mask, registry, FAISS/reference/model artifacts.

Old environment inventories và distribution RECORD SHA giữ nguyên: .venv **54** distributions, .venv-tensorrt **25** distributions. Đây là kiểm tra dependency inventory/RECORD, không tuyên bố hash mọi cache/bytecode của environment.

## Tests executed

| Check yêu cầu | Kết quả |
|---|---|
| import torch / torchvision trong .venv-gpu | PASS |
| CUDA available, RTX 3050, capability 8.6, sm_86 | PASS |
| Instantiate ResNet18, move CUDA, eager forward [1,3,256,256] | PASS |
| Actual ResNet18UNet 9-channel eager CUDA forward | PASS |
| Finite logits, raw logits, FP32/batch=1 | PASS |
| CPU eval repeat / TEMP state_dict strict save-load | PASS — bitwise |
| CUDA eval repeat | PASS — bitwise |
| Exactly-once normalization / 3 negative cases | PASS |
| valid_pixels preserved / independent anomaly storage | PASS |
| Parameter/buffer unchanged, no gradients | PASS |
| VRAM counters / tensor-reference cleanup / process exit | PASS — chi tiết dưới |
| pip check .venv | PASS — No broken requirements found |
| pip check .venv-gpu | PASS — No broken requirements found |
| pip check .venv-tensorrt | PASS — No broken requirements found |
| Dedicated Phase 3 unit suite | NOT RUN — chờ checkpoint review |
| Dedicated Phase 3 integration suite | NOT RUN — actual-loader CPU/GPU smoke đã chạy |
| Full project regression | NOT RUN — dừng theo checkpoint mới nhất |

### VRAM: allocator counters, MiB

| Stage | Allocated | Reserved | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|
| Cold context | 0.00 | 0.00 | 0.00 | 0.00 |
| Library-warmed baseline | 32.00 | 32.00 | 32.00 | 34.00 |
| Plain ResNet18 live | 77.44 | 128.00 | 104.07 | 128.00 |
| Plain ResNet18 cleanup | 32.00 | 32.00 | 104.07 | 128.00 |
| Actual Phase 3 model live | 86.16 | 136.00 | 119.67 | 136.00 |
| Actual model cleanup | 32.00 | 32.00 | 119.67 | 136.00 |

Các peak bao gồm workspace hiện diện, không trừ 32 MiB ra khỏi peak. Những số này không bao gồm toàn bộ driver/context/library overhead hoặc process khác; không phải training memory, batch-capacity proof, latency/throughput hay full-hybrid pipeline evidence.

Cleanup ban đầu fail vì so với cold zero baseline: sau cả hai model còn đúng 33.554.432 bytes allocated/reserved. Với CUBLAS_WORKSPACE_CONFIG=:4096:8, workspace này là 4096×1024×8 bytes; PyTorch 2.8 giữ theo handle/stream. Căn cứ [mã nguồn đúng tag v2.8.0](https://raw.githubusercontent.com/pytorch/pytorch/v2.8.0/aten/src/ATen/cuda/CublasHandlePool.cpp).

Đã sửa phép đo: init cuBLAS bằng một GEMM nhỏ TRƯỚC model, ghi cả cold/warm baseline, kiểm tra weakrefs của toàn bộ model parameters/buffers/input/output đều chết sau release, gc + empty_cache, allocator trở lại chính xác **32 MiB warm baseline** sau từng model. Không gọi private clearing API, không tắt workspace để làm đẹp kết quả. Sau process exit, nvidia-smi ghi **0 MiB used / 3962 MiB free**; không còn compute Python process của smoke. Driver vẫn 610.62.

## Full regression result

**Chưa chạy full regression của Phase 3** ở checkpoint này. Đúng yêu cầu mới nhất, dừng sau setup + eager verification để user review; không báo phase-complete hoặc tái dùng số test cũ. CPU smoke/actual-loader eager checks ở trên không thay thế dedicated suites/full regression trước khi đóng Phase 3.

## Metrics

MOCK/SYNTHETIC: software shape, normalization, determinism, parameter count, numerical agreement và VRAM smoke counters.

REAL: không evaluate.

NOT MEASURED: trained-model precision/recall/F1/IoU/Dice, unknown-defect recall, underkill/overkill, per-100 m rates, latency/throughput, training VRAM/fit, SLA hoặc acceptance criteria. Quality fields vẫn null. Decoder/head chưa train.

## Known limitations

Mới validate eager inference batch=1 trên một actual Mock loader batch; không chứng minh training stable/fit hoặc batch=2/4. Chưa loss/backward/optimizer, không benchmark/hybrid. Tensor-level bare API không thể tự biết normalization history khi values vẫn [0,1]; phải giữ checked handoff.

Validation/test mỗi phần chỉ 1 connected lineage component; dataset nhỏ và synthetic/derived. Không phải bằng chứng production-generalization độc lập, không fresh lock.

## Risks

Không promote Phase 17 probe, không register/activate candidate, không enable FP16/fallback. Hai fabric vẫn INACTIVE, active_reference null. Registry/API/frontend runtime không đổi; release giữ **BLOCKED BY DATA / TRAINED CANDIDATE** và acceptance metrics null.

Môi trường này chưa xác nhận mọi package cần cho training phase sau; không diễn giải pip check như security scan hoặc proof về model quality.

## Tiến độ so với yêu cầu

Phase 0/1/2 đã được user approve. Phase 3: CPU baseline + GPU environment/eager smoke checkpoint đã có; **chưa đóng Phase 3**. Còn dedicated unit tests, integration suite và full regression sau khi user review checkpoint. Phase 4 chưa bắt đầu.

## Manual verification

Chạy tại project root; không activate nhầm environment:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/check_mock_gpu_environment.py
.\.venv\Scripts\python.exe scripts/check_mock_model_baseline.py
.\.venv\Scripts\python.exe -m pip check
.\.venv-gpu\Scripts\python.exe -m pip check
.\.venv-tensorrt\Scripts\python.exe -m pip check
.\.venv-gpu\Scripts\python.exe -m pip freeze --all
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.free --format=csv,noheader
```

CUDA smoke phải exit 0, eager_pytorch, output [1,9,256,256], cleanup_verified=True và quality metrics null. Trong process có thể còn workspace 32 MiB; sau process exit context được giải phóng. Không chạy lệnh --train (không có flag đó).

Recreate chỉ khi directory mới/chưa tồn tại; không overwrite môi trường đang có:

```powershell
.\.venv\Scripts\python.exe -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install --use-feature=truststore --only-binary=:all: -r config/gpu_phase3/torch_requirements.txt
.\.venv-gpu\Scripts\python.exe -m pip install --use-feature=truststore --only-binary=:all: -r config/gpu_phase3/app_requirements.txt
```

Hai requirements files pin direct dependencies; environment_lock.txt là snapshot actual full installed distributions để review, không tự áp dụng vào environment cũ.

## Recommendation

Review compatibility, isolation, normalization guard và ý nghĩa cleanup counters. Sau phê duyệt checkpoint mới hoàn tất dedicated Phase 3 tests/full regression; không coi checkpoint này là approve Phase 4 hay cho phép training.

============================================================
GPU ENVIRONMENT SETUP + EAGER CUDA VERIFICATION COMPLETE
STATUS: WAITING FOR USER REVIEW
MOCK TRAINING PHASE 3 FULL CLOSURE: PENDING
PHASE 4 HAS NOT BEEN STARTED
============================================================
