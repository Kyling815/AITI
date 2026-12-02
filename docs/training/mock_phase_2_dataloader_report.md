# Mock Training Phase 2 — Preprocessing and Data Loader

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE

Ngày: 2026-10-18, Asia/Bangkok. Chỉ thực hiện Phase 2. Không bắt đầu Mock Phase 3/model baseline hoặc training run.

## Goal

Cung cấp supervised segmentation dataset/DataLoader chỉ dành cho Mock_Data, giữ nguyên split v1, aspect ratio và alignment ảnh/mask; Good background mask chỉ tồn tại khi load trong RAM. Không nối vào API hoặc production runtime.

## Dataset inspected

Source khởi tạo bằng cách verify/recompute immutable Phase 1 split và re-audit nguồn dưới `Data/Mock_Data`. Inventory hiện có: 565 physical files = 563 file nguồn + canonical CSV Phase 0 + split JSON Phase 1; không thêm file trong dataset ở Phase 2.

250 canonical images: 130 derived Good và 120 synthetic defect, với 120 binary defect masks. Hai fabric: fabric_001 có 121 ảnh (61 Good/60 defect); fabric_002 có 129 ảnh (69 Good/60 defect). Ảnh/mask canonical 1280×960. 62 known source groups, 8 source/content/mask connected components.

Nguồn Mock đầy đủ vẫn gồm 63 original copies, 80 legacy synthetic Good, 20 legacy synthetic defect và 20 masks, canonical 250 images/120 masks, 4 contact sheets, 6 metadata nguồn. Source audit kiểm tra 140 binary pairs tổng cộng; chỉ 120 canonical pairs dùng trong loader. Canonical ảnh input không trùng byte; mask templates trùng byte đã được giữ cùng split trong Phase 1.

## Implementation

### Reuse, không thay đổi legacy/production contract

Tái sử dụng `load_segmentation_sample`, `SegmentationPair`, `paired_segmentation_transform`, typed `SegmentationSample`, scoped path/SHA helpers và Phase 1 verifier hiện có.

Loader/taxonomy cũ chỉ cho phép một tập tên class legacy khác với mock, tự tính grouped split và resize trực tiếp về output rectangle. Vì thế dùng mock adapter riêng, không đổi `SegmentationDataset`, không nới taxonomy toàn cục, không gọi splitter cũ, không sửa model/runtime. `MockSegmentationTaxonomy` là subtype có validator riêng, chỉ nhận chính xác 9 class đã audit, không có ignore id.

Canonical source records giữ `origin=synthetic`/`annotation_source=synthetic_fixture` trong typed mock adapter để không bị hiểu thành annotation thật. Đây là mock synthetic/derived workstream, không tuyên bố source Good đã được human-verified cho production. Source_id dựa trên audited source_group; roll_id, lot_id, camera_id vẫn null, không suy ra từ legacy folder role.

### Input và normalization contract

- RGB uint8 tại original resolution, qua verified pair reader; grayscale được nhân thành 3 kênh. Reader tái sử dụng kiểm tra checksum, binary encoding, EXIF orientation, geometry và declared foreground.
- Defect mask binary 0/255 chuyển ở load time thành 0/class_id đúng taxonomy, không sửa source mask.
- Good có nhãn explicit từ audited Mock manifest: tạo mask int64 toàn 0 trong RAM. Không ghi background mask file; không áp dụng chính sách này sang Real_Wanek_Data.
- Letterbox isotropic, bilinear cho ảnh, nearest cho mask. 1280×960 → 256×192, pad top/bottom 32 pixels; ảnh pad RGB(128,128,128), mask pad 0. Optional 512: resize 512×384, pad 64 pixels top/bottom. Không kéo giãn thành vuông; rounding dimensions sai lệch tối đa nửa pixel.
- Output image float32 `[3,H,W]`, giá trị `[0,1]`; mask int64 `[H,W]`, IDs chỉ `0..8`.
- Normalize tại loader chỉ chia 255. Contract `rgb_float_0_1_imagenet_mean_std_in_model_v1` khớp model hiện hữu vốn tự trừ ImageNet mean/chia std bên trong; KHÔNG normalize ImageNet thêm lần nữa ở loader. Phase 3 phải kiểm tra lại tương thích này khi instantiate model.
- Trả thêm `valid_pixels` bool để phân biệt ảnh thật với padding/affine fill. Mask ngoài vùng valid luôn 0. Phase loss/metrics sau phải tôn trọng vùng valid để không làm đẹp chỉ số bằng padding background.
- Metadata `geometry` mô tả letterbox gốc (original/resized HW, padding LTRB, scale), không phải ma trận de-augmentation cho train.

### Augmentation — TRAIN ONLY

Mặc định: seed 42, horizontal flip probability 0,5; rotation ±3°; scale 1,00–1,05 (centered mild zoom/crop); brightness ±8%; contrast 0,92–1,08; Gaussian noise std 0,01 trên thang [0,1], clip về uint8. Không vertical flip, quarter-turn hoặc phép biến đổi mạnh.

Ảnh/mask/valid region dùng cùng affine và flip; ảnh bilinear, mask/valid nearest. Brightness/contrast/noise chỉ tác động ảnh. Seed được hash từ config seed + epoch + partition + sample_id, độc lập global RNG/worker ordering.

Nếu affine làm mất một class hoặc còn ít hơn 90% foreground pixels của class so với letterbox gốc, bỏ riêng affine, giữ base geometry, rồi vẫn có thể flip/photometric/noise; gắn `geometry_fallback`. Đây là heuristic bảo vệ transform có thể cấu hình, không phải acceptance threshold của model/customer. Không chứng minh mọi instance hoặc morphology đều nguyên vẹn.

Nếu ngay bước letterbox làm biến mất class, fail closed, không vẽ/invent foreground và không tự đổi resolution. Cần review resolution/preprocessing. Smoke hiện tại ở 256 không gặp trường hợp này trên 250 ảnh.

Validation/test luôn deterministic preprocessing, không augmentation kể cả config bật augmentation hoặc đổi epoch. Không model scoring/tuning trên test ở phase này; chỉ kiểm tra tensor/data contract.

### DataLoader

`MockDatasetSource` verify nguồn/split một lần, chia sẻ cho ba dataset. Snapshot split hash phải bind đúng JSON bytes đã verify; metadata thay đổi sau verify bị từ chối. Sample records là typed frozen records. Mỗi lần load kiểm tra lại path containment/link cùng checksum ảnh, mask và original source; không sinh lại split.

`make_mock_dataloader`: default batch=1, workers=0; hỗ trợ batch 1..4, workers 0..2 trên CPU. Train shuffle bằng private generator; val/test không shuffle, drop_last=False. Gọi `dataset.set_epoch(epoch)` trước khi tạo iterator; workers không persistent để nhận epoch mới. Integration đã kiểm tra Windows spawn 1 worker cho kết quả bằng 0 worker; chưa đo VRAM/GPU/batch capacity.

## Files created

- `backend/app/core/mock_segmentation_data.py`
- `backend/app/ai/mock_segmentation_dataset.py`
- `scripts/check_mock_dataloader.py`
- `tests/test_mock_segmentation_dataset.py`
- `tests/test_mock_segmentation_dataset_integration.py`
- `docs/training/mock_phase_2_dataloader_report.md`
- `docs/training/mock_phase_2_dataloader_report.json`

## Files modified

Không sửa file đã tồn tại trong Phase 2. Không đổi các file Phase 0/1, canonical CSV, split JSON, dependency, runtime hoặc registry. Các local changes có từ trước được giữ nguyên; không commit/stage/push. Frontend regression có thể tái tạo ignored build output, không sửa frontend source.

## Data used

Chỉ 250 canonical images trong Mock_Data được loader duyệt; original copies/metadata Mock chỉ dùng audit và lineage checks. Split giữ nguyên:

| Partition | Ảnh | Good | Defect | Fabric 001 | Fabric 002 | Augmentation |
|---|---:|---:|---:|---:|---:|---|
| Train | 172 | 95 | 77 | 83 | 89 | Có |
| Validation | 38 | 15 | 23 | 18 | 20 | Không |
| Test | 40 | 20 | 20 | 20 | 20 | Không |
| Tổng | 250 | 130 | 120 | 121 | 129 | Train only |

Cả 9 mask IDs được quan sát ở mỗi partition trong smoke, không class bị xóa hoàn toàn khỏi một ảnh defect. Epoch 0/default seed 42: 0 geometry fallbacks trên 172 train samples; không suy ra mọi epoch/seed đều như vậy.

| Class ID — name | Train | Validation | Test |
|---|---:|---:|---:|
| 0 — background | 95 | 15 | 20 |
| 1 — broken_or_loose_yarn | 12 | 4 | 2 |
| 2 — crease_or_pressure_line | 8 | 2 | 2 |
| 3 — foreign_fiber | 8 | 2 | 2 |
| 4 — hole_or_cut | 10 | 4 | 4 |
| 5 — missing_structure_or_loop | 7 | 3 | 2 |
| 6 — scratch_or_abrasion | 12 | 2 | 4 |
| 7 — stain_or_oil | 12 | 4 | 2 |
| 8 — texture_distortion | 8 | 2 | 2 |

Bảng là image-level class counts: background = ảnh Good, không phải toàn bộ background pixels. Giữ nguyên imbalance Phase 1; không tính “optimal” weights hoặc dùng test để điều chỉnh config.

## Data excluded

Không dùng Real_Wanek_Data, ảnh real Good/NG ngoài mock, test_image, historical factory data hoặc storage artifacts làm training/validation/tuning/headline metrics. Không load contact sheets/original/legacy synthetic packages như thêm canonical samples. Không dùng historical/postmortem/legacy locked role như fresh production lock.

Regression smoke đọc registry/reference/FAISS hiện hữu để kiểm tra tương thích; outside-data hash chỉ kiểm tra integrity, không ảnh hưởng split/model quality của workstream.

## Split / leakage checks

- Không augmentation trước split; không resplit hoặc copy sample vào partition khác.
- Phase 1 assignments vẫn 172/38/40; source_group, image/mask/source SHA và connected components disjoint như verifier đã kiểm tra.
- Hash split: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.
- Hash canonical CSV: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.
- Fingerprint source inventory: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.
- Legacy lot role chỉ diagnostic, không claim lot/roll/camera-disjoint. Validation/test mỗi phần vẫn chỉ 1 connected component.

Đối chiếu SHA-256 sau full regression: **1.000/1.000 file giữ nguyên**, gồm 565 Mock_Data, 78 Real_Wanek_Data và 357 storage. Không có file thêm, mất hoặc đổi nội dung trong ba root này. Canonical CSV, split JSON, source images/masks, registry và stored artifacts đều giữ nguyên. Việc đọc hash ngoài mock chỉ là integrity check.

## Tests executed

| Test | Result |
|---|---|
| Unit — `tests/test_mock_segmentation_dataset.py` | PASS — 49 passed, 2.36 s |
| Integration — `tests/test_mock_segmentation_dataset_integration.py` | PASS — 17 passed, 111.54 s |
| CLI default 256/batch=1 trên repository | PASS — đọc đủ 250 samples, observed IDs 0..8 mỗi partition, không write/training |
| Full pytest regression | PASS — 2.081 passed, 1 warning, 513.92 s |
| Frontend TypeScript/Vite build | PASS — 22 modules, Vite build 403 ms |
| Existing runtime/API/FAISS smoke | PASS — temporary DB/storage fixtures |
| Post-run SHA-256 integrity | PASS — 1.000/1.000 files unchanged |

Tests gồm scoped taxonomy không đổi legacy, config invalid/NaN/Inf/strong transforms, aspect ratio landscape/portrait/odd sizes, RGB [0,1], nearest labels, RAM Good mask, không mutate input/global RNG, paired affine/flip alignment, deterministic val/test, reproducible train seed/epoch, foreground disappearance/fallback guards, exact split provenance binding, stale image/mask/source/manifest, batch collation, missing split không tự tạo, Windows worker spawn và no-write CLI. IoU-like overlap trong analytical alignment test chỉ kiểm tra transform trên fixture, không phải model IoU.

Optional 512 đã kiểm tra analytical geometry và một repository sample validation + một test; chưa chạy model hoặc full 250-image smoke ở 512. Các unit/integration hoàn tất sau khi chốt code; không sửa source/test trong lúc full regression.

## Full regression result

Lệnh `scripts/check_phase0_baseline.py --regression --frontend` exit 0. Kết quả thực tế của lần chạy hiện tại: **2.081 passed, 0 failed, 1 warning, 513.92 s (8 phút 33 giây)**. Warning deprecation từ FAISS loader/NumPy, không sửa dependency trong phase này.

TypeScript/Vite build pass (22 modules, Vite build 403 ms). Smoke pass: existing registry/reference load, cached encoder finite/deterministic embeddings, FAISS dimensions/vectors/self-query, API contract/persistence/error paths. Cả fabric_001 và fabric_002 INACTIVE, active_reference=null, inspect trả 409 cho inactive fabrics. Mọi fixture kích hoạt giả chỉ nằm trong temporary DB/storage, không production registry. Build duration không phải inference/pipeline latency.

Full regression có các software sanity tests cũ sử dụng synthetic fixtures/training tạm và smoke inference encoder hiện hữu. Chúng không khởi chạy training workstream Mock_Data này, không tạo persistent Mock candidate, không làm acceptance evidence.

## Metrics

- **MOCK/SYNTHETIC:** inventory, loader counts, IDs, deterministic/data integrity contracts và geometry fallback count epoch 0.
- **REAL:** không evaluate, không có real factory quality metrics.
- **NOT MEASURED:** trained-model recall/precision/F1/IoU/Dice, unknown-defect recall, underkill/overkill, per-100 m rates, runtime P50/P95, throughput, VRAM hoặc customer SLA. Model fields vẫn null; thời gian test/build không phải latency pipeline.
- Chưa đo/class-weight pixel prevalence; valid-pixel counters trong machine report là diện tích vùng dữ liệu sau transform, không phải defect recall.

## Known limitations

- 256 làm giảm chi tiết lỗi nhỏ. Giữ class presence không đảm bảo giữ hoàn toàn hình thái hay mọi defect instance. Cần review visualization/morphology và optional 512 trước training/evaluation nghiêm túc.
- Mask là synthetic binary foreground của một class/ảnh; không biến thành human annotation thật hoặc suy ra multi-class overlap.
- Augmentation là cấu hình ban đầu nhẹ, không “tối ưu” dựa trên metric; area-retention guard chỉ heuristic.
- Valid padding mask đã có, nhưng training loss và model metric integration chưa được thực hiện ở phase này.
- Chưa instantiate/train CNN, chưa GPU/VRAM validation, chưa nối API/frontend/shadow, chưa ONNX/TensorRT.
- Windows worker=1 đã test; workers=2 được hỗ trợ nhưng chưa chạy riêng. Default workers=0 phù hợp debug/local nhỏ.
- Dataset vẫn nhỏ, mock-only, capture provenance không đầy đủ; hash không loại trừ near-duplicate morphology/generator family correlation.

## Risks

Không dùng kết quả loader/software tests như accuracy hoặc production evidence. Không tune checkpoint/threshold/config bằng model test metrics. Không promote Phase 17 research probe; TensorRT FP16 vẫn REJECTED, không fallback.

`fabric_001` và `fabric_002` vẫn INACTIVE, active_reference null. Registry/reference/FAISS/threshold/API behavior và Phase 18 acceptance metrics giữ nguyên. Release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Production activation sau này cần real reviewed labels/provenance, fresh disjoint locked test, full-hybrid evidence, owner-approved criteria và independent manual approval.

## Tiến độ so với yêu cầu

Phase 0/audit và Phase 1/split đã có; Phase 2 có software dataset/preprocessing/DataLoader và kiểm thử. Phase 3–14 workstream chưa bắt đầu. Không coi việc hoàn thành kiến trúc 18 phase là có trained/accepted production model.

## Manual verification

PowerShell tại project root, giữ nguyên environment/dependency:

```powershell
.\.venv\Scripts\python.exe scripts/check_mock_dataloader.py --size 256 --batch-size 1
.\.venv\Scripts\python.exe scripts/prepare_mock_split.py --verify-existing --summary
.\.venv\Scripts\python.exe -m pytest tests/test_mock_segmentation_dataset.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_segmentation_dataset_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
Get-FileHash -LiteralPath Data/Mock_Data/metadata/mock_split_v1.json -Algorithm SHA256
```

CLI phải exit 0, counts 172/38/40, image-size 256, mask IDs 0..8; augmentation_enabled chỉ train=True. Recall/precision/F1/IoU/Dice null, masks_written/training_started/production_approved/next_phase_started=False. Không có flag --train và không tạo output dưới dataset/storage.

Ví dụ sử dụng loader (không khởi tạo model/training):

```python
from pathlib import Path
import torch
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, make_mock_dataloader

source = MockDatasetSource(Path('Data/Mock_Data'))
dataset = source.dataset('train')
dataset.set_epoch(0)
batch = next(iter(make_mock_dataloader(dataset, batch_size=1, num_workers=0)))
assert batch['image'].shape == (1, 3, 256, 256)
assert batch['mask'].shape == (1, 256, 256)
assert batch['valid_pixels'].dtype == torch.bool
```

## Recommendation

Review aspect-ratio/padding policy, train augmentation bounds, valid-region contract và hạn chế morphology ở 256. Nếu chấp nhận thì phê duyệt Phase 3 để instantiate independent ResNet18 + U-Net-like decoder 9 channels, xác nhận input normalization/forward/save-load; chưa làm tại phase này. Training loop/run phải chờ phase được phê duyệt tương ứng.

============================================================
MOCK TRAINING PHASE 2 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================
