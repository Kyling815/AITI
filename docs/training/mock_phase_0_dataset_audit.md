# Mock Training Phase 0 — Dataset Audit and Canonical Manifest

**MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT**

**NOT PRODUCTION EVIDENCE**

Ngày: 2026-10-18, Asia/Bangkok. Chỉ thực hiện Phase 0; không train, không chia train/validation/test, không tune thresholds, không chạy Phase 1.

## Goal

Audit mọi file trong `Data/Mock_Data/`, kiểm tra số lượng/nhãn/mask/lineage và tạo canonical CSV cho taxonomy 9 class được yêu cầu, không sửa dữ liệu gốc.

Kết luận audit: **`Data/Mock_Data/fabrics/` phù hợp làm canonical supervised dataset cho workstream MOCK này**, gồm 250 ảnh và 120 mask binary defect. Đây là canonical inventory để review, chưa phải một dataset đã chia split hoặc được phép train.

## Dataset inspected

Chỉ đọc dataset bên trong `Data/Mock_Data` cho audit/canonical decisions. Không dùng `Data/Real_Wanek_Data`, đường legacy bên ngoài scope, `test_image`, storage references hoặc dữ liệu production để xác định training/validation/metrics của workstream.

### Physical inventory thực tế

| Nhóm | Fabric 001/A | Fabric 002/B | Tổng |
|---|---:|---:|---:|
| `original/` copies trong package cũ | 36 | 27 | 63 |
| `synthetic_good/` trong package cũ | 40 | 40 | 80 |
| `synthetic_defect/` trong package cũ | 10 | 10 | 20 |
| `defect_masks/` trong package cũ | 10 | 10 | 20 |
| Canonical derived Good images | 61 | 69 | 130 |
| Canonical synthetic defect images | 60 | 60 | 120 |
| Canonical synthetic masks | 60 | 60 | 120 |

Ngoài ra: 4 contact sheets và 6 metadata nguồn (3 CSV, 2 JSON, 1 README). Tổng nguồn **563 file**, trong đó **557 raster**. Có **413 input/source images**, 140 masks và 4 contact sheets; 413 không phải số sample sẽ đưa vào train.

Sau khi tạo canonical CSV mới: **564 physical files = 563 file nguồn giữ nguyên + 1 generated metadata CSV**. Không tính generated CSV thành ảnh/sample mới. Bộ Data tổng thể tăng đúng một file metadata; ảnh/mask nguồn không đổi.

### Kích thước/encoding đã đọc được

- 63 original copies: grayscale `L`, 2592×1944.
- 490 crop/sample/mask rasters: grayscale `L`, 1280×960, gồm 350 derived/synthetic sample images và 140 masks.
- Contact sheets: 2 RGB 1280×448 và 2 RGB 1280×896; không dùng làm sample.
- Không có raster không đọc được; không missing referenced image/mask hoặc orphan image/mask trong cấu trúc đã nhận diện.
- JSON metadata parse được; ba CSV nguồn có 100, 121 và 129 rows. Mọi file nguồn được hash, không chỉ đếm dòng theo prompt.

## Implementation

Thêm scoped audit/CSV publisher riêng cho mock workstream; reuse các helper SHA, image metadata và binary mask geometry hiện hữu. Không import model/trainer hoặc production services để audit dataset.

- Manifest path phải relative, resolve trong Mock_Data; absolute path, path escape, symlink/junction/reparse point trong scope bị từ chối.
- Đối chiếu manifest `quality`/`defect_category` với folder, class mapping và origin declaration; không gán defect class chỉ từ filename.
- Kiểm tra checksum, readable pixels, geometry, EXIF, single-channel và binary 0/255, foreground không rỗng với defect.
- Canonical defect mask phải ghép đúng image stem + `_mask`, đúng class, không tham chiếu lặp ảnh/mask, không orphan masks.
- Tạo CSV deterministic theo fabric/path, exclusive create; existing identical giữ nguyên, existing khác bytes bị từ chối. Publisher audit lại trước ghi để chặn stale/wrong-root report.
- Không ghi pixel mask; Good giữ `mask_path` và `mask_sha256` rỗng. Empty mask tại load time thuộc Phase 2 sau approval, chưa thực hiện.
- Old project audit integration test được điều chỉnh để phân biệt **source corpus cố định** với generated Mock metadata. Vẫn pin 645 file nguồn/archive cũ và 634 raster của toàn Data; không nới integrity checks cho ảnh mới/thiếu ảnh.

### Canonical CSV

File: `Data/Mock_Data/metadata/mock_supervised_manifest_v1.csv`.

**Đường dẫn trong CSV tính từ `Data/Mock_Data/`, không phải từ thư mục `metadata/`.** Đây là inventory CSV riêng, chưa phải JSON input trực tiếp cho legacy trainer CLI.

13 field yêu cầu đều có: `sample_id`, `image_path`, `mask_path`, `fabric_id`, `class_name`, `class_id`, `is_good`, `source_group`, `lot_group`, `origin`, `image_sha256`, `mask_sha256`.

Các field bổ sung: `source_image_path`, `source_sha256`, `source_manifest`, `source_manifest_line`, `declared_subset`, `crop_box_xywh`, `mask_encoding`, `lot_group_verified_capture`, `mock_data`, `production_approved`.

- `source_group = source_sha256:<SHA của original copy trong Mock_Data>`; không đọc ảnh gốc bên ngoài Mock_Data để tạo group.
- `origin=derived_good` với Good crop; `synthetic_defect` với defect generated. Không đổi chúng thành human-reviewed real factory data.
- `lot_group` chỉ giữ cột `lot` cũ, ví dụ `lot_001`; `lot_group_verified_capture=false`, không giả real lot/roll/camera ID.
- `declared_subset` lưu role cũ để truy vết, **không phải split mới của workstream**.
- Tất cả rows `mock_data=true`, `production_approved=false`.

SHA-256 CSV: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.

Fingerprint 563 source files (relative path, bytes, SHA; không gồm generated metadata): `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`. Thuật toán được ghi trong service; đây là reproducibility fingerprint, không phải production dataset approval.

### Taxonomy và per-class counts

Giữ nguyên thứ tự 0..8 theo yêu cầu. Cột background đếm ảnh Good, **không** phải số ảnh có pixel nền: ảnh defect cũng có pixel background.

| ID | Class | Fabric 001 | Fabric 002 | Tổng ảnh | Known source groups | Foreground pixels đo trên mask |
|---:|---|---:|---:|---:|---:|---:|
| 0 | background / Good | 61 | 69 | 130 | 62 | NOT MEASURED — chưa có Good mask |
| 1 | broken_or_loose_yarn | 9 | 9 | 18 | 18 | 23.716 |
| 2 | crease_or_pressure_line | 6 | 6 | 12 | 12 | 193.280 |
| 3 | foreign_fiber | 6 | 6 | 12 | 12 | 22.404 |
| 4 | hole_or_cut | 9 | 9 | 18 | 18 | 70.670 |
| 5 | missing_structure_or_loop | 6 | 6 | 12 | 12 | 120.882 |
| 6 | scratch_or_abrasion | 9 | 9 | 18 | 18 | 176.378 |
| 7 | stain_or_oil | 9 | 9 | 18 | 18 | 116.446 |
| 8 | texture_distortion | 6 | 6 | 12 | 12 | 230.074 |
| | **Tổng** | **121** | **129** | **250** | **62 distinct canonical groups** | Không phải model metrics |

Defect image-count imbalance là 18 so với 12 ảnh/class, nhưng pixel imbalance khác đáng kể. Chưa đặt class weights hoặc kết luận weights tối ưu.

### Mask alignment và ý nghĩa class IDs

- **120/120 canonical defect images có 120 mask paths riêng**, ghép 1:1, đúng geometry và binary 0/255.
- **20/20 legacy defect pairs** cũng hợp lệ binary geometry nhưng bị loại khỏi canonical multiclass dataset.
- Tổng audit: **140/140 binary pairs hợp lệ**, không có Good mask trong nguồn.
- Mask nguồn **không chứa multiclass IDs 1..8**. `class_id` trong CSV khai báo rằng foreground 255 của ảnh thuộc class tương ứng theo curated manifest; loader Phase 2 phải map có chủ đích ở load time sau approval. Không rewrite source masks trong Phase 0.
- Geometry hợp lệ và synthetic class declarations không chứng minh human semantic accuracy hoặc real factory defect quality.

## Files created

1. `backend/app/services/mock_dataset_audit.py`
2. `scripts/audit_mock_dataset.py`
3. `tests/mock_dataset_audit_fixtures.py`
4. `tests/test_mock_dataset_audit.py`
5. `tests/test_mock_dataset_audit_integration.py`
6. `Data/Mock_Data/metadata/mock_supervised_manifest_v1.csv` — local dataset artifact, Git-ignored theo policy hiện tại.
7. `docs/training/mock_phase_0_audit.json`
8. `docs/training/mock_phase_0_dataset_audit.md`

## Files modified

`tests/test_training_data_audit_integration.py`: không đếm generated Mock metadata như source corpus mới; giữ nguyên các assertions pixel/image/label/provenance cũ.

Các thay đổi README, Training_Instructions, data-layout/audit cũ, binary và local files đã tồn tại trước lượt này không phải implementation mới của Mock Phase 0 và không bị stage/commit/reset. Không sửa original manifests, ảnh/mask, real dataset, registry, FAISS, model artifacts hoặc deployment flags.

## Data used

Chỉ `Data/Mock_Data` cho audit/canonical decisions: curated CSVs + referenced images/masks; original copies **bên trong Mock_Data** để kiểm tra known lineage; package cũ/contact sheets/metadata chỉ để inventory và consistency audit.

Không có sample được đưa qua trainer, model inference, augmentation, threshold tuning hoặc quality evaluation trong Phase 0.

## Data excluded

- 4 contact sheets: không phải sample.
- 63 original copies: dùng cho source lookup trong scope, không tự thêm vào canonical training rows.
- 80 `synthetic_good` + 20 legacy `synthetic_defect`: không nhập vào canonical 250 rows. Legacy defect names không khớp 1:1 taxonomy mới, không auto-map các tên gần giống.
- 20 legacy masks: audit cấu trúc nhưng không làm multiclass GT của canonical dataset.
- Mọi real/production/historical input ngoài Mock_Data, gồm Real_Wanek_Data và Phase 18 fresh locked-test evidence.
- Phase 17 untrained probe không dùng làm trained model hoặc training artifact cho workstream.

## Split / leakage checks

**Chưa tạo split.** Không có train/validation/test assignments mới, không chạy augmentation.

| Kiểm tra | Kết quả thực tế | Diễn giải |
|---|---|---|
| Byte-identical raster groups trong Mock_Data | 59 nhóm, 59 extra files | Các nhóm này là **mask-only**, không phải duplicate input images |
| Byte-identical canonical images | 0 nhóm | Không chứng minh ảnh/crops độc lập; near-duplicate không bị hash phát hiện |
| Conflicting class labels cho cùng canonical image SHA | 0 nhóm | Không phát hiện xung đột byte-level trong canonical set |
| Known canonical root-source groups | 62 | Từ SHA của original copies; nhỏ hơn 250 sample rows |
| Shared source/crop templates | 112 nhóm | Cùng source hash và crop declaration; không gọi mọi nhóm là duplicate pixels |
| Source groups dùng nhiều legacy roles | 62 | 31 reference/adapter, 13 validation_good/validation, 18 locked_good/locked |
| Real lot/roll/camera independence | UNVERIFIED | Folder lot-like không chứng minh acquisition provenance |

Các role trùng ở trên thường nằm trong cùng coarse development/validation/old-locked partition; **không tuyên bố 62 nhóm đều là train/test leakage đã xảy ra**. Đây là cảnh báo không random split samples hoặc copy role cũ thành split mới mà không review lineage.

59 nhóm mask bytes trùng giữa các mẫu, gồm các template across-fabric. Dù ảnh không byte-identical, repeated synthetic mask morphology có thể làm development test dễ hơn thực tế. Phase 1 cần report mask-template overlap và quyết định group/holdout policy; mask hash trùng tự nó không chứng minh input ảnh cùng capture.

Các subset tên `locked`/`locked_good` là legacy MOCK roles đã được xem, không phải fresh production locked test. Giữ provenance đó trong CSV; nếu được duyệt Phase 1, chỉ được xây development split trong scope MOCK và báo đúng limitations, không gọi là fresh/production acceptance.

## Tests executed

| Test | Result |
|---|---|
| `python -m pytest tests/test_mock_dataset_audit.py -q` | PASS — **25 passed, 6.64 s** |
| `python -m pytest tests/test_mock_dataset_audit_integration.py -q` | PASS — **4 passed, 20.27 s** |
| Repository scoped audit | PASS — no audit errors; valid canonical inventory, every source file hashed |
| Canonical exclusive publication | PASS — created 250-row CSV, original images/masks untouched |
| Full regression | PASS — **1.975 passed, 1 warning, 366.56 s** |
| Frontend + runtime/API/FAISS smoke | PASS — 22 modules; build 486 ms; existing behavior preserved |
| Final source/outside integrity comparison | PASS — **563/563** original Mock files và **435/435** outside protected files không đổi SHA |

Unit tests dùng TEMP structural fixtures để exercise invalid paths, reparse refusal, corrupt images/masks, wrong dimensions/encoding, empty defect mask, orphan/Good mask, unknown classes, duplicate references, conflicting labels, stale audit và exclusive/idempotent CSV. Fixture arithmetic/labels không phải trained-model evidence.

## Full regression result

Command hiện có `.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend` kết thúc **exit 0**: **1.975 passed, 1 warning in 366.56 s**. Đây là kết quả thực tế, không suy từ số phase/test trước. Warning FAISS/NumPy private namespace đã có từ trước; không đổi dependency để che warning. Source code đã ngừng chỉnh sửa trước khi chạy lượt full này.

Frontend TypeScript/Vite build PASS (22 modules, 486 ms); runtime/API/FAISS smoke PASS, hai fabric INACTIVE tiếp tục bị từ chối inspection. Mọi fixture activation/inference test dùng phạm vi TEMP/isolated, không activate registry thật.

Đối chiếu toàn bộ 563 file Mock nguồn và 435 file `Real_Wanek_Data`/storage ngoài scope với hash đầu lượt: **0 changed/missing source files, 0 changed/missing protected outside files**. Chỉ thêm canonical CSV trong Mock_Data. Hash ngoài scope chỉ phục vụ kiểm tra bảo toàn file, không phải real-data evaluation hoặc input cho canonical decisions.

Full regression có thể đọc fixture/reference artifacts của project để bảo toàn phần mềm, nhưng không dùng chúng làm training/validation inputs hoặc headline quality metrics của workstream Mock_Data.

## Metrics

- **MOCK/SYNTHETIC:** inventory, per-fabric/class counts, measured synthetic foreground pixels, binary geometry checks và duplicate/lineage findings ở trên. Tất cả thuộc mock development, không phải model performance.
- **REAL:** không có real-factory quality metrics. Original image copies/derived Good nằm trong Mock_Data không biến báo cáo thành human-reviewed real factory evidence.
- **NOT MEASURED:** train/val/test loss, recall, precision, F1, IoU/Dice của model, unknown recall, factory underkill/overkill, per-100 m rates, latency/throughput/VRAM. Model metrics giữ null, không tạo perfect-score placeholder.

## Assumptions

1. Curated CSV declarations + matching folder/pair là nguồn mapping class cho synthetic experiment; chưa có human semantic verification độc lập.
2. `source_image` liên kết với original basename đúng fabric trong Mock_Data. SHA groups giúp pin bản copy hiện có, không xác minh acquisition bên ngoài scope.
3. Good được khai báo trong mock manifest, không có mask nguồn. Phase 0 không suy ra real factory defect-free attestation.
4. `lot_group` là lot-like metadata cũ, không real acquisition lot_id.
5. Canonical selection chỉ chọn `fabrics/`; không tự thêm sample từ package legacy để tăng dataset size.
6. Chưa có quyết định split ratios/class coverage hoặc policy chống shared-mask-template leakage; thuộc review/Phase 1 tiếp theo.

## Known limitations

- Audit structural, không phải visual/human review của chất lượng semantic masks.
- SHA chỉ bắt duplicate bytes; không bắt mọi near-duplicate hoặc crop overlap không khai báo.
- `crop_box_xywh` giữ declaration cũ để so reuse; chưa chứng nhận mọi phép biến đổi/generator provenance bên ngoài repo.
- CSV mới chưa nạp trực tiếp vào legacy trainer. Global `SegmentationTaxonomy` hiện vẫn có whitelist legacy, chưa hỗ trợ tám tên class mock mới; Phase 0 **không đổi global taxonomy/runtime**. Mock-scoped adapter/contracts cho loader/model phải được thiết kế trong phase được duyệt tương ứng.
- Legacy trainer yêu cầu verified roll grouping; mock lot folders không được dùng để giả real roll IDs. Mock-specific grouping/training policy phải được triển khai rõ ràng sau approval, không bypass production gate.
- Chưa build mock-only anomaly memory, chưa chứng minh baseline anomaly artifacts cũ đáp ứng scope-only rule cho comparison tương lai. Phase comparison phải review provenance/reference/threshold exposure, không mặc định dùng production artifacts ngoài scope làm headline mock result.

## Risks

Random image split sẽ rò source/crop templates; repeated mask morphology có thể làm held-out mock test lạc quan. Trộn package cũ với taxonomy gần giống tạo label noise. Auto-convert binary 255 thành class ID sai làm hỏng loss mà vẫn có tensor đúng shape. Dùng tên lot như metadata thật hoặc gọi legacy mock test là fresh production test đều sai scope.

## Manual verification

Chạy từ project root trong PowerShell:

```powershell
# Read-only; audit chỉ Mock_Data, không train/split/activate.
.\.venv\Scripts\python.exe scripts/audit_mock_dataset.py --summary

# Chi tiết từng file, mask pair, duplicates, lineage: JSON in stdout.
.\.venv\Scripts\python.exe scripts/audit_mock_dataset.py

# Existing identical CSV được giữ nguyên; khác bytes phải STOP, không overwrite.
.\.venv\Scripts\python.exe scripts/audit_mock_dataset.py --write-canonical --summary

$rows = Import-Csv Data/Mock_Data/metadata/mock_supervised_manifest_v1.csv
$rows.Count
$rows | Group-Object fabric_id,class_name | Select-Object Name,Count
Get-FileHash Data/Mock_Data/metadata/mock_supervised_manifest_v1.csv -Algorithm SHA256

.\.venv\Scripts\python.exe -m pytest tests/test_mock_dataset_audit.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_dataset_audit_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```

Kỳ vọng: source files 563, physical files 564, canonical rows 250 (130 Good + 120 defect), valid mask pairs 140, canonical mask pairs 120, errors rỗng, class IDs 0..8, `split_created=false`, `training_started=false`, `masks_written=false`, `next_phase_started=false`.

## Recommendation

**SAFE TO APPROVE — MOCK TRAINING PHASE 0 ONLY.** Full regression đã PASS. Canonical inventory và mapping class đủ để review bước split mock tiếp theo; không phải approval train/model quality/production.

Chờ explicit approval trước Mock Training Phase 1. Giữ nguyên hai fabric INACTIVE, FP16 deployment REJECTED, không production registry writes, không Phase 18 acceptance hoặc tự động promotion.

============================================================
MOCK TRAINING PHASE 0 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================
