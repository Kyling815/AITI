# Training Phase 0 — Data Readiness Audit

## Goal

Xác định dữ liệu hiện có có đủ để train segmentation CNN bằng nhãn thật hay không. Kết luận: **BLOCKED BY DATA**. Đây là kiểm kê dữ liệu và kiểm thử phần mềm, không phải training, đánh giá model hay production acceptance.

Ngày kiểm kê: 2026-10-15 (Asia/Bangkok). Chỉ Training Phase 0 được thực hiện; Training Phase 1 chưa bắt đầu.

## Repository/data inspected

- `Data/raw/Company/real/`, `Data/raw/Company/fabric_synthetic_testset/`, `Data/raw/Company/fabrics/`: ảnh, mask, ba CSV, README và generation summaries.
- `storage/metadata/company_demo_manifests/*.csv`, `report.json` và `storage/metadata/extended_dataset_manifests/*.csv`: các view dữ liệu và split cũ, không cộng dồn thành ảnh mới.
- `config/company_demo_fabrics.json`: đối chiếu tên fabric với ID; không suy đoán fabric cho ảnh unclassified.
- `backend/app/ai/segmentation_dataset.py`, `scripts/prepare_company_demo_manifests.py`, `scripts/prepare_extended_datasets.py`: hiểu encoding và nguồn sinh dữ liệu; không chạy generator/trainer.
- `backend/app/db/models.py` và `storage/app.db` mở read-only: 99 inspections, 73 detected_defects, 0 feedback. Bounding box trong DB là dự đoán của model, không phải human ground truth.
- Registry, Phase 17 research probe và Phase 18 release governance chỉ được kiểm tra để giữ nguyên các giới hạn đã duyệt.

## Implementation

Thêm audit CLI chỉ đọc, không import trainer/model, không chia dataset, không tạo nhãn, không resize hoặc sửa ảnh/mask. Công cụ kiểm tra SHA-256, khả năng đọc ảnh, geometry/encoding mask, annotation bbox dạng COCO/VOC/YOLO, tồn tại đường dẫn, source ancestry và metadata roll/lot/camera. Exit code 0 nghĩa là audit chạy thành công, **không** có nghĩa được phép train; phải đọc trường `status`.

Phân biệt file vật lý, sample row, source gốc, bản sao và ảnh dẫn xuất. Gộp alias fabric từ config trước khi so sánh source. ID source dựa trên khai báo manifest, chưa có capture attestation; không dùng tên file để xác định defect class.

Các trường `human_*verified` là số bằng chứng được xác nhận có trong phạm vi repository này, không phải kết quả tự động xác minh nội dung ảnh. Không có bằng chứng nhãn pixel thật để cho phép giữ lại taxonomy train nào; công cụ hiện nhận diện các dialect manifest đang có, không phải bộ chứng nhận annotation tổng quát cho mọi dataset tương lai.

## Files created

- `backend/app/services/training_data_audit.py`
- `scripts/audit_training_data.py`
- `tests/test_training_data_audit.py`
- `tests/test_training_data_audit_integration.py`
- `docs/training/data_readiness_report.md`

## Files modified

Không chỉnh sửa file có sẵn trong workstream này. Các thay đổi từ 18 phase trước và file người dùng được giữ nguyên. Không đổi dependency, driver, runtime, API, registry, FAISS, threshold, reference, ảnh hay model artifact.

## Data used

Chỉ đọc để audit, **không dùng để train**.

| Nhóm dữ liệu | Số lượng | Diễn giải |
|---|---:|---|
| File trong `Data/` | 643 | 634 raster + 3 CSV + 2 JSON + README + 3 gitkeep |
| Ảnh Good gốc được repo khai báo REAL | 63 | Fabric A: 36; B: 27; 63 SHA khác nhau; chưa xác minh acquisition/empty-mask annotation |
| Ảnh NG gốc được repo khai báo REAL | 14 | `real/unclassified/defect`; 14 SHA khác nhau; chưa xác minh class, fabric, mask hoặc provenance |
| Bản sao nguồn trong `original/` | 63 | Không phải 63 nguồn mới |
| Good crop/biến thể khai báo từ ảnh thật | 130 | Curated A: 61, B: 69; không phải 130 capture độc lập |
| SYNTHETIC Good | 80 | 40/fabric trong package cũ |
| SYNTHETIC defect | 140 | Curated 120 + package cũ 20 |
| SYNTHETIC masks | 140 | 140/140 pair hợp lệ geometry và binary encoding; không phải nhãn pixel thật |
| Contact sheet/montage | 4 | Không phải sample train |
| Bbox-only annotation được nhận diện trong `Data/` | 0 | 20 bbox trong generator notes đi kèm mask synthetic; crop box không phải defect box |
| Human-verified real defect masks | 0 | Chặn supervised segmentation thật |
| Human-verified real Good empty-mask attestations | 0 | Không tự sinh mask zero rồi gọi là nhãn người |

Đối soát raster: 63 + 14 + 63 + 130 + 220 + 140 + 4 = **634**. Có **122 nhóm SHA trùng**, mỗi nhóm hai file, tức 122 file dư theo byte và **512 raster byte-unique**. Con số 512 bao gồm mask/montage và ảnh dẫn xuất, không phải 512 nguồn độc lập. Hash khác nhau cũng không chứng minh hai ảnh chụp độc lập.

### Manifest và split hiện có

Ba CSV trong `Data/` có 350 row sample: curated 121 + 129 và synthetic package 100. Tất cả đường dẫn sample/mask hiện có, không phát hiện raster không đọc được. Trong 634 raster, bốn file ngoài các nhóm sample/source/mask nhận diện là các `*_contact.jpg` montage.

| View metadata | Row | File ảnh hiện có | Mask hiện có |
|---|---:|---:|---:|
| company demo all | 250 | 250 | 120 |
| extended company_all | 177 | 177 | 20 |
| company_reference_candidates | 63 | 63 | 0 |
| company_augmented_reference_candidates | 126 | 126 | 0 |
| company_synthetic_all | 100 | 100 | 20 |
| company_synthetic_train | 76 | 76 | 13 |
| company_synthetic_test | 24 | 24 | 7 |
| company_train | 153 | 153 | 13 |
| raw_all | 10.375 | 177 | 20 |

Các view trên dùng lại ảnh đã kiểm kê. 126 augmented reference candidates gồm Good thật và synthetic Good của train cũ, không phải 126 Good capture mới. `raw_all` tham chiếu **10.198 ảnh không tồn tại** trong workspace (khai báo các dataset ngoài như DME/WFDD/Lusitano); không được tính là dữ liệu local đã sẵn sàng.

Curated roles: reference 73 Good; adapter_train 55 synthetic defect; validation 17 Good + 25 synthetic defect; historical locked 40 Good + 40 synthetic defect. Không role nào là fresh training/locked-test evidence đã được xác minh cho workstream mới.

### Per-class counts

Tất cả số trong cột thứ hai dưới đây là **SYNTHETIC**, giữ nguyên legacy label để audit, không tự ánh xạ thành nhãn thật:

| Legacy defect label | Synthetic samples |
|---|---:|
| broken_or_loose_yarn | 18 |
| broken_yarn | 1 |
| crease_or_pressure_line | 12 |
| crease_pressure_band | 1 |
| crease_pressure_line | 1 |
| dropped_stitch_ladder | 1 |
| foreign_fiber | 14 |
| hole_missing_structure | 1 |
| hole_or_cut | 19 |
| local_texture_distortion | 1 |
| missing_loop_cluster | 1 |
| missing_structure_or_loop | 12 |
| nap_direction_change_rub_mark | 1 |
| needle_line_vertical | 1 |
| oil_stain | 2 |
| particle_contamination | 1 |
| pile_clump_matted_patch | 1 |
| pile_loss_bald_spot | 1 |
| pulled_yarn_snag | 1 |
| scratch_or_abrasion | 18 |
| stain_or_oil | 18 |
| surface_scratch_abrasion | 1 |
| texture_distortion | 12 |
| vertical_streak_finish_inconsistency | 1 |
| **Tổng** | **140** |

Curated riêng có 120 defect: broken_or_loose_yarn 18, crease_or_pressure_line 12, foreign_fiber 12, hole_or_cut 18, missing_structure_or_loop 12, scratch_or_abrasion 18, stain_or_oil 18, texture_distortion 12. 20 defect còn lại thuộc package synthetic cũ.

| Potential taxonomy | Verified real pixel-labeled images | Đủ nhãn thật? |
|---|---:|---|
| background | 0 | Không |
| scratch | 0 | Không |
| stain | 0 | Không |
| stripe | 0 | Không |
| hole | 0 | Không |
| missing_fabric | 0 | Không |
| wrong_color | 0 | Không |
| wrinkle | 0 | Không |
| spot | 0 | Không |
| broken_or_loose_yarn | 0 | Không |

**Không có class nào đủ bằng chứng nhãn thật để giữ lại cho training hiện tại.** Taxonomy train chưa được chốt (`null`), không chỉnh taxonomy hiện hữu. Các tên IQC_Spot/IQC_Stain/IQC_Contamination… của 14 ảnh NG chỉ là gợi ý tên file, không phải ground truth. Bản thân background/Good cũng cần người xác nhận vùng không lỗi.

### Provenance và leakage

| Kiểm tra | Kết quả | Ý nghĩa |
|---|---|---|
| roll_id / lot_id / camera_id | Thiếu ở toàn bộ 350 canonical sample rows cho từng trường | Không thể xác nhận roll/lot/camera-disjoint; kết quả là UNKNOWN, không phải PASS |
| source_image/source_original | Có khai báo nguồn ở 350 row | Chưa có source_id toàn cục/capture log; không chứng nhận provenance thật |
| lot_001/002/003 trong path/cột lot | Tên nhóm sinh theo split | Không được coi là acquisition lot_id |
| Curated development / validation / historical_locked | 0 source conflict theo khai báo, 0 byte cross-partition trong view all | Chỉ đúng trong catalog curated, không chứng minh lot/camera independence |
| Curated source trùng role | 62 nguồn | 31 reference/adapter_train, 13 validation_good/validation, 18 locked_good/locked; đều nằm trong cùng partition gộp |
| Extended company_all | 8 source conflict development/historical_locked | Raw parent/reference và synthetic descendant dùng lại nguồn; không trộn catalog rồi gọi test độc lập |
| Curated + extended company_all | 35 nguồn xuất hiện qua nhiều partition | Rủi ro nếu ghép catalog cũ thành dataset train/test mới; không tuyên bố đã sửa split |
| Duplicate SHA toàn Data | 122 nhóm | Cần quản lý lineage, không random patch split |

Ví dụ cross-catalog: `fabric_001/20260812_215102_387715.png` xuất hiện trong development, validation và historical_locked. Đây là phát hiện ancestry trên catalog đang có, không phải kết quả đánh giá model. Các tập historical/postmortem đã được quan sát không thể được đổi tên thành fresh locked test.

## Data excluded

- Toàn bộ ảnh/mask synthetic khỏi bằng chứng đủ nhãn thật; vẫn kiểm kê riêng, không xóa file.
- Historical/postmortem/legacy locked khỏi fresh locked-test evidence. Không tạo fresh test bằng cách chia lại dữ liệu đã xem.
- 14 ảnh NG khỏi typed/pixel ground truth đến khi con người xác minh; không suy luận class từ filename.
- 10.198 đường dẫn external không tồn tại khỏi số mẫu local.
- Bbox dự đoán DB, reference patch coordinates, crop box và montage khỏi human annotation.
- `storage/annotated` là output overlay; `test_image/` là ảnh thử chưa có manifest/annotation/provenance đủ điều kiện, không bổ sung vào nhãn train.
- Phase 17 synthetic/untrained research probe và ImageNet pretrained weights khỏi bằng chứng defect-trained candidate.

## Tests executed

| Test | Result |
|---|---|
| Unit: `python -m pytest tests/test_training_data_audit.py -q` | PASS — 18 passed, 0.28 s |
| Integration: `python -m pytest tests/test_training_data_audit_integration.py -q` | PASS — 6 passed, 35.42 s |
| CLI inventory and summary | PASS — BLOCKED BY DATA; no missing canonical images; no unreadable rasters |
| Full project regression | PASS — 1.944 passed, 1 warning, 199.62 s |
| Frontend build + runtime/API smoke | PASS — 22 modules; existing registry/FAISS/API behavior và fixture GOOD/NEEDS_REVIEW/BAD |
| Protected files / dependency fingerprint | PASS — 390/390 file baseline không đổi; 55/55 protected artifacts không đổi; CPU pip freeze không đổi |

Lần chạy test gộp đầu tiên có 23 passed/1 failed vì assertion nhầm 126 augmented-view paths thành 63. Đã đối chiếu CSV thực, sửa assertion thành 126 và chạy lại hai bộ test trên thành công. Không thay đổi dữ liệu để làm test pass.

## Full regression result

Command hiện có `.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend` kết thúc **exit code 0**: **1.944 passed, 1 warning in 199.62 s**. Đây là số thực tế của lượt chạy này (gồm 24 test audit mới), không suy từ phase trước. Warning là FAISS sử dụng NumPy private/deprecated namespace, không phải lỗi audit; không đổi dependency để che warning.

Frontend TypeScript/Vite build PASS (22 modules, 315 ms). Runtime/API smoke PASS: registry/FAISS/backbone tương thích, deterministic CPU forward, hai fabric INACTIVE bị từ chối với 409, và các trường hợp API/SQLite/temp synthetic fixtures giữ hành vi cũ. Không chạy API bằng cách activate reference thật.

Đối chiếu sau regression: không đổi file nào trong 390 file baseline đầu workstream; chỉ thêm năm file liệt kê ở trên. 55 artifact bảo vệ giữ nguyên SHA; Data 643 file, original storage 311 file, user files 10 file và torch cache 3 file khớp fingerprint Phase 0 kiến trúc. Phần original storage loại riêng subtree segmentation_candidates đã được tạo ở Phase 17; không xóa hoặc sửa subtree đó. Bộ integration cũng hash toàn bộ Data/storage trước và sau audit và xác nhận không thay đổi. CPU `.venv` pip freeze khớp baseline đầu lượt này.

| Protected scope | Files | SHA-256 fingerprint |
|---|---:|---|
| Data | 643 | A1D03384692ED879955842CFCCF2ECB414858CBC019E442A80A4CFBE4861EAF5 |
| Original storage | 311 | 51EE8182A46E03A03B22FF054B226023B499DDD4CA85CB691F4EF926F84486F3 |
| User files | 10 | 4B8667C67D06FADC599748A0836AF648F0EE61E3A1268F5DF430FC03AFC04639 |
| Torch cache | 3 | 4DDF9142D197A21D69F6125BB61EE77E261C19F3158834727F11E918B0FAD7DC |

Fingerprint dùng thuật toán và local absolute paths trong `docs/implementation/phase_0_baseline_manifest.json`; không phải dataset acceptance hash độc lập nền tảng.

## Metrics

- **REAL (repo-declared, chưa human-verified):** 63 Good source files, 14 NG source files; không báo cáo accuracy từ các file này.
- **SYNTHETIC:** 220 sample, 140 defect masks; 140/140 hợp lệ cấu trúc binary 0/255 và geometry. Đây là data-integrity counts, không phải recall/IoU/Dice.
- **NOT MEASURED:** train/val loss, recall, precision, F1, IoU, Dice, unknown recall, underkill/overkill, false alarms/missed defects per 100 m, P50/P95, throughput, VRAM. Không train/infer/benchmark model trong phase này; các acceptance metrics hiện có vẫn null.

## Known limitations

Chưa có human visual review hoặc xác nhận chủ dữ liệu. SHA chỉ bắt duplicate byte-identical, không phát hiện mọi near-duplicate, crop khác, ảnh liên tiếp cùng roll hay lỗi ghi provenance. Binary mask hợp lệ không xác nhận đúng defect/class; không phải mask đa class. Các schema annotation ngoài COCO/VOC/YOLO và hai dialect manifest Data hiện có cần bổ sung audit riêng nếu được cung cấp. Chưa có fresh dataset hay trained candidate đủ điều kiện.

## Risks

Train ngay sẽ học defect nhân tạo và có thể bị trình bày sai thành model thật. Ghép các catalog cũ hoặc random patch split tạo leakage. Tên lot trong folder và tên defect trong filename dễ bị nhầm thành metadata/nhãn đã xác minh. Số ảnh lớn từ crop/augmentation có thể che giấu số capture độc lập nhỏ; không thể đặt một số mẫu tối thiểu rồi tự kết luận đủ chất lượng.

## Tiến độ so với yêu cầu

| Yêu cầu Training Phase 0 | Trạng thái |
|---|---|
| Kiểm kê Data/manifests/masks/bbox/class | Hoàn thành; phân biệt file, nguồn, synthetic và view |
| Kiểm tra provenance và leakage | Hoàn thành audit; thiếu roll/lot/camera là blocker, không bị che bằng PASS |
| Chỉ giữ class có nhãn thật | Không có class đủ bằng chứng; chưa chốt taxonomy train |
| Báo cáo và test ba cấp | Hoàn thành; 18 unit, 6 integration, full regression 1.944 passed |
| Train/model local inference | Chưa thực hiện, không thuộc Training Phase 0 |
| Training Phase 1–12 | Chưa bắt đầu, cần explicit approval và giải quyết data blocker |
| Production release | Vẫn BLOCKED BY DATA / TRAINED CANDIDATE; hai fabric INACTIVE |

## Manual verification

Chạy tại project root trong PowerShell, không dùng môi trường TensorRT:

```powershell
.\.venv\Scripts\python.exe scripts/audit_training_data.py --summary
.\.venv\Scripts\python.exe scripts/audit_training_data.py
.\.venv\Scripts\python.exe -m pytest tests/test_training_data_audit.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_training_data_audit_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
(Get-Content storage/metadata/fabric_registry.json -Raw | ConvertFrom-Json).fabrics |
    ConvertTo-Json -Depth 12
```

Kỳ vọng audit: `status=BLOCKED BY DATA`, `enough_real_labels=false`, real verified masks=0, cả hai fabric INACTIVE, metrics null, `training_performed=false`, `next_training_phase_started=false`. Full audit JSON in ra stdout chứa chi tiết path/hash/leakage để đối chiếu, không tự ghi file. Fixture test/smoke là phần mềm synthetic/temp, không phải bằng chứng model.

Các SHA-256 để tái kiểm tra provenance của ba Data CSV:

| Manifest | SHA-256 |
|---|---|
| fabric_synthetic_testset/manifest.csv | 8c290e83cb365d85e2cf871b83d0234ea1a936d8b62d5be986e7a20900f77ccc |
| fabrics/fabric_001/manifest.csv | c7421c667a1812c412e409ab84897519ed63514fc636dd2edac82a8b9fd10d27 |
| fabrics/fabric_002/manifest.csv | b091f41e43d9f61f0a66175ab14ff3061e15644d2be61455aac0c8d89282e01b |

## Recommendation

**BLOCKED BY DATA.** Chỉ nên duyệt kết quả audit, chưa duyệt training. Cần chủ dữ liệu/annotation team cung cấp:

1. Ảnh defect **thật** thuộc từng fabric cần hỗ trợ; trước hết review 14 NG hiện có, xác nhận ảnh thật, fabric, class và quyền sử dụng. Không mặc định 14 ảnh này bao phủ đủ class hay điều kiện sản xuất.
2. Human pixel masks cho từng defect thật, đúng kích thước/hướng ảnh, annotation guide, class IDs, vùng ignore nếu cần, annotator/reviewer và phiên bản nhãn. Chỉ bbox không đủ cho segmentation; cần annotate mask chứ không tự chuyển bbox thành fake pixel GT.
3. Xác nhận Good thật không có defect và empty-mask annotation được review. Crop/augmentation chỉ kế thừa nguồn, không tạo capture mới hoặc nhãn thật mới.
4. Metadata thực cho mỗi sample/source: sample_id, source_id duy nhất, SHA-256 nguồn, image_path, mask_path, fabric_id, class_ids, roll_id, lot_id, camera_id, acquisition timestamp/session và quan hệ crop/augmentation. Truy lại nguồn cho dữ liệu cũ; không điền dummy IDs hoặc suy từ folder. Nếu không truy được, cách ly khỏi tập yêu cầu provenance đầy đủ.
5. Thu thập nhiều source/roll/lot và điều kiện camera thực theo class/fabric; owner xác nhận coverage và phân bố, bao gồm Good khó, defect nhỏ và biến thiên ánh sáng. Chưa có căn cứ để ấn định số mẫu/class hoặc ngưỡng chấp nhận; quyết định sufficiency cần review coverage và đánh giá validation thật sau này.
6. Lập kế hoạch train/validation source-grouped, disjoint theo roll rồi lot/source, và theo camera khi yêu cầu đánh giá đòi hỏi; kiểm tra ancestry + hash trước mọi augmentation. Đây là đề xuất cho Phase 1 sau approval, **chưa tạo split**.
7. Fresh locked test tương lai phải là capture mới, có custody và provenance disjoint, không tái dùng historical/postmortem hoặc Data đã xem. Chưa tạo tập này trong audit/Phase 1. Candidate tương lai vẫn cần full-hybrid evidence, owner-approved criteria và independent manual approval qua Phase 18.
8. Nếu muốn dùng dataset ngoài được nhắc trong `raw_all`, phải cung cấp file thật, nhãn thật, giấy phép và mapping/provenance; tên trong CSV không đủ. Audit lại trước khi đưa vào dataset.

FP16 deployment vẫn REJECTED, không fallback. Phase 17 probe không đăng ký/promote. Giữ nguyên anomaly encoder/FAISS, thresholds và production behavior. Không activate production candidate và không bắt đầu phase tiếp theo tự động.

============================================================
TRAINING PHASE 0 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================
