# Mock Training Phase 1 — Define Train/Validation/Test Splits

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE

Ngày: 2026-10-18, Asia/Bangkok. Chỉ Phase 1; không augmentation, loader, training hoặc activation.

## Goal

Tạo development split có thể tái lập từ canonical manifest Phase 0, tránh chia ngẫu nhiên các ảnh dẫn xuất cùng nguồn; mục tiêu gần 70/15/15 nhưng ưu tiên giữ nhóm và coverage.

## Dataset inspected

Re-audit toàn bộ 563 file nguồn dưới `Data/Mock_Data/`, cùng canonical CSV đã có. Trước Phase 1: 564 physical files. Sau Phase 1: 565, chỉ thêm một JSON split.

Nguồn gồm 63 original copies, 80 legacy synthetic Good, 20 legacy synthetic defect + 20 masks, 130 canonical derived Good, 120 canonical synthetic defect + 120 masks, 4 contact sheets và 6 metadata nguồn. Tổng 557 raster. 120 canonical defect pairs và 20 legacy pairs đều qua kiểm tra binary 0/255, geometry và pairing; không tạo mask mới. 250 canonical images và 120 masks có kích thước 1280×960.

Canonical dataset: `Data/Mock_Data/fabrics/`, gồm fabric_001: 121 ảnh (61 Good / 60 defect); fabric_002: 129 ảnh (69 Good / 60 defect). 62 source groups, không có ảnh input canonical trùng byte. Các mask template trùng byte được gộp, không bỏ tùy tiện.

## Implementation

Reuse scoped Phase 0 audit, taxonomy, SHA-256 và manifest serialization; không import trainer/model hoặc thay đổi taxonomy/runtime chung.

1. Yêu cầu canonical CSV hiện hữu phải khớp byte với kết quả re-audit; sai source, mask, geometry, path hoặc manifest thì fail closed.
2. Union-find gộp liên thông theo `source_group`, SHA nguồn, SHA ảnh và SHA mask. Hash dùng chung namespace giữa các vai trò và fabric: một nguồn/ảnh/mask trùng byte nối hai nhóm thì toàn bộ nhóm phải ở cùng partition.
3. Có 8 connected components bất khả phân, kích thước 46, 40, 40, 39, 38, 37, 6, 4. Exact bounded search duyệt 6.561 phép gán, 5.294 thỏa điều kiện cứng: ba partition không rỗng, train đủ 9 lớp.
4. Ưu tiên lần lượt: giảm thiếu cặp fabric–class ở mọi partition; giảm thiếu lớp val/test; sai lệch tỷ lệ sample; sai lệch phân bố lớp; tie-break theo seed 42. Không dùng bất kỳ metric model nào.
5. Kết quả: train 172, validation 38, test 40. Không ép tỷ lệ chính xác bằng cách phá source/mask grouping.
6. Publisher tạo độc quyền file v1; file đã có chỉ được chấp nhận khi giống byte, không overwrite. Re-audit trước publication; CLI hỗ trợ verify không tự sửa.

Các path trong split/CSV tính từ `Data/Mock_Data`, không từ thư mục metadata. JSON chứa manifest/source inventory hash, assignments theo sample_id, components, taxonomy, seed, counts, warnings và checks.

## Files created

- `backend/app/services/mock_dataset_split.py`
- `scripts/prepare_mock_split.py`
- `tests/mock_dataset_split_fixtures.py`
- `tests/test_mock_dataset_split.py`
- `tests/test_mock_dataset_split_integration.py`
- `Data/Mock_Data/metadata/mock_split_v1.json`
- `docs/training/mock_phase_1_split_report.md`
- `docs/training/mock_phase_1_split_report.json`

## Files modified

Không sửa file đã tồn tại trong Phase 1. Các thay đổi local có từ trước (README, Training_Instructions, executable, audit/docs cũ, archive...) được giữ nguyên; không commit, stage hoặc push.

## Data used

Chỉ 250 canonical ảnh được gán split; original copies/metadata trong Mock_Data chỉ phục vụ xác minh lineage và consistency. Không copy/move hoặc sửa pixel, nhãn, mask hay CSV gốc.

| Split | Ảnh | Tỷ lệ | Good | Defect | Fabric 001 | Fabric 002 | Source groups | Components |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 172 | 68.8% | 95 | 77 | 83 | 89 | 42 | 6 |
| validation | 38 | 15.2% | 15 | 23 | 18 | 20 | 11 | 1 |
| test | 40 | 16.0% | 20 | 20 | 20 | 20 | 9 | 1 |
| Tổng | 250 | 100% | 130 | 120 | 121 | 129 | 62 | 8 |

### Class distribution — image counts, không phải pixel prevalence

`background` trong bảng là ảnh Good. Mọi ảnh defect cũng chứa background pixels; bảng không đếm toàn bộ background pixels.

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

### Coverage từng fabric — image counts

Thứ tự class ID như bảng trên.

| Class ID | Train 001 | Train 002 | Validation 001 | Validation 002 | Test 001 | Test 002 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 44 | 51 | 7 | 8 | 10 | 10 |
| 1 | 6 | 6 | 2 | 2 | 1 | 1 |
| 2 | 4 | 4 | 1 | 1 | 1 | 1 |
| 3 | 4 | 4 | 1 | 1 | 1 | 1 |
| 4 | 5 | 5 | 2 | 2 | 2 | 2 |
| 5 | 4 | 3 | 1 | 2 | 1 | 1 |
| 6 | 6 | 6 | 1 | 1 | 2 | 2 |
| 7 | 6 | 6 | 2 | 2 | 1 | 1 |
| 8 | 4 | 4 | 1 | 1 | 1 | 1 |

Train có 55,2% ảnh Good và 44,8% ảnh defect. Số ảnh theo từng defect class là 7–12; toàn dataset là 12–18. Các lớp không cân bằng; chưa suy ra class weights hoặc weights “tối ưu”. Pixel-level class prevalence chưa tổng hợp ở phase này. Val/test có nhiều lớp chỉ 1 ảnh/fabric, không đủ để khẳng định chất lượng ổn định.

## Data excluded

- `Data/Real_Wanek_Data`, real factory Good/NG và mọi dataset ngoài Mock_Data: không dùng làm split/training/validation/tuning/headline metrics.
- Original copies, legacy synthetic Good/defect/masks, contact sheets: không bổ sung làm supervised samples; chỉ audit/lineage khi nằm trong Mock_Data.
- Historical/postmortem và legacy `locked_test` role không được biến thành fresh locked test production.
- Registry/reference/FAISS hiện hữu không dùng để tạo split. Chỉ được đọc bởi regression smoke và đối chiếu integrity, không làm bằng chứng model quality.

## Split / leakage checks

- 250 sample_id được gán đúng một lần; 62 source groups và 8 connected components không bị chia cắt.
- Train, validation, test đều đủ 9 classes và cả hai fabric; không có coverage gap, kể cả từng fabric.
- Mọi cặp train/validation, train/test, validation/test đều có giao rỗng cho image SHA, mask SHA, original source SHA và source_group. Union cũng kiểm tra hash trùng giữa các vai trò.
- Pairing/geometry: 120 canonical pairs hợp lệ; Good không có mask trên đĩa, không sinh background mask trong Phase 1.
- Cùng seed/input tạo cùng JSON bytes; thứ tự rows không ảnh hưởng kết quả. File v1 chỉ verify/idempotent, không tự ghi đè khi đổi seed/data.
- `lot_001/002/003` là tên role cũ, không phải provenance chụp được xác minh: `lot_group` chỉ diagnostic, không là hard constraint. Còn overlap `lot_002` giữa train/validation và `lot_003` giữa train/test; validation/test không overlap tên role. Không tuyên bố lot/roll/camera-disjoint.
- Chỉ dùng class labels/counts để stratify split, không dùng test metrics để chọn checkpoint/threshold. Test này là held-out development split của mock corpus đã audit, không là blind/fresh production lock.

Manifest SHA-256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.

Source inventory fingerprint: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.

Published split SHA-256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

Đối chiếu SHA-256 sau full regression với snapshot đầu phiên: **564/564 file Mock_Data có sẵn không đổi; 435/435 file ngoài scope (78 Real_Wanek + 357 storage) không đổi**, không mất file. Chỉ có một file mới trong các root này: `Data/Mock_Data/metadata/mock_split_v1.json`. Hash ngoài scope chỉ kiểm tra integrity, không dùng để gán split hoặc đo model quality.

## Tests executed

| Test | Result |
|---|---|
| Unit — `tests/test_mock_dataset_split.py` | PASS — 32 passed, 0.32 s |
| Integration — `tests/test_mock_dataset_split_integration.py` | PASS — 8 passed, 34.35 s |
| Published split verification | PASS — re-audit, recompute và byte equality; không ghi đè |
| Full pytest regression | PASS — 2.015 passed, 1 warning, 399.78 s |
| Frontend TypeScript/Vite build | PASS — 22 modules, Vite build 132 ms |
| Existing runtime/API/FAISS smoke | PASS — isolated temporary DB/storage fixtures |
| Post-run SHA-256 integrity | PASS — 564 existing Mock + 435 outside unchanged |

Focused tests bao gồm deterministic seed/shuffle, transitive/cross-fabric/cross-role hash grouping, source/hash disjoint, class coverage/gaps, train coverage hard constraint, invalid metadata/path/seed, mask pairing, insufficient groups, solver bound, immutable/idempotent publication, stale/tampered input, CLI và không training/augmentation. Các test ghi file chỉ dùng temporary fixtures; kiểm tra repository là read-only.

Lần focused đầu: 37 pass, 3 fail do thiết kế fixture/assertion (Good không có mask; chuyển một Good giữa source không tự nối component cũ; malformed JSON bị audit chặn sớm hơn publisher). Đã sửa tests, không bỏ guard của code, rồi chạy lại riêng unit và integration như trên. Source/test code đã dừng sửa trước full regression.

## Full regression result

Lệnh `scripts/check_phase0_baseline.py --regression --frontend` exit 0. Full suite chạy với DB/storage tạm: **2.015 passed, 0 failed, 1 warning, 399.78 s (6 phút 39 giây)**. Đây là số đếm của lần chạy hiện tại, không lấy từ phase trước.

Warning là deprecation `numpy.core._multiarray_umath` từ FAISS loader; không thay dependency để xử lý trong phase split. Frontend TypeScript/Vite build pass, 22 modules, Vite build 132 ms (không phải latency inference). Smoke xác nhận registry/reference load, cached encoder deterministic/finite embeddings, stored FAISS vectors, API compatibility, error paths và INACTIVE fabric API trả 409. Synthetic API fixtures chỉ ở temporary DB/storage; không activate registry thật. Build tái tạo ignored frontend dist; không sửa frontend source.

## Metrics

- **MOCK/SYNTHETIC:** chỉ inventory, split counts/ratios, class coverage và leakage checks ở trên.
- **REAL:** không đánh giá, không có real quality metrics.
- **NOT MEASURED:** recall, precision, F1, IoU, Dice, unknown-defect recall, overkill/underkill, false alarms/missed defects per 100 m, P50/P95, throughput và VRAM. Không train/infer CNN để đo chất lượng hoặc hiệu năng trong Phase 1; model metric fields vẫn `null`.
- Không đưa ra SLA hoặc acceptance threshold. Kết quả software tests không phải model accuracy.

## Known limitations

- Chỉ 8 connected components; validation và test mỗi bên 1 component dù chứa 11 và 9 source groups. Đây là độc lập theo content/lineage đã biết, không phải nhiều lần chụp độc lập.
- Tất cả cùng mock/synthetic development corpus; cách sinh/crop và near-duplicate morphology có thể còn tương quan. Hash chỉ xác nhận trùng byte, không chứng minh không có semantic leakage chưa biết.
- Provenance capture lot/roll/camera chưa được xác minh. Original copies có 63 file nhưng chỉ 62 source groups được canonical dataset sử dụng; không đưa bản copy chưa dùng vào split.
- Solver v1 chỉ hỗ trợ 3–10 components để exact search có giới hạn. Dataset lớn hơn phải review thuật toán/version mới; fail closed, không random fallback.
- Tỷ lệ 68,8/15,2/16 thay vì 70/15/15; coverage và tính bất khả phân được ưu tiên. Test count/labels đã được xem để kiểm tra coverage.
- Chưa có loader, augmentation, semantic mask conversion hoặc trained checkpoint cho workstream này.

## Risks

Dataset nhỏ dễ overfit và tạo chỉ số mock lạc quan. Hướng xử lý: giữ split v1 bất biến; không chọn model/threshold bằng test; bổ sung nguồn độc lập dưới version mới nếu cần. Đánh giá production sau này phải dùng trained/versioned candidate, nhãn thật được review, provenance đầy đủ, fresh source/lot/roll/camera-disjoint locked test, full-hybrid runtime evidence, tiêu chí owner phê duyệt và phê duyệt thủ công độc lập.

Cả `fabric_001` và `fabric_002` giữ INACTIVE. Không thay registry, runtime, reference, FAISS artifacts hoặc thresholds. TensorRT FP16 vẫn REJECTED, không fallback; Phase 17 probe không được promote. Release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; không thay acceptance metrics null của Phase 18.

## Tiến độ so với yêu cầu

Mock Phase 0 đã được review; Phase 1 hoàn tất software/split sau các kiểm tra ghi nhận ở báo cáo này, chờ user review. Phase 2–14 của workstream chưa bắt đầu. Kiến trúc 18 phase trước đó không đồng nghĩa đã train model hoặc được phép activate production.

## Manual verification

Chạy PowerShell tại project root, không đổi environment/dependency:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_mock_split.py --verify-existing --summary
.\.venv\Scripts\python.exe -m pytest tests/test_mock_dataset_split.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_dataset_split_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
Get-FileHash -LiteralPath Data/Mock_Data/metadata/mock_split_v1.json -Algorithm SHA256
```

`--verify-existing` phải exit 0 với counts 172/38/40 và hash ở trên. Lệnh không có `--write-split` là read-only proposal. Không xóa/sửa split để thử seed khác. Không chạy training hoặc bật feature flag.

## Recommendation

Review grouping, tỷ lệ split và giới hạn 1 component/holdout trước khi phê duyệt Phase 2 (preprocessing/loader). Nếu chấp nhận mock scope này, bước sau mới tạo Good background mask ở load time và deterministic validation preprocessing; không thực hiện ở turn này.

============================================================
MOCK TRAINING PHASE 1 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================
