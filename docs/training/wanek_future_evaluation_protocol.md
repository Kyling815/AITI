# Phase 12 — Wanek future evaluation protocol v1

Predeclared ngày **22/10/2026 (Asia/Bangkok)**, **trước khi dùng dataset Wanek mới cho model development**. Trạng thái hiện tại: **AWAITING NEW DATASET AND DATA AUDIT**. Đây là protocol, không phải audit/evaluation đã thực hiện, không xác nhận dataset mới đã đến và không tự cấp phép train. Không đọc Real_Wanek_Data hiện có trong Phase12.

Baseline tham chiếu: [MOCK_RESEARCH_BASELINE_CONFIG_V1](mock_research_final_summary.json). Mock workstream đóng băng; không tiếp tục tối ưu Mock. Phiên bản máy đọc: [wanek_future_evaluation_protocol.json](wanek_future_evaluation_protocol.json).

## 1. Các cổng bắt buộc và quyền thực thi

1. **Nhận dataset mới → DATA AUDIT ONLY.** Ghi delivery ID/version, owner, nguồn gốc và tình trạng đã từng xem/dùng dữ liệu. Không train/inference/model-quality evaluation trong audit.
2. **Con người review labels/masks và provenance.** Quarantine ảnh hỏng, nhãn tranh chấp, nguồn không rõ. Audit có lỗi/thiếu phải báo PARTIAL/BLOCKED; không tự điền metadata để “pass”. Chỉ mask human-reviewed thật mới đủ điều kiện supervised segmentation.
3. **Phê duyệt readiness và split proposal.** Owner/data steward xác nhận taxonomy, mục tiêu isolation và hạn chế; người dùng phải duyệt training riêng. Audit pass không tự chạy optimizer.
4. **Group split → niêm phong LOCKED TEST.** Pin inventory/split/annotation/provenance version và SHA; tách quyền developer/evaluator. Chỉ TRAIN+VALIDATION được dùng development.
5. **Đăng ký trước thí nghiệm đầu → TRAIN/VALIDATION.** Chốt seed list, budget, augmentation, checkpoint/threshold policy trước run. Không architecture search ở thí nghiệm đầu; không đọc TEST để giải quyết lựa chọn còn thiếu.
6. **Freeze model/config/evaluation bundle → TEST một lần.** Khóa checkpoint(s), taxonomy, preprocessing, normalization, decision rules, postprocessing, metrics, runtime scope và thresholds bằng hash trước khi mở TEST.
7. **Acceptance report → independent manual approval.** Evaluation không tự register/activate. Release production vẫn phải qua governance hiện hữu, owner-approved criteria và full-hybrid evidence.

Các cổng trên là kế hoạch tương lai, **không phase nào ngoài documentation này đã bắt đầu**. Historical/postmortem/Mock TEST không được đổi nhãn thành fresh Wanek holdout. Một delivery mới nhưng chứa ảnh/crops từ dữ liệu đã dùng cũng không phải fresh.

## 2. Data contract cho mỗi ảnh

Mỗi record phải có các field dưới đây; **giá trị không biết là null + missing_reason**, không đặt placeholder giả làm ID thật. `sample_id`, đường dẫn tương đối, delivery/version và SHA được tạo/tính hợp lệ trong audit; provenance acquisition chỉ lấy từ nguồn tin cậy. Thiếu acquisition metadata được báo rõ; không suy lot/roll/camera/session từ filename nếu chưa có xác nhận của owner.

| Field | Ý nghĩa / xử lý |
|---|---|
|sample_id, delivery_id, dataset_version|ID ổn định, unique trong version; giữ traceable tới file gốc |
|image_path, image_sha256|Đường dẫn relative trong delivery; SHA256 raw bytes do audit tính, không sửa source |
|fabric_type, fabric_id|Giữ tên/type native và ID được owner xác nhận; không ép thành fabric_001/002 |
|lot_id, roll_id|Provenance physical lot/roll; IDs có namespace/source để tránh collision |
|camera_id, capture_session_id|Camera/session thật; ghi missing nếu không biết |
|acquisition_timestamp, timestamp_timezone, acquisition_order|Timestamp/order nếu có; không lấy file mtime làm acquisition truth; giữ unit/timezone |
|source_id, source_provenance, source_image_sha256, ancestor_source_ids|Nguồn gốc, capture/export/crop lineage và các parent đã biết; không invent ancestor |
|good_ng_label|GOOD / NG / UNREVIEWED / DISPUTED; chỉ GOOD được human-confirmed defect-free mới là Good training label |
|native_defect_classes|Danh sách native classes, hỗ trợ nhiều defect trên một ảnh; unknown/unresolved không bị ép thành background |
|mask_path, mask_sha256, annotation_version|Nullable nếu chưa có mask; có mask phải pin version/hash, mapping class IDs và geometry |
|human_review_status, reviewed_by, reviewed_at|PENDING / VERIFIED / REJECTED / DISPUTED, người review và thời gian thật; không tự xác nhận bởi model |
|annotation_review, reviewed_valid_region, ignore_regions|Ai đã review mask; vùng chưa annotate/uncertain phải explicit ignore, không coi là Good background |
|orientation, image_width/height, color_mode, bit_depth|Thông tin audit thực tế; orientation ảnh/mask phải đồng bộ, không tự rotate source |
|instance_annotations / physical_length_metadata|Tùy có dữ liệu thật: instance IDs/geometry; roll position start_m/end_m, length, coverage/calibration và overlap |

Giữ file gốc immutable; annotation/correction tạo version mới, không overwrite source. Raw real, synthetic và augmentation-derived phải có origin/lineage riêng; không trộn Mock hoặc synthetic vào “real labeled” counts. Delivery version/manifest mới không làm nguồn đã thấy thành fresh.

## 3. Audit đầu tiên — DATA AUDIT ONLY

Trước training phải xuất report chứa **giá trị thực đo hoặc null + lý do**, không fabricated counts:

- Tổng ảnh vật lý unique, số row manifest, Good/NG/unreviewed/disputed; theo fabric và provenance. Nêu rõ counts ảnh đa-defect có thể xuất hiện trong nhiều class.
- Defect-class distribution và per-class pixel support: đo trên human-reviewed native masks, tách valid/ignore/background; nếu thiếu mask thì support=null, không zero. Không inference model để “điền” support.
- Dimensions/aspect ratio, orientation, RGB/grayscale/alpha/bit depth; ảnh corrupt/unreadable/unsupported, mask dimension/class-ID errors, orphan/missing image-mask pairs.
- SHA256 exact duplicates, renamed copies, known source/crop lineage; near-duplicate candidates khi phát hiện được, bằng phương pháp image-similarity không train và cấu hình ghi trước khi audit. Candidate gần giống phải review; không tự coi ảnh khác hash là independent.
- Annotation completeness/consistency: NG có pixel mask? class ontology rõ? multi-defect/overlap/ignore policy? ảnh Good được người xác nhận? mask/human label mâu thuẫn? version/reviewer đầy đủ?
- Lot/roll/camera/session/source distributions và tỷ lệ missing/unknown từng field; timestamp/order coverage. Không tạo metadata chưa được xác minh.
- Exposure ledger: data đã xem/train/validate/test, historical/postmortem, source duplicates/crops và nguồn đã dùng ở Mock/Real_Wanek cũ; không dùng các nguồn đó làm fresh locked evidence.
- Quyết định readiness, blockers, quarantine inventory, proposed eligible task theo annotation thực có; không đặt tối thiểu class-count/acceptance SLA chưa được owner duyệt.

Audit trước allocation có thể xem ảnh/nhãn để kiểm tra annotation bằng **data steward**, không phải model development. Sau khi chia và niêm phong, developers không được quay lại xem ảnh/GT LOCKED TEST. Kết quả audit tổng hợp phục vụ curation/split không phải quality metric. Những gì đã được developers xem phải ghi exposure; nếu ảnh đã dùng để lựa chọn model thì không được giữ trong fresh test.

## 4. Label/taxonomy compatibility và mask policy

Không giả định Wanek trùng Mock8 class. Tạo bảng versioned `native_label → compatible canonical_label / UNRESOLVED`, kèm semantic definition, lý do và human approval. Chỉ map nếu thực sự tương thích. Giữ native label cho unmatched classes; không chọn “lớp gần nhất”, không biến unknown thành background, không bỏ unmatched ra khỏi report mà không thông báo.

Nếu ontology hỗ trợ, giữ 9-channel Mock head/taxonomy. Nếu khác, chỉ đổi head/ID mapping cần thiết, ghi thành compatibility deviation trước training; không nói còn “y hệt9-class”. Không đổi backbone/decoder/loss để săn score. Nếu overlapping class masks không phù hợp softmax single-label CE, dừng và xin duyệt task/annotation representation; không âm thầm đổi sang multilabel loss.

Không có mask: **segmentation training/segmentation metrics BLOCKED**, không tạo mask từ filename, bbox, DB prediction boxes, anomaly output hoặc synthetic generator. Box/instance/image labels chỉ hỗ trợ đúng task/metric tương ứng; một task classification/detection khác cần được duyệt riêng. Good-only background mask chỉ hợp lệ khi người review xác nhận defect-free, không phải “không có mask nên chắc là Good”.

## 5. Group-disjoint split trước development

Không naive random image split khi provenance cho phép grouping. Ưu tiên isolation **lot/roll → capture session → source lineage**. Namespace IDs theo nguồn/fabric khi cần; source lineage/exact duplicates/confirmed near duplicates là ràng buộc **không được cắt**, không phải mức fallback cho phép leakage.

Data steward lập connected groups từ quan hệ lot/roll/session liên quan và source/ancestor/duplicate edges; crop/augmentation của cùng source luôn theo parent. Grouping không dùng model score. Nếu một group chứa quá nhiều data để split hợp lệ, báo infeasible, không tách group để đủ tỷ lệ. Camera distribution phải được báo; camera-disjoint bắt buộc nếu muốn claim cross-camera hoặc production acceptance theo governance hiện tại. Một camera chung không thể được tuyên bố camera-disjoint.

Tạo **TRAIN / VALIDATION / LOCKED TEST** group-disjoint ở mức metadata thực hỗ trợ; audit raw SHA/source overlap trước seal. Split ratios/counts/seed tối ưu phân bổ, class-support minimum và danh sách camera holdout để **null/TBD**, do owner/steward chốt sau audit nhưng trước model development. Được dùng nhãn để kiểm tra class coverage khi allocation, không dùng dự đoán/quality score. Không chia lại sau khi xem TEST result.

Thiếu lot/roll/camera/session/source: nêu cụ thể independence nào **không chứng minh được**, không suy “hash khác là disjoint”. Có thể cần thu thập thêm lot/roll/camera/session. Partial provenance chỉ được dùng nghiên cứu trong scope người dùng duyệt; không đáp ứng production gate đầy đủ, không được điền placeholder IDs để qua gate.

## 6. Seal và access policy cho LOCKED TEST mới

Trước seal, steward hoàn tất annotation review/dedup/provenance và pin inventory/split/labels/version. Sau seal, ảnh/mask/GT chỉ do independent custodian/evaluator giữ; developer dùng metadata tối thiểu để chặn đường dẫn, không preview/hash/decode/forward TEST trong loader, audit lặp lại, visualization hoặc regression. Hash raw payload được tạo **trước seal**; sau seal tham chiếu pins đã lưu, không đọc TEST để kiểm tra integrity trong development.

Regression dùng synthetic/TEMP/TRAIN/VAL. Các test cũ phụ thuộc TEST phải SKIPPED kèm node ID/lý do và coverage gap, không xóa/deselect hoặc biến kết quả thành PASS. Không warm-start, threshold tuning hay seed/checkpoint selection từ TEST. Chuẩn bị consumption ledger exclusive/append-only audit trước lượt mở cuối; lỗi hoặc invalid run không được tự reset/retry. Những cơ chế này phải được triển khai/kiểm tra bằng synthetic fixtures ở phase được duyệt sau, **không được tuyên bố đã triển khai cho Wanek bởi bốn tài liệu này**.

## 7. Thí nghiệm real-data đầu tiên — đúng một giả thuyết

Câu hỏi: **“Does the frozen 512 Mock research configuration transfer to real Wanek fabric data?”** Đây là transfer của **cấu hình**, không mặc định transfer Mock weights. Không bắt đầu bằng câu hỏi architecture nào đạt Wanek score cao nhất.

Default initialization: **ResNet18 ImageNet1K_V1 + fresh decoder/head**, supervised encoder độc lập anomaly encoder. Không tự load Phase9/10 BEST/FINAL, Phase17 probe hoặc chọn seed42 vì thắng Mock. Synthetic-to-real Mock-weight initialization chỉ là **ablation riêng được duyệt riêng**, không trộn hai giả thuyết.

Giữ nơi khả thi:512 whole-image, decoder128/64/32/16/16, Identity, raw head/taxonomy phù hợp labels, original0.5 unweighted valid CE +0.5 GT-present FG Dice; AdamW encoder3e-5/decoder-head3e-4/wd.01; B1 FP32, không AMP/FP16. Letterbox ảnh bilinear/mask nearest; RGB[0,1], ImageNet normalize một lần trong model, valid/ignore regions bị loại khỏi loss/metrics. Grayscale/bit-depth/orientation handling phải chốt theo audit, không silently thay đổi.

Historical100-epoch/augmentation/checkpoint policy trong Mock freeze là reference, **không lệnh chạy100 epoch trên Wanek**. Sau audit, preregister budget, seed list, augmentation phù hợp orientation/physical fabric, checkpoint rule, image decision rule và analysis plan trên TRAIN/VAL trước run. Mọi compatibility deviation phải có lý do; thay đổi không cần thiết cho data compatibility phải xin duyệt riêng. Không broad search, không chọn seed tốt nhất đại diện; báo tất cả seed đã tuyên bố.

## 8. Metrics định trước theo annotation

Tất cả metric tính trên đúng reviewed valid/ignore region. Báo numerator/denominator/support, per-class/per-fabric/provenance subgroup khi đủ support; undefined/unsupported là **null + reason**, không fabricate zero/perfect scores.

| Evidence có thật | Metric / nguyên tắc |
|---|---|
|Reviewed dense masks + compatible taxonomy|Per-class Dice, IoU, precision, recall, F1; foreground macro; confusion/support. Bỏ background khỏi macro; target/pred cùng vắng→null; FP-only Dice/IoU/F1=0, recall=null; GT-present nhưng không pred→Dice/IoU/F1/recall=0, precision=null. Padding/unknown annotation bị ignore, không tính thành TN |
|Human-reviewed Good/NG labels|Image-level precision/recall/F1, TN/FP/FN/TP; FPR=FP/(FP+TN), underkill=FN/(TP+FN), overkill=FPR với định nghĩa unit ảnh. Quy tắc chuyển map→image phải khóa trước TEST; không mặc định any-pixel Mock rule là phù hợp factory |
|Verified instance GT|Defect-instance recall và false detections/image; matching/IoU, confidence/area threshold, merge/split/duplicate policy phải chốt TRAIN/VAL trước TEST. Không gọi connected mask components là verified defect instances |
|Verified physical roll length, position and coverage + instance GT|Missed defects/100m=100×FN_instances/unique_inspected_m; false alarms/100m=100×unmatched_alarm_events/unique_inspected_m. Không double-count overlapping frames/cameras/repeated same defect; cần event association và length calibration đã khóa. Chỉ image counts hoặc pixel masks không tự đủ cho per100m |
|Truly unseen defect labels + known-label training inventory|Unknown-defect recall chỉ khi định nghĩa “unknown relative to training” và human GT đủ; nếu không có, null, không suy từ Mock8-class recall |
|Frozen full-hybrid hardware/runtime/workload evidence|P50/P95 latency và throughput, nêu endpoints/batch/warm-up/synchronization/concurrency/VRAM; thiếu thì null. Segmentation-only timing không là full factory pipeline/SLA |

Đây là metric definitions, **không numeric acceptance thresholds**. Mọi factory acceptance, release gate, false-alarm/missed-defect SLA, per100m requirement, latency/throughput target vẫn **null**, cần owner-approved criteria thực. Không lấy bất kỳ Mock metric nào làm ngưỡng. F1/Dice có thể trùng đại số trong pixel setting, không đếm thành bằng chứng độc lập.

## 9. Một lần final TEST sau freeze

TEST tuyệt đối không chọn architecture/loss/threshold/seed/checkpoint/augmentation. Chỉ TRAIN+VAL được development. Trước TEST khóa model/version/checkpoint SHA, provenance, configuration/code/dependencies, seed list, preprocessing, taxonomy, valid-region/metric definitions, postprocessing, threshold, hardware/runtime scope và reviewer approval; không còn TBD ảnh hưởng inference/metrics.

Default là **một configuration + một final candidate** chọn bằng rule TRAIN/VAL đăng ký trước, không TEST. Multi-seed final comparison **không được tự phê duyệt bởi protocol này**: nếu muốn phải được người dùng duyệt amendment riêng và đăng ký cả panel/cùng một evaluation event trước unseal; không chạy thêm seed/checkpoint sau khi thấy kết quả, không cherry-pick. Mỗi frozen candidate chỉ một pass; không tự retry sau lỗi. Báo cả failure/partial consumption và yêu cầu review; không reset ledger để giả “chưa xem”.

Sau final event: TEST trở thành consumed, các iteration/tuning tiếp theo là **post-TEST development**, cần untouched holdout mới để có final unbiased evidence. “Run once” không chứng minh generalization nếu split/provenance không độc lập hoặc data đã exposed.

## 10. Production governance — không tự kích hoạt

Candidate artifact → validation → fresh source/lot/roll/camera-disjoint locked test → acceptance report → **independent manual registry activation**. Required: trained/versioned candidate thật; verified real labels; complete source/lot/roll/camera provenance; full-hybrid runtime evidence; owner-approved criteria; independent manual approval. Không có thì **BLOCKED BY DATA / TRAINED CANDIDATE**.

Hiện tại: production metrics/thresholds/SLA=null; production **NOT YET EVALUATED**. Cả fabric_001/fabric_002 INACTIVE, active_reference=null. Không register/activate Mock checkpoints; không sửa FAISS/anomaly references/production thresholds, không bật FP16/fallback, không export TensorRT production candidate, không promote Phase17 probe. Protocol không tự tạo production artifact hay SLA.

## 11. Output yêu cầu ở phase audit tương lai và STOP hiện tại

Audit tương lai cần report MD/JSON, versioned manifest, raw-hash/duplicate/lineage inventory, annotation-review/mapping ledger, provenance missingness, quarantine list, split-feasibility proposal và readiness decision. Tất cả là **planned**, chưa tạo dataset/split/labels mới trong Phase12. Sau audit STOP để người dùng review; không tự train.

Phase12 hiện tại chỉ tạo bốn file summary/protocol, kiểm tra tĩnh JSON/link/hash/evidence và registry; không chạy full regression có model forward. Không có Wanek evaluation/score/threshold nào được tạo.

```text
============================================================
MOCK RESEARCH WORKSTREAM FROZEN

CURRENT DEVELOPMENT BASELINE:
WHOLE-IMAGE 512 RESNET18-U-NET CONFIGURATION

NEXT EXECUTABLE MODEL PHASE:
ONLY AFTER NEW WANEK DATASET ARRIVES AND PASSES DATA AUDIT

PRODUCTION:
NOT YET EVALUATED
============================================================
```
