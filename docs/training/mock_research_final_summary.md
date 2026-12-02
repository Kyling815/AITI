# Phase 12 — Mock research freeze & Wanek transition

Ngày đóng băng: **22/10/2026 (Asia/Bangkok)**. Trạng thái: **MOCK RESEARCH WORKSTREAM FROZEN**.

Mock_Data model-development đã đóng. Không tiếp tục tối ưu architecture, loss, threshold, augmentation, seed, patch, backbone hay decoder. Phase12 chỉ tổng hợp evidence đã có và soạn protocol; không train, load model/checkpoint, inference, đọc canonical TEST payload hay dùng Real_Wanek. Các số dưới đây được trích từ report lịch sử, không phải phép đo mới.

## 1. Đối tượng được đóng băng

**MOCK_RESEARCH_BASELINE_CONFIG_V1** là **cấu hình và toàn bộ evidence của ba seed**, không phải một model cuối cùng được chọn theo score. Không đề cử seed42 làm universal final model, không ensemble hay chọn seed thắng cuộc.

| Thành phần | Cấu hình nghiên cứu đóng băng |
|---|---|
| Input | Whole-image 512×512; không crop/patch/tile/multi-scale |
| Encoder | ResNet18 ImageNet1K_V1, storage độc lập anomaly encoder |
| Decoder | U-Net-like, widths128/64/32/16/16, GroupNorm/skip/interpolation như Phase9/10 |
| Final activation / head | Identity; Conv1×1 16→9 **raw logits**, không softmax/argmax trong model |
| Taxonomy | 0 background; 1 Yarn; 2 Crease; 3 Foreign; 4 Hole; 5 Missing; 6 Scratch; 7 Stain; 8 Texture; tên canonical đầy đủ trong JSON |
| Loss | 0.5 unweighted valid-pixel CE +0.5 GT-present foreground Dice |
| Dice/valid region | Bỏ background khỏi mean; chỉ GT-present class cho Dice loss; Good-only Dice graph-connected0; không thưởng absent class bằng1; padding không góp loss/metrics |
| Optimizer | AdamW; encoder_lr=3e-5; decoder_head_lr=3e-4; weight_decay=0.01; không gọi đây là LR tối ưu |
| Batch / precision | B1, eager FP32; AMP/FP16/TF32=false; không fallback FP16 |
| Chuẩn hóa | Loader RGB float32[0,1]; ImageNet mean/std **đúng một lần trong model**; valid_pixels giữ nguyên |
| Resize | Isotropic letterbox; ảnh bilinear, mask nearest. Mock1280×960→512×384+pad64; không giả định Wanek có cùng aspect ratio |
| Historical training controls |100 epoch; frozen BN running stats; không scheduler/early stopping/search; augmentation Phase9/10 giữ nguyên trong JSON |
| Checkpoint rule lịch sử | BEST riêng từng run theo VAL macro FG Dice→F1→lower loss; exact tie giữ epoch đầu; epoch0 không đủ điều kiện; F1=Dice không phải bằng chứng độc lập |

Không sửa manifest/split v1. TRAIN172, VALIDATION38; mỗi VAL/TEST chỉ có một connected lineage component. Đây không phải production-generalization evidence. Freeze này là quy ước nghiên cứu và hash-pinned evidence; **không** đổi ACL/read-only flag hay hứa có cơ chế chống sửa ở cấp OS.

Config SHA256: `f5eb5882862255ed406bd4163da26ba9f7080a4fd0e9f35bf6ca375c0d9d97c4`, tính trên canonical JSON của trường `config`; cách serialize và protocol JSON SHA256 nằm trong summary JSON.

## 2. Dòng thời gian khoa học Phase6–11

“TEST dùng?” trong bảng nghĩa là **model-quality evaluation**, không phải metadata/hash audit cũ. Phase12 không chạy lại bất kỳ bước nào.

| Phase | Câu hỏi | Biến duy nhất / loại so sánh | Partition | Kết quả lịch sử | Kết luận | TEST dùng? / mốc khoa học |
|---|---|---|---|---|---|---|
|6|Cấu hình256 cố định có học được segmentation9 lớp không?|Không có ablation mới; train cấu hình256 đã duyệt. Recovery chỉ sửa vận hành I/O, không đổi học|TRAIN172 / VAL38|BEST74 Dice0.433460026, IoU0.316934999; Yarn/Foreign Dice=0 suốt100 epoch VAL|B. PARTIAL MOCK MVP LEARNING EVIDENCE|Không; development **trước** canonical TEST|
|7|Frozen Phase6 BEST hoạt động thế nào trên held-out Mock?|Chỉ partition đánh giá→TEST; cùng BEST74, không đổi weights/config|TEST40, một lượt|Dice0.416459704, IoU0.299461740; Yarn/Foreign vẫn0|B. MOCK MVP RUNS PARTIALLY WELL ON HELD-OUT MOCK DATA|**Có**; cấu hình đã khóa trước TEST, đây là **mốc tiêu thụ TEST**, không phải post-TEST model development|
|8|Balanced foreground/background CE có cứu rare class không?|Chỉ CE reduction so với Phase6; vẫn256/original Dice|TRAIN172 / VAL38|BEST55 Dice0.302943169; coverage8/8 nhưng FP áp đảo; Good mean FG tăng16.54×|E. BALANCED CE HURTS THE MOCK MVP|Không evaluate lại; **POST-TEST DEVELOPMENT**|
|9|Giữ spatial resolution cao hơn có giúp thin defects không?|Chỉ256→512 so với **Phase6 original CE**, không kế thừa balanced CE Phase8|TRAIN172 / VAL38|Seed42 BEST100 Dice0.722614344, IoU0.596344533;8/8 classes có TP|A. HIGHER RESOLUTION CLEARLY IMPROVES MOCK MVP|Không evaluate lại; **POST-TEST DEVELOPMENT**|
|10|Cải thiện512 có tái lập giữa các seed không?|Chỉ seed:42 evidence bất biến;1337/2026 khởi tạo độc lập cùng config512|TRAIN172 / VAL38|BEST Dice mean0.695710896, SD(ddof0)0.019237414; cả3 seed8/8; Yarn nhạy seed|B. 512 BASELINE IS GENERALLY EFFECTIVE BUT SEED-SENSITIVE|Không evaluate lại; **POST-TEST DEVELOPMENT**|
|11|Proposed512 so với hai local paper-inspired methods trên cùng dữ liệu?|Đổi **method so sánh**, không phải single-variable architecture ablation; proposed không retrain|A fit95 TRAIN Good; B fit TRAIN172; comparison VAL38|Binary pixel Dice proposed0.849190466±0.005902380; A0.003392706; B0.011925594±0.001137007|**B. PROPOSED MODEL SHOWS PARTIAL ADVANTAGE WITH TRADE-OFFS**|Không evaluate lại; **POST-TEST DEVELOPMENT**|

Phase6 interrupted/restarted/recovered runs không phải nhiều seed; Phase10 run dở bị giữ lại nhưng không tính là seed thứ tư. Software regression lịch sử ở Phase8/9/10 từng được cho phép dùng untrained-model TEST smoke, **không** là evaluation của trained weights các phase đó. Phase11 áp dụng cấm TEST: lượt cuối2611 PASS/74 SKIP/0 FAIL; lượt đầu có một forbidden open bị chặn trước I/O, log vẫn giữ. Không viết lại lịch sử thành “TEST chưa từng được dùng”.

## 3. Giữ đủ evidence ba seed

| Seed | Nguồn bất biến | BEST epoch | Macro FG Dice | BEST SHA256 đã ghi trong evidence |
|---|---|---:|---:|---|
|42|[Phase9](development/mock_phase_9/20261021_resolution512_v1/run_config.json)|100|0.7226143436551354|`1c060ea40a5f3000a8ff1f56303f492a6865f409fdc77808182ad88f7d4dcd5b`|
|1337|[Phase10 rerun](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed1337/run_config.json)|100|0.6787562430753152|`9620ff47385884d8e64fafb803fd1258ba8ee3ef482094b984926775de6784f6`|
|2026|[Phase10 rerun](development/mock_phase_10/20261021_multiseed512_rerun1_v1/seed2026/run_config.json)|99|0.6857621025629095|`376d0ee6ea90e5b8deeda1614ddb08a92d7a3ceb8ba419a9849c4adf5a371933`|

Mean0.69571089643112; population SD0.019237413568209814; min0.6787562430753152; max0.7226143436551354. SD mô tả **ba seed trên cùng VAL**, không phải CI/kiểm định significance hay generalization. Hash checkpoint là provenance **đã lưu**, không load hoặc rehash weights trong Phase12. FINAL vẫn giữ trong manifest lịch sử; không chọn lại checkpoint.

| Class | BEST Dice mean ± population SD, ba seed |
|---|---:|
|Yarn|0.455970960 ±0.087809483|
|Crease|0.781957610 ±0.052025048|
|Foreign|0.440449603 ±0.058941054|
|Hole|0.873949249 ±0.033381582|
|Missing|0.858159241 ±0.029209091|
|Scratch|0.565305066 ±0.078775668|
|Stain|0.634469897 ±0.018973167|
|Texture|0.955425545 ±0.002346071|

8/8 nghĩa là mỗi class có Recall>0 và Dice>0 tại BEST/FINAL, **không** phải mọi defect được phát hiện hay class không từng collapse trong trajectory. Chi tiết từng seed/per-class vẫn ở Phase10/11 JSON.

## 4. Final Mock findings — A đến G

- **A.** Baseline256 hoạt động được nhưng partial class collapse, đặc biệt Yarn/Foreign.
- **B.** Foreground/background-balanced CE tăng sensitivity rare class nhưng gây FP quá mức và giảm chất lượng tổng thể; không promote experiment này.
- **C.** Whole-image512 tạo mức cải thiện có kiểm soát mạnh nhất trong workstream đã thực hiện. Không suy thành universal optimal resolution.
- **D.**512 hồi phục cả8 class trên ba seed độc lập; evidence cả ba seed được giữ.
- **E.**512 vẫn seed-sensitive ở rare/difficult classes, đặc biệt Yarn; Scratch/Stain/Foreign vẫn có underkill/trade-off.
- **F.** Proposed config có lợi thế local same-data lớn trên compatible binary pixel Dice/image F1 so với **hai implementation paper-inspired đã thực hiện**, nhưng classification vẫn **B**. A precision1/Good FP0 song bỏ22/23 NG; B recall1 song FP15/15 Good; proposed miss1/1/2 NG và FP3/3/1 Good. Không thắng mọi metric.
- **G.** Mọi kết luận trên chỉ thuộc **Mock development evidence**, không phải thực nghiệm Wanek/factory.

## 5. Claim được hỗ trợ và giới hạn

“In the current synthetic Mock_Data development setting, preserving higher spatial resolution substantially improved thin-defect segmentation, and the 512 ResNet18-U-Net configuration consistently recovered all eight defect classes across three seeds while showing a large same-data advantage over the two implemented paper-inspired baselines.”

Các qualifier bắt buộc đi cùng claim: **synthetic Mock_Data; development validation; post-TEST development; three seeds only; not production evidence**. VAL đã dùng để chọn BEST, chỉ một lineage component; three-seed repeat không tạo ba independent holdout. Thin-defect improvement là quan sát controlled experiment, không chứng minh cơ chế vật lý hoặc statistically significant superiority.

Phase11 đóng băng là **LOCAL SAME-DATA PAPER-INSPIRED COMPARISON**. Giữ nguyên `2023_PAPER_INSPIRED_BASELINE` và `2021_PAPER_INSPIRED_DCNN_SVM_BASELINE`; không đổi thành exact reproduction. Không so published percentages khác dataset với Mock metrics để tuyên bố thắng paper. Không so macro8 Dice của proposed với binary Dice như cùng một metric. Không xếp hạng latency/SLA từ timing scope khác nhau.

**NOT YET SUPPORTED:** Wanek generalization; factory production readiness; unseen real defect performance; unknown-defect recall; production false-alarm/missed-defect rates; production latency SLA; camera/lot/roll robustness; statistically significant superiority over source papers.

## 6. Hash-pinned evidence index

SHA256 dưới đây là **report JSON hiện tại**. [Summary JSON](mock_research_final_summary.json) lưu cả SHA report Markdown và các artifact manifest; các manifest liên kết tiếp toàn bộ evidence lịch sử. Không rehash ảnh/mask/NPZ/weights để dựng freeze này.

| Phase | Report | JSON SHA256 |
|---|---|---|
|6|[MD](mock_phase_6_full_training_validation_report.md) / [JSON](mock_phase_6_full_training_validation_report.json)|`65345ccbf04cde7e2a2ff28dc6b9c39cf448d433e066c1f8bd97b8cbe12dfa8c`|
|7|[MD](mock_phase_7_frozen_test_report.md) / [JSON](mock_phase_7_frozen_test_report.json)|`a6e3f4a9a1b26951c4077db2a1a5e63bd57f59e0e5a1b54abff7ec4d8f7c305a`|
|8|[MD](mock_phase_8_balanced_ce_report.md) / [JSON](mock_phase_8_balanced_ce_report.json)|`ee3e3c85092caacf36f1d3d46a09fa7bdbc1816a0b6c01a52b9160269b9621ed`|
|9|[MD](mock_phase_9_resolution512_report.md) / [JSON](mock_phase_9_resolution512_report.json)|`caa1b411d4eb5dcfdb21fc8bd868fc20580b64cd0113d907bdd88ef3e9057c9b`|
|10|[MD](mock_phase_10_multiseed512_report.md) / [JSON](mock_phase_10_multiseed512_report.json)|`3a8642e71b808d7cef48c7bbea84344c7afb861d3f20fd003f16c284d01cf305`|
|11|[MD](mock_phase_11_research_benchmark_report.md) / [JSON](mock_phase_11_research_benchmark_report.json)|`635a41d3eb5b5f75c90813dfd597be31ee8d28876ed7867008faeafa6a6f5eff`|

Phase11 dùng [manifest revision v2](development/mock_phase_11/artifact_manifest_no_test_regression_v2.json), gồm cả lượt regression thất bại ban đầu, SKIP và report amendment; manifest gốc vẫn mô tả bản report snapshot gốc. Không sửa Phase6–11 để cập nhật các trường next-phase lịch sử: đó là snapshot tại thời điểm tạo report, không phải current workstream status.

## 7. Governance và chuyển giao

Không Mock metric nào được chuyển thành factory acceptance threshold, release gate, false-alarm/missed-defect SLA, yêu cầu per100m hay activation criterion. Production acceptance fields/criteria/metrics đều **null**; trạng thái **BLOCKED BY DATA / TRAINED CANDIDATE**, **PRODUCTION: NOT YET EVALUATED**.

`fabric_001=INACTIVE`, `fabric_002=INACTIVE`, `active_reference=null`; không register Mock checkpoints, activate, đổi FAISS/anomaly references/production thresholds, bật FP16 hay export TensorRT candidate mới. Phase17 research probe không được promote. Freeze không tự cấp quyền cho training hoặc production release.

Protocol bước sau: [Wanek future evaluation protocol](wanek_future_evaluation_protocol.md) / [JSON](wanek_future_evaluation_protocol.json). Dataset mới phải đi qua DATA AUDIT ONLY và human-reviewed labels/provenance; không tự tái sử dụng Real_Wanek/historical/postmortem làm fresh holdout. Training cần người dùng duyệt riêng sau audit. Mặc định ImageNet encoder + fresh decoder/head; Mock-trained weights chỉ được thử bằng transfer ablation riêng nếu được duyệt.

## 8. Kiểm tra Phase12 và STOP

Kiểm tra tĩnh **PASS**: JSON parse/schema-contract, metric parity với report gốc/cả ba seed/8 class, link và19 report/manifest SHA256, registry status/hash. Không chạy full regression/unit/integration có forward vì **Phase12 cấm Mock inference**. Kết quả2611 PASS/74 SKIP là lịch sử Phase11, không ghi thành test mới Phase12. Không mở DATA payload, không load NPZ/checkpoint/model, không chạy audit Wanek hay model evaluation.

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
