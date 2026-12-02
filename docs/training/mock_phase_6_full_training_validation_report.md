# MOCK MVP Phase 6 — Full 9-class Training & Validation Feasibility

## 1. Kết luận và phạm vi

**B. PARTIAL MOCK MVP LEARNING EVIDENCE**

Một cấu hình học cố định đã hoàn tất **100 epoch / 17.200 optimizer steps**. BEST validation tại **epoch 74**, macro foreground Dice/F1 **0.433460**, mean foreground IoU **0.316935**. Mô hình học được nhiều lớp Mock nhưng **chưa giải quyết đầy đủ bài toán 9 lớp**: yarn và foreign fiber có Dice/recall bằng 0 suốt 100 epoch validation; một số lớp khác recall thấp và không ổn định.

Đây là **RESEARCH / MOCK MVP FEASIBILITY ONLY**. Không phải Wanek validation, source/lot/camera-disjoint evidence, production acceptance, customer SLA hay full-hybrid factory-pipeline evaluation. Release production vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Không có production candidate được register/activate. Có checkpoint đã train trên Mock, nhưng đây không phải trained candidate đủ điều kiện production và không làm mở khóa release.

Kết luận B được chọn định tính từ toàn bộ đường cong, confusion, per-class metrics và hình dự đoán; không có ngưỡng production tự đặt hoặc tuyên bố statistical significance. Kết quả không đủ để chọn A; có tiến bộ rõ và nhiều lớp học được nên không chọn C/D cho run đã hoàn tất. Lỗi I/O ở run cha vẫn được giữ nguyên như bằng chứng thất bại vận hành, không bị xóa.

## 2. Lịch sử vận hành và tính liên tục

Run bằng chứng cuối: `20261020_full_9class_mvp_recovery_v3`.

- `20261020_full_9class_mvp_v1`: bị gián đoạn sau 45 epoch; BEST epoch 43. Giữ nguyên.
- Theo yêu cầu reset/restart của người dùng, `20261020_full_9class_mvp_restart_v2` bắt đầu lại từ ImageNet/seed 42, không nạp BEST cũ. Sau epoch 3, Windows báo WinError 5 khi thay BEST tại epoch 4. Run này có `failure.json`, checkpoint tạm chưa commit và recovery epoch 3; tất cả được giữ nguyên.
- Run cuối là **operational recovery vào thư mục mới**, nạp chính xác model + AdamW + Python/NumPy/CPU/CUDA RNG tại epoch 3. Phần epoch 4 chưa commit được thực hiện lại; không tiếp tục từ trọng số BEST epoch 2 và không reset AdamW.
- Tất cả TRAIN/VALIDATION records epoch **0–45 khớp chính xác với run v1**; đây là một quỹ đạo học cố định, không phải các seed độc lập hay hyperparameter search.
- Thay đổi duy nhất sau lỗi là I/O/phục hồi: file tạm riêng, fsync, atomic replacement, tối đa 8 lần thử khi Windows trả WinError 5/32/33, tổng thời gian chờ có giới hạn 3,15 giây. Không retry training, thay ACL, vô hiệu antivirus hay chỉnh driver.
- Chưa chứng minh được tiến trình nào gây khóa file trước đó. Trong lúc train, việc theo dõi chỉ đọc log/history, không đọc/hash checkpoint đang cập nhật.
- Recovery provenance và source SHA được khóa trong [run_config.json](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/run_config.json). Bằng chứng preflight/test/source nằm ở [recovery audit](development/mock_phase_6_recovery_audit/20261020_full_9class_mvp_recovery_v3_software_verification.json).

## 3. Cấu hình thí nghiệm đã khóa

| Thuộc tính | Giá trị |
| --- | --- |
| Encoder | ResNet18 ImageNet1K_V1, instance độc lập hoàn toàn với anomaly encoder/adapter |
| Decoder widths | 128, 64, 32, 16, 16; GroupNorm, skip/interpolation không đổi |
| Thay đổi kiến trúc duy nhất | `decoder.4.layers.5: ReLU → Identity` |
| Head | Conv1×1 16→9, raw logits [B,9,256,256]; không softmax/argmax bên trong trainable model |
| Tham số | 12.461.017, bằng baseline 9 lớp |
| Input / batch / seed | RGB float32 [0,1], 256×256 / 1 / 42 |
| Optimizer | AdamW; encoder 3e-5, decoder/head 3e-4; weight decay 0.01 |
| Loss | 0.5 unweighted CE + 0.5 GT-present foreground Dice, classes 1..8 |
| BN / scheduler | Frozen running statistics / None |
| Precision | Eager FP32; AMP=false, FP16=false, TF32=false |
| Epochs | 100, không early stopping, không hyperparameter search |
| TRAIN order | Generator seed 42+epoch sau set_epoch; augmentation Phase 2 |
| VALIDATION | Đủ 38 ảnh, eval/no_grad, không augmentation, không optimizer update |

AdamW defaults có `lr=0.001` là giá trị mặc định không dùng; hai parameter groups thực tế luôn dùng LR 3e-5 / 3e-4 nêu trên. Không gọi các LR này là tối ưu.

Khởi tạo control trước phục hồi xác nhận toàn bộ initial state/head khớp baseline seed 42, chỉ khác loại module final activation; không chia sẻ parameter storage với baseline hoặc registered anomaly encoder/adapter. BN running statistics được xác nhận không đổi sau training.

## 4. Dataset và giới hạn split

Chỉ dùng `Data/Mock_Data`: TRAIN **172** (95 Good / 77 NG), VALIDATION **38** (15 Good / 23 NG), TEST **40 — KHÔNG ĐÁNH GIÁ**.

- Manifest v1 SHA256: `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.
- Split v1 SHA256: `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.
- Source inventory SHA256: `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.
- Không đổi ảnh/mask/manifest/split; không dùng Real_Wanek_Data; không tái dùng historical/postmortem data làm fresh locked test.
- Adapter Phase 6 chỉ dựng 210 records TRAIN/VALIDATION từ metadata đã khóa; không dựng TEST dataset hay decode/score TEST trong pipeline này.
- Đọc SHA/metadata không phải đánh giá chất lượng. Regression cũ được phép kiểm tra các software contract lịch sử trong fixture riêng; không dùng kết quả đó như TEST model-quality evidence.
- VALIDATION và TEST mỗi split **chỉ có một connected lineage component**. Không phải independent production-generalization evidence; xem [Phase 1 split report](mock_phase_1_split_report.md).
- Validation được dùng để chọn BEST trong 100 epoch, nên không phải một phép đo held-out unbiased cuối cùng.

## 5. Preprocessing và valid_pixels

Giữ nguyên Phase 2: resize isotropic letterbox, bilinear cho ảnh, nearest cho mask; RGB float32 [0,1] và ImageNet mean/std đúng **một lần bên trong model**.

TRAIN augmentation đúng cấu hình đã duyệt: horizontal flip p=0.5, rotation ≤3°, scale tối đa 1.05, brightness/contrast 0.08, noise std 0.01, minimum foreground retention 0.9; seed quyết định theo sample/epoch. VALIDATION không augmentation.

Padding bị loại khỏi CE, Dice, confusion, precision/recall/F1/IoU. Validation có **1.867.776 valid pixels**; 7.742 foreground, chỉ **0.4145%**. Các mask/valid-region/normalization/partition/source checks đều fail closed trước update.

## 6. Loss và định nghĩa metric

- CE không có class weights, chỉ valid pixels.
- Soft Dice loss bỏ background; chỉ lớp foreground có GT trong batch được active. Good-only Dice là graph-connected zero.
- Không balanced CE, focal, Tversky, class weighting hoặc hard-example mining.
- Metric là pooled confusion trên valid pixels từ raw-logit argmax; macro foreground chỉ IDs 1..8. Không chọn threshold sau run.
- Target và prediction cùng vắng: null, không thưởng Dice=1. FP-only: Dice/IoU/F1=0; recall null. Có GT nhưng không dự đoán: Dice/IoU/F1/recall=0, precision null.
- Tại BEST/FINAL, Dice/F1/IoU/recall macro dùng đủ 8 lớp; macro precision chỉ có **6 lớp có denominator xác định**. Không diễn giải precision cao như đã học đủ 8 lớp.
- F1 và Dice cùng công thức nên trùng nhau; tie-break F1 được giữ theo yêu cầu nhưng không phải bằng chứng độc lập.
- Micro foreground là **multiclass micro**, không gộp mọi defect thành binary; nhầm lớp foreground tạo cả FP và FN.
- Soft Dice loss trung bình per-image khác pooled hard-mask Dice. Không lấy 1−DiceLoss để thay macro Dice.

## 7. Rule chọn checkpoint

Thứ tự lexicographic đã khóa trước run:

1. Validation macro foreground Dice cao hơn.
2. Validation macro foreground F1 cao hơn.
3. Validation total loss thấp hơn.
4. Exact tie giữ checkpoint gặp trước.

Epoch 0 chỉ là untrained monitoring, không được chọn. Không dùng TEST, hình đẹp, per-class cherry picking hoặc ưu tiên epoch cuối. BEST được nạp lại và chạy lại đủ 38 validation: **metrics khớp chính xác**, SHA checkpoint không đổi.

| Checkpoint | Epoch | Vai trò |
| --- | --- | --- |
| BEST | 74 | MOCK_MVP_RESEARCH_CANDIDATE, chỉ nghiên cứu |
| FINAL | 100 | MOCK_MVP_FINAL_DIAGNOSTIC, chỉ đối chiếu |

BEST path: `docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_checkpoint.pt`  
BEST SHA256: `d3c72c8f7219642cdb8265c33eb5bb92a652ecaeb40fa587fbd48ecc22fdbfc8`

FINAL path: `docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/final_checkpoint.pt`  
FINAL SHA256: `34976cf3bbcbe68845f152d01e86704a2126bd8d173958eea85af7c04e03c09a`

Cả hai có mock_only=true, production_eligible=false, registered=false, wanek_validated=false. `last_training_state.pt` chỉ là trạng thái phục hồi, không phải candidate.

## 8. Loss TRAIN / VALIDATION

| Loss | TRAIN epoch 74 | VAL epoch 74 | TRAIN epoch 100 | VAL epoch 100 |
| --- | ---: | ---: | ---: | ---: |
| total | 0.093926 | 0.189060 | 0.087182 | 0.193271 |
| cross_entropy | 0.008595 | 0.018506 | 0.007124 | 0.022467 |
| foreground_dice_loss | 0.179256 | 0.359613 | 0.167239 | 0.364075 |

TRAIN total loss epoch 1: 0.380280 → epoch 100: 0.087182. Untrained validation total loss epoch 0: 0.954294. TRAIN metrics là online pre-update trên augmentation; không phải re-evaluation cố định của checkpoint trên TRAIN.

## 9. Validation aggregates

| Metric foreground | BEST epoch 74 | FINAL epoch 100 |
| --- | ---: | ---: |
| macro_foreground_precision | 0.757804 | 0.629860 |
| macro_foreground_recall | 0.409463 | 0.383631 |
| macro_foreground_f1 | 0.433460 | 0.393725 |
| macro_foreground_dice | 0.433460 | 0.393725 |
| macro_foreground_iou | 0.316935 | 0.284140 |
| micro_foreground_dice | 0.635199 | 0.576528 |
| micro_foreground_iou | 0.465415 | 0.405015 |

Pixel accuracy phụ trợ BEST=0.997644, FINAL=0.997097; **không phải headline**, vì background GT chiếm 99,5855% valid pixels.

Complete best/final validation payload, confusion, Good per-image, loss và metadata nằm trong [JSON report](mock_phase_6_full_training_validation_report.json), [best_metrics.json](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_metrics.json), [final_metrics.json](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/final_metrics.json). Toàn bộ TRAIN/VALIDATION metrics từng epoch nằm tại [epochs.jsonl](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/epochs.jsonl); không có TEST quality payload.

## 10. Per-class results

Support là valid GT pixel count; không phải số defect instances. Background chỉ báo riêng trong hàng 0, không nằm trong foreground mean.

| ID / class | GT pixels | Pred pixels | Precision BEST | Recall BEST | F1 BEST | IoU BEST | Dice BEST | Dice FINAL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 background | 1860034 | 1862404 | 0.998285 | 0.999557 | 0.998921 | 0.997844 | 0.998921 | 0.998725 |
| 1 broken_or_loose_yarn | 160 | 0 | null | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 2 crease_or_pressure_line | 1152 | 1086 | 0.615101 | 0.579861 | 0.596962 | 0.425478 | 0.596962 | 0.483404 |
| 3 foreign_fiber | 154 | 0 | null | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 4 hole_or_cut | 466 | 972 | 0.466049 | 0.972103 | 0.630042 | 0.459898 | 0.630042 | 0.622370 |
| 5 missing_structure_or_loop | 1350 | 536 | 0.785448 | 0.311852 | 0.446448 | 0.287372 | 0.446448 | 0.297945 |
| 6 scratch_or_abrasion | 970 | 353 | 0.943343 | 0.343299 | 0.503401 | 0.336364 | 0.503401 | 0.496135 |
| 7 stain_or_oil | 824 | 327 | 0.764526 | 0.303398 | 0.434405 | 0.277469 | 0.434405 | 0.388551 |
| 8 texture_distortion | 2666 | 2098 | 0.972355 | 0.765191 | 0.856423 | 0.748899 | 0.856423 | 0.861392 |

Yarn (160 GT pixels) và foreign (154) không có TP; toàn bộ được phân loại background tại BEST. Không loại chúng ra khỏi macro Dice. Texture mạnh nhất; hole recall cao nhưng precision chỉ khoảng 0,466, còn missing/scratch/stain có recall thấp nên vẫn bỏ sót đáng kể.

## 11. Confusion matrix BEST

Hàng=GT, cột=prediction, thứ tự taxonomy 0..8 như bảng trên; chỉ valid pixels.

| GT \\ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1859210 | 0 | 371 | 0 | 274 | 90 | 0 | 69 | 20 |
| 1 | 160 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 484 | 0 | 668 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 154 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 13 | 0 | 0 | 0 | 453 | 0 | 0 | 0 | 0 |
| 5 | 867 | 0 | 47 | 0 | 7 | 421 | 0 | 8 | 0 |
| 6 | 599 | 0 | 0 | 0 | 0 | 0 | 333 | 0 | 38 |
| 7 | 336 | 0 | 0 | 0 | 238 | 0 | 0 | 250 | 0 |
| 8 | 581 | 0 | 0 | 0 | 0 | 25 | 20 | 0 | 2040 |

Các lỗi đáng chú ý: 160 yarn và 154 foreign → background; 867/1.350 missing → background; 599/970 scratch → background; stain có 336 pixel → background và 238 → hole. Hole có 453 TP nhưng 972 pixel dự đoán, thể hiện over-segmentation/class confusion. Đây là pixel-level development errors, không quy đổi thành factory underkill/overkill rates.

![BEST validation confusion](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/confusion_matrix_validation.png)

## 12. Good-image behavior

| Aggregate foreground fraction | BEST | FINAL |
| --- | ---: | ---: |
| Mean | 0.000136990 | 0.000467936 |
| Median | 0.000000000 | 0.000000000 |
| P95 | 0.000746663 | 0.002219645 |
| Maximum | 0.001159668 | 0.002461751 |

Các giá trị là fraction 0..1, không phải phần trăm và không phải false alarms/100m. Không có production false-alarm threshold. BEST có 3/15 Good ảnh với foreground >0; đều dominant crease. P95 là mô tả trên chỉ 15 ảnh, không phải SLA.

| Validation Good sample_id | Valid pixels | FG pixels BEST | FG fraction BEST | Dominant false FG |
| --- | ---: | ---: | ---: | --- |
| fabric_001_306b5b7dfdf22556bba2 | 49152 | 57 | 0.001159668 | crease_or_pressure_line |
| fabric_001_5488e8db57a6fb25eaf5 | 49152 | 28 | 0.000569661 | crease_or_pressure_line |
| fabric_001_60613438899b4befb3e6 | 49152 | 0 | 0.000000000 | null |
| fabric_001_b6f7f65717feff39ba28 | 49152 | 16 | 0.000325521 | crease_or_pressure_line |
| fabric_001_bba7e17511bf1f88649c | 49152 | 0 | 0.000000000 | null |
| fabric_001_d2d3427c6bf3f5dd334f | 49152 | 0 | 0.000000000 | null |
| fabric_001_d4b29beccf9f3af5d15d | 49152 | 0 | 0.000000000 | null |
| fabric_002_04c354b471c589b58b9a | 49152 | 0 | 0.000000000 | null |
| fabric_002_7d0589b14e00db5e1cab | 49152 | 0 | 0.000000000 | null |
| fabric_002_8a73e6991683844a8683 | 49152 | 0 | 0.000000000 | null |
| fabric_002_8c29a03dadaa0c2f9589 | 49152 | 0 | 0.000000000 | null |
| fabric_002_969bf333950d721aeefc | 49152 | 0 | 0.000000000 | null |
| fabric_002_c24189158778d152c3b9 | 49152 | 0 | 0.000000000 | null |
| fabric_002_f2da675c8671ecf34535 | 49152 | 0 | 0.000000000 | null |
| fabric_002_f36c0b3a536d3f7e0237 | 49152 | 0 | 0.000000000 | null |

FINAL per-image đầy đủ trong JSON report/final_metrics. Trên toàn bộ run, mean Good FG cao nhất ở epoch 77: 0.003634983, individual maximum tại epoch đó 0.012268066. Không che các spike này bằng hành vi tốt hơn của BEST.

## 13. Collapse và diễn biến từng lớp

Trong **100 epoch trained validation**: SINGLE_CLASS_COLLAPSE=3 (epoch 1–3), PARTIAL_CLASS_COLLAPSE=97 (epoch 4–100), ALL_BACKGROUND_COLLAPSE=0. Epoch 0 untrained all-background được báo riêng, không trộn vào mẫu đếm training.

BEST/FINAL dự đoán 6/8 foreground classes và phục hồi recall/Dice >0 cho 6/8 lớp GT-supported. Predicted histogram BEST: `[1862404,0,1086,0,972,536,353,327,2098]`.

Các giá trị min/max per-class chỉ mô tả đường cong; không ghép thành một candidate từ các epoch khác nhau. Flag dựa trên coverage, không có tỷ lệ thống trị tự đặt. Histograms, số lớp predicted/recovered và per-class metrics được lưu ở mọi epoch. Yarn/foreign Dice=0 cả 100 epoch validation, cũng bằng 0 ở online TRAIN BEST/FINAL.

| Class | Dice min–max, epochs 1–100 | Epochs Dice >0 | Dice range last 20 |
| --- | --- | ---: | --- |
| broken_or_loose_yarn | 0.000000–0.000000 | 0/100 | 0.000000–0.000000 |
| crease_or_pressure_line | 0.000000–0.608377 | 76/100 | 0.195228–0.585470 |
| foreign_fiber | 0.000000–0.000000 | 0/100 | 0.000000–0.000000 |
| hole_or_cut | 0.000000–0.759378 | 98/100 | 0.380208–0.723742 |
| missing_structure_or_loop | 0.000000–0.562819 | 87/100 | 0.283761–0.512977 |
| scratch_or_abrasion | 0.000000–0.578378 | 84/100 | 0.201677–0.578378 |
| stain_or_oil | 0.000000–0.456464 | 98/100 | 0.286889–0.456464 |
| texture_distortion | 0.000000–0.929583 | 96/100 | 0.732026–0.929583 |

## 14. Learning curves và diễn giải

![Loss, validation aggregates, all eight per-class Dice curves](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/curves.png)

- Validation macro foreground Dice từ 0 (untrained) lên BEST 0.433460. Có bằng chứng học rõ trên một số lớp Mock.
- TRAIN loss còn giảm, trong khi validation loss/metrics chậm cải thiện và dao động; FINAL macro Dice thấp hơn BEST. Đây là dấu hiệu generalization gap/selection optimism hoặc overfitting có thể có, không phải chứng minh nhân quả chỉ từ một run.
- TRAIN có augmentation, metric online trước update; VALIDATION không augmentation, fixed weights, và tỷ lệ Good/NG khác nhau. Không so sánh trực tiếp hai loss như hai phép đo cùng phân phối.
- Yarn/foreign không học được ngay cả online TRAIN ở BEST/FINAL: vấn đề không chỉ là validation generalization. Dữ liệu/pixel support mỏng là một khả năng cần điều tra sau phê duyệt; chưa chứng minh nguyên nhân.
- Last 20 validation macro Dice: mean 0.394988, range 0.347705–0.429191. Đây là mô tả, không confidence interval hoặc statistical significance.
- Không làm Phase 5I, threshold sweep, head refit, balanced CE, binary intervention hoặc hyperparameter search.

## 15. Representative predictions và failures

11 ví dụ, chọn theo rule đã khóa: first canonical validation sample_id có GT cho mỗi foreground class; first 3 Good; first 3 mẫu có pixel mismatch; deduplicate. Vì thứ tự ID, bộ hình canonical này đều thuộc fabric_001; không đại diện cân bằng hai fabric và không được chọn bằng chất lượng dự đoán.

Mỗi sample lưu input, GT/prediction masks, color masks, overlay, valid_pixels, error map, 9-channel float probability array và class probability map tương ứng. Scale xác suất cố định 0..1, padding xám; không min–max normalize hoặc hậu xử lý để làm hình đẹp hơn. Overlay: predicted class blend; GT boundary trắng; error map đỏ ở mọi class mismatch.

| Sample / overlay | Deterministic role | Mismatch pixels | Pred FG pixels | Any-FG probability |
| --- | --- | ---: | ---: | --- |
| [fabric_001_0316d7c0c554c66a5e36](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_0316d7c0c554c66a5e36/overlay.png) | first_class_6, canonical_failure | 485 | 0 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_0316d7c0c554c66a5e36/foreground_probability_sum.png) |
| [fabric_001_26f21f0ca094861574c5](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_26f21f0ca094861574c5/overlay.png) | first_class_7, canonical_failure | 263 | 0 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_26f21f0ca094861574c5/foreground_probability_sum.png) |
| [fabric_001_29d624b13bb6124a7d3d](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_29d624b13bb6124a7d3d/overlay.png) | first_class_4, canonical_failure | 109 | 249 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_29d624b13bb6124a7d3d/foreground_probability_sum.png) |
| [fabric_001_306b5b7dfdf22556bba2](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_306b5b7dfdf22556bba2/overlay.png) | canonical_good | 57 | 57 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_306b5b7dfdf22556bba2/foreground_probability_sum.png) |
| [fabric_001_3a3eed722eaa71e35c37](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_3a3eed722eaa71e35c37/overlay.png) | first_class_2 | 483 | 147 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_3a3eed722eaa71e35c37/foreground_probability_sum.png) |
| [fabric_001_3b59c3d5f6ef58da6000](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_3b59c3d5f6ef58da6000/overlay.png) | first_class_8 | 493 | 929 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_3b59c3d5f6ef58da6000/foreground_probability_sum.png) |
| [fabric_001_5488e8db57a6fb25eaf5](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_5488e8db57a6fb25eaf5/overlay.png) | canonical_good | 28 | 28 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_5488e8db57a6fb25eaf5/foreground_probability_sum.png) |
| [fabric_001_60613438899b4befb3e6](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_60613438899b4befb3e6/overlay.png) | canonical_good | 0 | 0 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_60613438899b4befb3e6/foreground_probability_sum.png) |
| [fabric_001_688c12ea21b85b5a8ae3](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_688c12ea21b85b5a8ae3/overlay.png) | first_class_3 | 130 | 53 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_688c12ea21b85b5a8ae3/foreground_probability_sum.png) |
| [fabric_001_9f1efc3be9dcb6eb3808](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_9f1efc3be9dcb6eb3808/overlay.png) | first_class_1 | 67 | 27 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_9f1efc3be9dcb6eb3808/foreground_probability_sum.png) |
| [fabric_001_ba30fbd53e98ad17e9bd](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_ba30fbd53e98ad17e9bd/overlay.png) | first_class_5 | 546 | 20 | [map](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/fabric_001_ba30fbd53e98ad17e9bd/foreground_probability_sum.png) |

Đã kiểm tra trực quan curves, confusion, contact sheet và class-probability/overlay examples. Có localization quan sát được ở hole/texture, nhưng ba ví dụ canonical scratch/stain/missing bị bỏ sót nặng; scratch và stain đầu tiên dự đoán toàn background. Yarn/foreign không được dự đoán đúng lớp. Hai Good đầu có spurious foreground, Good thứ ba không có. Hình không chứng minh 9-class segmentation đã được giải quyết.

[Contact sheet](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/contact_sheet.png) — [Selection metadata](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/representative_examples.json).

## 16. Resource measurement

| Số đo | Giá trị |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU; nominal 4 GB, compute capability 8.6 |
| Python / torch / torchvision | 3.11.9 / 2.8.0+cu129 / 0.23.0+cu129 |
| CUDA runtime / driver | 12.9 / 610.62 |
| Measured cumulative train+validation loop duration | 7271.305 s ≈ 121.188 phút |
| Mean recorded epoch duration | 71.613 s |
| Min–max epoch duration | 42.909–150.250 s |
| Allocated / reserved at end of training | 176.433 / 354.000 MiB |
| Peak allocated / peak reserved | 274.449 / 354.000 MiB |
| Cleanup allocated / reserved | 32 / 32 MiB, exactly warm allocator baseline |

Duration là thời gian instrumented của quỹ đạo đã hoàn tất, gồm train/validation và overhead trong loop; không gồm thời gian chờ/review, các epoch bị bỏ của v1/v2, setup/tests hay regression. Không gọi đây là GPU kernel time. Mean epoch được ghi trước phần lớn recovery snapshot I/O nên khác total/100. Peak gộp với snapshot epoch 3 từ parent.

Đây là **PyTorch allocator memory**, không phải tổng GPU memory của driver/desktop. Không suy ra batch 2/4 capacity. Không đo production inference latency, throughput SLA, TensorRT hay full-hybrid factory latency.

## 17. Unit / integration / regression

Dedicated trước full continuation: **71 passed, 39.08s**. Bao gồm model/output/Identity/storage independence, actual loader CPU/CUDA FP32, exactly-once normalization, valid masking, deterministic order/eval, validation no-grad, state round-trip, selection, TEST exclusion, fail-closed loss/logits/grad/source/metadata, AdamW/RNG recovery, actual Windows no-delete-share handle, bounded I/O and persistent denial.

Full regression / frontend / API / anomaly-FAISS: **PASS — 2.534 tests, 0 failed, 1 warning, 733.63s (12:13); frontend build PASS; API/anomaly/FAISS smoke PASS**.

Lệnh: `.venv/Scripts/python.exe scripts/check_phase0_baseline.py --regression --frontend`. Job kết thúc exit code 0 lúc **20/10/2026 21:01:05 (Asia/Bangkok)**. Smoke xác minh 10 FAISS reference/memory-bank pairs; cả hai fabric INACTIVE trả HTTP 409; synthetic GOOD/NEEDS_REVIEW/BAD, persistence, served images và fail-closed error cases đều qua trong storage/DB tạm. Cảnh báo duy nhất là FAISS/NumPy deprecated private import, không được “sửa” bằng thay dependency ngoài scope.

Software fixtures, synthetic smoke decisions và tests chỉ là bằng chứng phần mềm, không phải trained-model quality. Không dùng kết quả regression làm acceptance metrics.

## 18. Integrity và governance

Sau regression: **1872 file protected không đổi SHA256**, gồm 565 file Mock_Data, 357 file storage, 916 file development Phase 5–5H, 18 báo cáo Phase 5–5H và các bằng chứng Phase 6 cũ. Không có file missing/changed.

11 source/test files đã khóa không đổi trong run. Inventory dependency/RECORD SHA của ba môi trường không đổi (54 / 17 / 25 distributions); cả ba `pip check` PASS sau regression. Không cài dependency hay chỉnh driver.

Manifest xác minh 151 artifact, không có hash/size mismatch; thư mục chứa đúng 152 file kể cả manifest. 101 history records, 17.200 updates, đủ canonical TRAIN/VALIDATION ở mọi epoch và không có TEST sample. Registry cuối: fabric_001/fabric_002 INACTIVE, active_reference=null, mỗi fabric 5 reference như cũ.

[Closure verification](development/mock_phase_6_recovery_audit/20261020_full_9class_mvp_recovery_v3_closure.json) ghi chi tiết kiểm tra; [preflight fingerprints](development/mock_phase_6_recovery_audit/20261020_full_9class_mvp_recovery_v3_preflight.json) lưu SHA đầu vào. Run hoàn tất không có retry I/O thực tế; các nhánh retry/persistent-denial đã được kiểm tra bằng software fixture và Windows handle thật.

BEST/final checkpoints và manifest được xác minh sau training đã kết thúc. Frozen BEST revalidation khớp chính xác toàn bộ payload; không cần hoặc thực hiện TEST evaluation.

Giữ nguyên registry, FAISS/memory banks, thresholds, anomaly artifacts, API/frontend runtime source, hai fabric INACTIVE/active_reference=null. Không register/activate probe Phase 17 hay research candidate Phase 6. FP16 vẫn REJECTED, không fallback/export TensorRT. Production acceptance metrics/SLA/thresholds không được điền từ kết quả Mock.

## 19. Artifact index

- [Frozen config](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/run_config.json), [environment](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/environment.json), [all epochs](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/epochs.jsonl).
- [BEST metrics](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_metrics.json), [FINAL metrics](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/final_metrics.json).
- [Per-class CSV — BEST/FINAL](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/per_class_metrics.csv).
- [Curves](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/curves.png), [confusion](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/confusion_matrix_validation.png), [visualizations](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations/contact_sheet.png).
- [Result/provenance](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/result.json).
- [Artifact manifest](development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/artifact_manifest_sha256.json): 151 files, 346277594 bytes; manifest itself excluded to avoid recursive hash.
- Manifest SHA256: `6d41e6dcfa8f91a55df6e05210a5fdf0ddbfbc2e2b7641d54032c8c541c38863`.
- [Job status](development/mock_phase_6_jobs/20261020_full_9class_mvp_recovery_v3/status.json), [training/regression log](development/mock_phase_6_job_logs/20261020_full_9class_mvp_recovery_v3.stdout.log).
- [Machine-readable closure report](mock_phase_6_full_training_validation_report.json).

## 20. Known weaknesses / phương hướng, chưa thực hiện

| Điểm chưa đạt | Evidence | Hướng cần phê duyệt riêng |
| --- | --- | --- |
| Yarn / foreign hoàn toàn chưa học | Dice/recall 0 trong 100 validation epochs; TRAIN BEST/FINAL cũng 0 | Review khả năng nhìn thấy defect, label alignment, tiny-pixel representation và độ phủ TRAIN; không tự thay loss/threshold |
| Missing / scratch / stain còn bỏ sót | BEST recall khoảng 0,312 / 0,343 / 0,303; canonical failure examples | Đánh giá có kiểm soát theo từng nguồn/fabric và chất lượng annotation; không refit/tune trên TEST |
| Hole precision thấp | Recall ≈0,972 nhưng precision ≈0,466; nhầm stain/background | Phân tích class confusion trên TRAIN/VALIDATION trong nghiên cứu sau, không đặt ngưỡng production |
| Instability / Good false foreground | Macro Dice dao động; epoch 77/88/97 có Good spikes | Chỉ thử cấu hình khác khi được phê duyệt bằng experiment mới; không thay đổi run hiện tại |
| Generalization evidence yếu | Một validation connected component, ít NG/lớp, data Mock | Dataset thật reviewed labels + provenance và fresh disjoint locked test trước mọi release |
| Chưa biết held-out Mock TEST quality | TEST untouched | Chỉ đánh giá frozen BEST khi người dùng phê duyệt Phase 7 riêng |
| Full hybrid / factory evidence chưa có | Chỉ supervised segmentation training/validation | Cần evidence full-hybrid, latency/throughput/length-based error metrics và owner-approved criteria trước production |
| Windows checkpoint lock từng xảy ra | Parent v2 failure preserved | I/O đã bổ sung giới hạn và kiểm thử; không bảo đảm filesystem ngoài tiến trình không thể khóa file về sau |

Không có nội dung nào trong cột hướng đi đã được triển khai như một phase tiếp theo.

## 21. Những điều Phase 6 chưa trả lời

Chưa biết held-out Mock TEST quality, unknown-defect recall, real Wanek performance, source/lot/camera-disjoint generalization, false alarms/missed defects per 100m, factory SLA, TensorRT/full-hybrid latency hoặc production acceptance. Những metric đó không được suy ra từ segmentation validation hoặc tự tạo.

## 22. Kết thúc

Đã hoàn tất phạm vi software + fixed-run Mock training/validation của Phase 6; phân loại duy nhất là **B. PARTIAL MOCK MVP LEARNING EVIDENCE**. Chờ người dùng review. Không bắt đầu Phase 7 hoặc architecture/training experiment mới.

============================================================
MOCK MVP PHASE 6 COMPLETE
STATUS: WAITING FOR USER REVIEW

BEST MOCK VALIDATION CHECKPOINT:
epoch 74 / docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_checkpoint.pt / SHA256 d3c72c8f7219642cdb8265c33eb5bb92a652ecaeb40fa587fbd48ecc22fdbfc8

MOCK TEST HAS NOT BEEN EVALUATED
PHASE 7 HAS NOT BEEN STARTED
PRODUCTION IS OUT OF SCOPE
============================================================
