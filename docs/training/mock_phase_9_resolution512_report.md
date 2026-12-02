# MOCK MVP PHASE 9 — Controlled high-resolution 512 experiment

`post_test_development=true` · `mock_only=true` · `production_eligible=false`

**POST-TEST DEVELOPMENT.** Canonical TEST đã được dùng ở Phase7 và KHÔNG được đánh giá lại bằng Phase9. Chỉ TRAIN/VALIDATION development evidence; không phải unbiased TEST, Wanek/factory/production evidence.

## 1. Kết luận

A. HIGHER RESOLUTION CLEARLY IMPROVES MOCK MVP

Trong run seed42 duy nhất trên cùng 38 ảnh VALIDATION, BEST=FINAL100: macro foreground Dice 0.433460026→0.722614344, IoU 0.316934999→0.596344533, recall 0.409463037→0.719766676; micro Dice 0.635199024→0.824906848. Dice và recall đều tăng ở cả sáu lớp đã học; Yarn Dice 0→0.577648766, Foreign 0→0.401124649, coverage 6/8→8/8. Good mean foreground fraction giảm 0.000136990→0.000016276. Vì vậy phân loại A là mô tả mức cải thiện quan sát được trên Mock VALIDATION này, KHÔNG phải ngưỡng acceptance, kiểm định ý nghĩa thống kê hay production approval. Trade-off vẫn có: scratch precision 0.943343→0.927857, stain 0.764526→0.702142; Foreign recall chỉ 0.338608 và Yarn recall 0.618012. Một số vùng GT canonical vẫn bị bỏ sót hoàn toàn, gồm mẫu Yarn diagnostic đầu và mẫu stain đầu; macro tốt hơn không đồng nghĩa mọi ảnh NG đã được phát hiện. Native512 có diện tích valid gấp4 và mask aliasing khác256; chỉ so sánh pixel counts kèm normalized fractions. Kết quả 100 epoch còn dao động, không giải quyết toàn bộ lỗi lớp mảnh hoặc chứng minh generalization; cần holdout mới untouched hoặc Wanek phù hợp cho đánh giá độc lập. Chưa đăng ký/kích hoạt candidate, chưa đánh giá TEST và chưa bắt đầu Phase10.

100/100 epoch; 17.200 cập nhật. BEST epoch 100; FINAL100. Không early stopping/search hoặc chỉnh tham số giữa run. STOP chờ review; Phase10 chưa bắt đầu.

## 2. Biến duy nhất, kiến trúc, loss và khởi tạo

Chỉ tăng input toàn ảnh 256→512. Không patch/tile/GT-centered crop/sliding window/multi-scale/pyramid. Source image và mask không đổi.

- Cùng ResNet18 ImageNet1K_V1 độc lập anomaly encoder; decoder128/64/32/16/16, final Identity, Conv1×1 16→9 raw logits; **12.461.017 tham số**. Không đổi GroupNorm/skip/interpolation/head.
- Khởi tạo MỚI seed42 theo nguyên hàm build_mvp Phase6. Các trainable tensors bitwise-identical với khởi tạo Phase6 cùng shape. Không nạp Phase6/8 BEST/FINAL để khởi tạo; không chia sẻ storage anomaly.
- Trường `only_module_difference` trong initialization control được kế thừa từ Phase6: so với control ReLU cũ, không phải một thay đổi mới của Phase9. Cả Phase6 và Phase9 đều dùng final Identity; proof là so với khởi tạo MỚI seed42, không phải warm start từ checkpoint đã train.
- Loss nguyên bản **MockMaskedLoss Phase6**: .5 mean unweighted CE trên valid pixels + .5 Dice GT-present foreground IDs1..8. Không balanced CE/class weights/focal/Tversky/boundary/hard mining. Good Dice graph-connected0; không thưởng lớp vắng mặt.
- AdamW encoder3e-5, decoder/head3e-4, wd.01, B1 FP32, seed42, BN running stats frozen; 100epoch không early stopping/search. Không scheduler/AMP/FP16/TF32/gradient checkpointing hoặc fallback.
- RGBfloat32[0,1], ImageNet normalization đúng một lần trong model. 1280×960→512×384, pad64 trên/dưới; image bilinear, mask nearest; valid padding loại khỏi loss/metrics.
- Cùng augmentation Phase6: hflip.5, rotation≤3°, scale1..1.05, brightness/contrast delta.08, Gaussian noise std.01, FG retention≥.9. Chỉ image_size đổi trong config. Noise raster và fallback retention có thể khác do resolution; không khẳng định augmentation pixelwise-equal.
- Cả100 thứ tự TRAIN khớp Phase6. TRAIN172/VAL38; TEST không nằm trong adapter Phase9. Phase6 là baseline; Phase8 chỉ là thí nghiệm âm đã đóng băng, không promote.

Manifest SHA256 `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`; split SHA256 `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

BEST: lexicographic VAL macro FG Dice→FG F1→loss thấp hơn, exact tie giữ epoch đầu; epoch0 chỉ theo dõi. F1=Dice ở định nghĩa này; tie-break không phải bằng chứng độc lập.

## 3. Resolution/mask audit trước training

Existing letterbox_pair via preprocess_mock_pair; original RGB unchanged, bilinear image and nearest class mask; valid padding excluded. 8-neighbor components; 2*inside Euclidean EDT and max(1,2*EDT-1) width proxy, pixel-center convention. Native pixel areas are NOT quality metrics.

Doubling spatial size ideally quadruples pixel area and doubles raster thickness; nearest sampling/rounding/aliasing can differ. Audit does not create or edit labels.

| Class | NG images | FG pixels256 | FG pixels512 | Area ratio mean | median | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| broken_or_loose_yarn | 16 | 878 | 3442 | 3.933297167 | 4.000000000 | 3.461538462 | 4.142857143 |
| crease_or_pressure_line | 10 | 7424 | 26624 | 3.666666667 | 4.000000000 | 3.000000000 | 4.000000000 |
| foreign_fiber | 10 | 766 | 3098 | 4.053173934 | 3.972222222 | 3.886792453 | 4.373134328 |
| hole_or_cut | 14 | 2512 | 10092 | 4.023545988 | 4.006756757 | 3.956521739 | 4.164705882 |
| missing_structure_or_loop | 10 | 4042 | 16128 | 3.988245391 | 3.985726590 | 3.968944099 | 4.038709677 |
| scratch_or_abrasion | 14 | 4906 | 19680 | 4.045625631 | 4.011029412 | 3.789690722 | 4.278074866 |
| stain_or_oil | 16 | 4096 | 16344 | 3.988606902 | 3.982508646 | 3.961977186 | 4.020408163 |
| texture_distortion | 10 | 8016 | 32456 | 4.068466866 | 4.095238095 | 3.935483871 | 4.206349206 |

100 NG masks thuộc TRAIN/VAL được audit trước augmentation; 110 Good không tham gia area ratio. `resolution_audit.json` chứa từng sample_id/class/partition, mask SHA, FG256/512, geometry; Yarn/Foreign có component area, bbox width/height,8-connectivity, EDT/local-thickness distributions và raster-width proxy ở cả hai kích thước. Không tạo/sửa mask.

| Class / input | Images | Total components | Component area median [min,max] | Mean image bbox W×H | Pixel-weighted mean EDT | Pixel-weighted mean 2×EDT |
|---|---:|---:|---:|---:|---:|---:|
| broken_or_loose_yarn / 256 | 16 | 16 | 51.500000000 [35,85] | 31.375000000×15.875000000 | 1.024532011 | 2.049064021 |
| broken_or_loose_yarn / 512 | 16 | 16 | 193.500000000 [140,337] | 63.125000000×31.875000000 | 1.266428752 | 2.532857503 |
| foreign_fiber / 256 | 10 | 60 | 6.000000000 [2,36] | 129.600000000×102.400000000 | 1.000000000 | 2.000000000 |
| foreign_fiber / 512 | 10 | 32 | 91.000000000 [40,147] | 262.400000000×205.200000000 | 1.038032078 | 2.076064155 |

Tổng hợp chỉ để trình bày từ audit PRETRAIN đã lưu: area thống kê theo component; bbox trung bình theo ảnh; EDT/thickness trung bình có trọng số số pixel foreground. Đây là pixel-center EDT của raster, không phải bề rộng vật lý; chi tiết từng component/ảnh và distributions vẫn ở JSON. Connected components không được giả định tương ứng 1:1 giữa hai raster.

## 4. Phase6 BEST256 vs Phase9 BEST512 — VALIDATION

| Metric | Phase6 | Phase9 | Delta |
|---|---:|---:|---:|
| macro_foreground_dice | 0.433460026 | 0.722614344 | 0.289154318 |
| macro_foreground_iou | 0.316934999 | 0.596344533 | 0.279409534 |
| macro_foreground_recall | 0.409463037 | 0.719766676 | 0.310303640 |
| macro_foreground_precision | 0.757803638 | 0.758356213 | 0.000552575 |
| macro_foreground_f1 | 0.433460026 | 0.722614344 | 0.289154318 |
| micro_foreground_dice | 0.635199024 | 0.824906848 | 0.189707824 |
| micro_foreground_iou | 0.465415130 | 0.701992728 | 0.236577598 |

Macro precision loại denominator không xác định theo từng metric; baseline có thể chỉ có6 lớp precision xác định. Không dùng pixel accuracy cao do background làm bằng chứng thành công.

## 5. Đủ8 lớp — không che trade-off

| Class | Dice P6→P9 | Recall P6→P9 | Precision P6→P9 | Raw predicted pixels P6→P9 | Pred/valid fraction P6→P9 |
|---|---:|---:|---:|---:|---:|
| broken_or_loose_yarn | 0.000000000 → 0.577648766 | 0.000000000 → 0.618012422 | null → 0.542234332 | 0 → 734 | 0.000000000 → 0.000098245 |
| crease_or_pressure_line | 0.596961573 → 0.749827348 | 0.579861111 → 0.942491319 | 0.615101289 → 0.622563073 | 1086 → 6976 | 0.000581440 → 0.000933731 |
| foreign_fiber | 0.000000000 → 0.401124649 | 0.000000000 → 0.338607595 | null → 0.491954023 | 0 → 435 | 0.000000000 → 0.000058224 |
| hole_or_cut | 0.630041725 → 0.905134474 | 0.972103004 → 0.977296727 | 0.466049383 → 0.842896175 | 972 → 2196 | 0.000520405 → 0.000293932 |
| missing_structure_or_loop | 0.446447508 → 0.898638132 | 0.311851852 → 0.856957328 | 0.785447761 → 0.944580777 | 536 → 4890 | 0.000286972 → 0.000654522 |
| scratch_or_abrasion | 0.503401361 → 0.632107623 | 0.343298969 → 0.479325354 | 0.943342776 → 0.927856767 | 353 → 1899 | 0.000188995 → 0.000254179 |
| stain_or_oil | 0.434404865 → 0.659740260 | 0.303398058 → 0.622167789 | 0.764525994 → 0.702142364 | 327 → 2894 | 0.000175075 → 0.000387359 |
| texture_distortion | 0.856423174 → 0.956693497 | 0.765191298 → 0.923274876 | 0.972354623 → 0.992622195 | 2098 → 9759 | 0.001123261 → 0.001306233 |

512 raster has4x valid pixel area. Raw predicted/support count deltas are NOT error-rate deltas. Normalized fractions included; nearest GT aliasing also changes targets.
GT support/fraction ở mỗi raster, per-class TP/FP/FN/F1/IoU và confusion9×9 có đầy đủ trong JSON/CSV; cùng ảnh nguồn không đồng nghĩa GT raster hai độ phân giải bitwise-identical.

## 6. BEST và FINAL100

| Metric | BEST | FINAL100 |
|---|---:|---:|
| macro_foreground_dice | 0.722614344 | 0.722614344 |
| macro_foreground_iou | 0.596344533 | 0.596344533 |
| macro_foreground_recall | 0.719766676 | 0.719766676 |
| macro_foreground_precision | 0.758356213 | 0.758356213 |
| macro_foreground_f1 | 0.722614344 | 0.722614344 |
| micro_foreground_dice | 0.824906848 | 0.824906848 |
| micro_foreground_iou | 0.701992728 | 0.701992728 |

| Class | BEST TP/FP/FN | BEST P/R | BEST Dice/IoU | FINAL P/R | FINAL Dice/IoU |
|---|---:|---:|---:|---:|---:|
| broken_or_loose_yarn | 398/336/246 | 0.542234332/0.618012422 | 0.577648766/0.406122449 | 0.542234332/0.618012422 | 0.577648766/0.406122449 |
| crease_or_pressure_line | 4343/2633/265 | 0.622563073/0.942491319 | 0.749827348/0.599779036 | 0.622563073/0.942491319 | 0.749827348/0.599779036 |
| foreign_fiber | 214/221/418 | 0.491954023/0.338607595 | 0.401124649/0.250879250 | 0.491954023/0.338607595 | 0.401124649/0.250879250 |
| hole_or_cut | 1851/345/43 | 0.842896175/0.977296727 | 0.905134474/0.826708352 | 0.842896175/0.977296727 | 0.905134474/0.826708352 |
| missing_structure_or_loop | 4619/271/771 | 0.944580777/0.856957328 | 0.898638132/0.815933581 | 0.944580777/0.856957328 | 0.898638132/0.815933581 |
| scratch_or_abrasion | 1762/137/1914 | 0.927856767/0.479325354 | 0.632107623/0.462103331 | 0.927856767/0.479325354 | 0.632107623/0.462103331 |
| stain_or_oil | 2032/862/1234 | 0.702142364/0.622167789 | 0.659740260/0.492248062 | 0.702142364/0.622167789 | 0.659740260/0.492248062 |
| texture_distortion | 9687/72/805 | 0.992622195/0.923274876 | 0.956693497/0.916982204 | 0.992622195/0.923274876 | 0.956693497/0.916982204 |

## 7. Yarn/Foreign theo từng epoch

| Class/checkpoint | Pred pixels | TP/FP/FN | Precision | Recall | Dice | Mean P(correct trên GT) | Mean P(bg trên GT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| broken_or_loose_yarn BEST | 734 | 398/336/246 | 0.542234332 | 0.618012422 | 0.577648766 | 0.597698261 | 0.324209904 |
| broken_or_loose_yarn FINAL | 734 | 398/336/246 | 0.542234332 | 0.618012422 | 0.577648766 | 0.597698261 | 0.324209904 |
| foreign_fiber BEST | 435 | 214/221/418 | 0.491954023 | 0.338607595 | 0.401124649 | 0.330091674 | 0.651889668 |
| foreign_fiber FINAL | 435 | 214/221/418 | 0.491954023 | 0.338607595 | 0.401124649 | 0.330091674 | 0.651889668 |

- broken_or_loose_yarn: epoch đầu có TP=45; có TP ở 56/100 validation epochs. TP>0 không phải ngưỡng chất lượng/acceptance.
- foreign_fiber: epoch đầu có TP=48; có TP ở 53/100 validation epochs. TP>0 không phải ngưỡng chất lượng/acceptance.

JSON chứa đủ diagnostics của101 VAL checkpoints kể cả epoch0; `epochs.jsonl` chứa toàn bộ TRAIN/VAL, per-class metrics/confusion và từng Good image. Không TEST-based tuning.

Baseline Phase6 được so trực tiếp bằng per-class Dice/precision/recall/IoU/predicted support và confusion có sẵn. Phase6 không lưu mean rare-class probabilities trên toàn bộ VALIDATION: các số này để null, không giả lập. Cached probabilities của hai ảnh canonical có trong representation JSON chỉ là selected-image context, không thay thế full-VALIDATION aggregate.

## 8. Bounded16-D representation diagnostic

Đúng first canonical VAL sample/class cho Yarn và Foreign (2 ảnh), BEST Phase9 cố định; tối đa4096 pixel/region theo evenly-spaced raster indices, không ranking. GT foreground vs valid target0 gần GT (EDT≤4 pixel512, tương đương2 pixel256) vs general background xa hơn. Không dùng vùng pad hoặc FG lớp khác làm background. Không fit classifier/probe hoặc update weights.

Population variance ddof0 trên16 channel; centroid Euclidean/cosine (null nếu zero norm/empty). Margins: z_correct−max(other8), z_BG−max(FG1..8); ghi thêm pairwise z_correct−z_BG tương thích về công thức với5H. Actual head algebra được kiểm tra từ W,h,b và raw logits.

| Class / region | Sampled/available | Mean channel variance | Mean correct margin | Mean BG margin | Mean correct−BG |
|---|---:|---:|---:|---:|---:|
| foreign_fiber / gt_foreground | 316/316 | 9.610933053 | -5.500188976 | 3.005025784 | -3.740953617 |
| foreign_fiber / near_boundary_background | 1305/1305 | 8.690888515 | -14.321149681 | 9.726679808 | -12.488765882 |
| foreign_fiber / general_background | 4096/194987 | 0.156971208 | -14.949291163 | 12.776743633 | -14.948765679 |
| broken_or_loose_yarn / gt_foreground | 160/160 | 0.199759213 | -16.160240230 | 12.182343847 | -16.160240230 |
| broken_or_loose_yarn / near_boundary_background | 446/446 | 0.113171907 | -17.155287924 | 12.714186524 | -17.155287924 |
| broken_or_loose_yarn / general_background | 4096/196002 | 0.156845875 | -17.116512037 | 13.044036502 | -17.116512037 |

| Class / groups | Centroid distance | Centroid cosine |
|---|---:|---:|
| foreign_fiber / gt_foreground_vs_near_boundary_background | 8.595823362 | 0.836548530 |
| foreign_fiber / gt_foreground_vs_general_background | 14.301524051 | 0.260888345 |
| foreign_fiber / near_boundary_background_vs_general_background | 6.538200774 | 0.689978064 |
| broken_or_loose_yarn / gt_foreground_vs_near_boundary_background | 1.719063284 | 0.964400288 |
| broken_or_loose_yarn / gt_foreground_vs_general_background | 1.998005231 | 0.951327055 |
| broken_or_loose_yarn / near_boundary_background_vs_general_background | 0.592383053 | 0.995832976 |

### So sánh bổ sung với model Phase6 đóng băng, tách biệt

Kế hoạch được ghi khi Phase9 còn training, trước chọn BEST cuối. Sau training/full regression mới nạp riêng Phase6 BEST74 để quan sát cùng2 unique VAL IDs ở native256, không loss/backward/optimizer hoặc metric-quality TEST. Không dùng weights này khởi tạo/chọn/cập nhật Phase9; không giữ hai model CUDA đồng thời. Phase9 dùng lại raw captures512 đã đóng băng, không forward thêm. Định nghĩa groups/cap/moments ở512 được reproduce exact; near radius2 ở256 tương ứng4 ở512.

| Class / pair | Centroid distance P6→P9 | Cosine P6→P9 |
|---|---:|---:|
| broken_or_loose_yarn / gt_foreground_vs_near_boundary_background | 0.183234954 → 1.719063284 | 0.999615074 → 0.964400288 |
| broken_or_loose_yarn / gt_foreground_vs_general_background | 0.130316149 → 1.998005231 | 0.999814316 → 0.951327055 |
| broken_or_loose_yarn / near_boundary_background_vs_general_background | 0.104310924 → 0.592383053 | 0.999893048 → 0.995832976 |
| foreign_fiber / gt_foreground_vs_near_boundary_background | 0.325571573 → 8.595823362 | 0.999237917 → 0.836548530 |
| foreign_fiber / gt_foreground_vs_general_background | 0.617586021 → 14.301524051 | 0.996673977 → 0.260888345 |
| foreign_fiber / near_boundary_background_vs_general_background | 0.313334568 → 6.538200774 | 0.998987430 → 0.689978064 |

| Class / region | Mean channel variance P6→P9 | Mean correct margin P6→P9 | Mean BG margin P6→P9 | Mean correct−BG P6→P9 |
|---|---:|---:|---:|---:|
| broken_or_loose_yarn / gt_foreground | 0.080697852 → 0.199759213 | -10.137268229 → -16.160240230 | 10.125819962 → 12.182343847 | -10.137268229 → -16.160240230 |
| broken_or_loose_yarn / near_boundary_background | 0.078034435 → 0.113171907 | -10.171405642 → -17.155287924 | 10.154208912 → 12.714186524 | -10.171405642 → -17.155287924 |
| broken_or_loose_yarn / general_background | 0.115545319 → 0.156845875 | -10.229015089 → -17.116512037 | 10.174830890 → 13.044036502 | -10.227200447 → -17.116512037 |
| foreign_fiber / gt_foreground | 0.152450002 → 9.610933053 | -10.655390383 → -5.500188976 | 10.471538420 → 3.005025784 | -10.655390383 → -3.740953617 |
| foreign_fiber / near_boundary_background | 0.122130580 → 8.690888515 | -10.465232573 → -14.321149681 | 10.286949120 → 9.726679808 | -10.465232573 → -12.488765882 |
| foreign_fiber / general_background | 0.123910023 → 0.156971208 | -10.438965248 → -14.949291163 | 10.211168775 → 12.776743633 | -10.434204257 → -14.948765679 |

**Diễn giải trên đúng hai mẫu đã chốt:** Trên hai VAL IDs cố định, centroid GT–near-background của Yarn tăng 0.183235→1.719063 và cosine giảm 0.999615→0.964400; tuy nhiên mean correct-class competitive margin trên GT lại xấu hơn -10.137268→-16.160240, mean background margin tăng 10.125820→12.182344. Toàn bộ160 pixel GT Yarn trong mẫu512 này vẫn có correct margin âm (max -13.464626), tức vùng defect bị bỏ sót hoàn toàn dù aggregate Yarn trên toàn VAL đã cải thiện. Foreign có centroid distance GT–near-background 0.325572→8.595823, cosine 0.999238→0.836549; mean correct margin trên GT bớt âm -10.655390→-5.500189 và mean background margin giảm 10.471538→3.005026, phù hợp với phục hồi MỘT PHẦN foreground. Nhưng GT mean channel variance Foreign tăng 0.152450→9.610933 và mean correct margin vẫn âm: không phải cụm foreground đã được tách tốt đồng đều. Kết luận bounded diagnostic là MIXED/PARTIAL: khoảng cách raw tăng không đủ chứng minh separability hoặc tất cả defect đều học được; riêng Yarn này không được cứu. Hai model có learned feature/logit scales khác nhau, native masks/near rings/cap sampling khác nhau; chỉ mô tả các số đo trên hai ảnh, không suy rộng tuyến tính, không fit classifier/probe và không dùng TEST. Kết quả aggregate validation tốt hơn hỗ trợ lợi ích của512 trong cấu hình này, không chứng minh cơ chế hoặc generalization toàn cục.

**Giới hạn:** original Phase9 artifact ghi đúng rằng chưa có matched SAVED Phase6 groups trước phép đo bổ sung; không sửa artifact đó. Bảng paired mới nằm ngoài run manifest, có source/checkpoint/capture hashes riêng. Raw feature distances/variance/logit scales của hai model học khác nhau không phải đơn vị calibrated; masks/near rings bị rasterization và cap4096 khác mẫu native. Chỉ mô tả moments trên2 ảnh, không chứng minh linear separability/generalization hay acceptance. Phase5H có công thức16-D mean/population variance/Euclidean distance/pairwise margin tương thích nhưng là binary2-head tinyTRAIN, loss.25/.75, groupsFN/TN khác; không tạo numerical delta nhân quả với5H, không fit probe.

## 9. Good false foreground và coverage

| Statistic | Phase6 BEST | Phase9 BEST | Delta | FINAL100 |
|---|---:|---:|---:|---:|
| mean | 0.000136990 | 0.000016276 | -0.000120714 | 0.000016276 |
| median | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| p95 | 0.000746663 | 0.000090027 | -0.000656637 | 0.000090027 |
| maximum | 0.001159668 | 0.000157674 | -0.001001994 | 0.000157674 |

Native valid-pixel fractions, raw argmax; không threshold/morphology cleanup, không đổi sang alarms/100m hoặc SLA. Per-image FG pixels/fraction/dominant class và histogram có đầy đủ trong epoch artifacts.

Số lớp cóTP/Recall/Dice>0: Phase6=6/8; Phase9 BEST=8/8; FINAL=8/8. Coverage không thay thế chất lượng.

Epoch counts theo coverage: `{1: 13, 3: 7, 4: 9, 5: 10, 6: 5, 7: 4, 8: 52}`. Collapse flags: `{'SINGLE_CLASS_COLLAPSE': 13, 'PARTIAL_CLASS_COLLAPSE': 35}`.

## 10. Curves, confusion và visual canonical

![Training curves](development/mock_phase_9/20261021_resolution512_v1/curves.png)

![BEST confusion](development/mock_phase_9/20261021_resolution512_v1/confusion_matrix_validation.png)

[Contact sheet](development/mock_phase_9/20261021_resolution512_v1/visualizations/contact_sheet.png)

Canonical first VAL/GT-supported class,3 first Good,3 first any-mismatch failures, deduplicate; không quality ranking. Individual input/GT/pred/overlay/error/Pmaps giữ512 native. Contact sheet preview256 chỉ để trình bày, không phải multi-scale model inference. PNG/NPZ có flag post-test; fixed0..1 probabilities, padding gray/NPZ0.

## 11. GPU memory, duration và software

GPU NVIDIA GeForce RTX 3050 Laptop GPU; torch 2.8.0+cu129; torchvision 0.23.0+cu129; CUDA 12.9. B1 FP32; không suy diễn B2/B4.

TRAIN+VAL có instrumentation/checkpoint=9054.72s; mean recorded epoch=89.81s. Không phải factory full-hybrid latency/throughput benchmark.

| PyTorch allocator | Bytes | MiB |
|---|---:|---:|
| allocated_bytes | 186758656 | 178.107 |
| reserved_bytes | 576716800 | 550.000 |
| peak_allocated_bytes | 534689280 | 509.919 |
| peak_reserved_bytes | 576716800 | 550.000 |

Cleanup về warm allocated baseline: True. Đây là allocator của process, không phải tổng VRAM toàn máy.

- Dedicated trước training: **28 passed,19.25s**, actual CPU+eager CUDA512 NG/Good, exact old loss/initialization/masks/normalization/valid pixels, TEST exclusion và OOM fail-closed. Có OOM thì STOP, không đổi batch/precision/model/patch/checkpointing.
- Full regression sau training: **2635 passed**, 1 warning(s), 762.18s; frontend build/API/anomaly/FAISS smoke PASS. Cảnh báo FAISS/NumPy deprecated API cũ nếu có; không đổi dependency để che warning.
- Historical software tests may touch canonical TEST loader/preprocessing/old untrained forward contracts, per explicit user approval. NO Phase9 weights on TEST, NO Phase9 TEST quality metrics, NO tuning/selection/comparison from TEST.

Tests chỉ là software-contract evidence, không phải chất lượng model hoặc acceptance.

## 12. Integrity và giới hạn khoa học

3104 file được bảo vệ và 359 Python baseline không thay đổi, gồm Phase6/7/8 và ledger TEST. Pip check cả .venv/.venv-gpu/.venv-tensorrt PASS; dependency/RECORD fingerprints không đổi.

- Hai fabric vẫn INACTIVE, active_reference=null; không registry registration/activation, anomaly/FAISS/reference/threshold/API runtime changes. FP16 vẫn REJECTED, không fallback/TensorRT export.
- Không Real_Wanek_Data, không production-trained candidate/acceptance claim; release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; acceptance metrics production chưa có vẫn null.
- VAL/test canonical mỗi partition chỉ có một connected lineage component: không coi run một seed trên Mock là production-generalization/statistical-significance evidence. TEST consumed Phase7, không re-evaluate bằng Phase9.
- Nếu cần final comparison độc lập: phải có holdout Mock mới untouched hoặc Wanek mới phù hợp; không biến historical/postmortem/test cũ thành fresh locked evidence.

Artifact manifest SHA256 `3170cf03b43bfdeebf86df19ecb56c4d3270304e7f4e7257fe73a21b129e618a`; 152 files + manifest tự loại khỏi hash đệ quy. Metadata/partition/native512/source-target counts đã được audit riêng.

```
============================================================
MOCK MVP PHASE 9 COMPLETE
STATUS: WAITING FOR USER REVIEW

POST-TEST DEVELOPMENT EXPERIMENT
CANONICAL MOCK TEST WAS NOT RE-EVALUATED
NO PRODUCTION CLAIMS
============================================================
```
