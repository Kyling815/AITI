# Mock Training Phase 5A — Tiny Overfit Failure Diagnostics

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE — DIAGNOSTIC ONLY

Ngày: 2026-10-19 — Asia/Bangkok.

**Recommendation: DIAGNOSIS COMPLETE — READY FOR ONE CONTROLLED RETRY**

Phase5 gốc **vẫn FAILED**. Phase5A chỉ thêm observations và diagnostic snapshots; không fix training. Chưa bắt đầu Phase5B hoặc Phase6. Recommendation là đủ bằng chứng cho MỘT controlled hypothesis test sau khi user approve, không phải unique-root-cause proof hay overfit success.

## Goal

Xác định hành vi gây tiny multiclass overfit failure dưới đúng approved configuration; tách background/foreground signal, class confusion và optimization hypotheses bằng actual probabilities, loss components, gradient norms và snapshots.

## Exact replay configuration

Original immutable run: `docs/training/development/mock_phase_5/20261019_tiny_v1/`.

NEW diagnostic run: `docs/training/development/mock_phase_5a/20261019_diag_v1/`.

| Setting | Original and Phase5A |
|---|---|
| Model | Independent ResNet18 ImageNet1K_V1 + same U-Net-like decoder +9 raw channels |
| Initialization / data-order seed |42; approved factory/loader reused |
| Input / batch / precision |256 /1 / eager FP32, no AMP/TF32/FP16 |
| Optimizer | AdamW, encoder3e-5; decoder/head3e-4; weight_decay0.01 |
| Objective |0.5 CE +0.5 foreground-aware Dice; class_weights=None |
| Augmentation / scheduler / focal |False / None / False |
| Budget |100 epochs,400 updates, no extension |
| BN policy |Same frozen encoder running state; affine parameters trainable |
| Data |Exact same4 TRAIN IDs; no validation/test model evaluation or selection |

Selected IDs, unchanged:

- Good: `fabric_001_01c8405588fe8435ecc0`.
- Class1 yarn,85 GT pixels: `fabric_001_0ca688aa0f42449a856c`.
- Class2 crease,1024 GT pixels: `fabric_002_0ba5234adee2e8dfdbea`.
- Class3 foreign fiber,53 GT pixels: `fabric_001_53791037d53d03429a13`.

Original code hashes, sample/image/mask/source hashes, manifest/split/source-inventory fingerprints và configuration đều được verify trước replay. Không reselect mẫu theo kết quả, không tăng epochs, không đổi criteria.

**Replay fidelity:**101/101 snapshots of epoch-summary traces (epoch0..100), gồm CE/Dice/total losses, per-class recall/Dice, LRs và foreground Dice/IoU, **khớp exact numeric values** của run gốc; full initial/final summary cũng exact. Numeric tolerance1e-6 được khai báo trước chỉ là software replay check, không customer threshold; observed differences đều0 trên các trace được đối chiếu. Original không có weight snapshots nên không tuyên bố so sánh toàn bộ parameter bits với original weights đã hủy.

Final total loss0.415846216, foreground Dice0.264604811, IoU0.219373219: **không cải thiện so với failed run** và không được reinterpret thành success.

## Instrumentation: logging only

Giữ nguyên Phase2/3/4/5 implementation. DiagnosticTinyLoss gọi nguyên loss hiện hữu; optimizer pre-step hook đọc gradients SAU finite checks/TRƯỚC AdamW.step, luôn returnNone. Không clipping/scaling/replacement gradients, không extra optimizer step. CPU control-vs-instrumented test cho model state/update bitwise equal sau một actual tiny epoch; actual GPU trace100epochs là replay exact.

Eval observer bọc đúng một original tiny-eval pass, không thêm forward vào training; all means/logits/Dice/confusion đều lọc valid_pixels. Ghi **404 per-sample rows** (4×101) và **400 per-step gradient rows**. Each class/Good có đúng100 training exposures; không có class2 oversampling.

### Logging semantics

- Per-sample total, CE, foreground Dice loss; GT/predicted foreground counts và histogram0..8.
- Mean softmax inside GT defect region: correct class, background, strongest wrong foreground class và strongest wrong any-class (bao gồm background).
- Outside GT: mean probability của cả9 classes trên valid pixels, không tính padding.
- Logits mean/std_population/min/max cho cả9 channels; per-image/per-class hard Dice/IoU/recall và full9×9 confusion, thêm1/2/3 submatrix.
- Soft Dice1/2/3: numerator, denominator, GT count, probability mass, active-in-objective flag.
- Encoder/decoder/head L2, RMS, nonzero counts; head weight+bias gradient L2 và signed bias gradient cho cả9 output channels ở MỖI step.
- Good không có GT defect region: inside meansnull; outside là toàn bộ valid pixels. GT-class probability map của Good dùng class0 và vì vậy trùng background map.
- Strongest wrong foreground map chọn class có highest mean trong GT region, loại GT/background; Good chọn trên valid image. Background được log/map riêng, không lặp như một wrong-foreground class.
- GT-absent soft Dice0 trong diagnostic table không được tính là perfect score hoặc active loss. Approved absent-class metric policy không đổi.

Raw evidence: [sample diagnostics](development/mock_phase_5a/20261019_diag_v1/sample_diagnostics.jsonl), [gradient steps](development/mock_phase_5a/20261019_diag_v1/gradient_steps.jsonl), [epoch summaries](development/mock_phase_5a/20261019_diag_v1/epochs.jsonl), [aggregation](development/mock_phase_5a/20261019_diag_v1/analysis.json).

## Per-sample losses

CE giảm mạnh trên mọi ảnh, kể cả ảnh vẫn sai GT class.

| Class | TRAIN sample_id | CE epoch0 →100 | Foreground Dice loss epoch0 →100 |
|---|---|---:|---:|
| 0 | fabric_001_01c8405588fe8435ecc0 | 1.472408 → 0.129129 | 0.000000 → 0.000000 |
| 1 | fabric_001_0ca688aa0f42449a856c | 1.484681 → 0.136868 | 0.996774 → 0.957178 |
| 2 | fabric_002_0ba5234adee2e8dfdbea | 1.528588 → 0.166311 | 0.972208 → 0.806911 |
| 3 | fabric_001_53791037d53d03429a13 | 1.486413 → 0.132777 | 0.997854 → 0.997595 |

Mean CE cả4 ảnh1.493022442→0.141271416; mean Dice loss0.741708979→0.690421030. Good góp Dice loss0; không được báo absent foreground Dice=1.

## Softmax / logit behavior

Mean probabilities **inside the true defect region**, không phải confidence/SLA:

| GT class | Correct probability0→100 | Background0→100 | Strongest wrong FG at100 | Correct-class probability outside GT at100 |
|---|---:|---:|---:|---:|
| 1 | 0.061683 → 0.107228 | 0.240327 → 0.124958 | 2: 0.146365 | 0.006758 |
| 2 | 0.065930 → 0.149987 | 0.277675 → 0.130168 | 7: 0.129168 | 0.008587 |
| 3 | 0.134355 → 0.033145 | 0.224325 → 0.856094 | 6: 0.030960 | 0.028633 |

Yarn: class2 mean probability0.146365 > correct class1 0.107228;80/85 GT yarn pixels bị predict class2,5 background. Class2/crease:770/1024 pixels đúng,254 background. Foreign fiber: toàn bộ53 pixels thành background.

Foreign-fiber trajectory cho thấy loss cải thiện cùng lúc object signal xấu đi:

| Epoch | P(class3 inside GT) | P(background inside GT) | CE | Soft Dice class3 |
|---|---:|---:|---:|---:|
| 0 | 0.134355 | 0.224325 | 1.486413 | 0.00214600 |
| 10 | 0.116993 | 0.442859 | 0.826433 | 0.00212232 |
| 25 | 0.096984 | 0.551520 | 0.591389 | 0.00211813 |
| 50 | 0.069364 | 0.681556 | 0.342898 | 0.00229014 |
| 75 | 0.046481 | 0.790077 | 0.206711 | 0.00235368 |
| 100 | 0.033145 | 0.856094 | 0.132777 | 0.00240546 |

Ở epoch100 trên ảnh foreign fiber, class0 logits valid-region mean2.655210/std0.073607, class3 mean-0.771756/std0.049431; toàn bộ per-class mean/std/min/max ở JSONL và snapshot samples.json. Đây là valid-region statistics, không nhầm với inside-GT-only logit means.

Outside-GT background probability ở final~0.878 cho cả3 NG ảnh. Đặc biệt foreign-fiber P(correct inside)=0.033145 chỉ hơi cao hơn outside0.028633: model không tạo được strong object-specific enrichment.

## Soft Dice decomposition

Công thức approved: numerator=2*sum_valid(p_c*y_c); denominator=sum_valid(p_c)+GT_count. Background class không vào class mean, nhưng **background spatial pixels vẫn góp p_c vào denominator của foreground class để phạt false positives**. Đây là intended behavior, không phải padding leak hay mask mapping error.

Final snapshot:

| Class | GT pixels | Numerator | Denominator | Predicted probability mass | Soft Dice |
|---|---:|---:|---:|---:|---:|
| 1 | 85 | 18.228813 | 425.690918 | 340.690918 | 0.04282171 |
| 2 | 1024 | 307.173828 | 1590.843018 | 566.843018 | 0.19308871 |
| 3 | 53 | 3.513394 | 1460.593628 | 1407.593628 | 0.00240546 |

Foreign fiber: predicted class3 mass1407.594 trên valid image so với53 GT pixels; chỉ~1.757 probability mass nằm trong GT. **99.875% class3 probability mass nằm ngoài GT**, denominator1460.594 và numerator3.513, nên soft Dice chỉ0.00240546.

Yarn cũng có97.325% probability mass ngoài GT, nhưng correct-GT probability/enrichment tốt hơn, soft Dice0.04282171. Crease soft Dice0.19308871. Không đồng nhất hard Dice với soft Dice hoặc coi mọi tiny object có cùng failure mechanism.

## Per-step gradient observations

Mean raw L2 qua **epochs76–100**, phân nhóm theo sample GT class; every entry lấy từ thực tế25 optimizer steps của class đó:

| Sample class | Encoder L2 | Decoder L2 | Head L2 | Own output-channel L2 | Background-channel L2 | Own-channel signed bias gradient |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.007881 | 0.137351 | 0.360548 | 0.335117 | 0.335117 | -0.074893 |
| 1 | 0.039044 | 0.255348 | 0.410428 | 0.074780 | 0.382432 | 0.002400 |
| 2 | 0.028606 | 0.282926 | 0.464827 | 0.143240 | 0.423084 | -0.043251 |
| 3 | 0.011751 | 0.144445 | 0.358342 | 0.074944 | 0.333137 | 0.016550 |

Small-class channel1/3 gradients **không bằng0**. All400 steps có finite gradients cho92 tensors; không disconnected head/decoder/encoder. Trong last25 epochs, own-channel bias gradient class1/3 dương trên25/25 own-sample steps; class2 âm25/25. Đây là gradient direction cục bộ, **không tự đồng nhất với AdamW update** vì moments/weight decay.

Saved bias trajectory bổ sung: background bias -0.121563→-0.040539; class1 -0.034192→-0.117024; class3 -0.099554→-0.183510. Class2 bias tổng thể0.228984→0.189243, nhưng tăng từ0.181935 ở75 lên0.189243 ở100. Logits còn phụ thuộc features/weights, không quy prediction chỉ cho bias.

Không so raw encoder L2 với head L2 để suy optimal LR: groups khác số parameters; RMS/nonzero counts cũng được lưu.

### Retrospective head-gradient decomposition

Load CPU checkpoint100, giữ nguyên weights/mode/0.5CE+0.5Dice; dùng autograd.grad chỉ đo head gradients, **không optimizer, không cập nhật .grad fields hoặc weights**. Đây là derivatives của post-epoch100 CPU state, KHÔNG phải raw GPU pre-step trajectory.

| GT sample class | L2(0.5∇CE), own channel | L2(0.5∇Dice), own channel | CE/Dice norm ratio | CE bias grad | Dice bias grad | Total bias grad |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.01453780 | 0.06959436 | 0.209 | 0.00260103 | -0.00219771 | 0.00040333 |
| 2 | 0.01847751 | 0.11550460 | 0.160 | -0.00465047 | -0.04929795 | -0.05394847 |
| 3 | 0.06273583 | 0.00013454 | 466.294 | 0.01377967 | -0.00003689 | 0.01374272 |

Class3: CE own-channel norm **466.29×** Dice; CE bias gradient+0.01377967 gần như không được đối trọng bởi Dice -0.00003689. Background-channel CE gradient cũng lớn hơn Dice~1337×. Đây là strong **local evidence** cho small-class supervision bị unweighted pixel CE/background pressure lấn át ở sample này.

Không áp cùng kết luận lên yarn: own-channel Dice norm~4.79×CE và whole-channel gradient vectors gần aligned, dù bias components đối dấu và gần triệt tiêu. Yarn vẫn có spatial line response nhưng class margin sai. Đây là lý do không gọi toàn bộ failure là “Dice không chạy” hay “mọi lớp nhỏ không có gradient”.

CE+Dice gradient decomposition khớp total trong float32 roundoff (max absolute difference~1.08e-6). Model-state hashes và .grad=None giữ nguyên sau inspection;0 optimizer steps. [Retrospective results](development/mock_phase_5a/20261019_diag_v1/checkpoint_inspection.json).

## Class2 dominance hypothesis: explicitly assessed

Có advantage/association: GT class2 có1024 pixels; own-channel gradient late mean0.143240 so với0.074780(class1)/0.074944(class3), own-sample bias direction thuận lợi hơn, và model dùng class2 cho yarn line.

Nhưng **chưa chứng minh class2 chi phối optimization vì pixel count**:

- Each class có đúng100 exposures, không oversampling.
- Raw encoder gradient mean của yarn0.039044 còn lớn hơn crease0.028606 trong last25; không phải mọi group đều class2-dominant.
- Trên yarn/foreign steps, output-channel2 norm~0.0285, nhỏ hơn own-channel1/3~0.0748. Không có blanket dominance của channel2 trên mọi step.
- Background channel norms~0.33–0.42 nổi trội hơn own-foreground channels; class3 retrospective CE/Dice mismatch là evidence rõ hơn một count-only argument.
- Không thực hiện causal intervention, đổi LR, class weighting hay weighting Dice trong Phase5A.

Kết luậnB: observed class2 confusion/optimization advantage, nhưng **global count-caused dominance chưa được xác lập**.

## Failure classification and evidence strength

| Mode | Classification / strength | What is and is not established |
|---|---|---|
| A Background dominance | Strong observed behavior + local derivative support | Class3 GT becomes background; CE drops while P(GT) falls; BG channel signals dominate. Not a unique global causal proof |
| B Class2 dominance | Partial association, causal claim unsupported | Yarn→class2 and class2 stronger own-sample signal; no universal group/channel dominance, no count-only causality |
| C Weak small-class gradient | Disconnected/zero-gradient hypothesis rejected; component weakness confirmed for class3 | Finite/nonzero total signals; class3 Dice gradient locally tiny vsCE. Not all class1/3 total gradients vanish |
| D Insufficient budget | Inconclusive as a fix |100epochs fail; class3 P(GT) continues declining75→100, so more time alone is not demonstrated sufficient |
| E Inappropriate LR balance | Inconclusive | No LR intervention; raw norms are not AdamW step sizes or an optimality test |
| F Dice ineffective for tiny objects | Strong local evidence for class3; not universal | Denominator/low enrichment and466× gradient ratio explain weak term locally; yarn Dice gradient remains material |
| G Architecture/receptive-field limit | Inconclusive | No architecture/capacity ablation; cannot infer incapacity from one bounded run |
| H Residual uncertainty | Explicitly retained | No unique proven root cause; evidence sufficient for one falsifiable controlled retry |

**Most supported mechanism:** foreground-specific supervision/class margin is inadequate under the current unweighted objective, with background suppression especially strong for foreign fiber, plus yarn→crease confusion. “Counts alone”, “buggy padding”, “disconnected gradient”, or “just train longer” are not justified single-cause answers.

## Checkpoint and visual evidence

All checkpoints are **DIAGNOSTIC ONLY, NOT MODEL CANDIDATES**: release_eligible=False, model_candidate=False, production_approved=False; no registry integration. Model + optimizer states retained for retrospective inspection, no scheduler/scaler.0 optimizer states at epoch0,92 at other snapshots.

| Epoch | Visual evidence | Diagnostic checkpoint | Per-sample statistics |
|---|---|---|---|
| 0 | [visuals](development/mock_phase_5a/20261019_diag_v1/epoch_000/contact_sheet.png) | [checkpoint](development/mock_phase_5a/20261019_diag_v1/epoch_000/diagnostic_state.pt) | [sample statistics](development/mock_phase_5a/20261019_diag_v1/epoch_000/samples.json) |
| 10 | [visuals](development/mock_phase_5a/20261019_diag_v1/epoch_010/contact_sheet.png) | [checkpoint](development/mock_phase_5a/20261019_diag_v1/epoch_010/diagnostic_state.pt) | [sample statistics](development/mock_phase_5a/20261019_diag_v1/epoch_010/samples.json) |
| 25 | [visuals](development/mock_phase_5a/20261019_diag_v1/epoch_025/contact_sheet.png) | [checkpoint](development/mock_phase_5a/20261019_diag_v1/epoch_025/diagnostic_state.pt) | [sample statistics](development/mock_phase_5a/20261019_diag_v1/epoch_025/samples.json) |
| 50 | [visuals](development/mock_phase_5a/20261019_diag_v1/epoch_050/contact_sheet.png) | [checkpoint](development/mock_phase_5a/20261019_diag_v1/epoch_050/diagnostic_state.pt) | [sample statistics](development/mock_phase_5a/20261019_diag_v1/epoch_050/samples.json) |
| 75 | [visuals](development/mock_phase_5a/20261019_diag_v1/epoch_075/contact_sheet.png) | [checkpoint](development/mock_phase_5a/20261019_diag_v1/epoch_075/diagnostic_state.pt) | [sample statistics](development/mock_phase_5a/20261019_diag_v1/epoch_075/samples.json) |
| 100 | [visuals](development/mock_phase_5a/20261019_diag_v1/epoch_100/contact_sheet.png) | [checkpoint](development/mock_phase_5a/20261019_diag_v1/epoch_100/diagnostic_state.pt) | [sample statistics](development/mock_phase_5a/20261019_diag_v1/epoch_100/samples.json) |

Saved for all4 samples at all6 epochs: input, GT/predicted mask IDs, GT/prediction color views, GT-class/background/strongest-wrong-FG probability maps. Grayscale fixed0..1, no adaptive contrast; padding gray and omitted from stats.8-bit maps are visualizations, not full-precision probabilities or annotations; precise numbers in JSONL/checkpoint.

Đã trực tiếp xem contact sheets0 và100: background map sáng dần; class3 region không có response riêng mạnh; yarn spatial line xuất hiện nhưng predicted class color sai. Probability maps không được gán customer confidence.

![Epoch100 diagnostic evidence — not production evidence](development/mock_phase_5a/20261019_diag_v1/epoch_100/contact_sheet.png)

## Exactly ONE proposed Phase5B change — NOT EXECUTED

**Only change CE.class_weights: None → existing TRAIN-only inverse-square-root frequency vector from Phase4.**

`w_c ∝ 1/sqrt(f_train,c)`, mean-normalized across9 classes. Không derive weights từ validation/test, tiny success, hoặc real/postmortem data. Dùng đúng candidate vector đã tính trong approved Phase4 report:

```json
[0.01729969623427854,1.8744360125837394,0.6342052266370052,2.030285582420303,1.1104014672660407,0.9680444823002233,0.8005810330083503,0.8780640453205766,0.6866824542294838]
```

Source: [Phase4 report](mock_phase_4_training_loop_report.json), train_only_prevalence.candidate_schemes_not_enabled.inverse_sqrt_frequency_mean_normalized. TRAIN-only valid-pixel counts=[8429246,718,6272,612,2046,2692,3936,3272,5350]; không re-estimate từ held-out partitions.

**Hypothesis tested:** tăng relative CE supervision tại rare GT labels trong NG images để kiểm tra liệu class1/class3 suppression/confusion giảm hay không. Đây là một thay đổi configurable duy nhất (None→explicit CE weights); không đồng thời đổi CE/Dice outer ratio, LR, budget, model, tiny subset, seed, augmentations, optimizer hay precision. Max_epochs vẫn100; giữ nguyên original overfit criteria/Good FP guard và báo per-class outcomes, không chọn checkpoint bằng background accuracy.

Future weighted/unweighted total losses không là cùng objective: relative loss reduction phải dùng epoch0 riêng từng run, còn hard per-class metrics/Good FP guard giữ nguyên để so sánh. Không gọi vector optimal, không hứa sẽ pass, không customer threshold. **Phase5B cần user approve riêng; Phase5A chưa bật vector này và chưa thực thi retry.** Không đưa thêm một alternative change khác trong recommendation.

## Tests executed / full regression

| Test | Result |
|---|---|
| Preflight observational tests before replay | PASS —20 tests at that implementation checkpoint |
| Final Phase5A dedicated unit | PASS —20 tests |
| Final actual-loader/model integration | PASS —3 tests |
| CPU instrumentation control: identical gradients/model updates | PASS |
| GPU replay101 epoch metrics vs original | PASS —exact numeric traces |
| Snapshot safe CPU load, flags, optimizer state, non-mutating retrospective derivatives | PASS |
| No overwrite / masking / null-Good / stats formulas / CLI import | PASS |
| pip check3 environments | PASS / PASS / PASS |
| Full regression + frontend + registered-artifact/API smoke | PASS —2,227 pytest tests; frontend/artifact/API smoke PASS |

Actual result: **2,227 passed, 1 warning in556.93s (9m16s)**, script exit0. Warning duy nhất từ FAISS/NumPy deprecated namespace; không đổi packages để che warning. TypeScript/Vite build PASS:22 modules,101ms; registered encoder/10 FAISS references consistency/self-query và API temporary fixtures PASS. Both INACTIVE fabric inspect vẫn HTTP409.

Reproduce software tests (không tự replay GPU diagnostics):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_tiny_diagnostics.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_tiny_diagnostics_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```

Preflight20=17 unit+3 integration ở checkpoint đầu; final20 unit+3 integration=23 dedicated tests sau bổ sung helper coverage. Không cộng preflight thành thêm20 unique tests. Final source/test freeze trước regression; không sửa approved foundation hoặc tested implementation trong lúc full suite chạy.

## Data / source safety

Only original four TRAIN images used by replay and retrospective model inspection. No model scoring/selection on validation/test; no real labels/source images used. Source constructor vẫn integrity-verifies whole Mock inventory; existing full-regression legacy read-only dataset/partition contract checks không phải Phase5A quality evidence.

SHA256 before/after **955 protected files**:565 Mock +357 storage +33 original_tiny_v1 artifacts, không thêm/xóa/thay byte nào. Hai Phase5 report files cũng giữ nguyên hashes/FAILED conclusion. Approved original source hashes và declared instrumentation hashes khớp; six final source/test files không đổi xuyên full regression. Ba package inventories/RECORD hashes giữ nguyên54/17/25 distributions, pip check cả3 PASS. Không direct-scan/hash Real_Wanek_Data trong workstream này.218 diagnostic artifacts mới có manifest path/bytes/SHA256 trong JSON report.

Original Phase5 report, FAILED status và `20261019_tiny_v1` giữ nguyên. Production registry/FAISS/reference/artifacts/thresholds/API/frontend source không đổi; both fabrics INACTIVE, active_reference null. FP16 REJECTED/no fallback; Phase17 probe không promote. Release vẫn BLOCKED BY DATA / TRAINED CANDIDATE, acceptance metricsnull.

## Runtime / storage limitations

Diagnostic loop268.186s gồm logging/snapshot IO, không so như optimized training throughput. Peak allocated411.20MiB, peak reserved510.00MiB; cao hơn Phase5 vì observation buffers/FP64 gradient norm computation. Sau release allocated/reserved về32MiB warm cuBLAS baseline, không tensor references giữ lại. No batch2/4, no full-hybrid latency/SLA inference.

Six snapshots chiếm khoảng761.44MiB; retained in development for user review, không tự xóa. They are not ONNX/TRT/production candidates. Temporary inspection CLI import-path issue đã được sửa và bổ sung regression unit trước full suite; không replay training lại hoặc thay hyperparameters vì lỗi helper đó.

## Files created

- backend/app/ai/mock_tiny_diagnostics.py
- scripts/run_mock_tiny_diagnostics.py
- scripts/analyze_mock_tiny_diagnostics.py
- scripts/inspect_mock_tiny_snapshots.py
- tests/test_mock_tiny_diagnostics.py
- tests/test_mock_tiny_diagnostics_integration.py
- docs/training/mock_phase_5a_failure_diagnostics.md
- docs/training/mock_phase_5a_failure_diagnostics.json
- NEW diagnostic directory with logs,6 snapshots/maps,curves,analysis and checkpoint inspection.

Không sửa file đã tồn tại của approved model/loss/optimizer/loader, original Phase5 implementation/reports/artifacts, dependencies hoặc driver; existing dirty changes được giữ nguyên. Không stage/commit/push.

## Tiến độ / recommendation

Phase5 implementation đã được approve như valid failed experiment; **overfit gate vẫn FAILED**. Phase5A diagnostics complete, có sufficient mechanistic evidence để đề xuất đúng một controlled test, **không có claim đã fix hoặc đã chứng minh unique cause**.

**DIAGNOSIS COMPLETE — READY FOR ONE CONTROLLED RETRY**

Chờ user review. Phase5B chưa bắt đầu; Phase6 chưa bắt đầu. Real/production metrics, SLA và acceptance thresholds vẫn chưa đo/null.

============================================================
MOCK TRAINING PHASE 5A DIAGNOSTICS COMPLETE
STATUS: WAITING FOR USER REVIEW
PHASE 6 HAS NOT BEEN STARTED
============================================================

