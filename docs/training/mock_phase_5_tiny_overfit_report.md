# Mock Training Phase 5 — Tiny Overfit Sanity Check

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT

NOT PRODUCTION EVIDENCE — SOFTWARE/TRAINING SANITY ONLY

Ngày: 2026-10-19 — Asia/Bangkok.

**Recommendation: OVERFIT FAILED — DO NOT CONTINUE**

Implementation và bounded experiment đã hoàn thành, nhưng **model KHÔNG ghi nhớ đúng tiny multiclass masks trong budget đã định**. Test phần mềm PASS không biến kết quả overfit thành PASS. Không bắt đầu full training/Phase 6, không nới tiêu chí, không đổi hyperparameters rồi chạy lại.

## Goal

Kiểm tra approved Phase 3 independent ResNet18 ImageNet1K_V1 + U-Net-like decoder + 9 logits, actual Phase 2 loader và Phase 4 masked loss/AdamW/training loop bằng một tiny TRAIN set cố định. Đây không phải model quality, generalization, real-factory hay production acceptance evidence.

## Dataset inspected

Chỉ chọn 4 sample IDs từ metadata TRAIN của canonical manifest/split v1; không chọn theo model performance, không chọn ảnh có mask lớn hơn để dễ pass. Một Good và ba NG thuộc taxonomy IDs 1,2,3; fabric_001 có3 mẫu, fabric_002 có1 mẫu.

Selection rule: sample_id lexical ascending; lấy Good đầu tiên; lấy ba foreground class đầu theo taxonomy, ưu tiên fabric xen kẽ theo sorted fabric IDs, rồi chọn sample_id nhỏ nhất trong nhóm. Rule và ID được ghi exclusive vào run_config.json **trước model initialization và trước training**.

| Selected TRAIN sample_id | Fabric | Class | GT foreground valid pixels at256 |
|---|---|---|---:|
| fabric_001_01c8405588fe8435ecc0 | fabric_001 | 0: background | 0 |
| fabric_001_0ca688aa0f42449a856c | fabric_001 | 1: broken_or_loose_yarn | 85 |
| fabric_002_0ba5234adee2e8dfdbea | fabric_002 | 2: crease_or_pressure_line | 1024 |
| fabric_001_53791037d53d03429a13 | fabric_001 | 3: foreign_fiber | 53 |

Tổng196,608 valid pixels =4×256×192; foreground1,162 (**0.591024%**), background195,446 (**99.408976%**). Crease chiếm1,024/1,162 foreground pixels; yarn chỉ85 và foreign fiber53. Good có zero mask trong RAM theo approved loader, không tạo source mask mới.

Tiny set có confounding class/fabric và chỉ một ảnh/lớp NG; không đại diện đủ9 lớp, hai fabric hay thực tế. Không dùng validation/test để train, chọn sample, đo loss/metrics của experiment, early stopping hoặc chọn hyperparameters.

## Implementation

### Reuse, không đổi approved foundation

- Model vẫn `ResNet18UNet`, 12,461,017 parameters, decoder widths(128,64,32,16,16), 9 raw output channels; không share encoder với anomaly. Initial decoder/head random theo seed42; chỉ transient model này được optimize trong RAM.
- Actual Mock dataset giữ RGB FP32 [0,1], valid_pixels và correct binary255→classID mapping. Normalize ImageNet đúng một lần trong model; Phase 4 checked forward được tái sử dụng.
- TinyTrainDataset chỉ tạo in-memory view của bốn TRAIN records; không sửa source/manifest/split. Input256, batch1; **augmentation=False** để targets cố định qua mọi epoch. Paired preprocessing/letterbox giữ nguyên.
- Loss đúng `0.5*CrossEntropy + 0.5*foreground-aware Dice`; loại padding bằng valid_pixels. Background không nằm trong foreground Dice mean; GT-absent classes không được thưởng perfect Dice. Good-only Dice term0, hard empty-class metricnull.
- AdamW reuse nguyên Phase 4 parameter groups: encoder_lr3e-5, decoder/head_lr3e-4, weight_decay0.01; initial values, không phải optimal values. class_weights=None, không focal loss/scheduler/AMP/FP16.
- `train_tiny_epoch()` gọi **train_one_epoch() hiện hữu** trên4 ảnh. `evaluate_tiny_train()` chỉ đo lại chính bốn TRAIN ảnh với eval/no_grad, không gọi validation loader hay giả partition thành validation.
- Epoch log có online train loss, CE, Dice loss, post-epoch tiny-TRAIN eval loss/CE/Dice loss, foreground mean Dice/IoU, per-class recall/Dice, LRs, finite-gradient status, criteria/streak. Online loss đi qua model đang cập nhật; eval loss là snapshot sau epoch trên cùng4 ảnh cố định.

### Predeclared sanity criteria

Các ngưỡng dưới đây là **software memorization criteria**, không phải customer SLA, production acceptance threshold hay giá trị được suy từ validation/test.

| Condition, phải cùng đạt3 epoch liên tiếp | Predeclared requirement | Final observation |
|---|---:|---:|
| Relative decrease in tiny-TRAIN eval total loss | ≥65% | 62.783339% — FAIL |
| Foreground mean hard Dice | ≥0.85 | 0.264605 — FAIL |
| Dice increase from initial snapshot | ≥0.50 | 0.263677 — FAIL |
| Foreground mean hard IoU | ≥0.75 | 0.219373 — FAIL |
| Mỗi NG image foreground Dice | ≥0.75 | 0 / 0.858417 / 0 — FAIL |
| Mỗi GT-present foreground class Dice | ≥0.75 | 0 / 0.793814 / 0 — FAIL |
| Good predicted foreground fraction | ≤0.002 | 0 — PASS |
| Finite loss/logits/gradients, no gradient failure | Required | PASS |
| Sustained criteria streak | 3 | 0 — FAIL |

Hard metric policy reuse Phase 4: foreground IDs1..8, skip undefined denominator; FP-only classes có Dice/IoU/F1=0, absent-in-both=null. Initial macro gồm thêm các FP-only classes; final chỉ ba GT-present foreground classes còn defined. Supports/confusions được cung cấp để không che thay đổi denominator. Macro precision final chỉ có lớp được predict, nên không dùng precision đơn lẻ để kết luận thành công.

### Budget and stopping

Chạy đúng **100 epochs ×4 batch1 steps =400 optimizer steps**, sau đó dừng vì hết budget; chưa có epoch nào all_met, không early-stop success, không best-epoch/cherry-pick checkpoint. Một experiment version duy nhất `20261019_tiny_v1`; không sửa rule/criteria/LRs/loss giữa run hoặc chạy lại để giấu failure.

Run_config có code SHA256, selection IDs/image-mask-source hashes, manifest/split/source-inventory hashes; được exclusive-create trước training. Initial bring-up từng có một syntax error ở chart definition; đã sửa trước khi model/run artifact đầu tiên được tạo, không phải thêm một training attempt.

### Initial → final, in-sample TRAIN only

| Metric | Initial epoch0 | Final epoch100 |
|---|---:|---:|
| Total masked loss | 1.117365718 | 0.415846216 |
| CE, mean over samples | 1.493022442 | 0.141271416 |
| Foreground Dice loss, Good contributes0 | 0.741708979 | 0.690421030 |
| Foreground mean hard Dice | 0.000928243 | 0.264604811 |
| Foreground mean hard IoU | 0.000464787 | 0.219373219 |
| Pixel accuracy, **NOT a pass criterion** | 97.612000% | 99.767049% |

CE giảm90.54%, nhưng Dice loss chỉ giảm6.91%. Loss curve giảm đều **không đủ** để chứng minh memorization; pixel accuracy99.767049% vẫn đi cùng missed/wrong classes. Good cuối run có0 foreground prediction; Dice của absent foreground vẫn null, không báo1.

| Foreground class | GT pixels | Initial Dice | Final Dice, pooled | Final IoU | Final recall |
|---|---:|---:|---:|---:|---:|
| 1: broken_or_loose_yarn | 85 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 2: crease_or_pressure_line | 1024 | 0.003259 | 0.793814 | 0.658120 | 0.751953 |
| 3: foreign_fiber | 53 | 0.002311 | 0.000000 | 0.000000 | 0.000000 |

Failure cụ thể từ confusion matrix:

- Yarn class1: **80/85 GT pixels bị dự đoán thành class2**,5 thành background; không pixel nào được predict đúng class1. Đây là wrong-class defect, không được tính đúng chỉ vì hình dáng đường line gần đúng.
- Crease class2:770/1,024 pixels đúng,254 thành background. Pooled class Dice0.793814 thấp hơn Dice của riêng crease image0.858417 vì có false positives class2 trên ảnh yarn.
- Foreign fiber class3: toàn bộ53 pixels thành background; class recall và Dice0.
- Các class4..8 không có GT trong tiny set: final metricsnull, không có bằng chứng học được các lớp đó.

### Curves and visual verification

[Loss and Dice/IoU curves](development/mock_phase_5/20261019_tiny_v1/curves.png)

[Four-sample contact sheet](development/mock_phase_5/20261019_tiny_v1/contact_sheet.png)

![Tiny TRAIN curves — not production evidence](development/mock_phase_5/20261019_tiny_v1/curves.png)

Mỗi sample có input.png, gt_mask_ids.png, predicted_mask_ids.png, valid_pixels.png, gt_color.png, predicted_color.png, overlay.png. Mask-ID PNG là **derived visualization exports**, không phải source annotation hay nhãn mới. Ngoài valid region, exported masks=0; color view cho vùng padding màu xám.

Đã trực tiếp inspect contact_sheet và curves. Row Good không có defect prediction; row yarn có GT cyan(ID1) nhưng prediction orange(ID2); row crease khớp một phần; row foreign fiber có GT yellow(ID3) nhưng prediction trống. Overlay dùng GT-edge xanh/pred-edge magenta, trùng cạnh trắng; **trùng vị trí cạnh không chứng minh đúng class**, phải đọc cùng color/ID panels.

### GPU / duration / VRAM

RTX3050 Laptop4GB, compute8.6; .venv-gpu torch2.8.0+cu129, torchvision0.23.0+cu129, CUDA runtime12.9; NVIDIA driver610.62 không đổi. Eager FP32, B1, TF32/AMP/FP16 disabled; deterministic algorithms enabled, cuDNN benchmarkFalse; encoder BN running state frozen theo approved architecture.

Epoch-loop duration **202.375 seconds**: gồm train + in-sample TRAIN evaluation + logging; không gồm startup source audit/model setup/initial evaluation/render/export. Không phải production latency/throughput benchmark.

| Allocator counter in training window | Bytes | MiB |
|---|---:|---:|
| Live allocated, after zero_grad | 185003520 | 176.43 |
| Live reserved | 350224384 | 334.00 |
| Peak allocated | 286579200 | 273.30 |
| Peak reserved | 350224384 | 334.00 |

Peak không trừ32MiB cuBLAS warm workspace; gồm model/grad/AdamW/activations và repeated in-sample eval trong measured window. Cold allocator0; sau model/optimizer release, weakrefs chết, gc/empty_cache đưa allocated/reserved về32MiB warm baseline. Driver/context/process khác không nằm trọn trong allocator counters.

Không test batch2/4; không suy ra capacity từ batch1; không giữ anomaly model trênGPU, không đo full-hybrid VRAM/P50/P95/throughput.

## Files created

- backend/app/ai/mock_tiny_overfit.py
- scripts/run_mock_tiny_overfit.py
- tests/test_mock_tiny_overfit.py
- tests/test_mock_tiny_overfit_integration.py
- docs/training/mock_phase_5_tiny_overfit_report.md
- docs/training/mock_phase_5_tiny_overfit_report.json
- **33 development artifacts** dưới directory mới `docs/training/development/mock_phase_5/20261019_tiny_v1/`:30 PNG,2 JSON(run_config/result),1 JSONL(epoch0..100).

Không có .pt/.pth/.onnx/.engine, không saved model/production candidate. Output directories/files exclusive-create, từ chối version/path đã tồn tại; không overwrite artifact cũ.

## Files modified

Không sửa approved Phase2/3/4 source, model architecture, production/anomaly source, dataset, registry, FAISS/reference, dependencies hoặc driver. Các dirty changes từ trước được giữ nguyên, không stage/commit/push. Regression có thể tạo ignored cache/frontend dist và temporary fixtures, không sửa API/frontend source.

## Data used

Chỉ bốn selected TRAIN images + existing mapped masks cho tiny optimization và in-sample measurement. CPU integration thêm một tiny epoch trên model disposable để kiểm tra loop; không phải rerun100 epochs hay model selection. Analytical unit tensors là software fixtures, không acceptance evidence.

Post-failure CPU gradient diagnostic không optimizer.step, không rerun training: tạo **initial model mới**, kiểm tra graph trên hai TRAIN NG class1/3. Không tái tạo hoặc suy diễn gradients của final failed GPU weights đã được release.

## Data excluded

Validation/test không được dùng bởi experiment để train/eval/select/stop/tune; không tiếp cận Real_Wanek_Data trong tiny workflow hay tạo masks/metadata của real data. Không dùng historical/postmortem dataset thành fresh locked test. Contact sheets không dùng làm input.

Existing source constructor vẫn integrity-audit toàn Mock inventory/hash trước khi tạo tiny view. Full-project regression giữ nguyên prior-phase software/data-audit/loader contract checks, có thể đọc held-out/source metadata read-only; đây không phải Phase5 held-out model evaluation hoặc selection. Không tuyên bố toàn bộ regression chưa từng đọc byte nào ngoài tiny set.

## Split / leakage checks

Manifest SHA256 `4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b`.

Split SHA256 `ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb`.

Source inventory fingerprint `8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7`.

Tiny sample metadata đều split=train; không reassign/split lại, không dùng same-source overlap làm generalization evidence. Validation/test mỗi bên chỉ có một connected lineage component, vẫn NOT independent production-generalization evidence.

Đối chiếu SHA256 trước/sau **922 protected files**:565 Mock +357 storage, không thêm/xóa/thay byte nào; manifest/split/source/reference/FAISS/thresholds/registry không đổi. Không scan/hash riêng Real_Wanek_Data trong workstream này.33 development artifacts cũng không đổi trong regression. Ba dependency inventories (54/17/25 distributions + RECORD hashes) không đổi; ba pip checks PASS. Experiment code hashes khớp run_config và code/test hashes không đổi xuyên final regression.

## Tests executed

| Test | Result |
|---|---|
| Dedicated Phase5 unit | PASS —25 tests |
| Dedicated Phase5 actual-loader/model integration | PASS —5 tests |
| Actual RTX3050 eager FP32 experiment, numerical/gradient safety | PASS for execution/safety; **FAIL overfit criteria** |
| CPU post-failure graph diagnostic, initial model, no optimizer update | PASS finite/nonzero encoder/decoder/head gradients for classes1/3 |
| Output exclusivity, mask-ID valid region, bounded config, criteria guards | PASS |
| pip check .venv / .venv-gpu / .venv-tensorrt | PASS / PASS / PASS |
| Full project regression / frontend / registered-artifact and API smoke | PASS —2,204 pytest tests; frontend/artifact/API smoke PASS |

Final tests chạy sau experiment. Software passing không override overfit failure.

## Full regression result

Actual result: **2,204 passed, 1 warning in616.48s (10m16s)**, script exit0. Warning duy nhất từ FAISS loader dùng deprecated NumPy internal namespace; không sửa dependencies để che warning.

TypeScript/Vite frontend build PASS:22 modules,411ms. Existing registered encoder forward/finite/normalization/determinism,10 reference FAISS-memory consistency/self-query checks và API temporary fixtures đều PASS. Hai fabric INACTIVE tiếp tục trả inspect HTTP409. Không production activation, không ghi storage/reference artifacts thật.

Tests reproduce:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mock_tiny_overfit.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_mock_tiny_overfit_integration.py -q
.\.venv\Scripts\python.exe scripts/check_phase0_baseline.py --regression --frontend
```

Không rerun overfit experiment tự động sau report. Nếu user approve tái hiện, phải dùng version directory mới và giữ failedv1.

Code/test frozen trước regression; code hashes của experiment source khớp run_config declaration, không thay implementation để reinterpret failed run.

## Failure investigation and next direction

| Investigated area | Evidence / conclusion | Direction, **not executed** |
|---|---|---|
| Loss | Approved0.5CE+0.5FG Dice, analytical masking/Good/empty tests pass; CE giảm90.54% nhưng Dice-loss chỉ6.91% | Log per-sample CE/Dice + softmax confidence để xác định small-class signal; không tự đổi loss |
| Mask mapping | IDs0/1/2/3 đúng tiny metadata/export; 85/1024/53 GT pixels còn sau resize | Giữ nguyên masks; không remap/fake masks hoặc chọn subset khác để force PASS |
| valid_pixels |196,608 valid pixels, padding excluded; source masks không foreground ngoài valid | Giữ masking contract; không lấy background/padding accuracy làm success |
| Learning rate |3e-5 /3e-4 giữ nguyên mọi epoch; loss tiếp tục giảm nhưng multiclass memorization chưa đạt | Chưa có bằng chứng optimal LR; cần approval trước một controlled LR/budget experiment |
| Augmentation | Tắt từ trước run; actual integration chứng minh image/mask/valid không đổi theo epoch | Không có augmentation-induced moving-target trong experiment này |
| Frozen BN | Running means/vars/counters không đổi, affine parameters nằm trong finite-gradient checks | Chưa có bằng chứng BN bug; không tự unfreeze |
| Decoder/head gradient flow | Runtime kiểm tra92 tensors mỗi step; CPU integration xác nhận encoder/head updates; additional initial-model diagnostic có finite nonzero gradients ở cả encoder60/decoder30/head2 tensors | Chứng minh graph kết nối ở initialization, không chứng minh norm trajectory của failed final GPU state; cần instrumentation nếu điều tra tiếp |
| Class imbalance / class confusion | Background99.409%; class2 chiếm88.12% FG; yarn→crease, foreign→background; pixel accuracy99.767% gây ảo tưởng | Đây là plausible contributing factor, **không phải unique proven root cause**. Không bật weighting hoặc focal loss trái yêu cầu |

Chưa đủ bằng chứng kết luận architecture không thể overfit, cũng không đủ để gọi failure chỉ do imbalance/BN/LR. Kết luận xác nhận được: **approved configuration + fixed selected subset +100 epochs không đạt predeclared multiclass sanity criteria**.

Đề xuất bước kế tiếp cần user approve riêng: trước hết replay đúng cấu hình/subset trong version mới, chỉ thêm per-group norm/softmax/per-sample logging để khoanh vùng; không đổi nhiều hyperparameters. Sau khi có bằng chứng, chọn **một** thay đổi kiểm soát, ví dụ budget hoặc LR, với budget/criteria khai báo trước. Không tự tăng quá100epochs, không tự bật class weighting, không đổi dataset/model để giấu failedv1.

## Metrics

**MOCK/SYNTHETIC:** toàn bộ số đo ở đây là same-four-TRAIN memorization/software diagnostics; không generalization.

**REAL:** không đo, production acceptance metrics vẫn null.

**NOT MEASURED:** held-out validation/test quality, full-training curves/best model, unknown recall, underkill/overkill rates, false alarms/missed defects per100m, full-hybrid P50/P95/throughput, customer SLA. Không bịa trained-model metrics hoặc acceptance thresholds.

## Known limitations / risks

Tiny4 samples, ba foreground classes, Good chỉ ở fabric001, severe sparsity và fabric/class confounding; không suy ra kết quả cho9 lớp hoặc hai fabric. Không lưu weights nên final failed-model gradient trajectory không thể kiểm tra hậu nghiệm; initial-model diagnostic được label riêng.100epochs=400steps, không đủ cơ sở bảo đảm convergence; không được dùng thiếu convergence làm lý do lặng lẽ kéo dài run.

High pixel accuracy/precision hoặc visually similar line không đảm bảo đúng class. Curves giảm đều không pass memorization. Full regression chỉ bảo vệ phần mềm, không chứng minh model học tốt.

## Manual verification

Đã xem curves/contact_sheet và đối chiếu color-ID confusion; numerical failure có bằng chứng visual phù hợp. User review immutable run_config, complete epochs.jsonl/result.json và hai sample lỗi trước khi quyết định điều tra tiếp. Giữ failedv1 không overwrite.

Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; fabric_001/fabric_002 INACTIVE, active_reference null; FP16 REJECTED/no fallback. Không đăng ký/promote Phase17 probe, không candidate/activation mới.

## Tiến độ so với yêu cầu

Phase0–4 đã được user approve. Phase5 implementation/experiment/report/test closure đã thực hiện, nhưng **tiny overfit gate FAILED**. Full training và Phase6 chưa được bắt đầu/approve. Không có trained production candidate hay acceptance evidence mới.

## Recommendation

**OVERFIT FAILED — DO NOT CONTINUE**

Dừng tại Phase5, chờ user review. Không full training, không Phase6, không automatic architecture/model/registry changes.

============================================================
MOCK TRAINING PHASE 5 IMPLEMENTATION COMPLETE
STATUS: WAITING FOR USER REVIEW
NEXT PHASE HAS NOT BEEN STARTED
============================================================

