# Mock MVP Phase 6 — latest status and restart history

## Cập nhật sau closure — 20/10/2026, 21:03 (Asia/Bangkok)

**Phase 6 đã hoàn tất**, chờ người dùng review. Run restart v2 bên dưới đã lỗi Windows checkpoint I/O tại epoch 4; không còn chạy. Run recovery mới `20261020_full_9class_mvp_recovery_v3` phục hồi chính xác epoch 3 và đã hoàn tất 100 epoch, 17.200 updates, với cùng cấu hình học.

- Phân loại: **B. PARTIAL MOCK MVP LEARNING EVIDENCE**.
- BEST epoch 74: validation macro foreground Dice 0.433460, IoU 0.316935. Yarn/foreign chưa học được.
- 71 dedicated tests và 2.534 full regression tests PASS; frontend/API/anomaly/FAISS smoke PASS.
- [Báo cáo Phase 6 cuối](mock_phase_6_full_training_validation_report.md) và [JSON](mock_phase_6_full_training_validation_report.json).
- TEST chưa đánh giá; Phase 7 chưa bắt đầu; không production activation.

## Snapshot lịch sử lúc khởi chạy v2 — không phải trạng thái hiện tại

Nội dung phía dưới được giữ để truy vết lần launch v2. Các câu RUNNING/chưa hoàn tất và lệnh resume trong snapshot này không còn là chỉ dẫn vận hành hiện tại. Run v2 có failure.json và phải được giữ nguyên; không chạy lại lệnh resume lịch sử.

## Trạng thái

Đã reset trạng thái thực nghiệm và **khởi động run mới từ đầu**, theo yêu cầu người dùng ngày 20/10/2026. Đây là restart vận hành sau gián đoạn, không phải tìm kiếm hyperparameter.

- Run mới: `20261020_full_9class_mvp_restart_v2`.
- Bắt đầu: **20/10/2026, 18:36:59 (Asia/Bangkok, UTC+7)**.
- Trạng thái lúc bàn giao: **RUNNING**, đã xác nhận epoch 1 hoàn tất và đang tiếp tục. Xem trạng thái động và log bên dưới; tài liệu này không tự cập nhật số epoch.
- Run cũ `20261020_full_9class_mvp_v1` được giữ nguyên: 45 epoch hoàn tất, BEST epoch 43. Không xóa, ghi đè, gộp lịch sử, nạp lại trọng số hay tiếp tục optimizer của run cũ.
- **Phase 6 chưa được tuyên bố hoàn tất.** Chưa có kết luận chất lượng cuối cùng hay báo cáo closure.

## Cấu hình không đổi

Đã đối chiếu với `run_config.json` của run cũ: cấu hình học, preprocessing, taxonomy, initialization và rule chọn BEST không có khác biệt.

- ResNet18 ImageNet1K_V1 độc lập + U-Net-like, 9 lớp, final decoder activation Identity; 12.461.017 tham số.
- Khởi tạo mới, seed 42; input 256×256; batch 1; eager CUDA FP32 trên RTX 3050 4 GB.
- AdamW: encoder LR 3e-5, decoder/head LR 3e-4, weight decay 0.01.
- Loss: 0.5 CE không trọng số + 0.5 Dice foreground GT-present; giữ valid_pixels, normalization đúng một lần.
- Frozen BatchNorm running statistics; không scheduler, AMP, FP16 hay TF32; tối đa 100 epoch.
- Manifest/split v1 không đổi: 172 TRAIN, 38 VALIDATION; không đánh giá chất lượng 40 TEST.
- BEST chọn bằng validation macro foreground Dice → F1 → loss thấp hơn; không chọn theo hình ảnh hoặc TEST.
- TRAIN/VALIDATION records epoch 1 của run mới khớp chính xác với epoch 1 run cũ. Đây là kiểm tra tái lập đầu run, không phải bằng chứng chất lượng cuối cùng.

## Bổ sung độ bền vận hành

Không sửa model/loss/augmentation đã duyệt. Chỉ bổ sung phần điều phối và phục hồi:

- Tiến trình nền có cửa sổ ẩn, tách khỏi phiên lệnh theo dõi.
- Sau mỗi epoch, ghi nguyên tử `last_training_state.pt`: model hiện tại, đầy đủ AdamW, Python/NumPy/CPU/CUDA RNG, lịch sử, BEST cùng epoch và provenance.
- Snapshot đầu tiên đã đọc kiểm chứng: epoch 1, 172 optimizer steps, 92 tensor trạng thái tham số AdamW, RNG của 1 GPU.
- Recovery state **không phải candidate**; BEST/FINAL vẫn là artifact nghiên cứu tách riêng.
- Resume chỉ khi cấu hình, source hashes, môi trường và provenance khớp; không tự retry hay tự điều chỉnh tham số. Nếu ngắt giữa epoch, phục hồi từ epoch đã commit gần nhất, không giả định tiếp tục được giữa batch.
- Run cũ không có recovery state nên không được dùng lệnh resume mới.

Nếu cần phục hồi run mới sau gián đoạn, trước hết xác nhận toàn bộ tiến trình liên quan đã dừng. Lệnh dành cho cùng môi trường/cấu hình, **không chạy đồng thời với job đang hoạt động**:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/run_mock_mvp_training.py --version 20261020_full_9class_mvp_restart_v2 --restart-of 20261020_full_9class_mvp_v1 --resume
```

Lệnh sẽ từ chối run có `failure.json`, đã hoàn thành hoặc đã bước sang lưu FINAL; các trường hợp đó cần xem xét riêng, không tự restart.

## Kiểm tra trước khi chạy

- **61 tests passed, 38.56 giây**: Phase-6 unit/integration, actual loader, eager CUDA FP32, recovery, và supervisor lifecycle.
- Recovery CPU/CUDA: model + AdamW/RNG khôi phục đúng; bước cập nhật tiếp theo khớp bitwise trong software fixtures.
- Các test từ chối config/environment mismatch, TEST partition, NaN optimizer, thay đổi frozen BN, sai learning rate, và gián đoạn commit đều qua.
- `pip check`: PASS cho `.venv`, `.venv-gpu`, `.venv-tensorrt`; không cài/chỉnh dependency hoặc driver.
- 1.860 file protected gồm Mock_Data, storage, Phase 5–5H và run Phase 6 cũ: SHA256 không đổi trước launch.
- `fabric_001`, `fabric_002`: INACTIVE, active_reference=null.

Đây là bằng chứng phần mềm, không phải metric chất lượng trained model.

## Theo dõi và bước sau training

- [Run configuration](development/mock_phase_6/20261020_full_9class_mvp_restart_v2/run_config.json)
- [Live job status](development/mock_phase_6_jobs/20261020_full_9class_mvp_restart_v2/status.json)
- [Training/regression stdout](development/mock_phase_6_job_logs/20261020_full_9class_mvp_restart_v2.stdout.log)
- [Stderr](development/mock_phase_6_job_logs/20261020_full_9class_mvp_restart_v2.stderr.log)
- [Preflight fingerprints / environments / tests](development/mock_phase_6_restart_audit/20261020_full_9class_mvp_restart_v2_preflight.json)
- [Launch/source fingerprints](development/mock_phase_6_restart_audit/20261020_full_9class_mvp_restart_v2_launch.json)

Supervisor chỉ chạy tuần tự: full fixed training → existing complete regression/frontend build/API/anomaly/FAISS smoke → `AWAITING_EVIDENCE_REVIEW`. Nếu training lỗi, dừng và không tự retry. Full regression **chưa chạy xong tại thời điểm launch**; phải kiểm tra kết quả thực tế sau training.

Sau đó vẫn cần đọc toàn bộ metrics, curves, confusion matrix và deterministic visualizations; kiểm tra integrity; chọn đúng một phân loại A/B/C/D; tạo hai báo cáo Phase 6 cuối theo yêu cầu. Không suy ra phân loại từ epoch 1.

VALIDATION và TEST chỉ có một connected lineage component mỗi split: không phải independent production-generalization evidence. Không dùng Real_Wanek, không register/activate model, không sửa registry/FAISS/thresholds, không TensorRT export, FP16 vẫn REJECTED. Release production vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**.

**MOCK TEST HAS NOT BEEN EVALUATED. PHASE 7 HAS NOT BEEN STARTED. PRODUCTION IS OUT OF SCOPE.**
