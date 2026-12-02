# Cấu trúc project hiện tại — hoàn tất 18 phase kiến trúc

> Cập nhật 2026-10-17: Data đã được tổ chức thành `Mock_Data/` và `Real_Wanek_Data/`; xem [layout hiện hành](data_layout.md). Cây Data bên dưới là snapshot trước migration; ba đường `raw/Company/...` hiện là junction tương thích, không phải bản sao vật lý. Không đếm đồng thời canonical roots và aliases.

Ngày xuất: 2026-10-15 (Asia/Bangkok).

Baseline Git: `054da35bd56bd74d5bfd9a48cbfa43c303c46b34` trên `main`, đã push lên `origin/main`.

## 1. Phạm vi và cách đọc

Tài liệu mô tả cấu trúc đang tồn tại sau 18 phase implementation, **không đưa workstream Training Phase 0 và Training Phase 1–12 sắp tới vào cây implementation**.

- Mục 3 liệt kê đầy đủ tên file đã tracked trong phạm vi source/config/tests/docs, không dựng cây file dự kiến.
- `Data/`, `storage/` và ảnh ví dụ được tách riêng. Mọi thư mục Data/storage hiện có đều được liệt kê; tên từng ảnh, tensor, engine, trọng số được gom theo extension/số lượng tại chính thư mục chứa.
- Không xuất nội dung `.env`, không bung dependency/vendor/cache, không giải nén ZIP.
- Giữ lại segmentation/trainer infrastructure đã có từ Phase 7–8 và các script anomaly/projection adapter cũ: chúng là implementation hiện hữu, **không chứng minh đã train supervised model thật**.
- Snapshot có **382 file được Git track** trước khi tạo tài liệu này; bao gồm cả một số file legacy và ảnh, không phải 382 file source code.
- Đây là document export local, không tự commit/push thêm.

## 2. Cấu trúc cấp cao

```text
AI Fabric Detect MVP/
├── backend/                     # FastAPI + vision/AI + services + DB
├── frontend/                    # React/TypeScript/Vite
├── config/                      # Runtime/research config mẫu
├── scripts/                     # CLI, diagnostics, evaluation, export, governance
├── tests/                       # Unit/integration/fixtures
├── docs/
│   ├── architecture/            # Baseline kiến trúc
│   ├── implementation/          # Báo cáo 18 phase và baseline Phase 0 cũ
│   └── project_structure.md     # Tài liệu xuất này
├── Data/                        # Ảnh, masks, manifests; local/ignored
├── storage/                     # DB, uploads, indexes, references, research artifacts
├── example/                     # 8 ảnh ví dụ đã tracked
├── test_image/                  # 7 ảnh thử local
├── .venv/                       # Môi trường hiện tại
├── .venv-tensorrt/               # Môi trường GPU/TensorRT riêng
├── .vscode/                     # Editor settings
├── .agents/                     # Thư mục local hiện rỗng
├── .git/                        # Git internals
├── .pytest_cache/               # Cache
├── .env                         # Cấu hình local/private, không xuất nội dung
├── .env.example
├── .gitignore
├── README.md
├── Revision.md
├── deep-research-report.md      # Research input local, chưa tracked
├── fabric_preprocessing_upgrade.md
├── report.txt
├── requirements.txt
├── requirements-onnx.txt
├── requirements-tensorrt.txt
├── requirements-tensorrt.lock.txt
└── tempCodeRunnerFile.exe       # File cá nhân/legacy; không thuộc 18 phase
```

Cây cấp cao cố ý không hiển thị workstream training mới. Các file đó vẫn tồn tại local, không bị sửa/xóa bởi lần xuất này.

## 3. Cây source, config, scripts, tests và tài liệu đã version-control

Tất cả đường dẫn sau có thật trong Git baseline. Data/storage và tám ảnh example được tách ra các mục khác.

```text
AI Fabric Detect MVP/
├── .vscode/
│   └── settings.json
├── backend/
│   ├── app/
│   │   ├── ai/  # CNN, anomaly, memory, segmentation, fusion
│   │   │   ├── preprocessing/  # Preprocessing v2
│   │   │   │   ├── __init__.py
│   │   │   │   ├── adapter.py
│   │   │   │   ├── cli.py
│   │   │   │   ├── color.py
│   │   │   │   ├── config.py
│   │   │   │   ├── contrast.py
│   │   │   │   ├── denoise.py
│   │   │   │   ├── fft_features.py
│   │   │   │   ├── illumination.py
│   │   │   │   ├── orientation.py
│   │   │   │   ├── patches.py
│   │   │   │   ├── pipeline.py
│   │   │   │   ├── preview.py
│   │   │   │   ├── quality.py
│   │   │   │   ├── resize.py
│   │   │   │   ├── roi.py
│   │   │   │   ├── sharpen.py
│   │   │   │   └── texture_view.py
│   │   │   ├── __init__.py
│   │   │   ├── anomaly_branch.py
│   │   │   ├── anomaly_detector.py
│   │   │   ├── bbox.py
│   │   │   ├── classifier.py
│   │   │   ├── coreset.py
│   │   │   ├── current_anomaly.py
│   │   │   ├── dense_anomaly.py
│   │   │   ├── dense_feature_extractor.py
│   │   │   ├── experimental_memory.py
│   │   │   ├── fabric_decision.py
│   │   │   ├── faiss_index.py
│   │   │   ├── feature_extractor.py
│   │   │   ├── fusion_adapter.py
│   │   │   ├── fusion.py
│   │   │   ├── lot_evaluation.py
│   │   │   ├── lot_memory.py
│   │   │   ├── model_registry.py
│   │   │   ├── patching.py
│   │   │   ├── pattern_memory.py
│   │   │   ├── pattern_period.py
│   │   │   ├── pattern_pooling.py
│   │   │   ├── pipeline.py
│   │   │   ├── preprocess.py
│   │   │   ├── projection_head.py
│   │   │   ├── quality_gate.py
│   │   │   ├── reference_compatibility.py
│   │   │   ├── reference_library.py
│   │   │   ├── segmentation_dataset.py
│   │   │   ├── segmentation_loss.py
│   │   │   ├── segmentation_metrics.py
│   │   │   ├── segmentation_model.py
│   │   │   ├── segmentation_onnx.py
│   │   │   ├── segmentation_shadow_worker.py
│   │   │   ├── segmentation_split.py
│   │   │   ├── segmentation_trainer.py  # Hạ tầng Phase 8, không phải trained candidate
│   │   │   └── tensorrt_benchmark.py
│   │   ├── api/  # FastAPI routes
│   │   │   ├── __init__.py
│   │   │   ├── routes_dataset.py
│   │   │   ├── routes_fabric.py
│   │   │   ├── routes_feedback.py
│   │   │   ├── routes_health.py
│   │   │   ├── routes_inspection.py
│   │   │   ├── routes_model.py
│   │   │   └── routes_reference.py
│   │   ├── core/  # Configuration, contracts, policies
│   │   │   ├── __init__.py
│   │   │   ├── acquisition.py
│   │   │   ├── config.py
│   │   │   ├── fusion.py
│   │   │   ├── inspection_contracts.py
│   │   │   ├── line_scan.py
│   │   │   ├── logging.py
│   │   │   ├── lot_evaluation.py
│   │   │   ├── lot_memory.py
│   │   │   ├── memory_experiment.py
│   │   │   ├── paths.py
│   │   │   ├── pattern_pooling.py
│   │   │   ├── pattern.py
│   │   │   ├── physical_coordinates.py
│   │   │   ├── qc.py
│   │   │   ├── release_governance.py
│   │   │   ├── runtime_profiling.py
│   │   │   ├── seam.py
│   │   │   ├── segmentation_data.py
│   │   │   ├── segmentation_onnx.py
│   │   │   ├── segmentation_shadow.py
│   │   │   ├── segmentation_training.py
│   │   │   └── tensorrt_benchmark.py
│   │   ├── db/  # SQLite models, schemas, CRUD
│   │   │   ├── __init__.py
│   │   │   ├── crud.py
│   │   │   ├── database.py
│   │   │   ├── models.py
│   │   │   └── schemas.py
│   │   ├── services/  # Điều phối runtime và nghiệp vụ
│   │   │   ├── __init__.py
│   │   │   ├── coordinate_mapper.py
│   │   │   ├── dataset_service.py
│   │   │   ├── fabric_registry.py
│   │   │   ├── feedback_service.py
│   │   │   ├── inspection_service.py
│   │   │   ├── line_scan_runtime.py
│   │   │   ├── line_scan_source.py
│   │   │   ├── model_service.py
│   │   │   ├── qc_decision.py
│   │   │   ├── reference_registry.py
│   │   │   ├── reference_service.py
│   │   │   ├── release_governance.py
│   │   │   ├── runtime_scheduler.py
│   │   │   ├── seam_merger.py
│   │   │   ├── segmentation_shadow.py
│   │   │   ├── simulated_acquisition.py
│   │   │   └── storage_service.py
│   │   ├── utils/  # File/image I/O, visualization
│   │   │   ├── __init__.py
│   │   │   ├── file_utils.py
│   │   │   ├── image_io.py
│   │   │   └── visualization.py
│   │   └── __init__.py
│   ├── __init__.py
│   └── main.py
├── config/  # Config mẫu; không phải production approval
│   ├── company_demo_fabrics.json
│   ├── fusion_example.json
│   ├── line_scan_simulation_example.json
│   ├── lot_memory_example.json
│   ├── memory_experiment_example.json
│   ├── pattern_observation_example.json
│   ├── pattern_pooling_example.json
│   ├── physical_calibration_example.json
│   ├── preprocessing_v2.json
│   ├── qc_policy_example.json
│   ├── quality_gate_example.json
│   ├── release_policy_unapproved_example.json
│   ├── seam_merging_example.json
│   ├── segmentation_baseline_example.json
│   ├── segmentation_pipeline_example.json
│   └── supervised_shadow_example.json
├── docs/
│   ├── architecture/
│   │   └── current_baseline.md
│   ├── implementation/  # Báo cáo baseline và Phase 1–18
│   │   ├── phase_0_baseline_manifest.json
│   │   ├── phase_0_baseline.md
│   │   ├── phase_01_runtime_refactor.md
│   │   ├── phase_02_quality_gate.md
│   │   ├── phase_03_pattern_observation.md
│   │   ├── phase_04_anomaly_memory_experiments.md
│   │   ├── phase_05_fabric_lot_memory.md
│   │   ├── phase_06_pattern_pooling_ablation.md
│   │   ├── phase_07_supervised_data_pipeline.md
│   │   ├── phase_08_supervised_cnn_baseline.md
│   │   ├── phase_09_supervised_shadow.md
│   │   ├── phase_1_parity_report.json
│   │   ├── phase_10_fusion_report.json
│   │   ├── phase_10_hybrid_fusion.md
│   │   ├── phase_11_qc_report.json
│   │   ├── phase_11_qc_separation.md
│   │   ├── phase_12_coordinates_report.json
│   │   ├── phase_12_physical_coordinates.md
│   │   ├── phase_13_line_scan_simulation.md
│   │   ├── phase_13_stream_report.json
│   │   ├── phase_14_seam_merging.md
│   │   ├── phase_14_seam_report.json
│   │   ├── phase_15_benchmark_report.json
│   │   ├── phase_15_runtime_profiling.md
│   │   ├── phase_16_onnx_export.md
│   │   ├── phase_16_onnx_report.json
│   │   ├── phase_17_benchmark_report.json  # Research/untrained segmentation-architecture evidence only
│   │   ├── phase_17_environment_report.json
│   │   ├── phase_17_environment_setup.md
│   │   ├── phase_17_tensorrt_optimization.md
│   │   ├── phase_18_release_governance.md
│   │   ├── phase_18_release_report.json  # Governance only; release BLOCKED
│   │   ├── phase_3_parity_report.json
│   │   ├── phase_4_memory_report.json
│   │   ├── phase_5_memory_report.json
│   │   ├── phase_6_pooling_report.json
│   │   ├── phase_7_data_report.json
│   │   ├── phase_8_baseline_report.json
│   │   └── phase_9_shadow_report.json
│   ├── company_dataset_v4_import_2026-08-17.md
│   ├── core_logic_v5_ablation_2026-09-03.md
│   ├── fabric_ab_demo_2026-08-14.md
│   ├── fabric_ab_retrain_v3_2026-08-15.md
│   ├── fabric_ab_retrain_v4_2026-08-17.md
│   ├── frontend_architecture.md
│   ├── frontend_detailed_analysis.md
│   ├── preprocessing_v2_work_log.md
│   ├── preprocessing_v2.md
│   └── project_update_2026-08-12.md
├── frontend/  # React + TypeScript + Vite
│   ├── public/
│   │   ├── favicon.svg
│   │   └── icons.svg
│   ├── src/
│   │   ├── assets/
│   │   │   ├── hero.png
│   │   │   ├── react.svg
│   │   │   └── vite.svg
│   │   ├── components/
│   │   │   ├── InspectionBay.tsx
│   │   │   ├── ReferenceList.tsx
│   │   │   ├── ResultLog.tsx
│   │   │   └── StatusIndicator.tsx
│   │   ├── services/
│   │   │   └── api.ts
│   │   ├── App.css
│   │   ├── App.tsx
│   │   ├── index.css
│   │   └── main.tsx
│   ├── .gitignore
│   ├── eslint.config.js
│   ├── index.html
│   ├── package-lock.json
│   ├── package.json
│   ├── README.md
│   ├── tsconfig.app.json
│   ├── tsconfig.json
│   ├── tsconfig.node.json
│   └── vite.config.ts
├── scripts/  # CLI/dev/research utilities hiện hữu
│   ├── benchmark_phase17_tensorrt.py
│   ├── build_extended_references.py
│   ├── build_fabric_references.py
│   ├── build_reference_library.py
│   ├── calibrate_fabric_references.py
│   ├── check_phase0_baseline.py
│   ├── check_phase10_fusion.py
│   ├── check_phase11_qc.py
│   ├── check_phase12_coordinates.py
│   ├── check_phase13_stream.py
│   ├── check_phase14_seam.py
│   ├── check_phase15_runtime.py
│   ├── check_phase17_environment.py
│   ├── check_phase18_release.py
│   ├── check_phase4_memory_support.py
│   ├── check_phase5_memory_hierarchy.py
│   ├── check_phase6_pattern_ablation.py
│   ├── check_phase9_supervised_shadow.py
│   ├── check_segmentation_pipeline.py
│   ├── compare_preprocessing_ablations.py
│   ├── evaluate_extended_pipeline.py
│   ├── evaluate_fabric_demo.py
│   ├── evaluate_fabric_lot_memory.py
│   ├── evaluate_pipeline.py
│   ├── evaluate_wfdd_fabrics.py
│   ├── experiment_anomaly_memory.py
│   ├── export_segmentation_onnx.py
│   ├── inspect_pattern_pooling.py
│   ├── observe_pattern_period.py
│   ├── prepare_company_demo_manifests.py
│   ├── prepare_dme_split.py
│   ├── prepare_extended_datasets.py
│   ├── prepare_model_weights.py
│   ├── prepare_phase17_candidate.py
│   ├── rebuild_v2_references.py
│   ├── recalibrate_v2_thresholds.py
│   ├── search_reference_index.py
│   ├── train_extended_projection_head.py
│   ├── train_projection_head.py
│   ├── train_segmentation_baseline.py  # CLI Phase 8 hiện hữu; chưa chạy cho workstream mới
│   └── train_shared_dense_adapter.py
├── tests/  # Unit, integration, fixtures
│   ├── fixtures/
│   │   └── phase_1_dense_baseline.json
│   ├── __init__.py
│   ├── fusion_fixtures.py
│   ├── line_scan_fixtures.py
│   ├── lot_memory_fixtures.py
│   ├── memory_experiment_fixtures.py
│   ├── pattern_period_fixtures.py
│   ├── pattern_pooling_fixtures.py
│   ├── phase1_fixtures.py
│   ├── physical_coordinate_fixtures.py
│   ├── qc_fixtures.py
│   ├── quality_gate_fixtures.py
│   ├── release_governance_fixtures.py
│   ├── seam_fixtures.py
│   ├── segmentation_onnx_fixtures.py
│   ├── segmentation_shadow_fixtures.py
│   ├── segmentation_training_fixtures.py
│   ├── test_acquisition_contracts.py
│   ├── test_anomaly_branch_integration.py
│   ├── test_anomaly_detector.py
│   ├── test_backend_skeleton.py
│   ├── test_bbox.py
│   ├── test_build_extended_references.py
│   ├── test_classifier.py
│   ├── test_coordinate_mapper.py
│   ├── test_coordinate_mapping_integration.py
│   ├── test_current_anomaly.py
│   ├── test_dataset_discovery.py
│   ├── test_dense_anomaly.py
│   ├── test_dense_feature_extractor.py
│   ├── test_evaluate_extended_pipeline.py
│   ├── test_evaluate_pipeline.py
│   ├── test_evaluate_wfdd_fabrics.py
│   ├── test_fabric_decision.py
│   ├── test_fabric_registry.py
│   ├── test_faiss_index.py
│   ├── test_feature_extractor.py
│   ├── test_feedback_service.py
│   ├── test_fusion_adapter.py
│   ├── test_fusion_contracts.py
│   ├── test_fusion_engine.py
│   ├── test_fusion_integration.py
│   ├── test_inspection_contracts.py
│   ├── test_inspection_service_phase1.py
│   ├── test_inspection_upload.py
│   ├── test_line_scan_contracts.py
│   ├── test_line_scan_integration.py
│   ├── test_line_scan_runtime.py
│   ├── test_line_scan_source_builder.py
│   ├── test_lot_evaluation.py
│   ├── test_lot_memory_integration.py
│   ├── test_lot_memory.py
│   ├── test_memory_experiment_cli.py
│   ├── test_memory_experiment.py
│   ├── test_model_registry.py
│   ├── test_patching.py
│   ├── test_pattern_memory.py
│   ├── test_pattern_observation_integration.py
│   ├── test_pattern_period.py
│   ├── test_pattern_pooling_cli.py
│   ├── test_pattern_pooling_integration.py
│   ├── test_pattern_pooling.py
│   ├── test_physical_coordinate_contracts.py
│   ├── test_prepare_company_demo_manifests.py
│   ├── test_prepare_dme_split.py
│   ├── test_prepare_extended_datasets.py
│   ├── test_preprocess.py
│   ├── test_preprocessing_v2.py
│   ├── test_projection_head.py
│   ├── test_qc_contracts.py
│   ├── test_qc_decision.py
│   ├── test_qc_integration.py
│   ├── test_qc_legacy_compatibility.py
│   ├── test_quality_gate_integration.py
│   ├── test_quality_gate.py
│   ├── test_reference_library.py
│   ├── test_reference_registry.py
│   ├── test_release_governance_integration.py
│   ├── test_release_governance.py
│   ├── test_runtime_profiling_integration.py
│   ├── test_runtime_profiling.py
│   ├── test_runtime_scheduler.py
│   ├── test_seam_contracts.py
│   ├── test_seam_integration.py
│   ├── test_seam_merger.py
│   ├── test_segmentation_data.py
│   ├── test_segmentation_loss.py
│   ├── test_segmentation_metrics.py
│   ├── test_segmentation_model.py
│   ├── test_segmentation_onnx_contracts.py
│   ├── test_segmentation_onnx_export.py
│   ├── test_segmentation_onnx_integration.py
│   ├── test_segmentation_pipeline_integration.py
│   ├── test_segmentation_shadow_contracts.py
│   ├── test_segmentation_shadow_integration.py
│   ├── test_segmentation_shadow_runner.py
│   ├── test_segmentation_shadow_worker.py
│   ├── test_segmentation_split.py
│   ├── test_segmentation_trainer.py
│   ├── test_segmentation_training_integration.py
│   ├── test_simulated_acquisition.py
│   ├── test_tensorrt_benchmark_contracts.py
│   ├── test_tensorrt_benchmark_integration.py
│   ├── test_tensorrt_environment_smoke.py
│   ├── test_train_extended_projection_head.py
│   └── test_visualization.py
├── .env.example
├── .gitignore
├── fabric_preprocessing_upgrade.md
├── README.md
├── report.txt
├── requirements-onnx.txt
├── requirements-tensorrt.lock.txt
├── requirements-tensorrt.txt
├── requirements.txt
├── Revision.md
└── tempCodeRunnerFile.exe  # File cá nhân/legacy đã tracked, không thuộc 18 phase
```

Các thành phần cài đặt/build hiện có, không liệt kê nội dung đệ quy:

```text
frontend/
├── node_modules/   # Dependency cài bằng npm
└── dist/           # Build output, không phải source
backend/
└── __pycache__/    # Python cache; package con cũng có thể có cache
```

## 4. Cây Data hiện tại

Có **645 file**: 634 raster, 3 CSV, 2 JSON, 1 README, 3 gitkeep và 2 ZIP. **74 thư mục** tính cả `Data/`. Không đếm nội dung chưa giải nén trong ZIP.

```text
Project root/
└── Data/
    ├── processed/
    │   ├── reference_ready/
    │   │   └── .gitkeep
    │   └── .gitkeep
    └── raw/
        ├── Company/
        │   ├── fabric_synthetic_testset/  # 4 .jpg — gom tên file
        │   │   ├── fabric_A_warp_knit_mesh/
        │   │   │   ├── defect_masks/  # 10 .png — gom tên file
        │   │   │   ├── original/  # 36 .png — gom tên file
        │   │   │   ├── synthetic_defect/  # 10 .png — gom tên file
        │   │   │   └── synthetic_good/  # 40 .png — gom tên file
        │   │   ├── fabric_B_brushed_pile_velour_like/
        │   │   │   ├── defect_masks/  # 10 .png — gom tên file
        │   │   │   ├── original/  # 27 .png — gom tên file
        │   │   │   ├── synthetic_defect/  # 10 .png — gom tên file
        │   │   │   └── synthetic_good/  # 40 .png — gom tên file
        │   │   ├── generation_summary.json
        │   │   ├── manifest.csv
        │   │   └── README.md
        │   ├── fabrics/
        │   │   ├── fabric_001/
        │   │   │   ├── images/
        │   │   │   │   ├── defect/
        │   │   │   │   │   ├── broken_or_loose_yarn/  # 9 .png — gom tên file
        │   │   │   │   │   ├── crease_or_pressure_line/  # 6 .png — gom tên file
        │   │   │   │   │   ├── foreign_fiber/  # 6 .png — gom tên file
        │   │   │   │   │   ├── hole_or_cut/  # 9 .png — gom tên file
        │   │   │   │   │   ├── missing_structure_or_loop/  # 6 .png — gom tên file
        │   │   │   │   │   ├── scratch_or_abrasion/  # 9 .png — gom tên file
        │   │   │   │   │   ├── stain_or_oil/  # 9 .png — gom tên file
        │   │   │   │   │   └── texture_distortion/  # 6 .png — gom tên file
        │   │   │   │   └── good/
        │   │   │   │       ├── lot_001/  # 33 .png — gom tên file
        │   │   │   │       ├── lot_002/  # 8 .png — gom tên file
        │   │   │   │       └── lot_003/  # 20 .png — gom tên file
        │   │   │   ├── masks/
        │   │   │   │   └── defect/
        │   │   │   │       ├── broken_or_loose_yarn/  # 9 .png — gom tên file
        │   │   │   │       ├── crease_or_pressure_line/  # 6 .png — gom tên file
        │   │   │   │       ├── foreign_fiber/  # 6 .png — gom tên file
        │   │   │   │       ├── hole_or_cut/  # 9 .png — gom tên file
        │   │   │   │       ├── missing_structure_or_loop/  # 6 .png — gom tên file
        │   │   │   │       ├── scratch_or_abrasion/  # 9 .png — gom tên file
        │   │   │   │       ├── stain_or_oil/  # 9 .png — gom tên file
        │   │   │   │       └── texture_distortion/  # 6 .png — gom tên file
        │   │   │   └── manifest.csv
        │   │   ├── fabric_002/
        │   │   │   ├── images/
        │   │   │   │   ├── defect/
        │   │   │   │   │   ├── broken_or_loose_yarn/  # 9 .png — gom tên file
        │   │   │   │   │   ├── crease_or_pressure_line/  # 6 .png — gom tên file
        │   │   │   │   │   ├── foreign_fiber/  # 6 .png — gom tên file
        │   │   │   │   │   ├── hole_or_cut/  # 9 .png — gom tên file
        │   │   │   │   │   ├── missing_structure_or_loop/  # 6 .png — gom tên file
        │   │   │   │   │   ├── scratch_or_abrasion/  # 9 .png — gom tên file
        │   │   │   │   │   ├── stain_or_oil/  # 9 .png — gom tên file
        │   │   │   │   │   └── texture_distortion/  # 6 .png — gom tên file
        │   │   │   │   └── good/
        │   │   │   │       ├── lot_001/  # 40 .png — gom tên file
        │   │   │   │       ├── lot_002/  # 9 .png — gom tên file
        │   │   │   │       └── lot_003/  # 20 .png — gom tên file
        │   │   │   ├── masks/
        │   │   │   │   └── defect/
        │   │   │   │       ├── broken_or_loose_yarn/  # 9 .png — gom tên file
        │   │   │   │       ├── crease_or_pressure_line/  # 6 .png — gom tên file
        │   │   │   │       ├── foreign_fiber/  # 6 .png — gom tên file
        │   │   │   │       ├── hole_or_cut/  # 9 .png — gom tên file
        │   │   │   │       ├── missing_structure_or_loop/  # 6 .png — gom tên file
        │   │   │   │       ├── scratch_or_abrasion/  # 9 .png — gom tên file
        │   │   │   │       ├── stain_or_oil/  # 9 .png — gom tên file
        │   │   │   │       └── texture_distortion/  # 6 .png — gom tên file
        │   │   │   └── manifest.csv
        │   │   └── generation_summary.json
        │   └── real/
        │       ├── fabric_A_warp_knit_mesh/
        │       │   └── good/  # 36 .png — gom tên file
        │       ├── fabric_B_brushed_pile_velour_like/
        │       │   └── good/  # 27 .png — gom tên file
        │       ├── unclassified/
        │       │   └── defect/  # 14 .jpg — gom tên file
        │       └── unclassified.zip
        ├── .gitkeep
        └── Company.zip
```

| Nhánh | Vai trò hiện tại |
|---|---|
| `real/.../good` | 63 ảnh nguồn được repo khai báo Good thật, chưa có human defect-free attestation |
| `real/unclassified/defect` | 14 ảnh NG chờ review, chưa có pixel masks thật được xác minh |
| `fabric_synthetic_testset/.../original` | 63 bản sao ảnh nguồn, không phải capture mới |
| `fabric_synthetic_testset/.../synthetic_*` | 80 synthetic Good + 20 synthetic defect; 20 synthetic masks |
| `fabrics/fabric_001`, `fabric_002` | 130 Good crop/biến thể + 120 synthetic defect/masks |
| `processed/reference_ready` | Chỉ có placeholder gitkeep |

`lot_001/002/003` là tên nhóm hiện hữu, chưa phải acquisition lot_id đã xác minh. Hai ZIP giải thích chênh lệch 645 file hiện tại so với 643 file audit trước; không diễn giải đó là nhãn mới.

## 5. Cây storage hiện tại

Có **357 file**, **45 thư mục** tính cả `storage/`. Phần lớn là local artifacts bị Git ignore, không nằm trong commit 18 phase. JSON/CSV/Markdown liệt kê theo tên; ảnh/tensor/engine gom theo extension.

```text
Project root/
└── storage/
    ├── annotated/  # 29 .png, 51 .jpg, 5 .jpeg, 1 .tif — gom tên file
    │   ├── preprocessing_v2_preview/  # 1 .png — gom tên file
    │   └── .gitkeep
    ├── indexes/  # 1 .npy, 1 .index — gom tên file
    │   └── .gitkeep
    ├── metadata/
    │   ├── company_demo_manifests/
    │   │   ├── all.csv
    │   │   ├── fabric_001_adapter_train.csv
    │   │   ├── fabric_001_all.csv
    │   │   ├── fabric_001_development_only.csv
    │   │   ├── fabric_001_locked_test.csv
    │   │   ├── fabric_001_reference.csv
    │   │   ├── fabric_001_validation.csv
    │   │   ├── fabric_002_adapter_train.csv
    │   │   ├── fabric_002_all.csv
    │   │   ├── fabric_002_development_only.csv
    │   │   ├── fabric_002_locked_test.csv
    │   │   ├── fabric_002_reference.csv
    │   │   ├── fabric_002_validation.csv
    │   │   └── report.json
    │   ├── evaluation_baseline_company_v2/
    │   │   ├── company_iqc_raw_all_v2_threshold_tuning.json
    │   │   ├── extended_evaluation_report.md
    │   │   ├── extended_evaluation_summary.csv
    │   │   └── extended_evaluation_summary.json
    │   ├── evaluation_results/
    │   │   ├── company_iqc_raw_all_v2_threshold_tuning.json
    │   │   ├── extended_evaluation_report.md
    │   │   ├── extended_evaluation_summary.csv
    │   │   └── extended_evaluation_summary.json
    │   ├── extended_dataset_manifests/
    │   │   ├── company_all.csv
    │   │   ├── company_augmented_reference_candidates.csv
    │   │   ├── company_reference_candidates.csv
    │   │   ├── company_synthetic_all.csv
    │   │   ├── company_synthetic_test.csv
    │   │   ├── company_synthetic_train.csv
    │   │   ├── company_train.csv
    │   │   ├── manifest_report.json
    │   │   └── raw_all.csv
    │   ├── fabric_demo_evaluation/
    │   │   ├── v4/
    │   │   │   ├── locked_test_evaluation.json
    │   │   │   └── locked_test_images.csv
    │   │   └── v5_hard_development/
    │   │       ├── locked_test_evaluation.json
    │   │       └── locked_test_images.csv
    │   ├── fabric_demo_evaluation_v1/
    │   │   ├── locked_test_evaluation.json
    │   │   └── locked_test_images.csv
    │   ├── fabric_demo_evaluation_v2/
    │   │   ├── locked_test_evaluation.json
    │   │   └── locked_test_images.csv
    │   ├── fabric_demo_evaluation_v3/
    │   │   ├── locked_test_evaluation.json
    │   │   └── locked_test_images.csv
    │   ├── training_reports/
    │   │   ├── projection_head_raw_all_v2_report.json
    │   │   ├── shared_dense_adapter_company_v1.json
    │   │   └── shared_dense_adapter_company_v4.json
    │   ├── .gitkeep
    │   ├── build_extended_references_raw_all_v2_plan.json
    │   ├── build_extended_references_raw_all_v2.json
    │   ├── fabric_registry.json
    │   ├── latest_reference.json
    │   ├── reference_registry.json
    │   └── resnet18_company_iqc_raw_all_v2_20260814052015690169_metadata.json
    ├── models/  # 3 .pt — gom tên file
    │   ├── segmentation_candidates/
    │   │   ├── phase17_full_architecture_probe_20261015_v1/  # 1 .onnx, 1 .ts, 1 .npz — gom tên file
    │   │   │   └── candidate_manifest.json
    │   │   ├── phase17_full_architecture_probe_20261015_v2/  # 1 .onnx, 1 .ts, 1 .npz — gom tên file
    │   │   │   └── candidate_manifest.json
    │   │   ├── phase17_full_architecture_probe_20261015_v3/  # 1 .onnx, 1 .ts, 1 .npz — gom tên file
    │   │   │   └── candidate_manifest.json
    │   │   ├── phase17_trt_benchmark_20261015_v1/  # 2 .engine — gom tên file
    │   │   │   ├── failure_report.json
    │   │   │   ├── fp16_mixed_inspector.json
    │   │   │   ├── fp32_inspector.json
    │   │   │   └── fp32_result.json
    │   │   ├── phase17_trt_benchmark_20261015_v2/  # 2 .engine — gom tên file
    │   │   │   ├── benchmark_report.json
    │   │   │   ├── fp16_mixed_inspector.json
    │   │   │   ├── fp16_mixed_result.json
    │   │   │   ├── fp32_inspector.json
    │   │   │   └── fp32_result.json
    │   │   ├── phase17_trt_benchmark_20261015_v3/  # 2 .engine — gom tên file
    │   │   │   ├── benchmark_report.json
    │   │   │   ├── fp16_mixed_inspector.json
    │   │   │   ├── fp16_mixed_result.json
    │   │   │   ├── fp32_inspector.json
    │   │   │   └── fp32_result.json
    │   │   ├── phase17_trt_benchmark_20261015_v4/  # 2 .engine — gom tên file
    │   │   │   ├── benchmark_report.json
    │   │   │   ├── fp16_mixed_inspector.json
    │   │   │   ├── fp16_mixed_result.json
    │   │   │   ├── fp32_inspector.json
    │   │   │   └── fp32_result.json
    │   │   └── phase17_trt_benchmark_20261015_v5/  # 2 .engine — gom tên file
    │   │       ├── benchmark_report.json
    │   │       ├── fp16_mixed_inspector.json
    │   │       ├── fp16_mixed_result.json
    │   │       ├── fp32_inspector.json
    │   │       └── fp32_result.json
    │   └── .gitkeep
    ├── references/
    │   ├── fabric_001/
    │   │   ├── v1/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   ├── v2/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   ├── v3/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   ├── v4/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   └── v5/  # 1 .faiss, 1 .npy — gom tên file
    │   │       ├── manifest.json
    │   │       ├── metrics.json
    │   │       ├── reference.json
    │   │       └── thresholds.json
    │   ├── fabric_002/
    │   │   ├── v1/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   ├── v2/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   ├── v3/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   ├── v4/  # 1 .faiss, 1 .npy — gom tên file
    │   │   │   ├── manifest.json
    │   │   │   ├── metrics.json
    │   │   │   ├── reference.json
    │   │   │   └── thresholds.json
    │   │   └── v5/  # 1 .faiss, 1 .npy — gom tên file
    │   │       ├── manifest.json
    │   │       ├── metrics.json
    │   │       ├── reference.json
    │   │       └── thresholds.json
    │   ├── shared/
    │   │   ├── shared_resnet18_imagenet1k_dense_adapter_company_v1/
    │   │   │   └── backbone.json
    │   │   ├── shared_resnet18_imagenet1k_dense_adapter_company_v4/
    │   │   │   └── backbone.json
    │   │   └── shared_resnet18_imagenet1k_v1/
    │   │       └── backbone.json
    │   └── .gitkeep
    ├── staging/
    ├── uploads/  # 51 .jpg, 42 .png, 1 .tif, 5 .jpeg — gom tên file
    │   └── .gitkeep
    └── app.db
```

- `app.db`: SQLite runtime, không phải kho human pixel annotation.
- `uploads/`, `annotated/`: ảnh input/output/preview, không tự trở thành labeled dataset.
- `indexes/`, `references/`: FAISS/memory/reference hiện hữu. Thư mục version tồn tại không có nghĩa fabric được ACTIVE.
- `metadata/`: registries, manifests và historical/development reports, không phải fresh locked-test evidence.
- `models/segmentation_candidates/phase17_*`: research probe/benchmark Phase 17, **không phải defect-trained candidate** và không được promote.
- File `.engine` cũ có thể còn trên đĩa từ experiment đã kết thúc. Tồn tại artifact không đồng nghĩa được runtime chấp nhận: **FP16 vẫn REJECTED, không fallback**.
- `metadata/training_reports/` là artifact lịch sử hiện hữu, không phải báo cáo training supervised mới.

## 6. Vai trò các nhóm implementation

| Thành phần | Trách nhiệm |
|---|---|
| `backend/app/api/` | HTTP endpoints: inspection, fabric/reference, model, dataset, feedback, health |
| `backend/app/ai/` | Preprocessing, CNN embeddings, anomaly/FAISS, pattern/lot memory, segmentation architecture, fusion, ONNX/TensorRT research |
| `backend/app/core/` | Contracts/config/policies cho acquisition, fusion/QC, coordinates, stream/seam, profiling, governance |
| `backend/app/services/` | Điều phối inspection/reference, shadow segmentation, scheduling, line scan, seam merge, release governance |
| `backend/app/db/` | SQLite models, schemas và CRUD |
| `frontend/src/` | Inspection UI, reference list, result log, status, API client |
| `config/` | Mẫu opt-in/dev/research, không tự tạo acceptance approval |
| `scripts/` | Kiểm tra phase, reference/dataset/evaluation utilities hiện hữu, export và benchmark |
| `tests/` | Test phần mềm; synthetic/temp fixtures không phải model-quality evidence |
| `docs/implementation/` | Báo cáo Phase 1–18 và baseline/fingerprints |

## 7. Phần cố ý nằm ngoài phạm vi lần xuất

Các file đang có local thuộc **workstream Training Phase 0 mới**, không phải 18 phase kiến trúc:

```text
backend/app/services/training_data_audit.py
scripts/audit_training_data.py
tests/test_training_data_audit.py
tests/test_training_data_audit_integration.py
docs/training/data_readiness_report.md
```

Không bổ sung cây dataset train/val mới, real annotation package mới, checkpoint defect-trained mới, development inference mới hoặc file dự kiến của Training Phase 1–12.

## 8. Trạng thái tại thời điểm xuất

- Architecture/software Phase 1–18 đã push ở commit nêu trên.
- Phase 17 chỉ chấp nhận **TensorRT FP32 technical/research baseline**. Probe synthetic/untrained; latency là segmentation architecture, không phải full-hybrid factory SLA.
- FP16 deployment **REJECTED**, không fallback.
- Phase 18 là governance/software infrastructure; release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**.
- `fabric_001`, `fabric_002` vẫn **INACTIVE**; không production candidate nào được đăng ký/activate.
- Chưa có supervised candidate defect-trained hợp lệ; training mới chưa bắt đầu. Synthetic/historical data không trở thành real labels hoặc fresh locked test.
- Lần xuất này không chạy generator, train, inference, benchmark, activation hoặc sửa source/runtime/data.

## 9. Cách kiểm tra lại

Chạy ở project root; chỉ đọc danh sách, không xuất secrets:

```powershell
git rev-parse HEAD
git ls-files
Get-ChildItem -Directory -Force
Get-ChildItem Data -Directory -Recurse
Get-ChildItem storage -Directory -Recurse
git status --short
```

Snapshot mô tả thời điểm xuất; số file runtime có thể thay đổi khi dùng ứng dụng.
