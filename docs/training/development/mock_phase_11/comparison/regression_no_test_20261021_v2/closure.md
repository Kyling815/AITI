# Phase 11 — Regression closure / strict NO canonical TEST

Software-contract evidence only. No research benchmark/model-quality evaluation was rerun.

Collected **2685**: **2611 PASSED**, **74 SKIPPED**, 0 FAILED, 0 ERROR, 0 deselected. Duration 423.99s.

Case execution fraction: 97.24%; **not line/branch coverage**. Policy skips: 74; other pre-existing skips: 0.

[All collected node IDs, actual outcomes, durations and skip reasons](results.json) · [JUnit](junit.xml) · [Raw pytest log](regression.log) · [Machine-readable closure](closure.json)

## Preserved first failed attempt

Initial attempt FAILED because the legacy manual governance CLI hashes Company exposure images in a child process where the TEMP ROOT monkeypatch is absent. The I/O guard blocked the forbidden open BEFORE file contents were read. Original failure/log/guard evidence retained. Retry adds a precollection SKIP with this explicit transitive reason; no original tests or model/runtime code changed. Path canonicalization in the diagnostic guard additionally collapses redundant Windows separators.

First attempt: {'PASSED': 2611, 'SKIPPED': 73, 'FAILED': 1, 'ERROR': 0, 'NOT_RUN': 0}; forbidden open attempts blocked before I/O: 1; canonical TEST payloads read: 0. [First raw log](../regression_no_test_20261021_v1/regression.log) · [First per-test results](../regression_no_test_20261021_v1/results.json) · [Attempt history](attempt_history.json).

## Policy and enforcement

No tests deleted, deselected or rewritten. Unsafe tests receive explicit collection-time SKIP markers, including transitive fixtures that audit all 250 images before consuming TRAIN/VAL. Synthetic temporary datasets may contain a partition named `test`; this is NOT canonical TEST.

No canonical TEST payload read/hash/decode/forward in this strict regression closure; manifest/split metadata only used to identify and block paths. Earlier whole-data hash audits are historical, not rerun.

Guard self-tests PASS. Denied physical paths/known aliases: 78; observed forbidden attempts: 0; unguarded Python child attempts: 0; Data paths outside permitted scope: 0. Guarded Python process logs: 77.

Collection/source-dependency review + Python audit hooks + NumPy/OpenCV readers + inherited Python workers. Process-local diagnostic policy, NOT an OS/native-code security sandbox or universal filesystem trace.

[Guard summary](guard_summary.json) · [TEMP guard self-tests](guard_selftest.json) · [Policy / original evidence hashes](policy.json)

## Executed and skipped cases by module

| Module | PASSED | SKIPPED |
|---|---:|---:|
| `tests/test_acquisition_contracts.py` | 3 | 0 |
| `tests/test_anomaly_branch_integration.py` | 23 | 0 |
| `tests/test_anomaly_detector.py` | 1 | 0 |
| `tests/test_backend_skeleton.py` | 2 | 0 |
| `tests/test_bbox.py` | 7 | 0 |
| `tests/test_build_extended_references.py` | 1 | 0 |
| `tests/test_classifier.py` | 5 | 0 |
| `tests/test_coordinate_mapper.py` | 65 | 0 |
| `tests/test_coordinate_mapping_integration.py` | 14 | 0 |
| `tests/test_current_anomaly.py` | 8 | 0 |
| `tests/test_dataset_discovery.py` | 3 | 0 |
| `tests/test_dense_anomaly.py` | 6 | 0 |
| `tests/test_dense_feature_extractor.py` | 2 | 0 |
| `tests/test_evaluate_extended_pipeline.py` | 1 | 0 |
| `tests/test_evaluate_pipeline.py` | 4 | 0 |
| `tests/test_evaluate_wfdd_fabrics.py` | 2 | 0 |
| `tests/test_fabric_decision.py` | 5 | 0 |
| `tests/test_fabric_registry.py` | 6 | 0 |
| `tests/test_faiss_index.py` | 2 | 0 |
| `tests/test_feature_extractor.py` | 2 | 0 |
| `tests/test_feedback_service.py` | 2 | 0 |
| `tests/test_fusion_adapter.py` | 16 | 0 |
| `tests/test_fusion_contracts.py` | 55 | 0 |
| `tests/test_fusion_engine.py` | 75 | 0 |
| `tests/test_fusion_integration.py` | 43 | 0 |
| `tests/test_inspection_contracts.py` | 4 | 0 |
| `tests/test_inspection_service_phase1.py` | 22 | 0 |
| `tests/test_inspection_upload.py` | 4 | 0 |
| `tests/test_line_scan_contracts.py` | 48 | 0 |
| `tests/test_line_scan_integration.py` | 8 | 0 |
| `tests/test_line_scan_runtime.py` | 22 | 0 |
| `tests/test_line_scan_source_builder.py` | 39 | 0 |
| `tests/test_lot_evaluation.py` | 35 | 0 |
| `tests/test_lot_memory.py` | 55 | 0 |
| `tests/test_lot_memory_integration.py` | 7 | 0 |
| `tests/test_memory_experiment.py` | 78 | 0 |
| `tests/test_memory_experiment_cli.py` | 7 | 0 |
| `tests/test_mock_balanced_ce.py` | 23 | 0 |
| `tests/test_mock_balanced_ce_integration.py` | 17 | 0 |
| `tests/test_mock_binary_diagnostic.py` | 35 | 0 |
| `tests/test_mock_binary_diagnostic_integration.py` | 1 | 5 |
| `tests/test_mock_binary_dice_retry.py` | 43 | 0 |
| `tests/test_mock_binary_dice_retry_integration.py` | 1 | 7 |
| `tests/test_mock_checkpoint_io.py` | 5 | 0 |
| `tests/test_mock_dataset_audit.py` | 25 | 0 |
| `tests/test_mock_dataset_audit_integration.py` | 1 | 3 |
| `tests/test_mock_dataset_split.py` | 32 | 0 |
| `tests/test_mock_dataset_split_integration.py` | 6 | 2 |
| `tests/test_mock_decoder_head_diagnostics.py` | 26 | 0 |
| `tests/test_mock_decoder_head_diagnostics_integration.py` | 1 | 4 |
| `tests/test_mock_final_relu_ablation.py` | 21 | 0 |
| `tests/test_mock_final_relu_ablation_integration.py` | 1 | 4 |
| `tests/test_mock_foreign_failure_diagnostics.py` | 25 | 0 |
| `tests/test_mock_foreign_failure_diagnostics_integration.py` | 1 | 3 |
| `tests/test_mock_frozen_test.py` | 27 | 1 |
| `tests/test_mock_frozen_test_cuda.py` | 1 | 0 |
| `tests/test_mock_model_baseline.py` | 45 | 0 |
| `tests/test_mock_model_baseline_integration.py` | 0 | 8 |
| `tests/test_mock_multiseed512.py` | 23 | 0 |
| `tests/test_mock_multiseed512_reporting.py` | 2 | 0 |
| `tests/test_mock_multiseed512_rerun.py` | 4 | 0 |
| `tests/test_mock_mvp_recovery.py` | 16 | 0 |
| `tests/test_mock_mvp_training.py` | 27 | 0 |
| `tests/test_mock_mvp_training_integration.py` | 18 | 0 |
| `tests/test_mock_phase6_supervisor.py` | 5 | 0 |
| `tests/test_mock_research_benchmark.py` | 21 | 0 |
| `tests/test_mock_resolution512.py` | 21 | 0 |
| `tests/test_mock_resolution512_artifacts.py` | 7 | 0 |
| `tests/test_mock_resolution512_report_geometry.py` | 2 | 0 |
| `tests/test_mock_resolution512_representation.py` | 2 | 0 |
| `tests/test_mock_segmentation_dataset.py` | 49 | 0 |
| `tests/test_mock_segmentation_dataset_integration.py` | 15 | 2 |
| `tests/test_mock_threshold_diagnostic.py` | 23 | 0 |
| `tests/test_mock_threshold_diagnostic_integration.py` | 5 | 0 |
| `tests/test_mock_tiny_diagnostics.py` | 20 | 0 |
| `tests/test_mock_tiny_diagnostics_integration.py` | 0 | 3 |
| `tests/test_mock_tiny_overfit.py` | 25 | 0 |
| `tests/test_mock_tiny_overfit_integration.py` | 0 | 5 |
| `tests/test_mock_tiny_weighted_retry.py` | 26 | 0 |
| `tests/test_mock_tiny_weighted_retry_integration.py` | 0 | 4 |
| `tests/test_mock_training_loop.py` | 25 | 0 |
| `tests/test_mock_training_loop_integration.py` | 0 | 15 |
| `tests/test_model_registry.py` | 2 | 0 |
| `tests/test_patching.py` | 2 | 0 |
| `tests/test_pattern_memory.py` | 18 | 0 |
| `tests/test_pattern_observation_integration.py` | 29 | 0 |
| `tests/test_pattern_period.py` | 55 | 0 |
| `tests/test_pattern_pooling.py` | 51 | 0 |
| `tests/test_pattern_pooling_cli.py` | 3 | 0 |
| `tests/test_pattern_pooling_integration.py` | 6 | 0 |
| `tests/test_physical_coordinate_contracts.py` | 51 | 0 |
| `tests/test_prepare_company_demo_manifests.py` | 3 | 0 |
| `tests/test_prepare_dme_split.py` | 2 | 0 |
| `tests/test_prepare_extended_datasets.py` | 3 | 0 |
| `tests/test_preprocess.py` | 4 | 0 |
| `tests/test_preprocessing_v2.py` | 17 | 0 |
| `tests/test_projection_head.py` | 2 | 0 |
| `tests/test_qc_contracts.py` | 36 | 0 |
| `tests/test_qc_decision.py` | 38 | 0 |
| `tests/test_qc_integration.py` | 35 | 0 |
| `tests/test_qc_legacy_compatibility.py` | 49 | 0 |
| `tests/test_quality_gate.py` | 41 | 0 |
| `tests/test_quality_gate_integration.py` | 24 | 0 |
| `tests/test_reference_library.py` | 1 | 0 |
| `tests/test_reference_registry.py` | 2 | 0 |
| `tests/test_release_governance.py` | 87 | 0 |
| `tests/test_release_governance_integration.py` | 25 | 1 |
| `tests/test_runtime_profiling.py` | 21 | 0 |
| `tests/test_runtime_profiling_integration.py` | 21 | 0 |
| `tests/test_runtime_scheduler.py` | 22 | 0 |
| `tests/test_seam_contracts.py` | 35 | 0 |
| `tests/test_seam_integration.py` | 14 | 0 |
| `tests/test_seam_merger.py` | 55 | 0 |
| `tests/test_segmentation_data.py` | 42 | 0 |
| `tests/test_segmentation_loss.py` | 16 | 0 |
| `tests/test_segmentation_metrics.py` | 9 | 0 |
| `tests/test_segmentation_model.py` | 13 | 0 |
| `tests/test_segmentation_onnx_contracts.py` | 58 | 0 |
| `tests/test_segmentation_onnx_export.py` | 40 | 0 |
| `tests/test_segmentation_onnx_integration.py` | 9 | 0 |
| `tests/test_segmentation_pipeline_integration.py` | 15 | 0 |
| `tests/test_segmentation_shadow_contracts.py` | 30 | 0 |
| `tests/test_segmentation_shadow_integration.py` | 50 | 0 |
| `tests/test_segmentation_shadow_runner.py` | 14 | 0 |
| `tests/test_segmentation_shadow_worker.py` | 15 | 0 |
| `tests/test_segmentation_split.py` | 21 | 0 |
| `tests/test_segmentation_trainer.py` | 34 | 0 |
| `tests/test_segmentation_training_integration.py` | 11 | 0 |
| `tests/test_simulated_acquisition.py` | 21 | 0 |
| `tests/test_tensorrt_benchmark_contracts.py` | 53 | 0 |
| `tests/test_tensorrt_benchmark_integration.py` | 13 | 0 |
| `tests/test_tensorrt_environment_smoke.py` | 17 | 0 |
| `tests/test_train_extended_projection_head.py` | 1 | 0 |
| `tests/test_training_data_audit.py` | 19 | 0 |
| `tests/test_training_data_audit_integration.py` | 0 | 7 |
| `tests/test_visualization.py` | 1 | 0 |

## Every skipped test and its explicit reason

- `tests/test_mock_binary_diagnostic_integration.py::test_actual_loader_unchanged_ram_remap_normalization_and_raw_logits`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_diagnostic_integration.dataset

- `tests/test_mock_binary_diagnostic_integration.py::test_cpu_training_step_finite_frozen_bn_deterministic_and_state_roundtrip`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_diagnostic_integration.dataset

- `tests/test_mock_binary_diagnostic_integration.py::test_nan_gradient_stops_before_optimizer_step`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_diagnostic_integration.dataset

- `tests/test_mock_binary_diagnostic_integration.py::test_metadata_partition_or_subset_poison_rejected_without_reading_heldout`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_diagnostic_integration.dataset

- `tests/test_mock_binary_diagnostic_integration.py::test_eager_cuda_fp32_binary_training_in_approved_gpu_environment`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.

- `tests/test_mock_binary_dice_retry_integration.py::test_actual_loader_unchanged_ram_remap_normalization_and_raw_logits`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_dice_retry_integration.dataset

- `tests/test_mock_binary_dice_retry_integration.py::test_cpu_training_step_finite_frozen_bn_deterministic_and_state_roundtrip`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_dice_retry_integration.dataset

- `tests/test_mock_binary_dice_retry_integration.py::test_nan_gradient_stops_before_optimizer_step`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_dice_retry_integration.dataset

- `tests/test_mock_binary_dice_retry_integration.py::test_metadata_partition_or_subset_poison_rejected_without_reading_heldout`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_dice_retry_integration.dataset

- `tests/test_mock_binary_dice_retry_integration.py::test_eager_cuda_fp32_binary_training_in_approved_gpu_environment`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.

- `tests/test_mock_binary_dice_retry_integration.py::test_old_phase5c_loss_guard_and_new_guard_remain_separate`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_dice_retry_integration.dataset

- `tests/test_mock_binary_dice_retry_integration.py::test_initial_cpu_predictions_components_and_maps_equal_unchanged_phase5c`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_binary_dice_retry_integration.dataset

- `tests/test_mock_dataset_audit_integration.py::test_repository_actual_canonical_counts_and_coverage`

  PHASE11 STRICT NO CANONICAL TEST — Repository-wide dataset audit/split preparation scans canonical TEST images/masks/hashes; no re-audit/resplit permitted. Transitive fixture: tests.test_mock_dataset_audit_integration.report

- `tests/test_mock_dataset_audit_integration.py::test_all_masks_good_absence_and_pairing`

  PHASE11 STRICT NO CANONICAL TEST — Repository-wide dataset audit/split preparation scans canonical TEST images/masks/hashes; no re-audit/resplit permitted. Transitive fixture: tests.test_mock_dataset_audit_integration.report

- `tests/test_mock_dataset_audit_integration.py::test_only_mock_scope_no_split_training_or_production_evidence`

  PHASE11 STRICT NO CANONICAL TEST — Repository-wide dataset audit/split preparation scans canonical TEST images/masks/hashes; no re-audit/resplit permitted. Transitive fixture: tests.test_mock_dataset_audit_integration.report

- `tests/test_mock_dataset_split_integration.py::test_current_repository_counts_lineage_and_class_coverage`

  PHASE11 STRICT NO CANONICAL TEST — Repository-wide dataset audit/split preparation scans canonical TEST images/masks/hashes; no re-audit/resplit permitted. Transitive fixture: tests.test_mock_dataset_split_integration.repository_split

- `tests/test_mock_dataset_split_integration.py::test_repository_all_hashes_and_source_groups_disjoint`

  PHASE11 STRICT NO CANONICAL TEST — Repository-wide dataset audit/split preparation scans canonical TEST images/masks/hashes; no re-audit/resplit permitted. Transitive fixture: tests.test_mock_dataset_split_integration.repository_split

- `tests/test_mock_decoder_head_diagnostics_integration.py::test_actual_cpu_good_and_ng_raw_logits_features_skip_path_and_gradients`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_decoder_head_diagnostics_integration.dataset

- `tests/test_mock_decoder_head_diagnostics_integration.py::test_fidelity_failure_stops_before_actual_forward`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_decoder_head_diagnostics_integration.dataset

- `tests/test_mock_decoder_head_diagnostics_integration.py::test_hook_exception_restores_mode_grad_rng_and_hook_inventory`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_decoder_head_diagnostics_integration.dataset

- `tests/test_mock_decoder_head_diagnostics_integration.py::test_actual_eager_cuda_non_mutating_gradient_diagnostic`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.

- `tests/test_mock_final_relu_ablation_integration.py::test_same_initial_groupnorm_only_identity_mapping_changes_head_input`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_final_relu_ablation_integration.dataset

- `tests/test_mock_final_relu_ablation_integration.py::test_actual_cpu_loss_step_identity_gradient_and_state_preservation`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_final_relu_ablation_integration.dataset

- `tests/test_mock_final_relu_ablation_integration.py::test_nan_gradient_fail_closed_before_step`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_final_relu_ablation_integration.dataset

- `tests/test_mock_final_relu_ablation_integration.py::test_actual_eager_cuda_fp32_step_and_identity_gradient_transmission`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.

- `tests/test_mock_foreign_failure_diagnostics_integration.py::test_actual_cpu_loader_preserves_fp32_normalization_valid_and_masks`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_foreign_failure_diagnostics_integration.dataset

- `tests/test_mock_foreign_failure_diagnostics_integration.py::test_actual_cpu_readonly_region_multiscale_and_gradient_contract`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_foreign_failure_diagnostics_integration.dataset

- `tests/test_mock_foreign_failure_diagnostics_integration.py::test_actual_eager_cuda_readonly_regions_and_chain_rule`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.

- `tests/test_mock_frozen_test.py::test_canonical_source_metadata_only_test40_no_pixel_decode`

  PHASE11 STRICT NO CANONICAL TEST — Canonical TEST40 source/record-set contract itself is excluded by strict Phase11 policy, although this historical test normally only inspects metadata.

- `tests/test_mock_model_baseline_integration.py::test_actual_partition_loader_cpu_forward_determinism_and_preserved_valid_region[train-172]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_model_baseline_integration.repository_source

- `tests/test_mock_model_baseline_integration.py::test_actual_partition_loader_cpu_forward_determinism_and_preserved_valid_region[validation-38]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_model_baseline_integration.repository_source

- `tests/test_mock_model_baseline_integration.py::test_actual_partition_loader_cpu_forward_determinism_and_preserved_valid_region[test-40]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_model_baseline_integration.repository_source

- `tests/test_mock_model_baseline_integration.py::test_actual_loader_both_fabrics_good_defect_and_no_source_writes`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_model_baseline_integration.repository_source

- `tests/test_mock_model_baseline_integration.py::test_actual_loader_double_normalization_and_nonbaseline_size_rejected`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_model_baseline_integration.repository_source

- `tests/test_mock_model_baseline_integration.py::test_actual_model_cpu_strict_state_dict_roundtrip_only_in_temp`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_model_baseline_integration.repository_source

- `tests/test_mock_model_baseline_integration.py::test_cpu_cli_actual_loader_no_training_arguments_or_persistent_candidate`

  PHASE11 STRICT NO CANONICAL TEST — Default-root subprocess check_mock_model_baseline.py constructs legacy full-corpus MockDatasetSource; indirectly touches canonical TEST before its smoke forward.

- `tests/test_mock_model_baseline_integration.py::test_required_actual_eager_cuda_in_gpu_environment_not_torchscript`

  PHASE11 STRICT NO CANONICAL TEST — Default-root subprocess mock_model_cuda_suite.py constructs legacy full-corpus MockDatasetSource; indirectly touches canonical TEST before its smoke forward.

- `tests/test_mock_segmentation_dataset_integration.py::test_all_250_repository_samples_class_mapping_alignment_good_masks_and_no_writes`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_segmentation_dataset_integration.repository_source

- `tests/test_mock_segmentation_dataset_integration.py::test_repository_validation_test_repeatable_512_optional`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_segmentation_dataset_integration.repository_source

- `tests/test_mock_tiny_diagnostics_integration.py::test_actual_eval_observer_bitwise_summary_and_state_unchanged`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_diagnostics_integration.dataset

- `tests/test_mock_tiny_diagnostics_integration.py::test_actual_one_epoch_logging_only_preserves_all_model_updates`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_diagnostics_integration.dataset

- `tests/test_mock_tiny_diagnostics_integration.py::test_actual_snapshot_model_optimizer_cpu_roundtrip_without_registry`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_diagnostics_integration.dataset

- `tests/test_mock_tiny_overfit_integration.py::test_actual_deterministic_train_only_selection_and_unchanging_targets`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_overfit_integration.source

- `tests/test_mock_tiny_overfit_integration.py::test_nontrain_id_rejected_using_metadata_only`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_overfit_integration.source

- `tests/test_mock_tiny_overfit_integration.py::test_exact_actual_model_phase4_step_eval_scalar_logs_and_frozen_bn`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_overfit_integration.source

- `tests/test_mock_tiny_overfit_integration.py::test_tiny_dataset_mutation_or_augmentation_refused`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_overfit_integration.source

- `tests/test_mock_tiny_overfit_integration.py::test_duplicate_ids_refused`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_overfit_integration.source

- `tests/test_mock_tiny_weighted_retry_integration.py::test_exact_actual_inputs_masks_validity_and_no_augmentation`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_weighted_retry_integration.dataset

- `tests/test_mock_tiny_weighted_retry_integration.py::test_actual_initialization_only_loss_differs_and_cpu_step_is_finite`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_weighted_retry_integration.dataset

- `tests/test_mock_tiny_weighted_retry_integration.py::test_wrong_loss_and_mutated_partition_fail_closed`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_tiny_weighted_retry_integration.dataset

- `tests/test_mock_tiny_weighted_retry_integration.py::test_actual_eager_cuda_fp32_weighted_step_in_separate_gpu_environment`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.

- `tests/test_mock_training_loop_integration.py::test_actual_one_batch_train_validate_and_anomaly_independence`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_train_only_prevalence_and_no_weight_selection`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_no_optimizer_step_on_invalid_training[nan_loss]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_no_optimizer_step_on_invalid_training[inf_loss]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_no_optimizer_step_on_invalid_training[nan_gradient]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_no_optimizer_step_on_invalid_training[inf_gradient]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_no_optimizer_step_on_invalid_training[nan_logits]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_no_optimizer_step_on_invalid_training[double_normalization]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_reject_wrong_partition_before_iteration_without_loading_test`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_actual_good_validation_mask_preserves_empty_foreground_policy`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_cpu_amp_is_explicitly_rejected_before_forward`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_invalid_batch_limit_rejected_before_forward[0]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_invalid_batch_limit_rejected_before_forward[-1]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_invalid_batch_limit_rejected_before_forward[True]`

  PHASE11 STRICT NO CANONICAL TEST — Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers. Transitive fixture: tests.test_mock_training_loop_integration.source

- `tests/test_mock_training_loop_integration.py::test_required_eager_cuda_fp32_one_batch_training`

  PHASE11 STRICT NO CANONICAL TEST — Default-root subprocess check_mock_training_loop.py constructs legacy full-corpus MockDatasetSource; indirectly touches canonical TEST before its smoke forward.

- `tests/test_release_governance_integration.py::test_explicit_manual_cli_uses_only_temp_fixture_registry`

  PHASE11 STRICT NO CANONICAL TEST — Manual governance CLI subprocess restores the real release_governance.ROOT (the TEMP fixture monkeypatch does not propagate); legacy_exposure_tokens hashes Company images including canonical TEST before checking the TEMP-only activation bundle.

- `tests/test_training_data_audit_integration.py::test_physical_counts_not_manifest_multiplication`

  PHASE11 STRICT NO CANONICAL TEST — Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope.

- `tests/test_training_data_audit_integration.py::test_new_source_roots_and_legacy_paths_resolve_to_same_files`

  PHASE11 STRICT NO CANONICAL TEST — Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope. Transitive fixture: tests.test_training_data_audit_integration.result

- `tests/test_training_data_audit_integration.py::test_synthetic_masks_not_real_training_evidence`

  PHASE11 STRICT NO CANONICAL TEST — Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope. Transitive fixture: tests.test_training_data_audit_integration.result

- `tests/test_training_data_audit_integration.py::test_metadata_views_reconcile_missing_external_files_and_repeated_rows`

  PHASE11 STRICT NO CANONICAL TEST — Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope. Transitive fixture: tests.test_training_data_audit_integration.result

- `tests/test_training_data_audit_integration.py::test_provenance_unknown_and_historical_locked_not_fresh`

  PHASE11 STRICT NO CANONICAL TEST — Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope. Transitive fixture: tests.test_training_data_audit_integration.result

- `tests/test_training_data_audit_integration.py::test_runtime_and_governance_unchanged`

  PHASE11 STRICT NO CANONICAL TEST — Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope. Transitive fixture: tests.test_training_data_audit_integration.result

- `tests/test_training_data_audit_integration.py::test_cli_summary_and_fail_closed`

  PHASE11 STRICT NO CANONICAL TEST — Default-root audit_training_data.py subprocess scans all Data, including canonical TEST payloads.

## Missing coverage / interpretation

- Legacy actual full250-image audit/split/dataset-loader integration was not rerun, including some TRAIN/VAL-named tests whose shared fixture re-audits TEST first.
- Old Phase3/4/5 actual-loader CPU/CUDA diagnostic/CLI checks with that dependency were skipped, not replaced by an equivalent whole-corpus test.
- Canonical TEST40 loader/record-set/forward contracts are not covered by this run; TEMP synthetic partitions named test are allowed and are not canonical TEST.
- The old subprocess manual-activation CLI contract is skipped because it hashes Company exposure data; TEMP-only in-process manual approval/CAS/registry tests still run. This does not authorize production activation.
- No fresh global Data hash verification: forbidden TEST payloads/known aliases and other data outside TRAIN/VAL payload scope were omitted explicitly.
- Counts are executed test-case coverage only, not measured line/branch coverage. No Phase11 TEST-quality, unbiased generalization, production SLA or acceptance evidence was generated.

## Restricted integrity and runtime

PASS: 3032 historical files rehashed; 560 explicitly omitted; 386 Python files unchanged; 54 pre-existing Phase11 artifact files unchanged. See [full checked/omitted inventory](restricted_integrity.json).

Frontend build and API/anomaly/FAISS synthetic runtime smoke PASS. All three pip checks PASS; distribution inventories/RECORD fingerprints unchanged. Both fabrics remain INACTIVE with active_reference=null. No dependency/driver changes, registry/FAISS edits, candidate activation, FP16 or TensorRT export.

Historical benchmark evidence/reports were snapshotted before this software-only amendment; classification, three-seed results, frozen checkpoints, thresholds and hyperparameters remain unchanged.

## Scientific status and STOP

Canonical TEST was consumed at Phase7; freezing now does not restore an untouched holdout. A fresh untouched dataset is required for unbiased final evidence.

Canonical TEST was consumed in Phase7; stopping access now does not make it a fresh holdout. No trained weights were evaluated on canonical TEST in this closure. Production release remains BLOCKED BY DATA / TRAINED CANDIDATE. Phase12 has not started.
