"""Evidence-only closure generator; post_test_development=true; never runs a model."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_balanced_ce import FLAGS,CLASSIFICATIONS
from backend.app.ai.mock_mvp_training import CLASSES,SELECTION_RULE
from scripts.mock_balanced_artifacts import json_new
from scripts.audit_mock_phase8 import sha


def fmt(value):
    return 'null' if value is None else (str(value) if isinstance(value,int) else f'{value:.9f}')


def create(version,classification,rationale,integrity_path,regression_log,regression_scope):
    directory=ROOT/'docs/training/development/mock_phase_8'/version
    result=json.loads((directory/'result.json').read_text(encoding='utf-8'))
    integrity=json.loads(Path(integrity_path).read_text(encoding='utf-8'))
    text=Path(regression_log).read_text(encoding='utf-8')
    matches=re.findall(r'(\d+) passed(?:, (\d+) warning[s]?)? in ([\d.]+)s',text)
    if not matches or 'SMOKE COMPLETE:' not in text or not integrity['passed']:
        raise ValueError('Full software closure evidence required; no assumed pass')
    passed,warnings,seconds=matches[-1]
    history=result['history'];best=result['best'];final=result['final'];compared=result['comparison']
    baseline_path=ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_metrics.json'
    baseline=json.loads(baseline_path.read_text(encoding='utf-8'))
    baseline_history_path=baseline_path.with_name('epochs.jsonl')
    baseline_history=[json.loads(line) for line in baseline_history_path.read_text(encoding='utf-8').splitlines()]
    def gt_counts(summary):
        return [sum(row) for row in summary['metrics']['confusion_matrix']]
    control=dict(initial_validation_metrics_exact_equal=baseline_history[0]['validation']['metrics']==history[0]['validation']['metrics'],
        initial_good_statistics_exact_equal=baseline_history[0]['validation']['good_images']==history[0]['validation']['good_images'],
        initial_dice_loss_exact_equal=baseline_history[0]['validation']['losses']['foreground_dice_loss']==history[0]['validation']['losses']['foreground_dice_loss'],
        all_100_train_sample_orders_exact_equal=all(row['train']['sample_order']==baseline_history[row['epoch']]['train']['sample_order'] for row in history[1:]),
        all_100_augmented_train_gt_class_counts_exact_equal=all(gt_counts(row['train'])==gt_counts(baseline_history[row['epoch']]['train']) for row in history[1:]),
        all_100_validation_gt_class_counts_exact_equal=all(gt_counts(row['validation'])==gt_counts(baseline_history[row['epoch']]['validation']) for row in history[1:]),
        note='Saved untrained epoch0 metrics/Dice and all100 order/GT-count comparisons; NOT trained-weight equality or a new TEST evaluation',
        baseline_history_sha256=sha(baseline_history_path))
    if any(control[key] is not True for key in control if key not in ('note','baseline_history_sha256')):
        raise ValueError('Single-variable data/initialization control comparison failed')
    manifest_path=directory/'artifact_manifest_sha256.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    artifact_audit_path=ROOT/'docs/training/development/mock_phase_8_audit'/f'{version}_artifact_audit.json'
    artifact_audit=json.loads(artifact_audit_path.read_text(encoding='utf-8'))
    if not artifact_audit['passed'] or artifact_audit['manifest_sha256']!=sha(manifest_path):
        raise ValueError('Artifact governance/partition audit required')
    for row in manifest['files']:
        path=directory/row['path']
        if sha(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:raise ValueError('Artifact integrity failed')
    flags=Counter(flag for row in history[1:] for flag in row['validation']['metrics']['collapse']['flags'])
    coverage=Counter(row['validation']['metrics']['collapse']['gt_present_classes_dice_gt0'] for row in history[1:])
    rare={}
    for c in (1,3):
        name=CLASSES[c]
        recovered=[row['epoch'] for row in history[1:] if row['validation']['rare_class_diagnostics'][name]['dice'] is not None
            and row['validation']['rare_class_diagnostics'][name]['dice']>0]
        rare[name]=dict(first_epoch_with_tp=recovered[0] if recovered else None,
            epochs_with_tp=len(recovered),initial=history[0]['validation']['rare_class_diagnostics'][name],
            best=best['rare_class_diagnostics'][name],final=final['rare_class_diagnostics'][name],
            complete_epoch_diagnostics=[dict(epoch=row['epoch'],**row['validation']['rare_class_diagnostics'][name]) for row in history])
    report=dict(phase='MOCK MVP PHASE8',status='IMPLEMENTATION AND FIXED EXPERIMENT COMPLETE; WAITING FOR USER REVIEW',
        generated_utc=datetime.now(timezone.utc).isoformat(),classification=CLASSIFICATIONS[classification],
        classification_rationale=rationale,experiment_type='POST-TEST DEVELOPMENT',
        warning='TRAIN/VALIDATION development evidence only. Canonical TEST was consumed in Phase7 and was NOT re-evaluated by Phase8. NOT a new unbiased held-out result.',
        exact_single_variable_change=result['configuration']['only_learning_change'],configuration=result['configuration'],
        single_variable_control=control,
        environment=result['environment'],baseline_phase6_validation=baseline,best_epoch=result['best_epoch'],
        final_epoch=100,best_validation=best,final_validation=final,phase6_vs_phase8_validation=compared,
        epochs_completed=result['epochs_completed'],optimizer_steps=result['optimizer_steps'],
        rare_class_analysis=rare,coverage=dict(epoch_counts_by_recovered_class_count=dict(coverage),collapse_flags=dict(flags),
            baseline=baseline['metrics']['collapse'],best=best['metrics']['collapse'],final=final['metrics']['collapse']),
        good_false_foreground=dict(baseline=baseline['good_images'],best=best['good_images'],final=final['good_images']),
        visualizations=result['visualizations'],resources={k:result[k] for k in (
            'training_validation_duration_seconds','mean_epoch_seconds','warm_vram','training_vram','vram_after_cleanup','cleanup_to_warm_baseline')},
        checkpoints=dict(best=result['best_checkpoint'],final=result['final_checkpoint']),
        software_tests=dict(dedicated_before_training={'passed':40,'duration_seconds':35.36,
            'evidence':'docs/training/development/mock_phase_8_audit/20261020_balanced_ce_v1_dedicated_tests.txt'},
            full_regression={'passed':int(passed),'warnings':int(warnings or 0),'duration_seconds':float(seconds),
                'frontend_build_passed':True,'api_anomaly_faiss_smoke_passed':True,
                'log':Path(regression_log).relative_to(ROOT).as_posix(),'scope':regression_scope},
            caveat='Software fixtures are NOT trained-model quality, full-hybrid performance, customer acceptance or production evidence'),
        integrity=integrity,artifact_inventory=dict(files=len(manifest['files']),bytes=sum(x['bytes'] for x in manifest['files']),
            manifest_sha256=sha(manifest_path),manifest_self_excluded=True),
        artifact_audit=artifact_audit,
        visual_qa=dict(reviewed=['curves.png','ce_rare_good_curves.png','confusion_matrix_validation.png',
            'visualizations/contact_sheet.png','first canonical Yarn and Foreign class-probability PNGs'],
            observations='Post-test scope headers present; fixed-scale maps and valid padding explicit; contact sheet visibly includes misses, wrong classes and false foreground on Good. No quality-based reselection or artifact retouching.'),
        artifact_directory=directory.relative_to(ROOT).as_posix(),
        canonical_test_evaluated=False,canonical_test_prediction_count=0,canonical_test_quality_metrics=None,
        test_ledger_unchanged=True,real_wanek_evaluated=False,registry_activation=False,fp16_enabled=False,
        release_status='BLOCKED BY DATA / TRAINED CANDIDATE',future_independent_evaluation='NEW untouched Mock holdout or NEW Wanek dataset; current validation is development only',
        phase9_started=False,**FLAGS)
    if report['epochs_completed']!=100 or report['optimizer_steps']!=17200:raise ValueError('Incomplete fixed experiment')
    json_path=ROOT/'docs/training/mock_phase_8_balanced_ce_report.json'
    markdown_path=ROOT/'docs/training/mock_phase_8_balanced_ce_report.md'
    json_new(json_path,report)
    lines=['# MOCK MVP PHASE 8 — Controlled foreground/background-balanced CE','',
        '`post_test_development=true` · `mock_only=true` · `production_eligible=false`','',
        '**POST-TEST DEVELOPMENT EXPERIMENT.** TRAIN/VALIDATION evidence only. Canonical Mock TEST was consumed in Phase 7 and was **NOT re-evaluated by Phase 8**. No new unbiased held-out TEST result; no Wanek/factory/production claim.','',
        '## 1. Kết luận','',report['classification'],'',rationale,'',
        f"Hoàn tất 100/100 epoch, 17.200 cập nhật AdamW. BEST epoch **{result['best_epoch']}**; FINAL epoch **100**. Không early stopping, không search/tuning, không đổi threshold/morphology. STOP chờ review; chưa bắt đầu phase tiếp theo.",'',
        '## 2. Thay đổi duy nhất và cấu hình','',
        'NG: `CE_balanced = 0.5 mean(CE | valid GT1..8) + 0.5 mean(CE | valid GT0)`. Good: `CE_balanced = mean(CE | valid GT0)`, không nhân thêm 0.5.','',
        '`total = 0.5 CE_balanced + 0.5 Dice_loss`. Dice được gọi nguyên bản Phase 4: chỉ GT-present IDs 1..8; loại background; Good graph-connected zero; padding không tham gia loss/metrics; không thưởng lớp vắng mặt Dice=1. NG không có valid background bị fail closed để tránh CE_bg không xác định; đã kiểm tra TRAIN/VAL trước run.','',
        'Chẩn đoán CE_foreground lấy trung bình trên ảnh NG (null nếu không có NG), CE_background trên mọi ảnh; total/CE_balanced/Dice là trung bình theo ảnh, batch=1. Loss Phase 6/8 có reduction khác nhau nên không dùng chênh lệch total loss giữa hai phase như cùng một thước đo chất lượng.','',
        '- Kiến trúc nguyên Phase 6: độc lập ResNet18 ImageNet1K_V1 + U-Net decoder 128/64/32/16/16, final Identity, Conv1×1 16→9 raw logits; 12.461.017 tham số. Không chia sẻ storage với anomaly encoder.',
        '- Khởi tạo MỚI seed42 + ImageNet; decoder/head cùng quy trình Phase 6. Không nạp BEST/FINAL Phase 6 hoặc state Phase 7.',
        '- RGB float32 [0,1], 256 letterbox bilinear/nearest; ImageNet mean/std đúng một lần bên trong model. TRAIN augmentation Phase 2 nguyên bản theo sample/epoch; VAL không augmentation.',
        '- AdamW encoder 3e-5, decoder/head 3e-4, weight decay .01; BN running stats frozen; B1 FP32. Không scheduler/AMP/FP16/TF32, class weights/focal/Tversky/hard mining/boundary loss.',
        '- TRAIN172, VALIDATION38; manifest/split v1 bất biến. TEST không nằm trong data adapter/loader Phase 8. Không Real_Wanek_Data.',
        '- Chọn BEST đúng quy tắc Phase 6: VAL macro FG Dice → FG F1 → total loss thấp hơn; tie giữ epoch đầu. Epoch0 chỉ giám sát, không đủ điều kiện BEST. Dice và F1 tương đương về đại số ở đây.',
        '',f"Manifest SHA256: `{result['configuration']['manifest_sha256']}`",'',f"Split SHA256: `{result['configuration']['split_sha256']}`",'',
        'Cấu hình đầy đủ, optimizer defaults, SHA source code và fingerprint khởi tạo được lưu trong `run_config.json` và báo cáo JSON.','',
        'Kiểm chứng thêm với lịch sử Phase6 bất biến: epoch0 validation metrics/Good/Dice loss khớp chính xác; cả 100 thứ tự TRAIN và class-count GT sau augmentation khớp chính xác, cũng như GT validation. Đây là kiểm soát khởi tạo/dữ liệu, không phải trained-weight equality hay TEST evaluation.','',
        '## 3. Phase 6 BEST74 so với Phase 8 BEST — VALIDATION','',
        '| Metric | Phase 6 | Phase 8 | Delta |','|---|---:|---:|---:|']
    for key,row in compared['aggregate'].items():lines.append(f"| {key} | {fmt(row['phase6'])} | {fmt(row['phase8'])} | {fmt(row['delta'])} |")
    lines+=['','Macro bỏ denominator không xác định theo từng metric; số lớp có precision xác định có thể khác nhau. Xem `macro_defined_class_counts` trong JSON. Pixel accuracy chỉ là chỉ số phụ, không dùng để tuyên bố thành công.','',
        '## 4. So sánh đủ 8 lớp','',
        '| Class | Dice P6→P8 | Recall P6→P8 | Precision P6→P8 | Pred pixels P6→P8 |','|---|---:|---:|---:|---:|']
    for c,name in enumerate(CLASSES[1:],1):
        row=compared['per_class'][name]
        cells=[f"{fmt(row[k]['phase6'])} → {fmt(row[k]['phase8'])}" for k in ('dice','recall','precision','predicted_pixels')]
        lines.append(f"| {c} {name} | "+' | '.join(cells)+' |')
    lines+=['','## 5. BEST và FINAL — toàn bộ foreground metrics','',
        '| Metric | BEST | FINAL100 |','|---|---:|---:|']
    for key in compared['aggregate']:
        lines.append(f"| {key} | {fmt(best['metrics'][key])} | {fmt(final['metrics'][key])} |")
    lines+=['', '| Class | BEST support / pred | BEST P / R | BEST Dice / IoU | FINAL P / R | FINAL Dice / IoU |',
        '|---|---:|---:|---:|---:|---:|']
    for name in CLASSES[1:]:
        a,b=best['metrics']['per_class'][name],final['metrics']['per_class'][name]
        lines.append(f"| {name} | {a['support']} / {a['predicted_pixels']} | {fmt(a['precision'])} / {fmt(a['recall'])} | {fmt(a['dice'])} / {fmt(a['iou'])} | {fmt(b['precision'])} / {fmt(b['recall'])} | {fmt(b['dice'])} / {fmt(b['iou'])} |")
    lines+=['',f"Secondary pixel accuracy BEST={fmt(best['metrics']['pixel_accuracy'])}, FINAL={fmt(final['metrics']['pixel_accuracy'])}. Confusion matrix 9×9 (valid pixels) và per-class background/F1/full counts nằm trong JSON/CSV và hình.",'',
        '## 6. Yarn / Foreign và các trade-off trọng điểm','',
        '| Class / checkpoint | TP | FP | FN | Dice | Recall | P(correct trên GT) | P(bg trên GT) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in (1,3):
        name=CLASSES[c]
        if c==3:
            lines+=['| Class / checkpoint | TP | FP | FN | Dice | Recall | P(correct trên GT) | P(bg trên GT) |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        for label,summary in (('BEST',best),('FINAL',final)):
            row=summary['rare_class_diagnostics'][name]
            lines.append(f"| {name} {label} | {row['tp']} | {row['fp']} | {row['fn']} | {fmt(row['dice'])} | {fmt(row['recall'])} | {fmt(row['mean_gt_probability_correct_class'])} | {fmt(row['mean_background_probability_on_gt'])} |")
        lines+=['',f"{name}: epoch đầu có TP={rare[name]['first_epoch_with_tp']}; có TP tại {rare[name]['epochs_with_tp']}/100 validation epochs. Đây là class coverage, không phải ngưỡng acceptance hay bằng chứng khả năng tổng quát độc lập.",'']
    lines+=['Scratch recall, Hole precision và Texture Dice (không ẩn trade-off):','']
    for c,key in ((6,'recall'),(4,'precision'),(8,'dice')):
        row=compared['per_class'][CLASSES[c]][key]
        lines.append(f"- {CLASSES[c]} {key}: {fmt(row['phase6'])} → {fmt(row['phase8'])}; delta {fmt(row['delta'])}.")
    lines+=['','## 7. Good false foreground','',
        '| Statistic | Phase6 BEST | Phase8 BEST | Delta | Phase8 FINAL |','|---|---:|---:|---:|---:|']
    for key,row in compared['good_false_foreground'].items():
        lines.append(f"| {key} | {fmt(row['phase6'])} | {fmt(row['phase8'])} | {fmt(row['delta'])} | {fmt(final['good_images'][key])} |")
    lines+=['','Fraction dùng valid pixels, raw argmax; không threshold tuning, không morphology. `epochs.jsonl` ghi từng Good sample: valid pixels, FG pixels/fraction, dominant false class và histogram ở mọi epoch; JSON báo cáo chứa BEST/FINAL. Đây không phải false alarms/100m hay SLA factory.','',
        '## 8. Coverage và collapse','',
        f"Số lớp có Recall/Dice>0: Phase6 {baseline['metrics']['collapse']['gt_present_classes_dice_gt0']}/8; BEST Phase8 {best['metrics']['collapse']['gt_present_classes_dice_gt0']}/8; FINAL {final['metrics']['collapse']['gt_present_classes_dice_gt0']}/8. Không đồng nghĩa hồi phục chất lượng đáng tin cậy.",'',
        f"Số epoch theo số lớp có Dice/Recall>0: `{dict(sorted(coverage.items()))}`.",'',
        f"Collapse flags trên 100 epoch: `{dict(flags)}`. Không có flag không đồng nghĩa đủ chất lượng; chỉ có TP ở đủ lớp. BEST dự đoán {best['metrics']['collapse']['foreground_classes_predicted']} lớp foreground; FINAL {final['metrics']['collapse']['foreground_classes_predicted']}.",'',
        '## 9. Curves và visual chọn xác định','',
        f"![Training curves](development/mock_phase_8/{version}/curves.png)",'',
        f"![CE, rare-class probabilities, Good curves](development/mock_phase_8/{version}/ce_rare_good_curves.png)",'',
        f"![BEST validation confusion](development/mock_phase_8/{version}/confusion_matrix_validation.png)",'',
        f"[Contact sheet](development/mock_phase_8/{version}/visualizations/contact_sheet.png)",'',
        'Chọn sample_id đầu tiên theo thứ tự canonical cho từng GT-supported FG class; 3 Good đầu; 3 mẫu đầu có bất kỳ pixel mismatch (không xếp hạng đẹp/xấu); deduplicate. Ghi input, GT, raw argmax, overlay, error, valid mask, GT-class Pmap và sum P1..8; NPZ xác suất chứa flag post-test. PNG chứa metadata `post_test_development=true`; maps scale cố định 0..1, padding không tính.','',
        f"Đã chọn {len(result['visualizations']['selected_sample_ids'])} mẫu. Danh sách, roles và full probability maps xem `visualizations/representative_examples.json`.",'',
        'Đã kiểm tra trực quan curves, confusion, contact sheet và Pmap của Yarn/Foreign canonical đầu tiên: có miss, sai lớp và foreground giả trên Good; giữ nguyên mọi ví dụ, không chọn lại theo chất lượng. Audit 148 artifact xác nhận SHA/flag post-test, toàn bộ epoch chỉ TRAIN/VALIDATION, 11 visual samples thuộc VALIDATION, checkpoint metadata/finite state hợp lệ mà không inference TEST.','',
        '## 10. Tài nguyên, fail-closed và kiểm thử phần mềm','',
        f"GPU: {result['environment']['gpu']}; torch {result['environment']['torch']}; torchvision {result['environment']['torchvision']}; CUDA runtime {result['environment']['cuda_runtime']}. B1 FP32, không suy diễn B2/B4.",'',
        f"Thời gian TRAIN+VAL có instrumentation/checkpoint: {result['training_validation_duration_seconds']:.2f}s; mean recorded epoch {result['mean_epoch_seconds']:.2f}s. Không phải full-hybrid factory latency/throughput.",'',
        '| PyTorch CUDA allocator | Bytes | MiB |','|---|---:|---:|']
    for key in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'):
        value=result['training_vram'][key];lines.append(f"| {key} | {value} | {value/1024**2:.3f} |")
    lines+=['',f"Cleanup về warm allocated baseline: {result['cleanup_to_warm_baseline']}. Đây là PyTorch allocator, không phải tổng VRAM toàn máy.",'',
        '- Trước update kiểm tra finite logits/loss/gradients, GT/valid/norm, partition ID, SHA manifest/split/source và BN running stats. Không fallback khi lỗi.',
        '- Dedicated trước full run: **40 passed, 35.36s**, CPU + eager CUDA actual loader. Tests là kiểm chứng phần mềm, không phải chất lượng model.',
        f"- Full regression sau training: **{passed} passed**, {warnings or 0} warning(s), {seconds}s; frontend build + API/anomaly/FAISS smoke PASS.",
        '- Warning nếu có: FAISS dùng private NumPy deprecated API; không đổi dependency để che warning.',
        f'- Phạm vi regression: {regression_scope}',
        '', '## 11. Integrity và governance','',
        f"{integrity['protected_count']} file cũ được bảo vệ; {integrity['preexisting_python_count']} Python baseline; không thay đổi file được bảo vệ. Pip check cả .venv/.venv-gpu/.venv-tensorrt PASS; dependency/RECORD fingerprint giữ nguyên.",'',
        '- Phase6/Phase7 artifacts và ledger TEST bất biến; không nạp trained baseline để khởi tạo; không đăng ký/promote model; hai fabric INACTIVE, active_reference=null.',
        '- Không đổi anomaly/FAISS/runtime/API/threshold/reference; không TensorRT export; FP16 vẫn REJECTED, không fallback; không dùng Real_Wanek_Data.',
        '- Production release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**. Checkpoint này là Mock research post-test, không phải candidate production; metric acceptance production vẫn null.',
        '- TRAIN/VAL/test là split Mock development; VAL và TEST mỗi partition chỉ có một connected lineage component. Không dùng chúng để khẳng định production-generalization hoặc statistical significance từ một run.',
        '',f"Artifact SHA manifest: `{sha(manifest_path)}`. {len(manifest['files'])} file được kê + manifest tự loại trừ checksum để tránh đệ quy; JSON báo cáo hash manifest riêng.",'',
        '## 12. Bước tiếp theo — chưa được triển khai','',
        'Chờ người dùng review kết quả và trade-off. Nếu cần đánh giá cuối độc lập, phải có Mock holdout mới chưa từng đụng tới hoặc dataset Wanek mới phù hợp câu hỏi nghiên cứu; không tái sử dụng canonical TEST hoặc historical/postmortem thành fresh locked test. Không tự động bắt đầu phase sau.','',
        '```','============================================================','MOCK MVP PHASE 8 COMPLETE','STATUS: WAITING FOR USER REVIEW','',
        'POST-TEST DEVELOPMENT EXPERIMENT','CANONICAL MOCK TEST WAS NOT RE-EVALUATED','NO PRODUCTION CLAIMS','============================================================','```','']
    with markdown_path.open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines))
    print(json.dumps(dict(markdown=str(markdown_path),json=str(json_path),classification=report['classification'],**FLAGS)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True);parser.add_argument('--classification',type=int,choices=range(5),required=True)
    parser.add_argument('--rationale',required=True);parser.add_argument('--integrity',required=True)
    parser.add_argument('--regression-log',required=True);parser.add_argument('--regression-scope',required=True)
    args=parser.parse_args();create(args.version,args.classification,args.rationale,args.integrity,args.regression_log,args.regression_scope)
