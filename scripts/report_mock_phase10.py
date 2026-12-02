"""Evidence-only three-seed Phase10 report. No training, inference, seed selection or TEST."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_multiseed512 import FLAGS,CLASSIFICATIONS,AGGREGATES,PER_CLASS,summarize
from backend.app.ai.mock_mvp_training import CLASSES
from scripts.run_mock_multiseed512 import BASELINE,DEV
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new


def fmt(v):return 'null' if v is None else (str(v) if type(v) is int else f'{v:.9f}')


def table_rows(stats):
    values=[fmt(v) for v in stats['individual']]
    return values+[fmt(stats[k]) for k in ('mean','std','minimum','maximum')]+[str(stats['n_defined'])]


def trajectory(history):
    """Zero-TP recurrence after first recovery, not initial unlearned epochs or acceptance."""
    rows=[r for r in history if r['epoch']>0];rare={}
    for name in (CLASSES[1],CLASSES[3]):
        positive=[r['epoch'] for r in rows if r['validation']['metrics']['per_class'][name]['tp']>0]
        first=min(positive) if positive else None
        rare[name]=dict(first_epoch_with_tp=first,epochs_with_tp=len(positive),never_recovered=first is None,
            zero_tp_after_first_recovery=[r['epoch'] for r in rows if first is not None and r['epoch']>first
                and r['validation']['metrics']['per_class'][name]['tp']==0])
    return dict(rare_classes=rare,coverage8_epochs=sum(r['validation']['metrics']['collapse']['gt_present_classes_dice_gt0']==8 for r in rows),
        epoch_count=len(rows),caution='TP>0/coverage8 are descriptive, not acceptance. Initial zeros are not post-recovery collapse.')


def create(version,classification,rationale,integrity_path,artifact_path,regression_path):
    if not rationale.strip():raise ValueError('Manual evidence-based interpretation required, no automatic thresholds')
    directory=DEV/version;integrity=json.loads(Path(integrity_path).read_text(encoding='utf-8'))
    artifact=json.loads(Path(artifact_path).read_text(encoding='utf-8'))
    status=json.loads((ROOT/'docs/training/development/mock_phase_10_jobs'/version/'status.json').read_text(encoding='utf-8'))
    log=Path(regression_path).read_text(encoding='utf-8');match=re.findall(r'(\d+) passed(?:, (\d+) warnings?)? in ([\d.]+)s',log)
    if not integrity['passed'] or not artifact['passed'] or not match or 'SMOKE COMPLETE:' not in log or status.get('regression_returncode')!=0:
        raise ValueError('Actual completed runs/full regression/integrity required')
    reference=json.loads((BASELINE/'result.json').read_text(encoding='utf-8'))
    runs=[dict(seed=42,best_epoch=reference['best_epoch'],final_epoch=100,best=reference['best'],final=reference['final'],
        evidence='IMMUTABLE Phase9; NOT rerun',path=BASELINE.relative_to(ROOT).as_posix(),source_sha256=sha(BASELINE/'result.json'))]
    for seed in (1337,2026):
        r=json.loads((directory/f'seed{seed}/result.json').read_text(encoding='utf-8'))
        if r['seed']!=seed or r['epochs_completed']!=100 or r['optimizer_steps']!=17200:raise ValueError('Incomplete independent replication')
        runs.append(dict(seed=seed,best_epoch=r['best_epoch'],final_epoch=100,best=r['best'],final=r['final'],
            evidence='NEW fresh independent replication',path=(directory/f'seed{seed}').relative_to(ROOT).as_posix(),
            source_sha256=sha(directory/f'seed{seed}/result.json'),configuration=r['configuration'],environment=r['environment'],
            training_validation_duration_seconds=r['training_validation_duration_seconds'],training_vram=r['training_vram'],
            cleanup_to_warm_baseline=r['cleanup_to_warm_baseline']))
    for row in runs:
        history=[json.loads(s) for s in (ROOT/row['path']/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
        row['trajectory']=trajectory(history)
    summary=summarize(runs);passed,warnings,seconds=match[-1]
    audit_dir=ROOT/'docs/training/development/mock_phase_10_audit'
    dedicated_path=audit_dir/f'{version}_dedicated_tests.txt'
    dedicated_match=re.findall(r'(\d+) passed in ([\d.]+)s',dedicated_path.read_text(encoding='utf-8'))
    if not dedicated_match or any(row['configuration']['dedicated_test_log_sha256']!=sha(dedicated_path) for row in runs[1:]):
        raise ValueError('Actual dedicated test evidence must match BOTH new runs')
    dedicated_count,dedicated_seconds=dedicated_match[-1]
    restart_path=audit_dir/f'{version}_restart.json'
    restart=json.loads(restart_path.read_text(encoding='utf-8')) if restart_path.is_file() else None
    report=dict(phase='MOCK MVP PHASE10',status='COMPLETE; WAITING FOR USER REVIEW',generated_utc=datetime.now(timezone.utc).isoformat(),
        classification=CLASSIFICATIONS[classification],classification_rationale=rationale,
        development_baseline='Approved Phase9 512 configuration; replication ONLY, not an improvement experiment or production baseline',
        version=version,seeds=runs,three_seed_summary=summary,
        statistical_limit='Three observed seeds on one canonical Mock validation set; population descriptive SD ddof0, undefined/null skipped explicitly with counts; no CI, significance or acceptance thresholds.',
        seed_policy='Seed changes initialization, data-order and augmentation randomness ONLY. ImageNet pretrained encoder values fixed; fresh independent decoder/head. VAL tensors unchanged.',
        historical_software_test_policy='Approved old loader/preprocessing/untrained TEST contracts only; NO Phase10 trained weights/TEST inference or quality/tuning/selection.',
        dedicated_tests_before_training=dict(passed=int(dedicated_count),duration_seconds=float(dedicated_seconds),cpu_and_actual_eager_cuda_fp32=True),
        rerun_provenance=restart,
        full_regression=dict(passed=int(passed),warnings=int(warnings or 0),duration_seconds=float(seconds),frontend_build=True,api_anomaly_faiss_smoke=True),
        integrity=integrity,artifact_audit=artifact,seed42_rerun=False,best_seed_selected=False,
        canonical_test_reevaluated=False,phase10_test_prediction_count=0,phase10_test_quality_metrics=None,real_wanek_used=False,
        production_release_status='BLOCKED BY DATA / TRAINED CANDIDATE',fp16_enabled=False,phase11_started=False,**FLAGS)
    json_new(ROOT/'docs/training/mock_phase_10_multiseed512_report.json',report)
    lines=['# MOCK MVP PHASE 10 — 512 multi-seed stability replication','',
        '`post_test_development=true` · `mock_only=true` · `production_eligible=false`','',
        '**POST-TEST DEVELOPMENT.** Canonical TEST consumed ở Phase7 và không được đánh giá lại. Chỉ TRAIN172 / VALIDATION38; không Real_Wanek. Không phải unbiased holdout/production evidence.','',
        '## 1. Kết luận','',report['classification'],'',rationale,'',
        'Phase9 seed42 được nhận làm **Mock DEVELOPMENT baseline về cấu hình**, không phải production candidate. Không chọn seed có score cao nhất làm “the model”. Tất cả ba seed là bằng chứng, kể cả seed xấu. Phase11 chưa bắt đầu.','',
        '## 2. Cấu hình đóng băng và seed policy','',
        ('Lần chạy lại theo yêu cầu người dùng: run cũ bị ngắt, giữ nguyên mọi artifact/log/checkpoint và không tính run dở dang là seed độc lập thứ tư. Hai seed mới bắt đầu fresh epoch0, không resume. Chi tiết trong JSON rerun_provenance.' if restart else 'Không có rerun tự động; tất cả seed là bằng chứng.'),'',
        'Whole-image512, isotropic letterbox512×384+pad64; image bilinear/mask nearest; RGBfloat32[0,1], ImageNet normalization đúng một lần trong model; valid_pixels loại padding khỏi loss/metrics. Không patch/tile/crop/sliding window/multi-scale.','',
        'ResNet18 ImageNet1K_V1 độc lập anomaly encoder; decoder128/64/32/16/16 final Identity, Conv1×1 16→9 raw logits; 12.461.017 tham số. Không sửa source Phase6–9.','',
        '.5 unweighted mean CE trên valid pixels + .5 GT-present FG Dice1..8; BG excluded, Good Dice graph-connected0; không class weights/balanced CE/focal/Tversky. AdamW encoder3e-5, decoder/head3e-4, wd.01; B1 FP32; BN running stats frozen; không scheduler/AMP/FP16/TF32. Đúng100 epoch/seed, không early stopping hoặc search.','',
        'Seed1337/2026 được áp dụng vào fresh decoder/head và Python/NumPy/Torch CPU/CUDA RNG, TRAIN shuffle/augmentation. Encoder pretrained giữ cùng ImageNet weights. Cùng augmentation distributions/config như Phase9, chỉ seed thay đổi; tensor VALIDATION không đổi. Không warm-start từ Phase9/6/8 hoặc seed khác. Seed42 chỉ dùng evidence đã có, không chạy lại training/evaluation.','',
        'BEST chọn độc lập trong mỗi run theo VAL macro FG Dice→FG F1→lower loss; tie giữ epoch đầu. Epoch0 monitoring only. Không dùng TEST/visual/Good thresholds hoặc chọn seed để thay rule.','',
        '## 3. Kết quả riêng từng seed','',
        '| Seed | Evidence | BEST epoch | FINAL epoch | BEST Dice | FINAL Dice | BEST IoU | BEST micro Dice |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in runs:
        lines.append(f"| {row['seed']} | {row['evidence']} | {row['best_epoch']} | 100 | {fmt(row['best']['metrics']['macro_foreground_dice'])} | {fmt(row['final']['metrics']['macro_foreground_dice'])} | {fmt(row['best']['metrics']['macro_foreground_iou'])} | {fmt(row['best']['metrics']['micro_foreground_dice'])} |")
    lines+=['','## 4. Ba seed — aggregate mean/std/min/max','',
        'SD là **population descriptive SD, ddof0** trên các quan sát đã có, không phải confidence interval hoặc kiểm định ý nghĩa thống kê. Null/undefined không thay bằng0; n_defined được ghi. Chỉ ba run trên cùng validation set: không suy ra ổn định toàn bộ phân phối seed hoặc generalization.','']
    header=['| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n_defined |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind in ('best','final'):
        lines+=['### '+kind.upper(),'']+header
        for key,value in summary[kind]['aggregate'].items():lines.append('| '+key+' | '+' | '.join(table_rows(value))+' |')
        lines+=['']
    lines+=['## 5. Per-class stability — đầy đủ, không chọn lớp tốt','',
        'BEST và FINAL đều có P/R/F1/Dice/IoU/TP/FP/FN/support/predicted pixels. Tất cả seed dùng cùng native512 valid raster; không so raw counts với raster256.','']
    for kind in ('best','final'):
        lines+=['### '+kind.upper(),'']+header
        for name,metrics in summary[kind]['per_class'].items():
            for key,value in metrics.items():lines.append('| '+name+' / '+key+' | '+' | '.join(table_rows(value))+' |')
        lines+=['']
    lines+=['## 6. Yarn/Foreign và class coverage','',
        'Phase9 seed42 reference: Yarn Dice.577648766/Recall.618012422/Precision.542234332; Foreign Dice.401124649/Recall.338607595/Precision.491954023. Không yêu cầu exact equality, không đặt production acceptance thresholds. TP>0/Dice>0 chỉ là coverage, không chứng minh chất lượng đủ dùng.','',
        '| Seed/checkpoint | GT-supported | Recall>0 | Dice>0 | Rare classes zero |','|---|---:|---:|---:|---|']
    for kind in ('best','final'):
        for row,cov in zip(runs,summary[kind]['coverage_per_seed']):
            lines.append(f"| {row['seed']} / {kind} | {cov['gt_supported']} | {cov['recall_gt0']} | {cov['dice_gt0']} | {', '.join(cov['rare_collapsed_to_zero']) or 'none'} |")
    lines+=['','### Zero-TP recurrence trong quá trình training','',
        'Phân biệt các epoch đầu chưa học được lớp với việc quay lại zero TP SAU khi đã có TP. Đây chỉ là mô tả trajectory, không đổi checkpoint selection hoặc acceptance criteria.','',
        '| Seed/class | First TP epoch | Epochs with TP /100 | Later epochs with zero TP |','|---|---:|---:|---|']
    for row in runs:
        for name,value in row['trajectory']['rare_classes'].items():
            lines.append(f"| {row['seed']} / {name} | {value['first_epoch_with_tp']} | {value['epochs_with_tp']} | {value['zero_tp_after_first_recovery'] if value['zero_tp_after_first_recovery'] else ('never recovered' if value['never_recovered'] else 'none')} |")
    lines+=['','## 7. Good-image stability','',
        'Raw argmax valid-pixel foreground fractions, không threshold/morphology cleanup; không đổi sang alarms/100m/SLA. Per-image 15 Good và dominant predicted class đầy đủ trong JSON/epochs cho từng seed.','']
    for kind in ('best','final'):
        lines+=['### '+kind.upper(),'']+header
        for key,value in summary[kind]['good_foreground_fraction'].items():lines.append('| '+key+' | '+' | '.join(table_rows(value))+' |')
        lines+=['']
    lines+=['## 8. Resources và artifacts','',
        'Hai run mới tuần tự trên RTX3050, không giữ hai model CUDA đồng thời. 100 epoch / 17.200 optimizer updates cho mỗi seed; seed42 historical không chạy lại. Memory là allocator của từng process, không suy diễn B2/B4 hoặc factory pipeline throughput.','',
        '| New seed | TRAIN+VAL seconds | Peak allocated MiB | Peak reserved MiB | Cleanup to warm baseline |','|---|---:|---:|---:|---|']
    for row in runs[1:]:
        m=row['training_vram'];lines.append(f"| {row['seed']} | {fmt(row['training_validation_duration_seconds'])} | {m['peak_allocated_bytes']/1024**2:.3f} | {m['peak_reserved_bytes']/1024**2:.3f} | {row['cleanup_to_warm_baseline']} |")
    lines+=['']
    for row in runs:
        relative=Path(row['path']).relative_to('docs/training').as_posix()
        lines+=[f"- Seed{row['seed']}: [curves]({relative}/curves.png), [confusion]({relative}/confusion_matrix_validation.png), [per-class CSV]({relative}/per_class_metrics.csv), [contact sheet]({relative}/visualizations/contact_sheet.png)."]
    lines+=['','Run configs, environment, every epoch TRAIN/VAL, BEST/FINAL/recovery states và SHA256 manifest được giữ riêng từng seed; mọi checkpoint mock_only/post_test_development, production_eligible=false. Không register/activate.','',
        '## 9. Software và integrity','',
        f"Dedicated tests trước training:{dedicated_count} PASS/{dedicated_seconds}s, gồm actual CPU training/38-VAL/save-load và eagerCUDA FP32 B1. AST test chứng minh epoch body nguyên Phase9, chỉ loader-seed guard đổi. Full historical regression sau CẢ HAI run: **{passed} PASS**, {warnings or 0} warning(s),{seconds}s; frontend build/API/anomaly/FAISS smoke PASS.",'',
        report['historical_software_test_policy'],'',
        f"{integrity['protected_count']} protected files và {integrity['preexisting_python_count']} Python baseline không thay đổi, gồm Phase6–9/seed42 và ledger TEST. .venv/.venv-gpu/.venv-tensorrt pip check PASS, dependency/RECORD fingerprints không đổi. Artifact audits/selection replay/GT native512/partition membership/finite checkpoint states PASS.",'',
        'Hai fabric vẫn INACTIVE, active_reference=null. Registry/FAISS/anomaly/model artifacts production/thresholds/API behavior không đổi. FP16 vẫn REJECTED không fallback. Acceptance production metrics chưa có vẫn null; release **BLOCKED BY DATA / TRAINED CANDIDATE**.','',
        '## 10. Giới hạn và trạng thái khoa học','',
        'Canonical Mock TEST đã consumed ở Phase7; KHÔNG đánh giá bất kỳ Phase10 checkpoint nào trên TEST. Không chọn best-of-three rồi báo TEST quality. Không Real_Wanek. VAL và historical TEST mỗi partition chỉ một connected lineage component: đây là kiểm tra seed stability trên Mock, không phải production-generalization evidence.','',
        'Unbiased final evidence cần holdout mới untouched hoặc incoming Wanek phù hợp, real labels/provenance và owner-approved criteria/manual approval. Không tái dùng historical/postmortem/test cũ làm fresh locked test. Không tự đặt ngưỡng production từ ba seed. Không improvement mới hoặc Phase11.','',
        '```','============================================================','MOCK MVP PHASE 10 COMPLETE','STATUS: WAITING FOR USER REVIEW','',
        '512 CONFIGURATION REPLICATION ONLY','CANONICAL MOCK TEST WAS NOT RE-EVALUATED','NO NEW MODEL IMPROVEMENT WAS INTRODUCED','============================================================','```','']
    with (ROOT/'docs/training/mock_phase_10_multiseed512_report.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines))
    print(json.dumps(dict(reports_created=True,classification=report['classification'],**FLAGS)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True);parser.add_argument('--classification',type=int,choices=range(4),required=True)
    parser.add_argument('--rationale',required=True);parser.add_argument('--integrity',required=True);parser.add_argument('--artifacts',required=True);parser.add_argument('--regression-log',required=True)
    args=parser.parse_args();create(args.version,args.classification,args.rationale,args.integrity,args.artifacts,args.regression_log)
