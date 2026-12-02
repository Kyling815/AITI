"""Honest TEST-free closure fallback. No old TEST-touching regression is executed.

Reporting-only artifact, created AFTER the frozen experiments. Never modifies their
learning code/protocol/checkpoints. Full historical regression remains NOT RUN.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from backend.app.ai import mock_research_benchmark as b
from backend.app.ai.mock_multiseed512 import statistics
from scripts.run_mock_phase11 import A,B,C,DEV,P10,protocol,status
from scripts.report_mock_phase11 import CLASSIFICATIONS,METRICS
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new


def fmt(v):return 'N/A' if v is None else str(v) if type(v) is int else f'{v:.9f}'
def ms(v):return fmt(v['mean'])+' ± '+fmt(v['std'])


def summarize(rows,key):return {k:statistics([r[key][k] for r in rows]) for k in METRICS}


def stats_table(lines,label,stats):
    lines.extend(['','### '+label,'','| Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max | n defined |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name,s in stats.items():lines.append('| '+name+' | '+' | '.join(fmt(v) for v in s['individual'])+' | '+' | '.join(fmt(s[k]) for k in ('mean','std','minimum','maximum','n_defined'))+' |')


def finalize(classification,rationale):
    p=protocol();old=json.loads(P10.read_text(encoding='utf-8'));frozen=old['three_seed_summary']['best']
    a=json.loads((A/'result.json').read_text(encoding='utf-8'))
    bs=[json.loads((B/f'seed{s}/result.json').read_text(encoding='utf-8')) for s in b.SEEDS]
    pr=json.loads((C/'proposed_validation_inference/result.json').read_text(encoding='utf-8'))
    integrity=json.loads((C/'closure_integrity.json').read_text(encoding='utf-8'));artifact=json.loads((C/'artifact_audit.json').read_text(encoding='utf-8'))
    testlog=ROOT/p['dedicated_tests']['path'];dedicated=re.findall(r'(\d+) passed in ([\d.]+)s',testlog.read_text(encoding='utf-8'))
    smoke=(C/'runtime_smoke.log').read_text(encoding='utf-8')
    if not integrity['passed'] or not artifact['passed'] or not dedicated or 'SMOKE COMPLETE:' not in smoke or 'built in' not in smoke:raise ValueError('Actual tests/smoke/artifact/integrity required')
    if [r['seed'] for r in bs]!=list(b.SEEDS) or [r['seed'] for r in pr['seeds']]!=list(b.SEEDS) or not rationale.strip():raise ValueError('All seeds/manual judgment required')
    bm={k:summarize([r['metrics'] for r in bs],k) for k in ('pixel_binary','image_binary')}
    pm={k:summarize(pr['seeds'],k) for k in ('pixel_binary','image_binary')}
    verification=dict(scope='TEST-FREE SCOPED SOFTWARE VERIFICATION, NOT FULL HISTORICAL REGRESSION',
        dedicated=dict(passed=int(dedicated[-1][0]),seconds=float(dedicated[-1][1]),log_sha256=sha(testlog),cpu_actual_loader_and_eager_cuda=True),
        frontend_build_pass=True,api_anomaly_faiss_synthetic_smoke_pass=True,runtime_smoke_log_sha256=sha(C/'runtime_smoke.log'),
        full_historical_regression=dict(status='NOT RUN: pending explicit confirmation of old canonical-TEST software-contract exception for Phase11',passed=None),
        note='Conservative interpretation of latest absolute TEST prohibition. No historical TEST-touching tests are silently counted as passed. Phase10 full regression is historical, NOT new Phase11 evidence.')
    report=dict(phase='MOCK MVP PHASE11',status='RESEARCH BENCHMARK COMPLETE; WAITING FOR USER REVIEW; SOFTWARE VERIFICATION SCOPED',
        generated_utc=datetime.now(timezone.utc).isoformat(),classification=CLASSIFICATIONS[classification],classification_rationale=rationale,
        protocol=p,protocol_sha256=sha(C/'protocol.json'),proposed_frozen_three_seed_best=frozen,
        proposed_additional_validation_inference=pr,baseline_2023=a,baseline_2021_seeds=bs,
        compatible_binary_summary=dict(baseline_2021=bm,proposed=pm),software_verification=verification,integrity=integrity,artifact_audit=artifact,
        statistics='Arithmetic mean, descriptive population SD ddof0/min/max/individuals; null skipped explicitly, not replaced by zero. No confidence interval/significance.',
        canonical_test_used=False,real_wanek_used=False,fp16_enabled=False,tensorrt_exported=False,phase12_started=False,production_metrics=None,
        production_release_status='BLOCKED BY DATA / TRAINED CANDIDATE',**b.FLAGS)
    lines=['# MOCK MVP PHASE 11 — Same-data research baseline benchmark','',
        '`POST-TEST DEVELOPMENT` · `mock_only=true` · `production_eligible=false`','',
        '## 1. Research question, conclusion and verification scope','',
        'Proposed whole-image512 có detection/localization tốt và đầy đủ hơn hai baseline nghiên cứu trên cùng Mock_Data không? Đây là comparison, KHÔNG optimization.','',
        report['classification'],'',rationale,'',
        '**Software verification có giới hạn:** '+verification['scope']+'. '+
        f"Dedicated tests **{verification['dedicated']['passed']} PASS** ({verification['dedicated']['seconds']}s), frontend build/API/anomaly/FAISS synthetic smoke PASS, artifact/integrity audits PASS. "
        '**Full historical regression CHƯA CHẠY**: chưa có xác nhận tiếp tục ngoại lệ cho test cũ có thể đọc canonical TEST. Không lấy 2.664 PASS Phase10 làm evidence mới của Phase11.','',
        'Phase10 classification B được giữ nguyên. Phase9/10 whole512 là **MOCK RESEARCH DEVELOPMENT BASELINE**, không phải production candidate; không chọn seed42/best-of-three đại diện.','',
        '## 2. Baseline definitions and exact-vs-inspired status','',
        '**2023_PAPER_INSPIRED_BASELINE — NOT EXACT.** Normal-only motif template reference. '
        '[Koulali & Eskil, 2023](https://arxiv.org/html/2312.00224v1), §§3–4: ACF-based periodicity, defect-free feature discovery và Manhattan anomaly scoring. '
        'Paper dùng training-normal response để lấy threshold; local implementation giữ nguyên nguyên tắc TRAIN-only nhưng không tái tạo đầy đủ thuật toán.','',
        'Adaptations được đóng băng trước fit: tất cả95 TRAIN Good theo fabric; grayscale histogram equalization/per-image z-score; '
        'median ACF peak spacing từng axis, max TRAIN axis medians, odd kernel5–31/fallback15;32 candidate/image trên stride4; canonical order deterministic; '
        'cosine `(cos+1)/2` threshold.7, supporter running mean, tối đa256 filters (cap hits ghi JSON). '
        'Nearest mean-L1, reflect context, bilinear dense valid raster; KHÔNG gọi score là probability; không Gaussian/2D maximum entropy. '
        'Per-fabric threshold=max dense score của95 TRAIN Good, strict `>`; self-reference optimism và sensitivity với outlier cần được thừa nhận.','',
        '**2021_PAPER_INSPIRED_DCNN_SVM_BASELINE — NOT EXACT.** '
        '[Biradar et al., 2021, publisher](https://link.springer.com/article/10.3103/S1060992X21030024) xác nhận three-layer DCNN/patch representation. '
        'Full text không có quyền truy cập; 6/36/216 maps + linear SVM lấy từ deep-research-report.md đã cung cấp, không khẳng định independently verified exact architecture.','',
        'Compatibility choices cố định trước fit: grayscale[0,1],32×32 nonoverlap patches; Conv3×3 same→ReLU→MaxPool2 ba tầng6/36/216; feature3456. '
        'CNN binary head học unweighted CE, FINAL30 epochs/Adam lr.001/B64, không augmentation/scheduler/AMP. '
        'TRAIN pool996 patches:498 positive (any GT foreground) +498 negatives theo SHA-order, mọi172 ảnh đóng góp; cùng pool ở3 seed. '
        'TRAIN-only StandardScaler→LinearSVC C1/dual=false/tol1e-4/max_iter10000; threshold0, không calibration/search. '
        'Patch margin lặp32×32 tạo coarse binary mask, KHÔNG pixel-trained segmentation hoặc 8-class taxonomy. '
        'Các lựa chọn này là fixed compatibility/computation budget, không phải optimum và không tuyên bố training-budget parity với proposed100 epochs.','',
        '## 3. Data, thresholds, seeds and proposed inference approval','',
        'Immutable manifest/split v1: TRAIN172=95 Good+77 NG; VALIDATION38=15 Good+23 NG. Không resplit/sửa masks/ảnh, không Real_Wanek, không canonical TEST model input. '
        'Cùng RGB512 isotropic letterbox512×384+pad64. Baselines bỏ padding khi trích patches/metrics; proposed giữ valid_pixels. '
        'A không đọc NG để fit; B chỉ fit TRAIN/labels, scaler cũng TRAIN-only. VAL chỉ để comparison, không chọn lại tham số/threshold/seed.','',
        'A deterministic, không giả ba replications; B giữ cả seeds42/1337/2026. Proposed không retrain: frozen BEST epochs100/100/99. '
        'Người dùng duyệt một inference-only pass/seed/VALIDATION38 để bổ sung image-level metrics. '
        'Raw9-class argmax, normalization ImageNet đúng một lần; không backward/optimizer, không threshold tuning/checkpoint reselection. '
        'Full pixel confusion khớp chính xác frozen metrics, state không đổi; binary pixel metrics chỉ là collapse của cùng frozen matrix.','',
        '**Rule khai báo trước inference:** '+b.IMAGE_RULE,'',
        'Exact IDs/hashes/configs/preprocessing/threshold policy trong [protocol](development/mock_phase_11/comparison/protocol.json); '
        'candidate positions, TRAIN patch indices, calibrations và resource measurements trong các directory baseline.','',
        '## 4. Primary comparison — incompatible macro metrics are N/A','',
        'Mean ± descriptive population SD(ddof0), không CI/significance. Foreground Recall dưới đây là binary any-defect; Macro8 là 8-class segmentation.','',
        '| Method | Training type | Output type | Input resolution | Supervision | Macro Dice8 | Macro IoU8 | Binary FG recall | Image F1 | Per-class output | Notes |',
        '|---|---|---|---|---|---:|---:|---:|---:|---|---|',
        f"|2023-inspired|normal-only deterministic|anomaly score/binary raster|whole512; motif17/stride4|95 Good|N/A|N/A|{fmt(a['metrics']['pixel_binary']['recall'])}|{fmt(a['metrics']['image_binary']['f1'])}|N/A|TRAIN-max conservative|",
        f"|2021-inspired DCNN+SVM|supervised,3 seeds|binary patch/coarse raster|whole512; patches32|TRAIN binary labels|N/A|N/A|{ms(bm['pixel_binary']['recall'])}|{ms(bm['image_binary']['f1'])}|N/A|fixed FINAL30|",
        f"|Proposed512 ResNet18-U-Net|frozen supervised,3 seeds|raw9-class pixel segmentation|whole512|TRAIN8-class masks|{ms(frozen['aggregate']['macro_foreground_dice'])}|{ms(frozen['aggregate']['macro_foreground_iou'])}|{ms(pm['pixel_binary']['recall'])}|{ms(pm['image_binary']['f1'])}|8 foreground classes|no retrain/no seed selection|",'',
        '## 5. Proposed headline — all3 frozen BEST, mean/SD/min/max','']
    stats_table(lines,'Proposed macro/micro metrics (multiclass)',frozen['aggregate'])
    lines+=['','Multiclass micro Dice phạt nhầm giữa các defect classes. Binary any-defect dưới đây tính các foreground-to-foreground confusions là TP; không trộn hai định nghĩa.','',
        '## 6. Compatible binary same-data comparison','',
        '| Method/seed | Dice | IoU | Precision | Recall | F1 | TP | FP | FN | TN |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,m in [('A deterministic',a['metrics']['pixel_binary'])]+[(f"B seed{r['seed']}",r['metrics']['pixel_binary']) for r in bs]+[(f"proposed seed{r['seed']}",r['pixel_binary']) for r in pr['seeds']]:
        lines.append('| '+label+' | '+' | '.join(fmt(m[k]) for k in ('dice','iou','precision','recall','f1','tp','fp','fn','tn'))+' |')
    stats_table(lines,'B binary pixels',bm['pixel_binary']);stats_table(lines,'Proposed binary pixels',pm['pixel_binary'])
    lines+=['','## 7. Image-level decisions — full38 validation images','',
        '| Method/seed | Precision | Recall | F1 | TP | FP | FN | TN |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,m in [('A deterministic',a['metrics']['image_binary'])]+[(f"B seed{r['seed']}",r['metrics']['image_binary']) for r in bs]+[(f"proposed seed{r['seed']}",r['image_binary']) for r in pr['seeds']]:
        lines.append('| '+label+' | '+' | '.join(fmt(m[k]) for k in ('precision','recall','f1','tp','fp','fn','tn'))+' |')
    stats_table(lines,'B image-level',bm['image_binary']);stats_table(lines,'Proposed image-level',pm['image_binary'])
    lines+=['','## 8. All8-class proposed analysis — no fabricated baseline classes','']
    for name,values in frozen['per_class'].items():stats_table(lines,name,values)
    lines+=['','Yarn/Foreign recovery vẫn có8/8 coverage nhưng seed-sensitive; Scratch/Stain còn underkill. '
        'Hole/Missing/Crease có precision/recall trade-offs; Texture có Dice cao hơn các lớp khó trong ba run này. '
        '8/8 coverage không chứng minh mọi ảnh/defect đều được phát hiện. A có binary localization, B coarse localization; proposed thêm taxonomy và multiclass pixel segmentation, không phải phương pháp duy nhất có localization.','',
        '## 9. Paper results vs local results — separate evidence','',
        '| Method | Paper-reported result | Our inspired baseline on Mock_Data |','|---|---|---|',
        f"|2023|Patterned Fabrics Box pixel F1.60; Star F1.77, Tables1–2|binary pixel F1 {fmt(a['metrics']['pixel_binary']['f1'])}; different data/implementation|",
        f"|2021|In-house accuracy98.33%/90.39%; TILDA99.06%, publisher abstract|binary pixel F1 {ms(bm['pixel_binary']['f1'])}; image F1 {ms(bm['image_binary']['f1'])}; NOT paper accuracy|",'',
        'Không so raw percentages khác dataset để tuyên bố superiority. Kết luận chỉ nói về các implementation cục bộ này trên cùng VALIDATION38 và metric tương thích.','',
        '## 10. Compute/resource observations — not production benchmarks','',
        '| Method/seed | Parameters | Fit/train seconds | Evaluation/features seconds | Peak allocated MiB | Peak reserved MiB |','|---|---|---|---|---:|---:|',
        f"|A deterministic|0 gradient-trained; {sum(v['stored_reference_scalar_count'] for v in a['reference_details'].values())} reference scalars|fit+TRAIN I/O {a['fit_seconds']:.3f}; calibration {a['calibration_seconds']:.3f}|scoring only {a['evaluation_seconds']:.3f}|{a['memory']['peak_allocated_bytes']/2**20:.3f}|{a['memory']['peak_reserved_bytes']/2**20:.3f}|"]
    for r in bs:
        t=r['cnn_training'];m=t['memory'];lines.append(f"|B seed{r['seed']}|train CNN{t['parameter_count']}; inference CNN{t['inference_feature_parameters']}+SVM{r['svm_parameter_count']}|CNN {t['train_seconds']:.3f}; CPU SVM incl feature loading {r['svm_fit_seconds']:.3f}|TRAIN+VAL features {t['feature_seconds']:.3f}; VAL SVM {r['svm_evaluation_seconds']:.3f}|{m['peak_allocated_bytes']/2**20:.3f}|{m['peak_reserved_bytes']/2**20:.3f}|")
    for r in pr['seeds']:
        m=r['memory'];lines.append(f"|proposed seed{r['seed']}|12461017|N/A—not retrained|VAL incl loader/hash {r['inference_seconds_including_loader_hashing']:.3f}|{m['peak_allocated_bytes']/2**20:.3f}|{m['peak_reserved_bytes']/2**20:.3f}|")
    lines+=['','GPU workers eager FP32 RTX3050/.venv-gpu; SVM/scaler CPU .venv. Timing boundaries/environment khác nhau: KHÔNG rank exact speed hoặc gọi factory latency/throughput/SLA. '
        'Full allocated/reserved/peaks/environment và historical proposed training durations trong artifacts/Phase9–10, không chạy lại.','',
        '## 11. Verification, provenance and governance','',
        f"{verification['dedicated']['passed']} dedicated tests PASS; actual TRAIN/VAL loader + CPU forward/backward/save-load + eager CUDA FP32 baseline smokes; frontend/API/anomaly/FAISS synthetic smoke PASS. "
        'Full historical regression NOT RUN pending policy confirmation. Không che giấu/đếm test chưa chạy là PASS.','',
        '[Artifact audit](development/mock_phase_11/comparison/artifact_audit.json) tính lại binary confusion/metrics từ saved maps độc lập, kiểm tra threshold,172 TRAIN provenance,996 fixed patches, '
        '3 independent CNN initializations và proposed fixed-BEST parity. Không inference trong audit.','',
        f"Integrity PASS: {integrity['protected_count']} protected historical files và {integrity['preexisting_python_count']} Python files unchanged; .venv/.venv-gpu/.venv-tensorrt pip check PASS. "
        'Hai fabric vẫn INACTIVE, active_reference=null. Dataset,Phase6–10,registry,FAISS/reference/anomaly,threshold/API behavior không đổi. '
        'Không register/activate/FP16/TensorRT export; production metrics vẫn null; release BLOCKED BY DATA / TRAINED CANDIDATE.','',
        '## 12. Scientific limitations and stop state','',
        'Canonical TEST đã consumed từ Phase7; không có Phase11 checkpoint inference hoặc quality/tuning/selection trên TEST. '
        'Integrity chỉ hash raw bytes, không decode TEST. Không Real_Wanek. VAL một connected lineage component và đã dùng chọn proposed BEST; đây là **development validation evidence**, không unbiased holdout. '
        'Cùng dataset không đồng nghĩa cùng supervision/capacity/training budget: A Good-only, B binary patches, proposed dense8-class labels. '
        'Fixed inspired baseline adaptations có thể yếu, không chứng minh source papers yếu hoặc exact paper superiority. '
        'Không CI/significance từ3 seeds; any-pixel image rule nhạy với FP và giữ nguyên sau kết quả. '
        'So sánh unbiased cuối cùng cần untouched holdout mới hoặc Wanek với real labels/provenance và owner-approved criteria. Phase12 chưa bắt đầu.','',
        '```','============================================================','MOCK MVP PHASE 11 COMPLETE','STATUS: WAITING FOR USER REVIEW','',
        'RESEARCH BENCHMARK ONLY','CANONICAL MOCK TEST WAS NOT RE-EVALUATED','NO PRODUCTION CLAIMS','============================================================','```','']
    target=ROOT/'docs/training/mock_phase_11_research_benchmark_report'
    json_new(target.with_suffix('.json'),report)
    with target.with_suffix('.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    status('WAITING_FOR_USER_REVIEW',classification=report['classification'],software_verification_scope=verification['scope'],full_historical_regression_run=False)
    files=[dict(path=f.relative_to(DEV).as_posix(),sha256=sha(f),bytes=f.stat().st_size) for f in sorted(DEV.rglob('*')) if f.is_file()]
    json_new(DEV/'artifact_manifest_sha256.json',dict(files=files,report_md_sha256=sha(target.with_suffix('.md')),report_json_sha256=sha(target.with_suffix('.json'))))
    print(json.dumps(dict(reports_created=True,classification=report['classification'],full_historical_regression_run=False,files=len(files))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--classification',type=int,choices=range(5),required=True);p.add_argument('--rationale',required=True);a=p.parse_args();finalize(a.classification,a.rationale)
