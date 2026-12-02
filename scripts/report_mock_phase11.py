"""Evidence-only Phase11 comparison; no model fitting/inference or TEST access."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.ai import mock_research_benchmark as b
from backend.app.ai.mock_multiseed512 import statistics
from scripts.run_mock_phase11 import A,B,C,DEV,P10,protocol,status
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new

CLASSIFICATIONS=('A. PROPOSED 512 MODEL SHOWS CLEAR SAME-DATA ADVANTAGE',
    'B. PROPOSED MODEL SHOWS PARTIAL ADVANTAGE WITH TRADE-OFFS','C. RESULTS ARE MIXED / METHOD-DEPENDENT',
    'D. BASELINES MATCH OR OUTPERFORM PROPOSED MODEL','E. COMPARISON INCONCLUSIVE')
METRICS=('precision','recall','f1','dice','iou','tp','fp','fn','tn')


def summary(rows,key):return {name:statistics([row['metrics'][key][name] for row in rows]) for name in METRICS}
def fmt(value):return 'N/A' if value is None else f'{value:.6f}'
def mean_sd(value):return fmt(value['mean'])+' ± '+fmt(value['std'])


def create(classification,rationale):
    p=protocol();old=json.loads(P10.read_text(encoding='utf-8'));a=json.loads((A/'result.json').read_text(encoding='utf-8'))
    baselines=[json.loads((B/f'seed{seed}/result.json').read_text(encoding='utf-8')) for seed in b.SEEDS]
    proposed=json.loads((C/'proposed_validation_inference/result.json').read_text(encoding='utf-8'))
    integrity=json.loads((C/'closure_integrity.json').read_text(encoding='utf-8'));log=(C/'regression.log').read_text(encoding='utf-8')
    match=re.findall(r'(\d+) passed(?:, (\d+) warnings?)? in ([\d.]+)s',log)
    if not integrity['passed'] or not match or 'SMOKE COMPLETE:' not in log or not rationale.strip():raise ValueError('Actual regression/integrity/manual interpretation required')
    if [r['seed'] for r in baselines]!=list(b.SEEDS) or [r['seed'] for r in proposed['seeds']]!=list(b.SEEDS):raise ValueError('All three seeds required, no selection')
    expected={row['sample_id'] for row in p['sources'] if row['partition']=='validation'}
    for row in [a,*baselines]:
        if {r['sample_id'] for r in row['metrics']['per_image']}!=expected:raise ValueError('Same38 comparison required')
    for row in proposed['seeds']:
        if {r['sample_id'] for r in row['per_image']}!=expected or not row['confusion_parity_exact'] or row['one_pass_samples']!=38:raise ValueError('Frozen inference mismatch')
    bs={key:summary(baselines,key) for key in ('pixel_binary','image_binary')}
    ps={key:{name:statistics([row[key][name] for row in proposed['seeds']]) for name in METRICS} for key in ('pixel_binary','image_binary')}
    result=dict(phase='MOCK MVP PHASE11',status='COMPLETE; WAITING FOR USER REVIEW',generated_utc=datetime.now(timezone.utc).isoformat(),
        classification=CLASSIFICATIONS[classification],classification_rationale=rationale,protocol=p,protocol_sha256=sha(C/'protocol.json'),
        proposed_frozen_three_seed_best=old['three_seed_summary']['best'],proposed_additional_validation_inference=proposed,
        baseline_2023=a,baseline_2021_seeds=baselines,compatible_binary_summary=dict(baseline_2021=bs,proposed=ps),
        statistics='Arithmetic mean, population descriptive SD ddof0/min/max/individuals; no CI/statistical significance. Undefined=null, rendered N/A.',
        comparison_contract='VALIDATION38 native valid512 raster; binary foreground metrics use TP of any foreground class; not multiclass micro. No class predictions invented for binary baselines.',
        image_rule=b.IMAGE_RULE,paper_reported_results=p['paper_sources'],integrity=integrity,
        full_regression=dict(passed=int(match[-1][0]),warnings=int(match[-1][1] or 0),seconds=float(match[-1][2]),frontend_api_faiss_smoke_pass=True),
        canonical_test_used=False,real_wanek_used=False,phase12_started=False,fp16_enabled=False,production_metrics=None,
        production_release_status='BLOCKED BY DATA / TRAINED CANDIDATE',**b.FLAGS)
    json_new(ROOT/'docs/training/mock_phase_11_research_benchmark_report.json',result)
    lines=['# MOCK MVP PHASE 11 — Same-data research baseline benchmark','',
        '`POST-TEST DEVELOPMENT` · `mock_only=true` · `production_eligible=false`','',
        '## 1. Research question and conclusion','',
        'So sánh khả năng detection/localization của proposed512 với hai implementation paper-inspired trên cùng Mock validation; không tối ưu thêm model.','',
        result['classification'],'',rationale,'',
        'Phase10 classification B được giữ nguyên. Cấu hình Phase9/10 là **MOCK RESEARCH DEVELOPMENT BASELINE**, không phải production baseline; không chọn seed42 hoặc best-of-three đại diện.','',
        '## 2. Definitions, sources and reproduction status','',
        'Baseline2023: **2023_PAPER_INSPIRED_BASELINE**, KHÔNG exact reproduction. Normal-only texture reference, không học mask NG. '
        'Nguồn [Koulali & Eskil, arXiv2312.00224v1](https://arxiv.org/html/2312.00224v1), §§3–4: motif/ACF, defect-free reference, feature discovery và nearest-normal Manhattan scoring.','',
        'Adaptations công khai: cùng whole512 letterbox rồi bỏ padding; tất cả95 TRAIN Good theo fabric thay vì một reference; '
        'ACF và odd kernel giới hạn5–31 (fallback15);32 candidate/image từ lattice stride4 thay vì dense stride1; canonical order deterministic thay shuffle; '
        'cosine mapping `(cos+1)/2`, similarity .7, supporter running mean, tối đa256 reference filters/fabric (cap hits ghi trong JSON); '
        'mean-L1 standardized grayscale, không coi score là probability; bilinear stride4 raster, không Gaussian weighting/2D maximum-entropy. '
        'Threshold=max response của TRAIN Good từng fabric, strict `>`; có self-reference optimism. Không sửa FAISS/anomaly runtime.','',
        'Baseline2021: **2021_PAPER_INSPIRED_DCNN_SVM_BASELINE**, KHÔNG exact reproduction. '
        '[Biradar et al., DOI10.3103/S1060992X21030024](https://link.springer.com/article/10.3103/S1060992X21030024): publisher abstract xác nhận three-layer DCNN/patch representation. '
        'Full text không truy cập được; channels6/36/216 và SVM lấy từ deep-research-report.md đã cung cấp, không khẳng định kiểm chứng độc lập toàn bộ paper.','',
        'Mock compatibility choices được cố định trước final fit: grayscale32 patches, Conv3×3 same→ReLU→MaxPool2 ba tầng6/36/216, feature3456; '
        'binary CNN head học CE trên TRAIN patch pool gần cân bằng, FINAL30 epoch Adam lr.001, B64; không augmentation/scheduler/AMP. '
        'Tất cả patch có GT foreground + background SHA-order, ít nhất một negative/image; cùng pool ở cả3 seed. '
        'TRAIN-only StandardScaler→LinearSVC C1/dual=false/tol1e-4/max_iter10000; threshold0; no search/validation selection. '
        'SVM margin được rasterize thành cell32×32: coarse binary localization, KHÔNG pixel-trained segmentation hoặc 8-class output.','',
        '## 3. Immutable data, fitting and threshold contract','',
        'Manifest/split v1 nguyên trạng: TRAIN172 (95 Good/77 NG), VALIDATION38 (15 Good/23 NG). Không resplit, không Real_Wanek, không canonical TEST. '
        'Cùng RGB512 letterbox512×384, padding64 loại hoàn toàn khỏi patch extraction/loss/metrics. A fit/calibrate chỉ95 TRAIN Good; B fit chỉ TRAIN patches/labels; VAL không fit scaler/SVM/CNN/threshold.','',
        'Exact source IDs/hashes, candidate/patch positions, configs, pretrained-checkpoint provenance và code hashes trong [protocol](development/mock_phase_11/comparison/protocol.json). '
        'Không broad search, không seed search, không chọn seed tốt nhất; A deterministic; B seeds42/1337/2026 đều giữ.','',
        'Image-level rule khai báo trước inference: **'+b.IMAGE_RULE+'**','',
        'Người dùng cho phép thêm đúng một inference-only pass/BEST/seed trên VALIDATION38: no train/backward/optimizer, no threshold tuning/reselection. '
        'Raw9-class argmax, ImageNet normalization đúng một lần và preprocessing512 cũ. Full confusion khớp BITWISE từng BEST evidence đã ghi; state không đổi/grad=None. '
        'Đây là development validation evidence, không unbiased holdout.','',
        '## 4. Primary comparison — do not mix metric semantics','',
        'Mean ± population SD(ddof0) cho phương pháp3 seed. Macro Dice/IoU ở đây là mean8-class; binary methods phải N/A. '
        'Foreground Recall trong bảng dùng **binary any-defect** để tương thích; macro8 recall nằm ở bảng proposed chi tiết.','',
        '| Method | Training type | Output type | Input resolution | Supervision | Macro Dice8 | Macro IoU8 | Binary FG Recall | Image F1 | Per-class output | Notes |',
        '|---|---|---|---|---|---:|---:|---:|---:|---|---|',
        f"| 2023-inspired | normal-only deterministic reference | anomaly score / binary dense raster | whole512; motif{[v['kernel'] for v in a['reference_details'].values()]}, stride4 |95 Good| N/A | N/A | {fmt(a['metrics']['pixel_binary']['recall'])} | {fmt(a['metrics']['image_binary']['f1'])} | N/A | TRAIN-max threshold; no NG fit |",
        f"| 2021-inspired DCNN+SVM | supervised;3 seeds | binary patch margins / coarse mask | whole512;32×32 patches |TRAIN binary patch labels| N/A | N/A | {mean_sd(bs['pixel_binary']['recall'])} | {mean_sd(bs['image_binary']['f1'])} | N/A | FINAL CNN30; fixed linear boundary |",
        f"| Proposed512 ResNet18-U-Net | frozen supervised;3 seeds | raw9-class pixel segmentation | whole512 |TRAIN8-class masks| {mean_sd(old['three_seed_summary']['best']['aggregate']['macro_foreground_dice'])} | {mean_sd(old['three_seed_summary']['best']['aggregate']['macro_foreground_iou'])} | {mean_sd(ps['pixel_binary']['recall'])} | {mean_sd(ps['image_binary']['f1'])} |8 foreground classes| Phase10 BEST unchanged |",'',
        '## 5. Compatible binary foreground comparison','',
        'Từ frozen9×9 confusion, collapse mọi foreground→defect: off-diagonal foreground-to-foreground là binary TP. '
        'Đây KHÁC multiclass micro Dice (phạt taxonomy confusion). Tất cả pixel metrics chỉ valid512 raster. Không so binary Dice với macro8 Dice.','',
        '| Method/seed | Binary Dice | Binary IoU | Precision | Recall | F1 | TP | FP | FN | TN |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,row in [('2023 deterministic',a['metrics']['pixel_binary'])]+[(f"2021 seed{x['seed']}",x['metrics']['pixel_binary']) for x in baselines]+[(f"proposed seed{x['seed']}",x['pixel_binary']) for x in proposed['seeds']]:
        lines.append('| '+label+' | '+' | '.join(fmt(row[k]) for k in ('dice','iou','precision','recall','f1','tp','fp','fn','tn'))+' |')
    lines+=['','### Three-seed binary mean / SD / min / max','',
        '| Method | Metric | Individual(seed42/1337/2026) | Mean | SD(ddof0) | Min | Max |','|---|---|---|---:|---:|---:|---:|']
    for method,stats in [('2021',bs['pixel_binary']),('proposed',ps['pixel_binary'])]:
        for key,value in stats.items():lines.append('| '+method+' | '+key+' | '+', '.join(fmt(v) for v in value['individual'])+' | '+' | '.join(fmt(value[k]) for k in ('mean','std','minimum','maximum'))+' |')
    lines+=['','## 6. Image-level decisions — all38 images, not inferred from aggregate pixel scores','',
        '| Method/seed | Precision | Recall | F1 | TP | FP | FN | TN |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,row in [('2023 deterministic',a['metrics']['image_binary'])]+[(f"2021 seed{x['seed']}",x['metrics']['image_binary']) for x in baselines]+[(f"proposed seed{x['seed']}",x['image_binary']) for x in proposed['seeds']]:
        lines.append('| '+label+' | '+' | '.join(fmt(row[k]) for k in ('precision','recall','f1','tp','fp','fn','tn'))+' |')
    lines+=['','| Method | Image metric | Individual(seed42/1337/2026) | Mean | SD(ddof0) | Min | Max |','|---|---|---|---:|---:|---:|---:|']
    for method,stats in [('2021',bs['image_binary']),('proposed',ps['image_binary'])]:
        for key,value in stats.items():lines.append('| '+method+' | '+key+' | '+', '.join(fmt(v) for v in value['individual'])+' | '+' | '.join(fmt(value[k]) for k in ('mean','std','minimum','maximum'))+' |')
    lines+=['','## 7. Proposed all8-class analysis — Phase10 BEST evidence unchanged','',
        '| Class | Metric | seed42 | seed1337 | seed2026 | Mean | SD(ddof0) | Min | Max |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,metrics in old['three_seed_summary']['best']['per_class'].items():
        for key,value in metrics.items():lines.append('| '+name+' | '+key+' | '+' | '.join(fmt(v) for v in value['individual'])+' | '+' | '.join(fmt(value[k]) for k in ('mean','std','minimum','maximum'))+' |')
    lines+=['','Yarn/Foreign recovery giữ8/8 coverage ở cả3 BEST, nhưng Yarn Dice/precision seed-sensitive. Scratch/Stain còn underkill; Hole/Missing/Crease cũng có trade-offs. '
        'Không biến output binary của hai baseline thành class predictions. Proposed bổ sung taxonomy và pixel multiclass segmentation; A đã có binary localization, B có coarse patch localization, nên không được tuyên bố chỉ proposed mới có localization.','',
        '## 8. Paper-reported vs local results — different datasets are not a superiority claim','',
        '| Method | Paper-reported result | Our inspired baseline on Mock_Data VALIDATION38 |','|---|---|---|',
        f"| 2023 | Patterned Fabrics Box F1.60; Star F1.77 (Tables1–2) | binary pixel F1 {fmt(a['metrics']['pixel_binary']['f1'])}; NOT same dataset/implementation |",
        f"| 2021 | In-house accuracy98.33%/90.39%; TILDA accuracy99.06% (publisher abstract) | binary pixel F1 {mean_sd(bs['pixel_binary']['f1'])}; image F1 {mean_sd(bs['image_binary']['f1'])}; NOT paper accuracy |",'',
        '## 9. Compute and resource observations — NOT production benchmarks','',
        f"A:0 gradient-trained parameters; stored reference scalars {sum(v['stored_reference_scalar_count'] for v in a['reference_details'].values())}; fit {a['fit_seconds']:.3f}s (includes TRAIN I/O), calibration {a['calibration_seconds']:.3f}s, eval scoring {a['evaluation_seconds']:.3f}s.",'',
        '| Method/seed | Parameter count | Fit/train seconds | Eval/features seconds | Peak PyTorch allocated MiB | Peak reserved MiB |','|---|---:|---:|---|---:|---:|',
        f"| A deterministic |0 learned| {a['fit_seconds']:.3f} | scoring {a['evaluation_seconds']:.3f} | {a['memory']['peak_allocated_bytes']/2**20:.3f} | {a['memory']['peak_reserved_bytes']/2**20:.3f} |"]
    for row in baselines:
        t=row['cnn_training'];m=t['memory'];lines.append(f"| B seed{row['seed']} | CNN train{t['parameter_count']}; deploy features{t['inference_feature_parameters']}+SVM{row['svm_parameter_count']} | CNN {t['train_seconds']:.3f}; CPU SVM{row['svm_fit_seconds']:.3f} | TRAIN+VAL feature{t['feature_seconds']:.3f}; VAL SVM{row['svm_evaluation_seconds']:.3f} | {m['peak_allocated_bytes']/2**20:.3f} | {m['peak_reserved_bytes']/2**20:.3f} |")
    for row in proposed['seeds']:
        m=row['memory'];lines.append(f"| proposed seed{row['seed']} |12461017| N/A (not retrained) | VAL incl loader/hash{row['inference_seconds_including_loader_hashing']:.3f} | {m['peak_allocated_bytes']/2**20:.3f} | {m['peak_reserved_bytes']/2**20:.3f} |")
    lines+=['','FP32 eager CUDA RTX3050 cho A/CNN/proposed; linear SVM/scaler CPU .venv, GPU workers .venv-gpu. '
        'Thời gian có scope khác nhau (A scoring-only; B features+CPU; proposed includes loader/hash): KHÔNG rank exact speed, không SLA/P50/P95/throughput factory claim. '
        'Training time proposed historical được giữ trong Phase9/10, không cộng lại thành new training. Full environments/memory allocated/reserved/peaks trong JSON.','',
        '## 10. Tests, provenance and governance','',
        f"Full historical regression after local runs: {result['full_regression']['passed']} PASS, {result['full_regression']['warnings']} warnings; frontend/API/anomaly/FAISS smoke PASS. "
        'Dedicated Phase11 tests trước final fit gồm actual TRAIN/VAL loader, masks/padding, binary semantics, deterministic reference, CPU CNN backward/save-load, CPU linear SVM và eager CUDA FP32 software smokes. '
        'Historical TEST software-contract policy giữ nguyên: old loader/untrained smoke có thể chạm TEST, KHÔNG Phase11 weights/quality trên TEST.','',
        f"Integrity: {integrity['protected_count']} historical files, {integrity['preexisting_python_count']} Python sources unchanged;3 pip checks PASS; registry/FAISS/thresholds/API runtime unchanged. "
        'fabric_001/fabric_002 vẫn INACTIVE, active_reference=null. No TensorRT export/FP16/registration/activation. Production metrics vẫn null, release BLOCKED BY DATA / TRAINED CANDIDATE.','',
        '## 11. Scientific limitations','',
        'POST-TEST DEVELOPMENT: canonical TEST đã consumed ở Phase7 và tuyệt đối không re-evaluate bằng Phase11 models. '
        'Không dùng Phase7 TEST scores để chọn tham số. VAL chỉ một connected lineage component; đã được dùng để chọn proposed BEST, nên không unbiased held-out comparison. '
        'A chỉ Good, B binary patches, proposed dense8-class masks: supervision/capacity khác nhau. Inspired implementations không chứng minh thắng/thua exact papers; '
        'A cap/sampling/stride và B patch32/balanced pool/30epochs là compatibility choices, không tối ưu. '
        'Ba seeds không đủ CI/statistical significance. Image any-pixel rule nhạy với FP; không tune để sửa kết quả. '
        'Future unbiased final comparison cần untouched holdout hoặc Wanek với labels/provenance hợp lệ và owner-approved criteria. Phase12 chưa bắt đầu.','',
        '```','============================================================','MOCK MVP PHASE 11 COMPLETE','STATUS: WAITING FOR USER REVIEW','',
        'RESEARCH BENCHMARK ONLY','CANONICAL MOCK TEST WAS NOT RE-EVALUATED','NO PRODUCTION CLAIMS','============================================================','```','']
    report=ROOT/'docs/training/mock_phase_11_research_benchmark_report.md'
    with report.open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    status('WAITING_FOR_USER_REVIEW',classification=result['classification'])
    files=[dict(path=p.relative_to(DEV).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(DEV.rglob('*')) if p.is_file()]
    json_new(DEV/'artifact_manifest_sha256.json',dict(files=files,report_md_sha256=sha(report),report_json_sha256=sha(report.with_suffix('.json'))))
    print(json.dumps(dict(reports_created=True,classification=result['classification'],artifact_files=len(files))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--classification',type=int,choices=range(5),required=True);p.add_argument('--rationale',required=True);a=p.parse_args();create(a.classification,a.rationale)
