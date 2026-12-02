"""Evidence-only Phase9 report generator; post_test_development=true. No model inference."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import re
from statistics import mean,median
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_resolution512 import FLAGS,CLASSIFICATIONS,OOM_MESSAGE
from backend.app.ai.mock_mvp_training import CLASSES
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new


def fmt(value):return 'null' if value is None else (str(value) if isinstance(value,int) else f'{value:.9f}')


def rare_geometry_summary(audit):
    """Display-only aggregation of the immutable PRETRAIN audit; never decode masks."""
    def summary(values):
        return dict(count=len(values),mean=mean(values) if values else None,
            median=median(values) if values else None,minimum=min(values) if values else None,
            maximum=max(values) if values else None)
    result=[]
    for class_id in (1,3):
        images=[r for r in audit['per_image'] if r['class_id']==class_id]
        for size in (256,512):
            spatial=[r['sizes'][str(size)]['spatial'] for r in images]
            components=[c for image in spatial for c in image['components']]
            pixels=sum(image['foreground_pixels'] for image in spatial)
            weighted={key:sum(image[key]['mean']*image[key]['count'] for image in spatial)/pixels if pixels else None
                for key in ('inside_edt','local_thickness_2edt','raster_width_proxy')}
            result.append(dict(class_id=class_id,class_name=CLASSES[class_id],input_size=size,images=len(images),
                foreground_pixels=pixels,total_connected_components=len(components),
                component_count_per_image=summary([image['connected_components'] for image in spatial]),
                component_area=summary([c['area'] for c in components]),
                image_bbox_width=summary([image['bbox_xywh'][2] for image in spatial if image['bbox_xywh'] is not None]),
                image_bbox_height=summary([image['bbox_xywh'][3] for image in spatial if image['bbox_xywh'] is not None]),
                foreground_pixel_weighted_means=weighted))
    return dict(source='Pretraining resolution_audit.json only; no image/mask reread or model forward',
        units='Native raster pixels, not physical cloth dimensions',rows=result)


def blocked_report(directory,version):
    failure=json.loads((directory/'failure.json').read_text(encoding='utf-8'))
    if failure.get('status')!=OOM_MESSAGE:raise ValueError('Actual CUDA OOM evidence required for F')
    payload=dict(phase='MOCK MVP PHASE9',status=OOM_MESSAGE,classification=CLASSIFICATIONS[5],version=version,
        failure=failure,best_validation_metrics=None,final_validation_metrics=None,phase9_test_quality_metrics=None,
        full_training_completed=False,no_precision_architecture_crop_fallback=True,phase10_started=False,**FLAGS)
    json_new(ROOT/'docs/training/mock_phase_9_resolution512_report.json',payload)
    text='\n'.join(['# MOCK MVP PHASE 9 — BLOCKED','', 'post_test_development=true','',OOM_MESSAGE,'',CLASSIFICATIONS[5],'',
        'Actual CUDA OOM: '+failure['reason'],'','Training100 chưa hoàn tất; không tạo metric FINAL/TEST giả. Không retry/fallback/AMP/FP16/crop/architecture changes. Phase10 chưa bắt đầu. Dừng chờ review.',''])
    with (ROOT/'docs/training/mock_phase_9_resolution512_report.md').open('x',encoding='utf-8') as stream:stream.write(text)


def create(version,classification,rationale,integrity_path,regression_log,representation_interpretation=''):
    directory=ROOT/'docs/training/development/mock_phase_9'/version
    if classification==5:return blocked_report(directory,version)
    if not rationale.strip() or not representation_interpretation.strip():
        raise ValueError('Evidence-based manual classification and bounded representation interpretation required')
    result=json.loads((directory/'result.json').read_text(encoding='utf-8'))
    integrity=json.loads(Path(integrity_path).read_text(encoding='utf-8'))
    artifact_audit=json.loads((ROOT/'docs/training/development/mock_phase_9_audit'/f'{version}_artifact_audit.json').read_text(encoding='utf-8'))
    log=Path(regression_log).read_text(encoding='utf-8');matches=re.findall(r'(\d+) passed(?:, (\d+) warning[s]?)? in ([\d.]+)s',log)
    if not matches or 'SMOKE COMPLETE:' not in log or not integrity['passed'] or not artifact_audit['passed']:raise ValueError('Complete actual closure evidence required')
    passed,warnings,seconds=matches[-1];history=result['history'];best=result['best'];final=result['final'];compare=result['comparison']
    resolution=json.loads((directory/'resolution_audit.json').read_text(encoding='utf-8'))
    representation=result['representation_analysis'];manifest=json.loads((directory/'artifact_manifest_sha256.json').read_text(encoding='utf-8'))
    geometry_summary=rare_geometry_summary(resolution)
    paired_path=ROOT/'docs/training/development/mock_phase_9_audit'/f'{version}_representation_comparison'/'comparison.json'
    paired=json.loads(paired_path.read_text(encoding='utf-8'))
    if not paired['passed'] or not paired['phase9_definition_reproduction_exact']:raise ValueError('Compatible separate frozen Phase6 representation observer required')
    if sha(directory/'artifact_manifest_sha256.json')!=artifact_audit['manifest_sha256']:raise ValueError('Frozen artifact manifest mismatch')
    for row in manifest['files']:
        if sha(directory/row['path'])!=row['sha256']:raise ValueError('Artifact SHA changed')
    baseline_path=ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_metrics.json'
    baseline=json.loads(baseline_path.read_text(encoding='utf-8'))
    baseline_history=[json.loads(line) for line in baseline_path.with_name('epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    train_orders=all(row['train']['sample_order']==baseline_history[row['epoch']]['train']['sample_order'] for row in history[1:])
    original=json.loads(baseline_path.with_name('run_config.json').read_text(encoding='utf-8'))
    differences={partition:{key:[original[partition][key],result['configuration'][partition][key]] for key in original[partition]
        if original[partition][key]!=result['configuration'][partition][key]} for partition in ('train_preprocessing','validation_preprocessing')}
    if not train_orders or any(value!={'image_size':[256,512]} for value in differences.values()):raise ValueError('Single-variable data contract mismatch')
    if result['epochs_completed']!=100 or result['optimizer_steps']!=17200:raise ValueError('Incomplete fixed run')
    flags=Counter(flag for row in history[1:] for flag in row['validation']['metrics']['collapse']['flags'])
    coverage=Counter(row['validation']['metrics']['collapse']['gt_present_classes_dice_gt0'] for row in history[1:])
    rare={name:dict(first_epoch_with_tp=next((r['epoch'] for r in history[1:] if r['validation']['rare_class_diagnostics'][name]['tp']>0),None),
        epochs_with_tp=sum(r['validation']['rare_class_diagnostics'][name]['tp']>0 for r in history[1:]),
        best=best['rare_class_diagnostics'][name],final=final['rare_class_diagnostics'][name],
        complete_epoch_diagnostics=[dict(epoch=r['epoch'],**r['validation']['rare_class_diagnostics'][name]) for r in history]) for name in (CLASSES[1],CLASSES[3])}
    scope='Historical software tests may touch canonical TEST loader/preprocessing/old untrained forward contracts, per explicit user approval. NO Phase9 weights on TEST, NO Phase9 TEST quality metrics, NO tuning/selection/comparison from TEST.'
    report=dict(phase='MOCK MVP PHASE9',status='COMPLETE; WAITING FOR USER REVIEW',generated_utc=datetime.now(timezone.utc).isoformat(),
        classification=CLASSIFICATIONS[classification],classification_rationale=rationale,
        warning='POST-TEST DEVELOPMENT; TRAIN/VALIDATION only. Phase7 consumed canonical TEST; no Phase9 TEST inference/evaluation, no new unbiased held-out result or production claim.',
        single_variable='Whole-image spatial input256->512; no patches/crops/tiles/sliding windows/multiscale, unchanged architecture and original Phase6 objective',
        configuration=result['configuration'],environment=result['environment'],resolution_audit=resolution,
        rare_geometry_display_summary=geometry_summary,
        initialization_proof=result['configuration']['initialization_control'],
        initialization_proof_scope='Bitwise match to fresh seed42 Phase6 builder, not a warm start. The inherited only_module_difference field compares Phase6 research Identity against the earlier approved ReLU control, NOT Phase9 against Phase6; both Phase6 and Phase9 already use Identity.',
        preprocessing_differences_only_image_size=differences,
        all_100_train_orders_equal_phase6=train_orders,baseline_phase6_validation=baseline,
        best_epoch=result['best_epoch'],final_epoch=100,best_validation=best,final_validation=final,
        comparison_phase6_vs_phase9=compare,rare_classes=rare,representation_analysis=representation,
        phase6_full_validation_rare_probability_means=None,
        phase6_rare_probability_scope='Historical Phase6 BEST metrics did not record whole-VALIDATION rare-class probability means. Existing selected-image cached probability context is available in representation_analysis only; never substitute it for a full-VALIDATION aggregate.',
        paired_native_representation_comparison=paired,
        representation_interpretation=representation_interpretation,
        representation_comparison_limit='Separate frozen Phase6 BEST native256 observer supplies matched-ID groups after training; Phase9 frozen captures unchanged. Native rasters, bounded background sampling and learned feature/logit scales differ; descriptive comparisons, no fitted probe or linear-separability/production proof. Phase5H binary tinyTRAIN is not a matched baseline.',
        coverage=dict(epochs_by_tp_class_count=dict(coverage),collapse_flags=dict(flags),best=best['metrics']['collapse'],final=final['metrics']['collapse']),
        good_false_foreground=dict(phase6=baseline['good_images'],best=best['good_images'],final=final['good_images']),
        epoch_summary=[dict(epoch=r['epoch'],train_losses=r['train']['losses'] if r['train'] else None,
            validation_losses=r['validation']['losses'],validation_macro_dice=r['validation']['metrics']['macro_foreground_dice'],
            good_images=r['validation']['good_images'],rare_classes=r['validation']['rare_class_diagnostics']) for r in history],
        visualizations=result['visualizations'],resource_usage={k:result[k] for k in ('training_validation_duration_seconds','mean_epoch_seconds',
            'warm_vram','training_vram','vram_after_cleanup','cleanup_to_warm_baseline')},
        software_tests=dict(dedicated_before_training={'passed':28,'duration_seconds':19.25},full_regression=dict(passed=int(passed),warnings=int(warnings or 0),
            duration_seconds=float(seconds),frontend_build_passed=True,api_anomaly_faiss_smoke_passed=True,scope=scope),
            caveat='Software-contract evidence only; not model-quality/factory SLA evidence'),
        integrity=integrity,artifact_audit=artifact_audit,artifact_inventory=dict(files=len(manifest['files']),bytes=sum(r['bytes'] for r in manifest['files']),
            manifest_sha256=sha(directory/'artifact_manifest_sha256.json'),self_excluded=True),
        checkpoints=dict(best=result['best_checkpoint'],final=result['final_checkpoint']),
        canonical_test_reevaluated_with_phase9=False,phase9_test_prediction_count=0,phase9_test_quality_metrics=None,
        real_wanek_evaluated=False,production_release_status='BLOCKED BY DATA / TRAINED CANDIDATE',fp16_enabled=False,phase10_started=False,**FLAGS)
    json_new(ROOT/'docs/training/mock_phase_9_resolution512_report.json',report)
    lines=['# MOCK MVP PHASE 9 — Controlled high-resolution 512 experiment','',
        '`post_test_development=true` · `mock_only=true` · `production_eligible=false`','',
        '**POST-TEST DEVELOPMENT.** Canonical TEST đã được dùng ở Phase7 và KHÔNG được đánh giá lại bằng Phase9. Chỉ TRAIN/VALIDATION development evidence; không phải unbiased TEST, Wanek/factory/production evidence.','',
        '## 1. Kết luận','',report['classification'],'',rationale,'',
        f"100/100 epoch; 17.200 cập nhật. BEST epoch {result['best_epoch']}; FINAL100. Không early stopping/search hoặc chỉnh tham số giữa run. STOP chờ review; Phase10 chưa bắt đầu.",'',
        '## 2. Biến duy nhất, kiến trúc, loss và khởi tạo','',
        'Chỉ tăng input toàn ảnh 256→512. Không patch/tile/GT-centered crop/sliding window/multi-scale/pyramid. Source image và mask không đổi.','',
        '- Cùng ResNet18 ImageNet1K_V1 độc lập anomaly encoder; decoder128/64/32/16/16, final Identity, Conv1×1 16→9 raw logits; **12.461.017 tham số**. Không đổi GroupNorm/skip/interpolation/head.',
        '- Khởi tạo MỚI seed42 theo nguyên hàm build_mvp Phase6. Các trainable tensors bitwise-identical với khởi tạo Phase6 cùng shape. Không nạp Phase6/8 BEST/FINAL để khởi tạo; không chia sẻ storage anomaly.',
        '- Trường `only_module_difference` trong initialization control được kế thừa từ Phase6: so với control ReLU cũ, không phải một thay đổi mới của Phase9. Cả Phase6 và Phase9 đều dùng final Identity; proof là so với khởi tạo MỚI seed42, không phải warm start từ checkpoint đã train.',
        '- Loss nguyên bản **MockMaskedLoss Phase6**: .5 mean unweighted CE trên valid pixels + .5 Dice GT-present foreground IDs1..8. Không balanced CE/class weights/focal/Tversky/boundary/hard mining. Good Dice graph-connected0; không thưởng lớp vắng mặt.',
        '- AdamW encoder3e-5, decoder/head3e-4, wd.01, B1 FP32, seed42, BN running stats frozen; 100epoch không early stopping/search. Không scheduler/AMP/FP16/TF32/gradient checkpointing hoặc fallback.',
        '- RGBfloat32[0,1], ImageNet normalization đúng một lần trong model. 1280×960→512×384, pad64 trên/dưới; image bilinear, mask nearest; valid padding loại khỏi loss/metrics.',
        '- Cùng augmentation Phase6: hflip.5, rotation≤3°, scale1..1.05, brightness/contrast delta.08, Gaussian noise std.01, FG retention≥.9. Chỉ image_size đổi trong config. Noise raster và fallback retention có thể khác do resolution; không khẳng định augmentation pixelwise-equal.',
        '- Cả100 thứ tự TRAIN khớp Phase6. TRAIN172/VAL38; TEST không nằm trong adapter Phase9. Phase6 là baseline; Phase8 chỉ là thí nghiệm âm đã đóng băng, không promote.',
        '',f"Manifest SHA256 `{result['configuration']['manifest_sha256']}`; split SHA256 `{result['configuration']['split_sha256']}`.",'',
        'BEST: lexicographic VAL macro FG Dice→FG F1→loss thấp hơn, exact tie giữ epoch đầu; epoch0 chỉ theo dõi. F1=Dice ở định nghĩa này; tie-break không phải bằng chứng độc lập.','',
        '## 3. Resolution/mask audit trước training','',resolution['method'],'',resolution['physical_scale_note'],'',
        '| Class | NG images | FG pixels256 | FG pixels512 | Area ratio mean | median | min | max |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,value in resolution['per_class'].items():
        ratio=value['area_ratio'];lines.append(f"| {name} | {value['images']} | {value['foreground_pixels_256']} | {value['foreground_pixels_512']} | {fmt(ratio['mean'])} | {fmt(ratio['median'])} | {fmt(ratio['minimum'])} | {fmt(ratio['maximum'])} |")
    lines+=['','100 NG masks thuộc TRAIN/VAL được audit trước augmentation; 110 Good không tham gia area ratio. `resolution_audit.json` chứa từng sample_id/class/partition, mask SHA, FG256/512, geometry; Yarn/Foreign có component area, bbox width/height,8-connectivity, EDT/local-thickness distributions và raster-width proxy ở cả hai kích thước. Không tạo/sửa mask.','',
        '| Class / input | Images | Total components | Component area median [min,max] | Mean image bbox W×H | Pixel-weighted mean EDT | Pixel-weighted mean 2×EDT |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in geometry_summary['rows']:
        area=row['component_area'];weighted=row['foreground_pixel_weighted_means']
        lines.append(f"| {row['class_name']} / {row['input_size']} | {row['images']} | {row['total_connected_components']} | {fmt(area['median'])} [{fmt(area['minimum'])},{fmt(area['maximum'])}] | {fmt(row['image_bbox_width']['mean'])}×{fmt(row['image_bbox_height']['mean'])} | {fmt(weighted['inside_edt'])} | {fmt(weighted['local_thickness_2edt'])} |")
    lines+=['','Tổng hợp chỉ để trình bày từ audit PRETRAIN đã lưu: area thống kê theo component; bbox trung bình theo ảnh; EDT/thickness trung bình có trọng số số pixel foreground. Đây là pixel-center EDT của raster, không phải bề rộng vật lý; chi tiết từng component/ảnh và distributions vẫn ở JSON. Connected components không được giả định tương ứng 1:1 giữa hai raster.','',
        '## 4. Phase6 BEST256 vs Phase9 BEST512 — VALIDATION','',
        '| Metric | Phase6 | Phase9 | Delta |','|---|---:|---:|---:|']
    for key,row in compare['aggregate'].items():lines.append(f"| {key} | {fmt(row['phase6'])} | {fmt(row['phase9'])} | {fmt(row['delta'])} |")
    lines+=['','Macro precision loại denominator không xác định theo từng metric; baseline có thể chỉ có6 lớp precision xác định. Không dùng pixel accuracy cao do background làm bằng chứng thành công.','',
        '## 5. Đủ8 lớp — không che trade-off','',
        '| Class | Dice P6→P9 | Recall P6→P9 | Precision P6→P9 | Raw predicted pixels P6→P9 | Pred/valid fraction P6→P9 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,row in compare['per_class'].items():
        cells=[f"{fmt(row[k]['phase6'])} → {fmt(row[k]['phase9'])}" for k in ('dice','recall','precision','predicted_pixels','predicted_valid_pixel_fraction')]
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines+=['',compare['raw_count_caution'],'GT support/fraction ở mỗi raster, per-class TP/FP/FN/F1/IoU và confusion9×9 có đầy đủ trong JSON/CSV; cùng ảnh nguồn không đồng nghĩa GT raster hai độ phân giải bitwise-identical.','',
        '## 6. BEST và FINAL100','', '| Metric | BEST | FINAL100 |','|---|---:|---:|']
    for key in compare['aggregate']:lines.append(f"| {key} | {fmt(best['metrics'][key])} | {fmt(final['metrics'][key])} |")
    lines+=['','| Class | BEST TP/FP/FN | BEST P/R | BEST Dice/IoU | FINAL P/R | FINAL Dice/IoU |','|---|---:|---:|---:|---:|---:|']
    for name in CLASSES[1:]:
        a,b=best['metrics']['per_class'][name],final['metrics']['per_class'][name]
        lines.append(f"| {name} | {a['tp']}/{a['fp']}/{a['fn']} | {fmt(a['precision'])}/{fmt(a['recall'])} | {fmt(a['dice'])}/{fmt(a['iou'])} | {fmt(b['precision'])}/{fmt(b['recall'])} | {fmt(b['dice'])}/{fmt(b['iou'])} |")
    lines+=['','## 7. Yarn/Foreign theo từng epoch','',
        '| Class/checkpoint | Pred pixels | TP/FP/FN | Precision | Recall | Dice | Mean P(correct trên GT) | Mean P(bg trên GT) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in (CLASSES[1],CLASSES[3]):
        for label,value in (('BEST',best),('FINAL',final)):
            row=value['rare_class_diagnostics'][name]
            lines.append(f"| {name} {label} | {row['predicted_pixels']} | {row['tp']}/{row['fp']}/{row['fn']} | {fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['dice'])} | {fmt(row['mean_gt_probability_correct_class'])} | {fmt(row['mean_background_probability_on_gt'])} |")
    lines+=['']
    for name,value in rare.items():lines+= [f"- {name}: epoch đầu có TP={value['first_epoch_with_tp']}; có TP ở {value['epochs_with_tp']}/100 validation epochs. TP>0 không phải ngưỡng chất lượng/acceptance."]
    lines+=['','JSON chứa đủ diagnostics của101 VAL checkpoints kể cả epoch0; `epochs.jsonl` chứa toàn bộ TRAIN/VAL, per-class metrics/confusion và từng Good image. Không TEST-based tuning.','',
        'Baseline Phase6 được so trực tiếp bằng per-class Dice/precision/recall/IoU/predicted support và confusion có sẵn. Phase6 không lưu mean rare-class probabilities trên toàn bộ VALIDATION: các số này để null, không giả lập. Cached probabilities của hai ảnh canonical có trong representation JSON chỉ là selected-image context, không thay thế full-VALIDATION aggregate.','',
        '## 8. Bounded16-D representation diagnostic','',
        'Đúng first canonical VAL sample/class cho Yarn và Foreign (2 ảnh), BEST Phase9 cố định; tối đa4096 pixel/region theo evenly-spaced raster indices, không ranking. GT foreground vs valid target0 gần GT (EDT≤4 pixel512, tương đương2 pixel256) vs general background xa hơn. Không dùng vùng pad hoặc FG lớp khác làm background. Không fit classifier/probe hoặc update weights.','',
        'Population variance ddof0 trên16 channel; centroid Euclidean/cosine (null nếu zero norm/empty). Margins: z_correct−max(other8), z_BG−max(FG1..8); ghi thêm pairwise z_correct−z_BG tương thích về công thức với5H. Actual head algebra được kiểm tra từ W,h,b và raw logits.','',
        '| Class / region | Sampled/available | Mean channel variance | Mean correct margin | Mean BG margin | Mean correct−BG |',
        '|---|---:|---:|---:|---:|---:|']
    for row in representation['samples']:
        for group,value in row['statistics']['groups'].items():
            lines.append(f"| {row['class_name']} / {group} | {value['sampled_pixels']}/{value['available_pixels']} | {fmt(value['mean_channel_population_variance'])} | {fmt(value['correct_class_competitive_margin']['mean'])} | {fmt(value['background_competitive_margin']['mean'])} | {fmt(value['correct_vs_background_raw_margin']['mean'])} |")
    lines+=['','| Class / groups | Centroid distance | Centroid cosine |','|---|---:|---:|']
    for row in representation['samples']:
        for group,value in row['statistics']['comparisons'].items():
            lines.append(f"| {row['class_name']} / {group} | {fmt(value['centroid_distance']) if value else 'null'} | {fmt(value['centroid_cosine_similarity']) if value else 'null'} |")
    lines+=['','### So sánh bổ sung với model Phase6 đóng băng, tách biệt','',
        'Kế hoạch được ghi khi Phase9 còn training, trước chọn BEST cuối. Sau training/full regression mới nạp riêng Phase6 BEST74 để quan sát cùng2 unique VAL IDs ở native256, không loss/backward/optimizer hoặc metric-quality TEST. Không dùng weights này khởi tạo/chọn/cập nhật Phase9; không giữ hai model CUDA đồng thời. Phase9 dùng lại raw captures512 đã đóng băng, không forward thêm. Định nghĩa groups/cap/moments ở512 được reproduce exact; near radius2 ở256 tương ứng4 ở512.','',
        '| Class / pair | Centroid distance P6→P9 | Cosine P6→P9 |','|---|---:|---:|']
    for row in paired['samples']:
        for name,a in row['phase6_native256']['comparisons'].items():
            b=row['phase9_native512']['comparisons'][name]
            lines.append(f"| {row['class_name']} / {name} | {fmt(a['centroid_distance']) if a else 'null'} → {fmt(b['centroid_distance']) if b else 'null'} | {fmt(a['centroid_cosine_similarity']) if a else 'null'} → {fmt(b['centroid_cosine_similarity']) if b else 'null'} |")
    lines+=['','| Class / region | Mean channel variance P6→P9 | Mean correct margin P6→P9 | Mean BG margin P6→P9 | Mean correct−BG P6→P9 |','|---|---:|---:|---:|---:|']
    for row in paired['samples']:
        for name,a in row['phase6_native256']['groups'].items():
            b=row['phase9_native512']['groups'][name]
            lines.append(f"| {row['class_name']} / {name} | {fmt(a['mean_channel_population_variance'])} → {fmt(b['mean_channel_population_variance'])} | {fmt(a['correct_class_competitive_margin']['mean'])} → {fmt(b['correct_class_competitive_margin']['mean'])} | {fmt(a['background_competitive_margin']['mean'])} → {fmt(b['background_competitive_margin']['mean'])} | {fmt(a['correct_vs_background_raw_margin']['mean'])} → {fmt(b['correct_vs_background_raw_margin']['mean'])} |")
    lines+=['','**Diễn giải trên đúng hai mẫu đã chốt:** '+representation_interpretation,'',
        '**Giới hạn:** original Phase9 artifact ghi đúng rằng chưa có matched SAVED Phase6 groups trước phép đo bổ sung; không sửa artifact đó. Bảng paired mới nằm ngoài run manifest, có source/checkpoint/capture hashes riêng. Raw feature distances/variance/logit scales của hai model học khác nhau không phải đơn vị calibrated; masks/near rings bị rasterization và cap4096 khác mẫu native. Chỉ mô tả moments trên2 ảnh, không chứng minh linear separability/generalization hay acceptance. Phase5H có công thức16-D mean/population variance/Euclidean distance/pairwise margin tương thích nhưng là binary2-head tinyTRAIN, loss.25/.75, groupsFN/TN khác; không tạo numerical delta nhân quả với5H, không fit probe.','',
        '## 9. Good false foreground và coverage','',
        '| Statistic | Phase6 BEST | Phase9 BEST | Delta | FINAL100 |','|---|---:|---:|---:|---:|']
    for key,row in compare['good_false_foreground'].items():lines.append(f"| {key} | {fmt(row['phase6'])} | {fmt(row['phase9'])} | {fmt(row['delta'])} | {fmt(final['good_images'][key])} |")
    lines+=['','Native valid-pixel fractions, raw argmax; không threshold/morphology cleanup, không đổi sang alarms/100m hoặc SLA. Per-image FG pixels/fraction/dominant class và histogram có đầy đủ trong epoch artifacts.','',
        f"Số lớp cóTP/Recall/Dice>0: Phase6=6/8; Phase9 BEST={best['metrics']['collapse']['gt_present_classes_dice_gt0']}/8; FINAL={final['metrics']['collapse']['gt_present_classes_dice_gt0']}/8. Coverage không thay thế chất lượng.",'',
        f"Epoch counts theo coverage: `{dict(sorted(coverage.items()))}`. Collapse flags: `{dict(flags)}`.",'',
        '## 10. Curves, confusion và visual canonical','',
        f"![Training curves](development/mock_phase_9/{version}/curves.png)",'',
        f"![BEST confusion](development/mock_phase_9/{version}/confusion_matrix_validation.png)",'',
        f"[Contact sheet](development/mock_phase_9/{version}/visualizations/contact_sheet.png)",'',
        'Canonical first VAL/GT-supported class,3 first Good,3 first any-mismatch failures, deduplicate; không quality ranking. Individual input/GT/pred/overlay/error/Pmaps giữ512 native. Contact sheet preview256 chỉ để trình bày, không phải multi-scale model inference. PNG/NPZ có flag post-test; fixed0..1 probabilities, padding gray/NPZ0.','',
        '## 11. GPU memory, duration và software','',
        f"GPU {result['environment']['gpu']}; torch {result['environment']['torch']}; torchvision {result['environment']['torchvision']}; CUDA {result['environment']['cuda_runtime']}. B1 FP32; không suy diễn B2/B4.",'',
        f"TRAIN+VAL có instrumentation/checkpoint={result['training_validation_duration_seconds']:.2f}s; mean recorded epoch={result['mean_epoch_seconds']:.2f}s. Không phải factory full-hybrid latency/throughput benchmark.",'',
        '| PyTorch allocator | Bytes | MiB |','|---|---:|---:|']
    for key in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'):
        value=result['training_vram'][key];lines.append(f"| {key} | {value} | {value/1024**2:.3f} |")
    lines+=['',f"Cleanup về warm allocated baseline: {result['cleanup_to_warm_baseline']}. Đây là allocator của process, không phải tổng VRAM toàn máy.",'',
        '- Dedicated trước training: **28 passed,19.25s**, actual CPU+eager CUDA512 NG/Good, exact old loss/initialization/masks/normalization/valid pixels, TEST exclusion và OOM fail-closed. Có OOM thì STOP, không đổi batch/precision/model/patch/checkpointing.',
        f"- Full regression sau training: **{passed} passed**, {warnings or 0} warning(s), {seconds}s; frontend build/API/anomaly/FAISS smoke PASS. Cảnh báo FAISS/NumPy deprecated API cũ nếu có; không đổi dependency để che warning.",
        '- '+scope,'','Tests chỉ là software-contract evidence, không phải chất lượng model hoặc acceptance.','',
        '## 12. Integrity và giới hạn khoa học','',
        f"{integrity['protected_count']} file được bảo vệ và {integrity['preexisting_python_count']} Python baseline không thay đổi, gồm Phase6/7/8 và ledger TEST. Pip check cả .venv/.venv-gpu/.venv-tensorrt PASS; dependency/RECORD fingerprints không đổi.",'',
        '- Hai fabric vẫn INACTIVE, active_reference=null; không registry registration/activation, anomaly/FAISS/reference/threshold/API runtime changes. FP16 vẫn REJECTED, không fallback/TensorRT export.',
        '- Không Real_Wanek_Data, không production-trained candidate/acceptance claim; release vẫn **BLOCKED BY DATA / TRAINED CANDIDATE**; acceptance metrics production chưa có vẫn null.',
        '- VAL/test canonical mỗi partition chỉ có một connected lineage component: không coi run một seed trên Mock là production-generalization/statistical-significance evidence. TEST consumed Phase7, không re-evaluate bằng Phase9.',
        '- Nếu cần final comparison độc lập: phải có holdout Mock mới untouched hoặc Wanek mới phù hợp; không biến historical/postmortem/test cũ thành fresh locked evidence.',
        '',f"Artifact manifest SHA256 `{sha(directory/'artifact_manifest_sha256.json')}`; {len(manifest['files'])} files + manifest tự loại khỏi hash đệ quy. Metadata/partition/native512/source-target counts đã được audit riêng.",'',
        '```','============================================================','MOCK MVP PHASE 9 COMPLETE','STATUS: WAITING FOR USER REVIEW','',
        'POST-TEST DEVELOPMENT EXPERIMENT','CANONICAL MOCK TEST WAS NOT RE-EVALUATED','NO PRODUCTION CLAIMS','============================================================','```','']
    with (ROOT/'docs/training/mock_phase_9_resolution512_report.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines))
    print(json.dumps(dict(phase='MOCK MVP PHASE9',classification=report['classification'],reports_created=True,**FLAGS)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True)
    parser.add_argument('--classification',required=True,type=int,choices=range(6));parser.add_argument('--rationale',default='')
    parser.add_argument('--representation-interpretation',default='')
    parser.add_argument('--integrity');parser.add_argument('--regression-log');args=parser.parse_args()
    create(args.version,args.classification,args.rationale,args.integrity,args.regression_log,args.representation_interpretation)
