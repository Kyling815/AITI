"""One fixed Phase8 100-epoch experiment. post_test_development=true. NO TEST."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torchvision
from backend.app.ai.mock_balanced_ce import (
    FLAGS, CLASSIFICATIONS, BalancedCELoss, epoch_balanced, bn_snapshot, assert_bn,
    checkpoint_metadata, save_checkpoint, load_checkpoint,
)
from backend.app.ai.mock_mvp_training import (
    ARCHITECTURE, CLASSES, MANIFEST_SHA, SPLIT_SHA, INVENTORY_SHA, SELECTION_RULE,
    Phase6MockSource, build_mvp, initialization_control, make_mvp_loader, is_better, state_digest,
)
from backend.app.ai.mock_training_loop import build_mock_optimizer
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.ai.mock_checkpoint_io import atomic_write
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import is_link
from scripts.mock_balanced_artifacts import (
    json_new, VISUAL_SELECTION, write_curves, write_confusion, write_class_csv,
    write_visualizations, comparison, artifact_manifest,
)
from scripts.mock_mvp_recovery import _cpu, _finite, _digest
from scripts.audit_mock_phase8 import sha

DEV_ROOT=ROOT/'docs/training/development/mock_phase_8'
BASELINE=ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_metrics.json'
LEDGER=ROOT/'docs/training/development/mock_phase_7/test_consumption_v1.json'
LEDGER_SHA='de18a2910a4068c563a09ce5d25c70ef396af8ed92ef111f35d6b21ddf255a80'


def memory():
    return dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        device_total_bytes=torch.cuda.get_device_properties(0).total_memory,device_free_bytes=torch.cuda.mem_get_info()[0])


def new_directory(version):
    if not re.fullmatch(r'[0-9]{8}_balanced_ce_v1',version):raise ValueError('One fixed safe Phase8 version required')
    if any(p.exists() and is_link(p) for p in (DEV_ROOT,*DEV_ROOT.parents)):raise ValueError('Linked destination forbidden')
    if shutil.disk_usage(ROOT).free<2*1024**3:raise RuntimeError('At least2GiB free required')
    DEV_ROOT.mkdir(parents=True,exist_ok=True)
    output=DEV_ROOT/version;output.mkdir(exist_ok=False);return output


def save_recovery(output, model, optimizer, history, best_payload, config, environment, elapsed):
    """Durable exact epoch state; no automatic resume, retry, or alternative initialization."""
    numpy_rng=np.random.get_state()
    payload=dict(schema='MOCK_PHASE8_RECOVERY_V1',candidate_type='RECOVERY_ONLY_NOT_A_RELEASE_CANDIDATE',
        config_sha256=_digest(config),environment_sha256=_digest(environment),
        model_state=_cpu(model.state_dict()),optimizer_state=_cpu(optimizer.state_dict()),
        history=history,best_checkpoint=best_payload,epoch=history[-1]['epoch'],elapsed_seconds=elapsed,
        rng=dict(python=random.getstate(),numpy=[numpy_rng[0],numpy_rng[1].tolist(),*numpy_rng[2:]],
            torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all()),**FLAGS)
    if not _finite(payload):raise ValueError('Nonfinite recovery state')
    atomic_write(output/'last_training_state.pt',lambda stream:torch.save(payload,stream))


def run(version, preflight, dedicated_log):
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError('Approved eager RTX3050 required; no fallback')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if memory()['device_free_bytes']<1024**3:raise RuntimeError('Less than1GiB GPU free')
    audit=json.loads(Path(preflight).read_text(encoding='utf-8'))
    protected={row['path']:row['sha256'] for row in audit['protected_files']}
    # Check immutable prior evidence as bytes, never load old trained weights.
    for path in (BASELINE,LEDGER):
        if sha(path)!=protected.get(path.relative_to(ROOT).as_posix()):raise ValueError('Historical anchor changed')
    if sha(LEDGER)!=LEDGER_SHA:raise ValueError('Frozen TEST consumption ledger changed')
    baseline_metrics=json.loads(BASELINE.read_text(encoding='utf-8'))
    if baseline_metrics['epoch']!=74 or baseline_metrics['metrics']['macro_foreground_dice']!=.43346002563574837:
        raise ValueError('Wrong Phase6 validation baseline')
    test_log=Path(dedicated_log).read_text(encoding='utf-8')
    if 'passed' not in test_log or ' failed' in test_log or 'ERROR ' in test_log:raise ValueError('Dedicated tests must pass first')
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    if any(registry['fabrics'][k]['status']!='INACTIVE' or registry['fabrics'][k]['active_reference'] is not None for k in ('fabric_001','fabric_002')):
        raise ValueError('Production references must remain INACTIVE')
    source=Phase6MockSource(ROOT/'Data/Mock_Data')
    train,validation=source.dataset('train'),source.dataset('validation')
    # Preflight prescribed reduction domain: no pixel reads from TEST.
    for dataset in (train,validation):
        for index in range(len(dataset)):
            item=dataset[index]
            labels=item['mask'][item['valid_pixels']]
            if not (labels==0).any():raise ValueError('Valid background required for prescribed balanced CE')
    model,control=build_mvp(),build_mock_baseline(seed=42)
    registered=registry['shared_backbone']
    with torch.random.fork_rng(devices=[]):
        anomaly=SharedDenseResNet18(backbone_version=registered['backbone_version'],device='cpu',
            use_pretrained_weights=registered['use_pretrained_weights'],adapter_path=str(ROOT/registered['adapter_path']))
    init=initialization_control(model,control,[anomaly.model]+([anomaly.adapter] if anomaly.adapter is not None else []))
    init['fresh_model_state_sha256']=state_digest(model)
    init['phase6_or_phase7_weights_loaded']=False
    del control,anomaly
    output=new_directory(version)
    with torch.no_grad():a=torch.ones((16,16),device='cuda');b=a@a
    del a,b;torch.cuda.empty_cache();warm=memory()
    model=model.to('cuda');optimizer=build_mock_optimizer(model);criterion=BalancedCELoss()
    frozen=bn_snapshot(model)
    environment=dict(python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),numpy=np.__version__,cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),compute_capability=list(torch.cuda.get_device_capability(0)),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch_cpu_threads=2,
        nvidia_smi=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],
            check=True,capture_output=True,text=True).stdout.strip(),deterministic_algorithms=True,
        cudnn_deterministic=True,tf32=False,amp=False,fp16=False,**FLAGS)
    source_files=[*sorted((ROOT/'backend/app/ai').glob('mock_*.py')),
        ROOT/'scripts/run_mock_balanced_ce.py',ROOT/'scripts/mock_balanced_artifacts.py',ROOT/'scripts/audit_mock_phase8.py']
    config=dict(phase='MOCK MVP PHASE8',version=version,experiment_type='POST-TEST DEVELOPMENT',
        hypothesis='Single change: foreground/background-balanced CE recovers Yarn/Foreign without destroying learned classes',
        architecture_version=ARCHITECTURE,encoder='Independent ResNet18 ImageNet1K_V1',
        pretrained_weights_sha256=model.encoder_weights_sha256,decoder_widths=[128,64,32,16,16],
        final_activation='Identity',head='Conv1x1 16->9 raw logits',parameter_count=12461017,taxonomy=list(CLASSES),
        seed=42,batch_size=1,input_size=256,precision='FP32',optimizer='AdamW',encoder_lr=3e-5,
        decoder_head_lr=3e-4,weight_decay=.01,optimizer_defaults=optimizer.defaults,
        only_learning_change='NG CE=.5meanCE(valid GT1..8)+.5meanCE(valid GT0); Good CE=meanCE(valid GT0), not halved',
        loss='0.5 CE_balanced +0.5 EXACT Phase4 GT-present foreground Dice (delegated verbatim)',
        dice_policy='IDs1..8 only; GT-present classes only; Good graph-connected0; absent classes never rewarded',
        empty_background_policy='Fail closed if any image has no valid background; checked TRAIN/VAL before training',
        diagnostic_ce_policy='FG CE: mean over NG images only/null if none; BG CE: mean over all images; no pixel weights',
        class_weights=None,focal=False,scheduler=None,amp=False,fp16=False,tf32=False,bn_running_stats_frozen=True,
        max_epochs=100,early_stopping=False,hyperparameter_search=False,initialization_control=init,
        initialization_source='Fresh seed42 + ImageNet1K_V1; never Phase6/Phase7 trained state',
        train_preprocessing=MockPreprocessingConfig().model_dump(),
        validation_preprocessing=MockPreprocessingConfig(train_augmentation=False).model_dump(),
        normalization='RGBfloat32[0,1]; exactly-once ImageNet inside model',
        manifest_sha256=MANIFEST_SHA,split_sha256=SPLIT_SHA,source_inventory_sha256=INVENTORY_SHA,
        counts={'train':172,'validation':38},test_partition_forbidden=True,checkpoint_selection=SELECTION_RULE,
        visual_selection=VISUAL_SELECTION,classification_labels=list(CLASSIFICATIONS),
        classification_policy='Exactly one qualitative A/B/C/D/E from complete validation evidence; no invented production thresholds',
        canonical_test_status='Consumed Phase7; not loaded/decoded/evaluated by Phase8; ledger immutable',
        future_independent_evaluation='Requires NEW untouched Mock holdout or NEW Wanek data',
        phase6_validation_baseline_sha256=sha(BASELINE),phase7_ledger_sha256=sha(LEDGER),
        preflight_sha256=sha(preflight),dedicated_test_log_sha256=sha(dedicated_log),
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in source_files},
        recovery='Durable exact model/AdamW/RNG/history/BEST each epoch; no automatic restart or training retry',**FLAGS)
    json_new(output/'run_config.json',config);json_new(output/'environment.json',environment)
    print(json.dumps(dict(event='PREDECLARED',version=version,selection=SELECTION_RULE,**FLAGS)),flush=True)
    torch.cuda.reset_peak_memory_stats();history=[];best=None;best_epoch=None;best_payload=None;last=0
    start=time.perf_counter()
    try:
        with (output/'epochs.jsonl').open('x',encoding='utf-8') as stream:
            initial=epoch_balanced(model,make_mvp_loader(validation,epoch=0),device='cuda',epoch=0,frozen_bn=frozen)
            row=dict(epoch=0,train=None,validation=initial,new_best=False,duration_seconds=time.perf_counter()-start,**FLAGS)
            history.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            for epoch in range(1,101):
                epoch_start=time.perf_counter()
                def progress(partition):
                    return lambda n:print(json.dumps(dict(event='BATCH',epoch=epoch,partition=partition,done=n,**FLAGS)),flush=True)
                training=epoch_balanced(model,make_mvp_loader(train,epoch=epoch),device='cuda',epoch=epoch,
                    optimizer=optimizer,criterion=criterion,progress=progress('train'),frozen_bn=frozen)
                valid=epoch_balanced(model,make_mvp_loader(validation,epoch=epoch),device='cuda',epoch=epoch,
                    criterion=criterion,progress=progress('validation'),frozen_bn=frozen)
                better=is_better(valid,best)
                if better:
                    best,best_epoch=valid,epoch
                    meta=checkpoint_metadata(epoch,valid,'best',version)
                    save_checkpoint(output/'best_checkpoint.pt',model,meta)
                    best_payload=dict(metadata=meta,model_state=_cpu(model.state_dict()))
                row=dict(epoch=epoch,train=training,validation=valid,duration_seconds=time.perf_counter()-epoch_start,
                    new_best=better,best_epoch_so_far=best_epoch,**FLAGS)
                history.append(row)
                save_recovery(output,model,optimizer,history,best_payload,config,environment,time.perf_counter()-start)
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();last=epoch
                print(json.dumps(dict(event='EPOCH_COMPLETE',epoch=epoch,train_loss=training['losses']['total'],
                    validation_loss=valid['losses']['total'],macro_dice=valid['metrics']['macro_foreground_dice'],
                    macro_iou=valid['metrics']['macro_foreground_iou'],best_epoch=best_epoch,
                    recovered_classes=valid['metrics']['collapse']['gt_present_classes_dice_gt0'],
                    yarn_dice=valid['rare_class_diagnostics'][CLASSES[1]]['dice'],
                    foreign_dice=valid['rare_class_diagnostics'][CLASSES[3]]['dice'],
                    good_fg_mean=valid['good_images']['mean'],duration_seconds=row['duration_seconds'],**FLAGS)),flush=True)
        duration=time.perf_counter()-start;training_memory=memory();final=history[-1]['validation']
        save_checkpoint(output/'final_checkpoint.pt',model,checkpoint_metadata(100,final,'final',version))
        json_new(output/'best_metrics.json',best);json_new(output/'final_metrics.json',final)
        frozen_best_sha=sha(output/'best_checkpoint.pt');assert_bn(model,frozen)
        del optimizer,criterion,best_payload;gc.collect();torch.cuda.empty_cache()
        metadata=load_checkpoint(output/'best_checkpoint.pt',model,kind='best');items=[]
        def capture(raw,batch,logits):
            items.append(dict(sample_id=raw['sample_id'][0],is_good=bool(raw['is_good'][0]),
                image=batch.image[0].detach().cpu().permute(1,2,0).numpy().copy(),
                target=batch.mask[0].cpu().numpy().copy(),valid=batch.valid_pixels[0].cpu().numpy().copy(),
                prediction=logits.argmax(1)[0].cpu().numpy().copy(),probabilities=logits.softmax(1)[0].cpu().numpy().copy()))
        verified=epoch_balanced(model,make_mvp_loader(validation,epoch=best_epoch),device='cuda',epoch=best_epoch,
            capture=capture,frozen_bn=frozen)
        if verified!=best or sha(output/'best_checkpoint.pt')!=frozen_best_sha:raise ValueError('BEST validation/state mismatch')
        visuals=write_visualizations(output,items);del items
        write_curves(output/'curves.png',history);write_confusion(output/'confusion_matrix_validation.png',best)
        write_class_csv(output/'per_class_metrics.csv',best,final)
        compared=comparison(baseline_metrics,best);json_new(output/'phase6_vs_phase8_validation.json',compared)
        result=dict(phase='MOCK MVP PHASE8',version=version,configuration=config,environment=environment,
            initial_validation=initial,history=history,best_epoch=best_epoch,final_epoch=100,best=best,final=final,
            epochs_completed=100,optimizer_steps=sum(x['train']['optimizer_steps'] for x in history[1:]),
            best_checkpoint=dict(path=(output/'best_checkpoint.pt').relative_to(ROOT).as_posix(),sha256=frozen_best_sha,metadata=metadata),
            final_checkpoint=dict(path=(output/'final_checkpoint.pt').relative_to(ROOT).as_posix(),sha256=sha(output/'final_checkpoint.pt')),
            best_validation_reverification_exact=True,frozen_batchnorm_unchanged=True,
            training_validation_duration_seconds=duration,mean_epoch_seconds=sum(x['duration_seconds'] for x in history[1:])/100,
            warm_vram=warm,training_vram=training_memory,visualizations=visuals,comparison=compared,
            test_prediction_count=0,test_quality_metrics=None,real_wanek_evaluated=False,**FLAGS)
    except Exception as exc:
        json_new(output/'failure.json',dict(reason=str(exc),last_completed_epoch=last,automatic_retry=False,**FLAGS))
        raise
    del model,frozen;gc.collect();torch.cuda.empty_cache()
    result['vram_after_cleanup']=memory()
    result['cleanup_to_warm_baseline']=result['vram_after_cleanup']['allocated_bytes']==warm['allocated_bytes']
    if not result['cleanup_to_warm_baseline']:raise ValueError('CUDA cleanup failed')
    if sha(LEDGER)!=LEDGER_SHA:raise ValueError('Historical ledger changed')
    json_new(output/'result.json',result);manifest=artifact_manifest(output)
    print(json.dumps(dict(event='COMPLETE',best_epoch=best_epoch,epochs=100,steps=result['optimizer_steps'],
        artifacts=len(manifest['files']),**FLAGS)),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True);parser.add_argument('--preflight',required=True)
    parser.add_argument('--dedicated-log',required=True)
    args=parser.parse_args();run(args.version,args.preflight,args.dedicated_log)
