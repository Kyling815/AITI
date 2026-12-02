"""One fixed100-epoch Phase9 resolution experiment; post_test_development=true. NO TEST."""
import argparse
import gc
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
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torchvision
from backend.app.ai.mock_resolution512 import (
    FLAGS,CLASSIFICATIONS,OOM_MESSAGE,Phase9Source,make_loader,epoch_512,bn_snapshot,assert_bn,
    checkpoint_metadata,save_checkpoint,load_checkpoint,oom_guard,
)
from backend.app.ai.mock_mvp_training import (
    ARCHITECTURE,CLASSES,MANIFEST_SHA,SPLIT_SHA,INVENTORY_SHA,SELECTION_RULE,
    build_mvp,initialization_control,is_better,state_digest,
)
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.mock_training_loop import MockMaskedLoss,build_mock_optimizer
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.ai.mock_checkpoint_io import atomic_write
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import is_link
from scripts.mock_mvp_recovery import _cpu,_finite,_digest
from scripts.audit_mock_phase8 import sha
from scripts.mock_resolution512_artifacts import (
    json_new,VISUAL_SELECTION,write_visualizations,write_curves,write_confusion,
    write_class_csv,comparison,artifact_manifest,
)

DEV_ROOT=ROOT/'docs/training/development/mock_phase_9'
BASELINE=ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_metrics.json'
LEDGER=ROOT/'docs/training/development/mock_phase_7/test_consumption_v1.json'
LEDGER_SHA='de18a2910a4068c563a09ce5d25c70ef396af8ed92ef111f35d6b21ddf255a80'


def memory():
    return dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        device_total_bytes=torch.cuda.get_device_properties(0).total_memory,device_free_bytes=torch.cuda.mem_get_info()[0])


def new_directory(version):
    if not re.fullmatch(r'[0-9]{8}_resolution512_v1',version):raise ValueError('One fixed safe resolution512_v1 version required')
    if any(p.exists() and is_link(p) for p in (DEV_ROOT,*DEV_ROOT.parents)):raise ValueError('Linked destination forbidden')
    if shutil.disk_usage(ROOT).free<3*1024**3:raise RuntimeError('At least3GiB free required')
    DEV_ROOT.mkdir(parents=True,exist_ok=True);output=DEV_ROOT/version;output.mkdir(exist_ok=False);return output


def save_recovery(output,model,optimizer,history,best_payload,config,environment,elapsed):
    rng=np.random.get_state()
    payload=dict(schema='MOCK_PHASE9_RECOVERY_V1',candidate_type='RECOVERY_ONLY_NOT_A_RELEASE_CANDIDATE',
        config_sha256=_digest(config),environment_sha256=_digest(environment),model_state=_cpu(model.state_dict()),
        optimizer_state=_cpu(optimizer.state_dict()),history=history,best_checkpoint=best_payload,
        epoch=history[-1]['epoch'],elapsed_seconds=elapsed,
        rng=dict(python=random.getstate(),numpy=[rng[0],rng[1].tolist(),*rng[2:]],torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all()),**FLAGS)
    if not _finite(payload):raise ValueError('Nonfinite recovery state')
    atomic_write(output/'last_training_state.pt',lambda stream:torch.save(payload,stream))


def run(version,preflight,dedicated_log,resolution_audit):
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError('Approved RTX3050 eager CUDA required; no fallback')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    audit=json.loads(Path(preflight).read_text(encoding='utf-8'));protected={r['path']:r['sha256'] for r in audit['protected_files']}
    for path in (BASELINE,LEDGER):
        if sha(path)!=protected.get(path.relative_to(ROOT).as_posix()):raise ValueError('Historical anchor changed')
    if sha(LEDGER)!=LEDGER_SHA:raise ValueError('Frozen TEST ledger changed')
    baseline=json.loads(BASELINE.read_text(encoding='utf-8'))
    if baseline['epoch']!=74 or baseline['metrics']['macro_foreground_dice']!=.43346002563574837:raise ValueError('Wrong Phase6 reference baseline')
    tests=Path(dedicated_log).read_text(encoding='utf-8')
    if ' passed in ' not in tests or ' failed' in tests or 'ERROR ' in tests:raise ValueError('Dedicated reviewed software tests must pass before training')
    spatial=json.loads(Path(resolution_audit).read_text(encoding='utf-8'))
    if spatial['defect_images']!=100 or spatial['good_images']!=110 or not spatial['post_test_development']:raise ValueError('Complete TRAIN/VAL-only resolution audit required')
    source=Phase9Source(ROOT/'Data/Mock_Data');train=source.dataset('train');validation=source.dataset('validation')
    if {r['sample_id'] for r in spatial['per_image']}!={s.sample_id for s,_ in source.records if s.label!='normal'}:
        raise ValueError('Resolution audit sample membership mismatch')
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    if any(registry['fabrics'][k]['status']!='INACTIVE' or registry['fabrics'][k]['active_reference'] is not None for k in ('fabric_001','fabric_002')):
        raise ValueError('Production references must remain INACTIVE')
    model,control=build_mvp(),build_mock_baseline(seed=42)
    registered=registry['shared_backbone']
    with torch.random.fork_rng(devices=[]):
        anomaly=SharedDenseResNet18(backbone_version=registered['backbone_version'],device='cpu',
            use_pretrained_weights=registered['use_pretrained_weights'],adapter_path=str(ROOT/registered['adapter_path']))
    initialization=initialization_control(model,control,[anomaly.model]+([anomaly.adapter] if anomaly.adapter is not None else []))
    fresh=build_mvp()
    if any(not torch.equal(p,dict(fresh.named_parameters())[name]) for name,p in model.named_parameters()):raise ValueError('Phase6 fresh trainable parameters changed')
    initialization.update(trainable_parameters_bitwise_equal_fresh_phase6=True,fresh_state_sha256=state_digest(model),trained_weights_loaded=False)
    del fresh,control,anomaly
    output=new_directory(version);json_new(output/'resolution_audit.json',spatial)
    if sha(output/'resolution_audit.json')!=sha(resolution_audit):raise ValueError('Predeclared audit copy mismatch')
    config=dict(phase='MOCK MVP PHASE9',version=version,experiment_type='POST-TEST DEVELOPMENT',
        hypothesis='Only whole-image input256->512; small/thin spatial representation, not another loss hypothesis',
        preferred_baseline='Phase6 BEST74; Phase8 is frozen negative experiment, never promoted or warm start',
        architecture_version=ARCHITECTURE,encoder='Independent ResNet18 ImageNet1K_V1',
        pretrained_weights_sha256=model.encoder_weights_sha256,decoder_widths=[128,64,32,16,16],final_activation='Identity',
        head='Conv1x1 16->9 raw logits',parameter_count=12461017,taxonomy=list(CLASSES),
        seed=42,input_size=512,batch_size=1,precision='FP32',optimizer='AdamW',encoder_lr=3e-5,decoder_head_lr=3e-4,weight_decay=.01,
        loss='EXACT Phase6: .5 mean unweighted CE over valid pixels + .5 GT-present foreground Dice IDs1..8; Good graph-connected Dice0',
        loss_implementation='Unmodified backend.app.ai.mock_training_loop.MockMaskedLoss',
        balanced_ce=False,class_weights=None,focal=False,tversky=False,boundary_loss=False,hard_mining=False,
        max_epochs=100,early_stopping=False,hyperparameter_search=False,scheduler=None,amp=False,fp16=False,tf32=False,bn_running_stats_frozen=True,
        train_preprocessing=MockPreprocessingConfig(image_size=512).model_dump(),
        validation_preprocessing=MockPreprocessingConfig(image_size=512,train_augmentation=False).model_dump(),
        normalization='RGBfloat32[0,1]; ImageNet mean/std exactly once inside model',
        geometry='1280x960 ->512x384 isotropic content, padding64 top/bottom; bilinear image/nearest GT; valid padding excluded',
        augmentation_caution='Same seed/config/meaning as Phase6; raster shape/noise draw count and FG-retention fallback can differ as inherent resolution effects; do not claim pixelwise-identical augmentation',
        patches=False,crops=False,sliding_windows=False,multiscale_input=False,pyramid_inference=False,
        manifest_sha256=MANIFEST_SHA,split_sha256=SPLIT_SHA,source_inventory_sha256=INVENTORY_SHA,counts={'train':172,'validation':38},
        canonical_test_forbidden=True,phase7_ledger_sha256=sha(LEDGER),phase6_baseline_metrics_sha256=sha(BASELINE),
        initialization_control=initialization,initialization_source='Fresh Phase6 build_mvp(seed42 ImageNetV1), never Phase6/8 BEST/FINAL',
        checkpoint_selection=SELECTION_RULE,visual_selection=VISUAL_SELECTION,
        representation_protocol=spatial['representation_protocol'],classification_labels=list(CLASSIFICATIONS),
        classification_policy='Exactly one qualitative A/B/C/D/E/F from full development evidence; no production thresholds',
        oom_policy=OOM_MESSAGE+'; STOP no retry, AMP/FP16, architecture/crop/patch/gradient-checkpoint fallback',
        software_regression_policy='Historical software-contract tests may touch canonical TEST with old untrained models; NO Phase9 weights/inference/quality on TEST',
        future_independent_evaluation='Requires NEW untouched Mock holdout or NEW Wanek data',
        preflight_sha256=sha(preflight),dedicated_test_log_sha256=sha(dedicated_log),resolution_audit_sha256=sha(resolution_audit),
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in ('backend/app/ai','scripts') for p in sorted((ROOT/folder).glob('*.py'))},
        no_automatic_recovery_or_training_retries=True,**FLAGS)
    json_new(output/'run_config.json',config)
    def blocked(payload):json_new(output/'failure.json',payload)
    def train_fixed():
        with torch.no_grad():a=torch.ones((16,16),device='cuda');b=a@a
        del a,b;torch.cuda.empty_cache();warm=memory()
        gpu_model=model.to('cuda');optimizer=build_mock_optimizer(gpu_model);criterion=MockMaskedLoss();frozen=bn_snapshot(gpu_model)
        environment=dict(python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),
            numpy=np.__version__,cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0),compute_capability=list(torch.cuda.get_device_capability(0)),
            gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch_cpu_threads=2,
            nvidia_smi=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],
                check=True,capture_output=True,text=True).stdout.strip(),deterministic_algorithms=True,cudnn_deterministic=True,tf32=False,amp=False,fp16=False,**FLAGS)
        json_new(output/'environment.json',environment)
        torch.cuda.reset_peak_memory_stats();history=[];best=None;best_epoch=None;best_payload=None;last=0;start=time.perf_counter()
        print(json.dumps(dict(event='PREDECLARED',version=version,input_size=512,selection=SELECTION_RULE,**FLAGS)),flush=True)
        with (output/'epochs.jsonl').open('x',encoding='utf-8') as stream:
            initial=epoch_512(gpu_model,make_loader(validation,epoch=0),device='cuda',epoch=0,frozen_bn=frozen)
            row=dict(epoch=0,train=None,validation=initial,new_best=False,duration_seconds=time.perf_counter()-start,**FLAGS)
            history.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            for epoch in range(1,101):
                epoch_start=time.perf_counter()
                def progress(partition):return lambda n:print(json.dumps(dict(event='BATCH',epoch=epoch,partition=partition,done=n,**FLAGS)),flush=True)
                training=epoch_512(gpu_model,make_loader(train,epoch=epoch),device='cuda',epoch=epoch,optimizer=optimizer,
                    criterion=criterion,progress=progress('train'),frozen_bn=frozen)
                valid=epoch_512(gpu_model,make_loader(validation,epoch=epoch),device='cuda',epoch=epoch,
                    criterion=criterion,progress=progress('validation'),frozen_bn=frozen)
                better=is_better(valid,best)
                if better:
                    best,best_epoch=valid,epoch;metadata=checkpoint_metadata(epoch,valid,'best',version)
                    save_checkpoint(output/'best_checkpoint.pt',gpu_model,metadata)
                    best_payload=dict(metadata=metadata,model_state=_cpu(gpu_model.state_dict()))
                row=dict(epoch=epoch,train=training,validation=valid,new_best=better,best_epoch_so_far=best_epoch,
                    duration_seconds=time.perf_counter()-epoch_start,**FLAGS)
                history.append(row);save_recovery(output,gpu_model,optimizer,history,best_payload,config,environment,time.perf_counter()-start)
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();last=epoch
                print(json.dumps(dict(event='EPOCH_COMPLETE',epoch=epoch,best_epoch=best_epoch,train_loss=training['losses']['total'],
                    validation_loss=valid['losses']['total'],macro_dice=valid['metrics']['macro_foreground_dice'],macro_iou=valid['metrics']['macro_foreground_iou'],
                    coverage=valid['metrics']['collapse']['gt_present_classes_dice_gt0'],yarn_dice=valid['rare_class_diagnostics'][CLASSES[1]]['dice'],
                    foreign_dice=valid['rare_class_diagnostics'][CLASSES[3]]['dice'],good_mean=valid['good_images']['mean'],
                    duration_seconds=row['duration_seconds'],**FLAGS)),flush=True)
        duration=time.perf_counter()-start;training_memory=memory();final=history[-1]['validation']
        save_checkpoint(output/'final_checkpoint.pt',gpu_model,checkpoint_metadata(100,final,'final',version))
        json_new(output/'best_metrics.json',best);json_new(output/'final_metrics.json',final)
        best_sha=sha(output/'best_checkpoint.pt');assert_bn(gpu_model,frozen)
        del optimizer,criterion,best_payload;gc.collect();torch.cuda.empty_cache()
        metadata=load_checkpoint(output/'best_checkpoint.pt',gpu_model,kind='best')
        selected={}
        for c in (1,3):
            sample=next(s for s,_ in validation.records if s.binary_class_name==CLASSES[c]);selected[sample.sample_id]=c
        (output/'representation').mkdir(exist_ok=False);feature=[];captures=[];items=[]
        hook=gpu_model.decoder[4].register_forward_hook(lambda m,a,out:feature.__setitem__(slice(None),[out.detach()]))
        def capture(raw,batch,logits):
            sid=raw['sample_id'][0]
            items.append(dict(sample_id=sid,is_good=bool(raw['is_good'][0]),image=batch.image[0].detach().cpu().permute(1,2,0).numpy().copy(),
                target=batch.mask[0].cpu().numpy().copy(),valid=batch.valid_pixels[0].cpu().numpy().copy(),
                prediction=logits.argmax(1)[0].cpu().numpy().copy(),probabilities=logits.softmax(1)[0].cpu().numpy().copy()))
            if sid in selected:
                if len(feature)!=1 or feature[0].shape!=(1,16,512,512):raise ValueError('Actual16-D native512 pre-head required')
                path=output/'representation'/(sid+'.npz')
                with path.open('xb') as stream:
                    np.savez_compressed(stream,prehead=feature[0][0].cpu().numpy(),logits=logits[0].cpu().numpy(),
                        target=batch.mask[0].cpu().numpy(),valid_pixels=batch.valid_pixels[0].cpu().numpy(),
                        head_weight=gpu_model.head.weight.detach().cpu().numpy()[:,:,0,0],head_bias=gpu_model.head.bias.detach().cpu().numpy(),
                        post_test_development=np.array(True))
                captures.append(dict(sample_id=sid,class_id=selected[sid],path=path.relative_to(output).as_posix(),sha256=sha(path),**FLAGS))
        try:verified=epoch_512(gpu_model,make_loader(validation,epoch=best_epoch),device='cuda',epoch=best_epoch,capture=capture,frozen_bn=frozen)
        finally:hook.remove();feature.clear()
        if verified!=best or sha(output/'best_checkpoint.pt')!=best_sha:raise ValueError('Frozen BEST re-verification mismatch')
        if len(captures)!=2:raise ValueError('Bounded2 canonical validation representation captures required')
        json_new(output/'representation_capture.json',dict(protocol=config['representation_protocol'],samples=captures,best_checkpoint_sha256=best_sha))
        visuals=write_visualizations(output,items);del items
        write_curves(output/'curves.png',history);write_confusion(output/'confusion_matrix_validation.png',best)
        write_class_csv(output/'per_class_metrics.csv',best,final);compared=comparison(baseline,best)
        json_new(output/'phase6_vs_phase9_validation.json',compared)
        result=dict(phase='MOCK MVP PHASE9',version=version,configuration=config,environment=environment,initial_validation=initial,
            history=history,best_epoch=best_epoch,final_epoch=100,best=best,final=final,epochs_completed=100,optimizer_steps=17200,
            best_checkpoint=dict(path=(output/'best_checkpoint.pt').relative_to(ROOT).as_posix(),sha256=best_sha,metadata=metadata),
            final_checkpoint=dict(path=(output/'final_checkpoint.pt').relative_to(ROOT).as_posix(),sha256=sha(output/'final_checkpoint.pt')),
            best_validation_reverification_exact=True,frozen_batchnorm_unchanged=True,training_validation_duration_seconds=duration,
            mean_epoch_seconds=sum(r['duration_seconds'] for r in history[1:])/100,warm_vram=warm,training_vram=training_memory,
            visualizations=visuals,comparison=compared,phase9_test_prediction_count=0,test_quality_metrics=None,real_wanek_evaluated=False,**FLAGS)
        del gpu_model,frozen;gc.collect();torch.cuda.empty_cache()
        # The outer CPU model variable refers to the same moved model; clear it below before cleanup check.
        return result
    try:result=oom_guard(train_fixed,blocked)
    except torch.cuda.OutOfMemoryError:raise
    except Exception as exc:
        if not (output/'failure.json').exists():json_new(output/'failure.json',dict(reason=str(exc),automatic_retries=0,**FLAGS))
        raise
    del model;gc.collect();torch.cuda.empty_cache()
    result['vram_after_cleanup']=memory();result['cleanup_to_warm_baseline']=result['vram_after_cleanup']['allocated_bytes']==result['warm_vram']['allocated_bytes']
    if not result['cleanup_to_warm_baseline']:raise ValueError('CUDA cleanup failed')
    subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),str(ROOT/'scripts/analyze_mock_resolution512.py'),'--representation',str(output)],cwd=ROOT,check=True)
    result['representation_analysis']=json.loads((output/'representation_analysis.json').read_text(encoding='utf-8'))
    if sha(LEDGER)!=LEDGER_SHA:raise ValueError('Frozen TEST ledger changed')
    json_new(output/'result.json',result);manifest=artifact_manifest(output)
    print(json.dumps(dict(event='COMPLETE',epochs=100,best_epoch=result['best_epoch'],artifacts=len(manifest['files']),**FLAGS)),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True)
    parser.add_argument('--preflight',required=True);parser.add_argument('--dedicated-log',required=True);parser.add_argument('--resolution-audit',required=True)
    args=parser.parse_args()
    try:run(args.version,args.preflight,args.dedicated_log,args.resolution_audit)
    except torch.cuda.OutOfMemoryError:print(OOM_MESSAGE,flush=True);sys.exit(75)
