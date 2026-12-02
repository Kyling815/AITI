"""One approved fresh Phase10 seed.100 epochs; exact Phase9 configuration; NO TEST."""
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
from backend.app.ai.mock_multiseed512 import (SEEDS,FLAGS,ReplicationSource,build_seeded,check_seed,make_loader,epoch_replication,
    metadata,save_checkpoint,load_checkpoint,bn_snapshot,assert_bn)
from backend.app.ai.mock_mvp_training import initialization_control,state_digest,is_better,SELECTION_RULE,CLASSES
from backend.app.ai.mock_model_baseline import build_mock_baseline,tensor_sha256
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.ai.mock_training_loop import MockMaskedLoss,build_mock_optimizer
from backend.app.ai.mock_checkpoint_io import atomic_write
from backend.app.services.mock_dataset_audit import is_link
from scripts.audit_mock_phase8 import sha
from scripts.mock_mvp_recovery import _cpu,_finite,_digest
from scripts.run_mock_resolution512 import memory
from scripts.mock_resolution512_artifacts import json_new,write_curves,write_confusion,write_class_csv,write_visualizations,artifact_manifest

BASELINE=ROOT/'docs/training/development/mock_phase_9/20261021_resolution512_v1'
DEV=ROOT/'docs/training/development/mock_phase_10'
LEDGER=ROOT/'docs/training/development/mock_phase_7/test_consumption_v1.json'
CONTRACT_KEYS=('architecture_version','encoder','pretrained_weights_sha256','decoder_widths','final_activation','head','parameter_count','taxonomy',
    'seed','input_size','batch_size','precision','optimizer','encoder_lr','decoder_head_lr','weight_decay','loss','loss_implementation',
    'balanced_ce','class_weights','focal','tversky','boundary_loss','hard_mining','max_epochs','early_stopping','hyperparameter_search',
    'scheduler','amp','fp16','tf32','bn_running_stats_frozen','train_preprocessing','validation_preprocessing','normalization','geometry',
    'patches','crops','sliding_windows','multiscale_input','pyramid_inference','manifest_sha256','split_sha256','source_inventory_sha256','counts','checkpoint_selection')


def frozen_contract(seed):
    check_seed(seed);reference=json.loads((BASELINE/'run_config.json').read_text(encoding='utf-8'))
    contract={k:reference[k] for k in CONTRACT_KEYS}
    contract['seed']=seed
    for key in ('train_preprocessing','validation_preprocessing'):contract[key]={**contract[key],'seed':seed}
    return contract


def new_directory(version,seed):
    check_seed(seed)
    if not re.fullmatch(r'[0-9]{8}_multiseed512(?:_rerun[1-9][0-9]*)?_v1',version):raise ValueError('Fixed safe version required')
    parent=DEV/version
    if any(p.exists() and is_link(p) for p in (parent,*parent.parents)):raise ValueError('Linked output forbidden')
    if shutil.disk_usage(ROOT).free<3*1024**3:raise RuntimeError('At least3GiB free required')
    parent.mkdir(parents=True,exist_ok=True);output=parent/f'seed{seed}';output.mkdir(exist_ok=False);return output


def save_recovery(output,model,optimizer,history,best,config,environment,elapsed):
    rng=np.random.get_state()
    payload=dict(schema='MOCK_PHASE10_RECOVERY_ONLY_V1',seed=config['seed'],epoch=history[-1]['epoch'],
        candidate_type='RECOVERY_ONLY_NOT_A_RELEASE',config_sha256=_digest(config),environment_sha256=_digest(environment),
        model_state=_cpu(model.state_dict()),optimizer_state=_cpu(optimizer.state_dict()),history=history,best_checkpoint=best,
        elapsed_seconds=elapsed,rng=dict(python=random.getstate(),numpy=[rng[0],rng[1].tolist(),*rng[2:]],
        torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all()),**FLAGS)
    if not _finite(payload):raise ValueError('Nonfinite recovery state')
    atomic_write(output/'last_training_state.pt',lambda stream:torch.save(payload,stream))


def run(version,seed,preflight,dedicated_log):
    check_seed(seed)
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError('RTX3050 eager CUDA FP32 required; no fallback')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    audit=json.loads(Path(preflight).read_text(encoding='utf-8'));protected={r['path']:r['sha256'] for r in audit['protected_files']}
    for path in (BASELINE/'run_config.json',BASELINE/'result.json',BASELINE/'artifact_manifest_sha256.json',LEDGER):
        if sha(path)!=protected.get(path.relative_to(ROOT).as_posix()):raise ValueError('Frozen historical anchor changed')
    for row in json.loads((BASELINE/'artifact_manifest_sha256.json').read_text(encoding='utf-8'))['files']:
        if sha(BASELINE/row['path'])!=row['sha256']:raise ValueError('Immutable Phase9 seed42 artifact changed')
    tests=Path(dedicated_log).read_text(encoding='utf-8')
    if ' passed in ' not in tests or ' failed' in tests or 'ERROR ' in tests:raise ValueError('Dedicated tests must pass BEFORE training')
    source=ReplicationSource(ROOT/'Data/Mock_Data',seed);train=source.dataset('train');validation=source.dataset('validation')
    contract=frozen_contract(seed)
    if train.config.model_dump()!=contract['train_preprocessing'] or validation.config.model_dump()!=contract['validation_preprocessing']:
        raise ValueError('Frozen Phase9 preprocessing differs beyond seed')
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    if any(registry['fabrics'][k]['status']!='INACTIVE' or registry['fabrics'][k]['active_reference'] is not None for k in ('fabric_001','fabric_002')):
        raise ValueError('Fabrics must remain INACTIVE')
    model,control=build_seeded(seed),build_mock_baseline(seed=seed)
    registered=registry['shared_backbone']
    with torch.random.fork_rng(devices=[]):
        anomaly=SharedDenseResNet18(backbone_version=registered['backbone_version'],device='cpu',
            use_pretrained_weights=registered['use_pretrained_weights'],adapter_path=str(ROOT/registered['adapter_path']))
    initialization=initialization_control(model,control,[anomaly.model]+([anomaly.adapter] if anomaly.adapter is not None else []))
    repeated=build_seeded(seed)
    if any(not torch.equal(v,repeated.state_dict()[k]) for k,v in model.state_dict().items()):raise ValueError('Fresh seeded initialization not reproducible')
    initial_hash=state_digest(model)
    old_config=json.loads((BASELINE/'run_config.json').read_text(encoding='utf-8'))
    if initial_hash==old_config['initialization_control']['fresh_state_sha256']:raise ValueError('New seed did not change fresh decoder/head')
    encoder_hash=_digest({k:tensor_sha256(v) for k,v in model.encoder.state_dict().items()})
    decoder_hash=_digest({k:tensor_sha256(v) for k,v in model.state_dict().items() if k.startswith(('decoder.','head.'))})
    previous=DEV/version/'seed1337/run_config.json'
    if seed==2026:
        other=json.loads(previous.read_text(encoding='utf-8'))['initialization_control']
        if decoder_hash==other['decoder_head_initial_sha256'] or encoder_hash!=other['encoder_initial_sha256']:
            raise ValueError('Independent fresh decoder/head and same pretrained encoder required')
    initialization.update(fresh_state_sha256=initial_hash,encoder_initial_sha256=encoder_hash,decoder_head_initial_sha256=decoder_hash,
        same_seed_initialization_bitwise_reproducible=True,trained_weights_loaded=False,seed=seed)
    if model.encoder_weights_sha256!=contract['pretrained_weights_sha256']:raise ValueError('Pretrained encoder changed')
    del repeated,control,anomaly
    output=new_directory(version,seed)
    config=dict(phase='MOCK MVP PHASE10',version=version,seed=seed,experiment_type='POST-TEST DEVELOPMENT REPLICATION ONLY',
        development_baseline='Immutable Phase9 seed42 native512; adopted ONLY as Mock DEVELOPMENT baseline',
        frozen_training_contract=contract,initialization_control=initialization,
        seed_scope='Python/NumPy/Torch CPU/CUDA RNG, fresh decoder/head, TRAIN augmentation and shuffle; same distributions/hyperparameters. VAL tensors unchanged.',
        seed42_rerun=False,baseline_directory=BASELINE.relative_to(ROOT).as_posix(),baseline_config_sha256=sha(BASELINE/'run_config.json'),
        baseline_result_sha256=sha(BASELINE/'result.json'),preflight_sha256=sha(preflight),dedicated_test_log_sha256=sha(dedicated_log),
        canonical_test_forbidden=True,phase7_ledger_sha256=sha(LEDGER),real_wanek_used=False,select_best_seed=False,phase11_started=False,
        oom_policy='STOP without automatic retry or precision/batch/resolution/architecture fallback',
        software_regression_policy='Old TEST loader/untrained software contracts only; NO Phase10 weights/quality on TEST',
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in ('backend/app/ai','scripts') for p in sorted((ROOT/folder).glob('*.py'))},**FLAGS)
    json_new(output/'run_config.json',config)
    with torch.no_grad():a=torch.ones((16,16),device='cuda');b=a@a
    del a,b;torch.cuda.empty_cache();warm=memory()
    model=model.to('cuda');optimizer=build_mock_optimizer(model);criterion=MockMaskedLoss();frozen=bn_snapshot(model)
    environment=dict(python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        numpy=np.__version__,cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0),compute_capability=list(torch.cuda.get_device_capability(0)),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch_cpu_threads=2,
        nvidia_smi=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],check=True,capture_output=True,text=True).stdout.strip(),
        deterministic_algorithms=True,cudnn_deterministic=True,tf32=False,amp=False,fp16=False,**FLAGS)
    json_new(output/'environment.json',environment);torch.cuda.reset_peak_memory_stats()
    history=[];best=None;best_epoch=None;best_payload=None;start=time.perf_counter()
    try:
        with (output/'epochs.jsonl').open('x',encoding='utf-8') as stream:
            initial=epoch_replication(model,make_loader(validation,epoch=0),device='cuda',epoch=0,frozen_bn=frozen)
            row=dict(seed=seed,epoch=0,train=None,validation=initial,new_best=False,**FLAGS)
            history.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            for epoch in range(1,101):
                tick=time.perf_counter()
                def progress(partition):return lambda n:print(json.dumps(dict(event='BATCH',seed=seed,epoch=epoch,partition=partition,done=n,**FLAGS)),flush=True)
                training=epoch_replication(model,make_loader(train,epoch=epoch),device='cuda',epoch=epoch,optimizer=optimizer,
                    criterion=criterion,frozen_bn=frozen,progress=progress('train'))
                valid=epoch_replication(model,make_loader(validation,epoch=epoch),device='cuda',epoch=epoch,criterion=criterion,
                    frozen_bn=frozen,progress=progress('validation'))
                better=is_better(valid,best)
                if better:
                    best,best_epoch=valid,epoch;meta=metadata(seed,epoch,valid,'best',version)
                    save_checkpoint(output/'best_checkpoint.pt',model,meta);best_payload=dict(metadata=meta,model_state=_cpu(model.state_dict()))
                row=dict(seed=seed,epoch=epoch,train=training,validation=valid,new_best=better,best_epoch_so_far=best_epoch,
                    duration_seconds=time.perf_counter()-tick,**FLAGS)
                history.append(row);save_recovery(output,model,optimizer,history,best_payload,config,environment,time.perf_counter()-start)
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                print(json.dumps(dict(event='EPOCH_COMPLETE',seed=seed,epoch=epoch,best_epoch=best_epoch,
                    macro_dice=valid['metrics']['macro_foreground_dice'],coverage=valid['metrics']['collapse']['gt_present_classes_dice_gt0'],
                    yarn_dice=valid['rare_class_diagnostics'][CLASSES[1]]['dice'],foreign_dice=valid['rare_class_diagnostics'][CLASSES[3]]['dice'],
                    good_mean=valid['good_images']['mean'],duration_seconds=row['duration_seconds'],**FLAGS)),flush=True)
        duration=time.perf_counter()-start;vram=memory();final=history[-1]['validation']
        save_checkpoint(output/'final_checkpoint.pt',model,metadata(seed,100,final,'final',version))
        json_new(output/'best_metrics.json',best);json_new(output/'final_metrics.json',final)
        assert_bn(model,frozen);del optimizer,criterion,best_payload;gc.collect();torch.cuda.empty_cache()
        meta=load_checkpoint(output/'best_checkpoint.pt',model,seed=seed,kind='best');items=[]
        def capture(raw,batch,logits):
            items.append(dict(sample_id=raw['sample_id'][0],is_good=bool(raw['is_good'][0]),image=batch.image[0].detach().cpu().permute(1,2,0).numpy().copy(),
                target=batch.mask[0].cpu().numpy().copy(),valid=batch.valid_pixels[0].cpu().numpy().copy(),
                prediction=logits.argmax(1)[0].cpu().numpy().copy(),probabilities=logits.softmax(1)[0].cpu().numpy().copy()))
        verified=epoch_replication(model,make_loader(validation,epoch=best_epoch),device='cuda',epoch=best_epoch,capture=capture,frozen_bn=frozen)
        if verified!=best:raise ValueError('Frozen own BEST validation recheck mismatch')
        visuals=write_visualizations(output,items);del items
        write_curves(output/'curves.png',history);write_confusion(output/'confusion_matrix_validation.png',best);write_class_csv(output/'per_class_metrics.csv',best,final)
        result=dict(phase='MOCK MVP PHASE10',version=version,seed=seed,configuration=config,environment=environment,
            best_epoch=best_epoch,final_epoch=100,epochs_completed=100,optimizer_steps=17200,best=best,final=final,
            best_checkpoint_sha256=sha(output/'best_checkpoint.pt'),final_checkpoint_sha256=sha(output/'final_checkpoint.pt'),
            best_validation_reverification_exact=True,frozen_batchnorm_unchanged=True,training_validation_duration_seconds=duration,
            training_vram=vram,warm_vram=warm,visualizations=visuals,phase10_test_prediction_count=0,test_quality_metrics=None,
            seed42_rerun=False,select_best_seed=False,phase11_started=False,**FLAGS)
        del model,frozen;gc.collect();torch.cuda.empty_cache();result['vram_after_cleanup']=memory()
        result['cleanup_to_warm_baseline']=result['vram_after_cleanup']['allocated_bytes']==warm['allocated_bytes']
        if not result['cleanup_to_warm_baseline']:raise ValueError('GPU model cleanup failed')
        if sha(LEDGER)!=config['phase7_ledger_sha256']:raise ValueError('TEST ledger changed')
        json_new(output/'result.json',result);artifact_manifest(output)
        print(json.dumps(dict(event='COMPLETE',seed=seed,best_epoch=best_epoch,epochs=100,**FLAGS)),flush=True)
    except Exception as exc:
        json_new(output/'failure.json',dict(seed=seed,reason=str(exc),cuda_oom=isinstance(exc,torch.cuda.OutOfMemoryError),automatic_retries=0,**FLAGS));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--preflight',required=True);parser.add_argument('--dedicated-log',required=True);args=parser.parse_args()
    try:run(args.version,args.seed,args.preflight,args.dedicated_log)
    except torch.cuda.OutOfMemoryError:print('PHASE 10 BLOCKED BY GPU MEMORY; NO RETRY/FALLBACK',flush=True);sys.exit(75)
