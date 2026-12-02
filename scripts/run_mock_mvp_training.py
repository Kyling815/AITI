"""ONE predeclared full9-class Mock research run; Phase5 CLOSED; TEST/Phase7 forbidden."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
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

from backend.app.ai.mock_mvp_training import (
    ARCHITECTURE,MANIFEST_SHA,SPLIT_SHA,INVENTORY_SHA,CLASSES,SELECTION_RULE,CLASSIFICATION_LABELS,
    Phase6MockSource,build_mvp,initialization_control,make_mvp_loader,epoch_mvp,
    checkpoint_rank,is_better,checkpoint_metadata,save_checkpoint,load_checkpoint,state_digest,
)
from backend.app.ai.mock_training_loop import MockMaskedLoss,build_mock_optimizer
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import is_link
from scripts.mock_mvp_artifacts import (
    json_new,VISUAL_SELECTION,write_visualizations,write_curves,write_confusion,write_class_csv,
)
from scripts.mock_mvp_recovery import save_training_state,restore_training_state,fork_training_state

DEV_ROOT=ROOT/'docs/training/development/mock_phase_6'
PHASE5H_REPORT='docs/training/mock_phase_5h_foreign_failure_diagnostics.json'
PHASE5H_SHA='69d1d4c6796cee52a573fe0dd47b08d33f114e1eb1d0b96aab08c13e104527af'
SOURCE_FILES=('backend/app/ai/mock_mvp_training.py','scripts/run_mock_mvp_training.py',
              'scripts/mock_mvp_artifacts.py','scripts/mock_mvp_recovery.py','backend/app/ai/mock_checkpoint_io.py')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def memory():
    return {'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'device_total_bytes':torch.cuda.get_device_properties(0).total_memory,
        'device_free_bytes':torch.cuda.mem_get_info()[0]}


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):
        raise ValueError('Safe NEW research run version required')
    if any(p.exists() and is_link(p) for p in (DEV_ROOT,*DEV_ROOT.parents)):
        raise ValueError('No linked research destination')
    if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('At least1GiB disk free required')
    DEV_ROOT.mkdir(parents=True,exist_ok=True)
    path=DEV_ROOT/version;path.mkdir(exist_ok=False);return path


def artifact_manifest(output):
    rows=[]
    for path in sorted(output.rglob('*')):
        if is_link(path):raise ValueError('Linked output forbidden')
        if path.is_file() and path.name!='artifact_manifest_sha256.json':
            rows.append({'path':path.relative_to(output).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)})
    payload={'schema_version':1,'path_base':output.relative_to(ROOT).as_posix(),'files':rows,
        'self_excluded':True,'self_exclusion_reason':'A SHA256 manifest cannot include its own checksum without recursion; closure report hashes this manifest separately.',
        'mock_only':True,'production_eligible':False}
    json_new(output/'artifact_manifest_sha256.json',payload)
    return payload


def restart_provenance(version):
    if version is None:return None
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):raise ValueError('Safe prior run version required')
    prior=DEV_ROOT/version
    if any(p.exists() and is_link(p) for p in (prior,*prior.parents)):raise ValueError('Linked prior run forbidden')
    history=[json.loads(line) for line in (prior/'epochs.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    return {'authorized_by':'User explicitly requested reset/restart Phase6 from the beginning on 2026-10-20',
        'previous_run':prior.relative_to(ROOT).as_posix(),'last_completed_epoch':history[-1]['epoch'],
        'previous_best_epoch':history[-1]['best_epoch_so_far'],'previous_weights_loaded':False,
        'reason':'Previous process interrupted; no optimizer recovery state in original run',
        'previous_artifacts_sha256':{name:sha(prior/name) for name in
            ('run_config.json','environment.json','epochs.jsonl','best_checkpoint.pt')}}


def recovery_provenance(version):
    if version is None:return None
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):raise ValueError('Safe recovery version required')
    parent=DEV_ROOT/version
    if any(p.exists() and is_link(p) for p in (parent,*parent.parents)):raise ValueError('Linked recovery source forbidden')
    return {'parent_version':version,'parent_directory':parent.relative_to(ROOT).as_posix(),
        'snapshot_sha256':sha(parent/'last_training_state.pt'),
        'parent_config_sha256':sha(parent/'run_config.json'),
        'parent_failure_sha256':sha(parent/'failure.json') if (parent/'failure.json').exists() else None,
        'purpose':'Operational Windows checkpoint I/O recovery only; same exact learning configuration; parent immutable',
        'epoch4_uncommitted_work':'Discarded; repeat deterministically from committed epoch3 including AdamW/RNG; not a hyperparameter restart'}


def run(version,*,resume=False,restart_of=None,recover_from=None):
    if resume and recover_from:raise ValueError('Choose same-run resume OR NEW recovery fork')
    if (not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0)
            or torch.cuda.get_device_capability(0)!=(8,6)):
        raise RuntimeError('Approved RTX3050 eager CUDA required; no fallback')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if memory()['device_free_bytes']<1024**3:raise RuntimeError('Less than1GiB GPU free')
    if sha(ROOT/PHASE5H_REPORT)!=PHASE5H_SHA:raise ValueError('Immutable approved Phase5H report changed')
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    if any(registry['fabrics'][k]['status']!='INACTIVE' or registry['fabrics'][k]['active_reference'] is not None for k in ('fabric_001','fabric_002')):
        raise ValueError('Both production fabrics must stay INACTIVE')
    source=Phase6MockSource(ROOT/'Data/Mock_Data');train=source.dataset('train');validation=source.dataset('validation')
    model,baseline=build_mvp(),build_mock_baseline(seed=42)
    registered=registry['shared_backbone']
    with torch.random.fork_rng(devices=[]):
        anomaly=SharedDenseResNet18(backbone_version=registered['backbone_version'],device='cpu',
            use_pretrained_weights=registered['use_pretrained_weights'],adapter_path=str(ROOT/registered['adapter_path']))
    controls=initialization_control(model,baseline,[anomaly.model]+([anomaly.adapter] if anomaly.adapter is not None else []))
    del baseline,anomaly
    if resume:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):raise ValueError('Safe existing version required')
        output=DEV_ROOT/version
        if not output.is_dir():raise ValueError('Existing epoch-recovery run required')
        if (output/'final_checkpoint.pt').exists():raise ValueError('Training finalized; do not resume artifact generation automatically')
    else:output=new_directory(version)
    with torch.no_grad():a=torch.ones((16,16),device='cuda');b=a@a
    del a,b;torch.cuda.empty_cache();warm=memory()
    model=model.to('cuda');optimizer=build_mock_optimizer(model);criterion=MockMaskedLoss()
    environment={'python':platform.python_version(),'platform':platform.platform(),'torch':str(torch.__version__),
        'torchvision':str(torchvision.__version__),'numpy':np.__version__,'cuda_runtime':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(0),'compute_capability':list(torch.cuda.get_device_capability(0)),
        'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,'torch_cpu_threads':2,
        'nvidia_smi':subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],
            check=True,capture_output=True,text=True).stdout.strip(),
        'deterministic_algorithms':True,'cudnn_deterministic':True,'tf32':False,'amp':False,'fp16':False}
    config={'phase':'MOCK MVP PHASE6','version':version,'purpose':'RESEARCH/MVP FEASIBILITY ONLY, NOT production/Wanek/factory/SLA evidence',
        'phase5_diagnostic_workstream':'CLOSED','phase5i_created':False,'phase5h_loss_proposal_used':False,
        'architecture_version':ARCHITECTURE,'encoder':'Independent ResNet18 ImageNet1K_V1',
        'pretrained_weights_sha256':model.encoder_weights_sha256,'decoder_widths':[128,64,32,16,16],
        'final_activation':'Identity','only_architecture_correction':'decoder.4.layers.5 ReLU -> Identity',
        'head':'Conv1x1 16->9 raw logits','taxonomy':list(CLASSES),'seed':42,'input_size':256,'batch_size':1,'precision':'FP32',
        'optimizer':'AdamW','encoder_lr':3e-5,'decoder_head_lr':3e-4,'weight_decay':.01,'optimizer_defaults':optimizer.defaults,
        'loss':'0.5 unweighted CrossEntropy +0.5 GT-present foreground Dice classes1..8; Good-only graph-connected0',
        'class_weights':None,'balanced_ce':False,'focal':False,'scheduler':None,'amp':False,'fp16':False,'tf32':False,
        'max_epochs':100,'early_stopping':False,'hyperparameter_search':False,
        'user_authorized_fresh_restart':restart_provenance(restart_of),'bn_running_stats_frozen':True,
        'initialization_source':'Fresh ImageNet1K_V1 + seed42 original9-class architecture control, then exact state restoration ONLY if recovery_provenance is declared',
        'recovery':'Atomic end-of-epoch model + AdamW + Python/NumPy/CPU/CUDA RNG + full history + frozen BEST; same configuration/environment only; explicit --resume, never automatic',
        'recovery_provenance':recovery_provenance(recover_from),
        'train_preprocessing':MockPreprocessingConfig().model_dump(),
        'validation_preprocessing':MockPreprocessingConfig(train_augmentation=False).model_dump(),
        'normalization':'RGBfloat32[0,1]; ImageNet mean/std exactly once inside model',
        'manifest_sha256':MANIFEST_SHA,'split_sha256':SPLIT_SHA,'source_inventory_sha256':INVENTORY_SHA,
        'counts':{'train':172,'validation':38,'test_not_loaded_or_evaluated':40},
        'sampler':'TRAIN generator seed42+epoch AFTER set_epoch; same approved per-image deterministic augmentation; validation sorted/no augmentation',
        'validation_baseline_epoch0':True,'eligible_checkpoint_epochs':'1..100 only;0 is diagnostic before training',
        'checkpoint_selection':SELECTION_RULE,'dice_f1_tie_break_caveat':'Multiclass per-class F1=Dice here, so the F1 tie-break is mathematically redundant, not independent evidence.',
        'visual_selection':VISUAL_SELECTION,'classification_labels':list(CLASSIFICATION_LABELS),
        'classification_policy':'Qualitative research classification justified from COMPLETE validation curves/classes/collapse/Good behavior; no fixed production thresholds or statistical-significance claim from one run.',
        'source_adapter':'Frozen SHA metadata-only adapter; no full Phase0 pixel re-audit/resplit, no TEST dataset/canonical TEST pixel load in Phase6 pipeline.',
        'initialization_control':controls,'mock_only':True,'production_eligible':False,'registered':False,'wanek_validated':False,
        'test_evaluated':False,'phase7_started':False,'source_sha256':{p:sha(ROOT/p) for p in SOURCE_FILES},
        'closed_phase5h_anchor':{'path':PHASE5H_REPORT,'sha256':PHASE5H_SHA}}
    if resume:
        existing_config=json.loads((output/'run_config.json').read_text(encoding='utf-8'))
        config['recovery_provenance']=existing_config.get('recovery_provenance')
        if (existing_config!=json.loads(json.dumps(config))
                or json.loads((output/'environment.json').read_text(encoding='utf-8'))!=environment):
            raise ValueError('Resume requires exact frozen configuration, source hashes, prior-run evidence and environment')
    else:
        json_new(output/'run_config.json',config);json_new(output/'environment.json',environment)
    print(json.dumps({'event':'PREDECLARED','version':version,'counts':config['counts'],'selection':SELECTION_RULE,'architecture':ARCHITECTURE}),flush=True)
    bn={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    history=[];best=None;best_epoch=None;last=0;previous_duration=0.;previous_peak={};resume_count=0
    torch.cuda.reset_peak_memory_stats()
    if recover_from:
        fork_training_state(DEV_ROOT/recover_from,output,config=config,environment=environment)
    recovering=resume or recover_from is not None
    if recovering:
        recovered=restore_training_state(output,model,optimizer,config=config,environment=environment)
        history=recovered['history'];last=recovered['epoch'];best_epoch=recovered['best_epoch']
        baseline_metrics=history[0]['validation'];best=history[best_epoch]['validation']
        previous_duration=recovered['duration_seconds'];previous_peak=recovered['training_vram']
        resume_count=recovered['resume_count']+1
        print(json.dumps({'event':'RESUMED','last_completed_epoch':last,'resume_count':resume_count}),flush=True)
        del recovered
    start=time.perf_counter()
    try:
        with (output/'epochs.jsonl').open('a' if recovering else 'x',encoding='utf-8') as stream:
            if not recovering:
                baseline_metrics=epoch_mvp(model,make_mvp_loader(validation,epoch=0),device='cuda',epoch=0)
                initial={'epoch':0,'train':None,'validation':baseline_metrics,'duration_seconds':time.perf_counter()-start,'new_best':False}
                history.append(initial);stream.write(json.dumps(initial,allow_nan=False)+'\n');stream.flush()
                print(json.dumps({'event':'INITIAL_VALIDATION','macro_dice':baseline_metrics['metrics']['macro_foreground_dice'],
                    'loss':baseline_metrics['losses']['total']}),flush=True)
            for epoch in range(last+1,101):
                epoch_start=time.perf_counter()
                def progress(partition):
                    return lambda n:print(json.dumps({'event':'BATCH','epoch':epoch,'partition':partition,'done':n}),flush=True)
                training=epoch_mvp(model,make_mvp_loader(train,epoch=epoch),device='cuda',epoch=epoch,
                                  optimizer=optimizer,criterion=criterion,progress=progress('train'))
                valid=epoch_mvp(model,make_mvp_loader(validation,epoch=epoch),device='cuda',epoch=epoch,
                               criterion=criterion,progress=progress('validation'))
                better=is_better(valid,best)
                if better:
                    best,best_epoch=valid,epoch
                    save_checkpoint(output/'best_checkpoint.pt',model,checkpoint_metadata(epoch,valid,'best',version))
                row={'epoch':epoch,'train':training,'validation':valid,'duration_seconds':time.perf_counter()-epoch_start,
                     'new_best':better,'best_epoch_so_far':best_epoch}
                history.append(row);last=epoch
                snapshot_memory=memory()
                for key in ('peak_allocated_bytes','peak_reserved_bytes'):
                    snapshot_memory[key]=max(snapshot_memory[key],previous_peak.get(key,0))
                save_training_state(output,model,optimizer,history=history,best_epoch=best_epoch,
                    config=config,environment=environment,duration_seconds=previous_duration+time.perf_counter()-start,
                    training_vram=snapshot_memory,resume_count=resume_count)
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                print(json.dumps({'event':'EPOCH_COMPLETE','epoch':epoch,'train_loss':training['losses']['total'],
                    'validation_loss':valid['losses']['total'],'macro_dice':valid['metrics']['macro_foreground_dice'],
                    'macro_iou':valid['metrics']['macro_foreground_iou'],'macro_f1':valid['metrics']['macro_foreground_f1'],
                    'collapse':valid['metrics']['collapse']['flags'],'good_fg_mean':valid['good_images']['mean'],
                    'new_best':better,'best_epoch':best_epoch,'duration_seconds':row['duration_seconds']}),flush=True)
        duration=previous_duration+time.perf_counter()-start;training_memory=memory()
        for key in ('peak_allocated_bytes','peak_reserved_bytes'):
            training_memory[key]=max(training_memory[key],previous_peak.get(key,0))
        final=history[-1]['validation']
        save_checkpoint(output/'final_checkpoint.pt',model,checkpoint_metadata(100,final,'final',version))
        json_new(output/'best_metrics.json',best);json_new(output/'final_metrics.json',final)
        frozen_best_sha=sha(output/'best_checkpoint.pt')
        if any(not torch.equal(v.detach().cpu(),bn[k]) for k,v in model.state_dict().items() if k in bn):
            raise ValueError('Frozen encoder BN statistics changed')
        del optimizer,criterion;gc.collect();torch.cuda.empty_cache()
        metadata=load_checkpoint(output/'best_checkpoint.pt',model,kind='best')
        items=[]
        def capture(raw,batch,logits):
            items.append({'sample_id':raw['sample_id'][0],'is_good':bool(raw['is_good'][0]),
                'image':batch.image[0].detach().cpu().permute(1,2,0).numpy().copy(),
                'target':batch.mask[0].cpu().numpy().copy(),'valid':batch.valid_pixels[0].cpu().numpy().copy(),
                'prediction':logits.argmax(1)[0].cpu().numpy().copy(),
                'probabilities':logits.softmax(1)[0].cpu().numpy().copy()})
        verified=epoch_mvp(model,make_mvp_loader(validation,epoch=best_epoch),device='cuda',epoch=best_epoch,capture=capture)
        if verified!=best or sha(output/'best_checkpoint.pt')!=frozen_best_sha:
            raise ValueError('Frozen BEST validation re-evaluation/checkpoint mismatch')
        visuals=write_visualizations(output,items);del items
        write_curves(output/'curves.png',history)
        write_confusion(output/'confusion_matrix_validation.png',best)
        write_class_csv(output/'per_class_metrics.csv',best,final)
        result={'phase':'MOCK MVP PHASE6','version':version,'configuration':config,'environment':environment,
            'initial_validation':baseline_metrics,'history':history,'best_epoch':best_epoch,'final_epoch':100,
            'best':best,'final':final,'epochs_completed':100,'optimizer_steps':sum(x['train']['optimizer_steps'] for x in history[1:]),
            'best_checkpoint':{'path':(output/'best_checkpoint.pt').relative_to(ROOT).as_posix(),'sha256':frozen_best_sha,'metadata':metadata},
            'final_checkpoint':{'path':(output/'final_checkpoint.pt').relative_to(ROOT).as_posix(),'sha256':sha(output/'final_checkpoint.pt')},
            'best_validation_reverification_exact':True,'best_frozen':True,'frozen_batchnorm_unchanged':True,
            'user_authorized_fresh_restart':config['user_authorized_fresh_restart'],'resume_count':resume_count,
            'recovery_provenance':config['recovery_provenance'],
            'epoch_recovery_checkpoint':'last_training_state.pt; recovery only, not a release candidate',
            'training_validation_duration_seconds':duration,'mean_epoch_seconds':sum(x['duration_seconds'] for x in history[1:])/100,
            'warm_vram':warm,'training_vram':training_memory,'visualizations':visuals,
            'phase5_diagnostics_closed':True,'balanced_ce_implemented':False,'test_evaluated':False,
            'test_prediction_count':0,'test_quality_metrics':None,'real_wanek_evaluated':False,'registered':False,
            'production_eligible':False,'wanek_validated':False,'mock_only':True,'phase7_started':False,
            'feasibility_assessment':'See Phase6 closure report after complete metrics/curve review; no automated production threshold.'}
    except Exception as exc:
        json_new(output/'failure.json',{'classification':CLASSIFICATION_LABELS[3],'reason':str(exc),
            'last_completed_epoch':last,'manual_restart_performed':False,'test_evaluated':False,'phase7_started':False})
        raise
    del model;gc.collect();torch.cuda.empty_cache()
    result['vram_after_cleanup']=memory()
    result['cleanup_to_warm_baseline']=result['vram_after_cleanup']['allocated_bytes']==warm['allocated_bytes']
    if not result['cleanup_to_warm_baseline']:raise ValueError('CUDA cleanup failed')
    json_new(output/'result.json',result)
    manifest=artifact_manifest(output)
    print(json.dumps({'event':'COMPLETE','best_epoch':best_epoch,'best_checkpoint_sha256':frozen_best_sha,
        'epochs':100,'steps':result['optimizer_steps'],'artifacts':len(manifest['files']),'test_evaluated':False,'phase7_started':False}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True,help='Exclusive research run version; no hyperparameter overrides')
    parser.add_argument('--restart-of',help='Immutable interrupted run, only when a fresh restart is user-authorized')
    parser.add_argument('--resume',action='store_true',help='Explicit same-run recovery from last committed epoch; no config changes')
    parser.add_argument('--recover-from',help='Explicit recovery into NEW directory, preserving failed parent and frozen learning contract')
    args=parser.parse_args()
    run(args.version,resume=args.resume,restart_of=args.restart_of,recover_from=args.recover_from)

