"""Phase5G single-variable final-ReLU -> Identity tiny-TRAIN experiment only."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from backend.app.ai.mock_binary_diagnostic import (
    BinaryCriteria, build_binary_baseline, assert_binary_dataset, binary_checks, advance_binary_gate,
)
from backend.app.ai.mock_final_relu_ablation import (
    build_identity_baseline, initialization_control, build_identity_optimizer,
    train_identity_epoch, evaluate_identity_tiny, inspect_identity, classify_ablation,
    CLASSIFICATION_RULE, INCONCLUSIVE,
)
from backend.app.ai.mock_decoder_head_diagnostics import state_digest
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.services.mock_dataset_audit import is_link
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference
from scripts.run_mock_binary_diagnostic import write_probability_maps, epoch_row
from scripts.run_mock_tiny_overfit import json_new, memory, write_curve

REPORT_F='docs/training/mock_phase_5f_decoder_head_diagnostics.json'
REPORT_F_SHA256='0d0ee7ad735f8739635b565058ed78f2dd30cdce3d01aa3ff951a7307304f897'
RUN_F='docs/training/development/mock_phase_5f/20261020_decoder_head_v1'
RUN_E='docs/training/development/mock_phase_5e/20261020_dice_heavy_v1'
SNAPSHOTS=(0,10,25,50,75,100)
DEV_ROOT=ROOT/'docs/training/development/mock_phase_5g'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def authenticated_reference():
    if sha(ROOT/REPORT_F)!=REPORT_F_SHA256:
        raise ValueError('Approved Phase5F report anchor changed')
    report=json.loads((ROOT/REPORT_F).read_text(encoding='utf-8'))
    for item in report['artifacts']+report['source_code']+report['integrity']['old_python_source_inventory']:
        path=ROOT/item['path']
        if sha(path)!=item['sha256'] or ('bytes' in item and path.stat().st_size!=item['bytes']):
            raise ValueError('Immutable source/artifact changed: '+item['path'])
    f=json.loads((ROOT/RUN_F/'result.json').read_text(encoding='utf-8'))
    e=json.loads((ROOT/RUN_E/'result.json').read_text(encoding='utf-8'))
    if not f['replay']['fidelity']['all_epoch_summaries_bitwise_equal'] or e['overfit_succeeded']:
        raise ValueError('Approved failed Phase5E and exact Phase5F replay required')
    return report,f,e


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):
        raise ValueError('Safe NEW Phase5G version required')
    for p in (DEV_ROOT,*DEV_ROOT.parents):
        if p.exists() and is_link(p):
            raise ValueError('No linked artifact destination')
    if shutil.disk_usage(ROOT).free<1024**3:
        raise RuntimeError('At least 1 GiB free required')
    DEV_ROOT.mkdir(parents=True,exist_ok=True)
    output=DEV_ROOT/version
    output.mkdir(exist_ok=False)
    return output


def snapshot(output,epoch,model,dataset,summary):
    directory=output/f'epoch_{epoch:03d}'
    before=state_digest(model)
    rows=[]
    for raw in DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0):
        row,logits=inspect_identity(model,raw,split_sha256=dataset.source.split_sha256,
            device='cuda',epoch=epoch,gradients=not bool(raw['is_good'][0]))
        metric=next(x for x in summary['per_image'] if x['sample_id']==row['sample_id'])
        row['hard_metrics']={k:metric[k] for k in ('tp','fp','fn','dice','iou','recall',
            'predicted_foreground_pixels','predicted_foreground_fraction')}
        path=directory/row['sample_id']/'raw_logits.npy'
        with path.open('xb') as stream:
            np.save(stream,logits,allow_pickle=False)
        row['raw_logits_artifact']=path.relative_to(ROOT).as_posix()
        rows.append(row)
    if state_digest(model)!=before:
        raise ValueError('Snapshot inspection mutated model state')
    json_new(directory/'causal_diagnostics.json',rows)
    return rows


def run(version):
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError('Approved eager RTX3050 CUDA required; no fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if memory()['device_free_bytes']<1024**3:
        raise RuntimeError('Less than 1 GiB GPU free')
    report_f,reference_f,reference_e=authenticated_reference()
    dataset=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
    assert_binary_dataset(dataset)
    criteria=BinaryCriteria()
    config=reference_e['config']
    if config['criteria_declared_before_training']!=asdict(criteria):
        raise ValueError('Original criteria changed')
    actual={'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),
        'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
        'manifest_sha256':dataset.source.split['manifest']['sha256'],'split_sha256':dataset.source.split_sha256}
    if any(config[k]!=v for k,v in actual.items()):
        raise ValueError('Approved environment or data contract changed')
    output=new_directory(version)
    model,baseline,nine=build_identity_baseline(),build_binary_baseline(),build_mock_baseline(seed=42)
    # Private CPU instance of the ACTUAL registered anomaly architecture, never cached/activated.
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    registered=registry['shared_backbone']
    with torch.random.fork_rng(devices=[]):
        anomaly=SharedDenseResNet18(backbone_version=registered['backbone_version'],device='cpu',
            use_pretrained_weights=registered['use_pretrained_weights'],adapter_path=str(ROOT/registered['adapter_path']))
    anomaly_modules=[anomaly.model]+([anomaly.adapter] if anomaly.adapter is not None else [])
    controls=initialization_control(model,baseline,nine,anomaly_modules)
    checkpoint=torch.load(ROOT/RUN_F/'epoch_000/diagnostic_state.pt',map_location='cpu',weights_only=True)
    controls['state_dict_bitwise_equal_approved_phase5f_epoch0']=all(torch.equal(v,checkpoint['model_state'][k]) for k,v in model.state_dict().items())
    if not controls['state_dict_bitwise_equal_approved_phase5f_epoch0']:
        raise ValueError('Initialization differs from actual approved snapshot0')
    controls['anomaly_control']={'class':'SharedDenseResNet18','backbone_version':registered['backbone_version'],
        'private_cpu_instance':True,'adapter_included':anomaly.adapter is not None,'cache_or_registry_mutation':False}
    del baseline,nine,anomaly,anomaly_modules,checkpoint
    metadata={'phase':'5G','version':version,'baseline_phase5e_configuration':config,
        'only_changed_variable':'decoder.4.layers.5 ReLU -> Identity, diagnostic binary subclass ONLY',
        'initialization_control':controls,'criteria_declared_before_training':asdict(criteria),
        'classification_rule_declared_before_training':CLASSIFICATION_RULE,
        'early_stop_policy':'Same Phase5E: stop only after original gate holds for 3 consecutive epochs; max100. Unreached requested snapshots remain unavailable, never fabricated.',
        'snapshot_epochs':list(SNAPSHOTS),'final_snapshot_if_early_stop':True,
        'head_bias_changed':False,'loss_changed':False,'threshold_changed':False,
        'release_eligible':False,'production_candidate':False,'diagnostic_only':True,'phase6_started':False,
        'baseline_report_anchor_sha256':REPORT_F_SHA256,
        'source_sha256':{p:sha(ROOT/p) for p in ('backend/app/ai/mock_final_relu_ablation.py','scripts/run_mock_final_relu_ablation.py')}}
    json_new(output/'run_config.json',metadata)
    print(json.dumps({'event':'PREDECLARED','controls':controls,'criteria':asdict(criteria)}),flush=True)
    with torch.no_grad():
        x=torch.ones((16,16),device='cuda'); y=x@x
    del x,y
    torch.cuda.empty_cache()
    warm=memory()
    model=model.to('cuda')
    optimizer,criterion=build_identity_optimizer(model),DiceHeavyLoss()
    bn={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    history,diagnostics,saved=[],[],[]
    initial,maps=evaluate_identity_tiny(model,dataset,device='cuda',epoch=0,capture_maps=True)
    write_probability_maps(output,0,maps,initial['per_image'])
    diagnostics+=snapshot(output,0,model,dataset,initial); saved.append(0); del maps
    final,streak,succeeded=initial,0,False
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    try:
        with (output/'epochs.jsonl').open('x',encoding='utf-8') as epochs:
            for epoch in range(101):
                train=None
                if epoch:
                    train=train_identity_epoch(model,dataset,criterion,optimizer,device='cuda',epoch=epoch)
                    # Same sampler as immutable Phase5E, verified before interpreting metrics.
                    if train['sample_order']!=reference_e['history'][epoch]['sample_order']:
                        raise ValueError('Controlled TRAIN data order changed')
                    final,maps=evaluate_identity_tiny(model,dataset,device='cuda',epoch=epoch,capture_maps=epoch in SNAPSHOTS)
                    if epoch in SNAPSHOTS:
                        write_probability_maps(output,epoch,maps,final['per_image'])
                        diagnostics+=snapshot(output,epoch,model,dataset,final); saved.append(epoch)
                    del maps
                checks=binary_checks(final,gradients_finite=train is not None and train['finite_gradient_parameter_tensors']==92)
                streak,succeeded=advance_binary_gate(streak,checks,epoch=epoch)
                row=epoch_row(epoch,final,train,checks,streak)
                row['sample_order']=train['sample_order'] if train else None
                history.append(row); epochs.write(json.dumps(row,allow_nan=False)+'\n'); epochs.flush()
                print(json.dumps({'event':'EPOCH','epoch':epoch,'dice':row['foreground_mean_dice'],
                    'iou':row['foreground_mean_iou'],'good_fp':row['good_foreground_fraction'],'streak':streak}),flush=True)
                if succeeded:
                    break
        last=history[-1]['epoch']
        repeated,maps=evaluate_identity_tiny(model,dataset,device='cuda',epoch=last,capture_maps=True)
        if repeated!=final:
            raise ValueError('Final deterministic evaluation failed')
        if last not in saved:
            write_probability_maps(output,last,maps,final['per_image'])
            diagnostics+=snapshot(output,last,model,dataset,final); saved.append(last)
        del maps
        if any(not torch.equal(v.detach().cpu(),bn[k]) for k,v in model.state_dict().items() if k in bn):
            raise ValueError('Frozen BN running state changed')
        final_diag=[x for x in diagnostics if x['epoch']==last]
        classification=classify_ablation(final,final_diag,succeeded=succeeded,baseline_metrics=reference_e['final']['metrics'])
        write_curve(output,history)
        result={'phase':'5G','version':version,'configuration':metadata,'initial':initial,'final':final,
            'history':history,'diagnostics':diagnostics,'epochs_used':last,'optimizer_steps':sum(x['optimizer_steps'] for x in history),
            'overfit_succeeded':succeeded,'epochs_to_success':last if succeeded else None,'classification':classification,
            'last_checks':history[-1]['checks'],'snapshot_epochs_recorded':saved,
            'requested_snapshots_not_reached':[x for x in SNAPSHOTS if x not in saved],
            'frozen_batchnorm_unchanged':True,'deterministic_final_evaluation':True,'diagnostic_optimizer_updates':0,
            'duration_seconds_train_eval_snapshots_and_diagnostics':time.perf_counter()-start,
            'vram_warm_baseline':warm,'vram_experiment':memory(),'checkpoint_saved':False,'registered':False,
            'production_candidate':False,'release_eligible':False,'phase6_started':False,'fp16_enabled':False,
            'baseline_final_phase5e':reference_e['final'],
            'baseline_phase5f_diagnostics_path':str(Path(RUN_F)/'result.json')}
    except Exception as exc:
        json_new(output/'failure.json',{'classification':INCONCLUSIVE,'reason':str(exc),'phase6_started':False})
        raise
    del model,optimizer,criterion
    gc.collect(); torch.cuda.empty_cache()
    result['vram_after_cleanup']=memory()
    result['cleanup_to_warm_baseline']=result['vram_after_cleanup']['allocated_bytes']==warm['allocated_bytes']
    if not result['cleanup_to_warm_baseline']:
        raise ValueError('GPU cleanup failed')
    json_new(output/'result.json',result)
    print(json.dumps({'event':'COMPLETE','classification':classification,'epochs':last,'phase6_started':False}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True,help='NEW exclusive Phase5G version')
    run(parser.parse_args().version)

