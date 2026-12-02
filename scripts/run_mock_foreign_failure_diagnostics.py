"""Phase5H: EXACT Phase5G replay, then read-only diagnostic, no new experiment."""
import argparse
from dataclasses import asdict
import gc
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

from backend.app.ai.mock_final_relu_ablation import (
    build_identity_baseline, build_identity_optimizer, train_identity_epoch, evaluate_identity_tiny, inspect_identity,
)
from backend.app.ai.mock_binary_diagnostic import BinaryCriteria, binary_checks, advance_binary_gate, assert_binary_dataset
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_foreign_failure_diagnostics import (
    PROTOCOL, STANDARD_EPOCHS, DESCRIPTIVE_EPOCHS, MISMATCH, ATOL, RTOL, RAW_ATOL, RAW_RTOL,
    inspect_spatial, require_fidelity,
)
from backend.app.ai.mock_decoder_head_diagnostics import compare_tree, ReplayMismatch, state_digest
from backend.app.services.mock_dataset_audit import is_link
from scripts.run_mock_final_relu_ablation import authenticated_reference, sha
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference
from scripts.run_mock_binary_diagnostic import epoch_row, write_probability_maps
from scripts.run_mock_tiny_overfit import json_new, memory, write_curve

REPORT_G='docs/training/mock_phase_5g_final_relu_ablation_report.json'
REPORT_G_SHA='22bf50f900df11e7bd8d11b58884eb32f6f56449c89b614b359bbb92b162ca39'
RUN_G='docs/training/development/mock_phase_5g/20261020_final_identity_v1'
DEV_ROOT=ROOT/'docs/training/development/mock_phase_5h'


def authenticated_phase5g():
    if sha(ROOT/REPORT_G)!=REPORT_G_SHA:
        raise ReplayMismatch(MISMATCH+': approved Phase5G anchor changed')
    report=json.loads((ROOT/REPORT_G).read_text(encoding='utf-8'))
    for item in report['artifacts']['sha256_manifest']+report['implementation']['new_files']:
        path=ROOT/item['path']
        if sha(path)!=item['sha256'] or ('bytes' in item and path.stat().st_size!=item['bytes']):
            raise ReplayMismatch(MISMATCH+': immutable Phase5G evidence changed '+item['path'])
    authenticated_reference()  # Read-only transitive Phase5F/5E/source authentication.
    reference=json.loads((ROOT/RUN_G/'result.json').read_text(encoding='utf-8'))
    if reference['epochs_used']!=100 or reference['overfit_succeeded'] or reference['optimizer_steps']!=400:
        raise ReplayMismatch(MISMATCH+': approved failed 100 epoch baseline required')
    return report,reference


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):
        raise ValueError('Safe NEW Phase5H version required')
    for path in (DEV_ROOT,*DEV_ROOT.parents):
        if path.exists() and is_link(path):
            raise ValueError('No linked diagnostic destination')
    if shutil.disk_usage(ROOT).free<1024**3:
        raise RuntimeError('At least 1 GiB disk free required')
    DEV_ROOT.mkdir(parents=True,exist_ok=True)
    output=DEV_ROOT/version
    output.mkdir(exist_ok=False)
    return output


def compare_snapshot(output,epoch,model,dataset,summary,reference):
    rows=[]
    bitwise=True
    for raw in DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0):
        row,logits=inspect_identity(model,raw,split_sha256=dataset.source.split_sha256,
                                   device='cuda',epoch=epoch,gradients=not bool(raw['is_good'][0]))
        metric=next(x for x in summary['per_image'] if x['sample_id']==row['sample_id'])
        row['hard_metrics']={k:metric[k] for k in ('tp','fp','fn','dice','iou','recall','predicted_foreground_pixels','predicted_foreground_fraction')}
        if epoch in STANDARD_EPOCHS:
            previous=next(x for x in reference['diagnostics'] if x['epoch']==epoch and x['sample_id']==row['sample_id'])
            expected={k:v for k,v in previous.items() if k!='raw_logits_artifact'}
            compare_tree(row,expected,atol=ATOL,rtol=RTOL)
            bitwise=bitwise and row==expected
            old=np.load(ROOT/previous['raw_logits_artifact'],allow_pickle=False)
            if old.dtype!=logits.dtype or old.shape!=logits.shape or not np.allclose(logits,old,atol=RAW_ATOL,rtol=RAW_RTOL) or not np.array_equal(logits.argmax(1),old.argmax(1)):
                raise ReplayMismatch(MISMATCH+': raw logits/argmax mismatch')
            row['raw_logit_max_abs_error_vs_phase5g']=float(np.abs(logits-old).max())
            bitwise=bitwise and np.array_equal(logits,old)
        path=output/f'epoch_{epoch:03d}'/row['sample_id']/'raw_logits.npy'
        with path.open('xb') as stream:np.save(stream,logits,allow_pickle=False)
        rows.append(row)
    json_new(output/f'epoch_{epoch:03d}'/'phase5g_snapshot_replay.json',rows)
    return rows,bitwise


def run(version):
    if (not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0)
            or torch.cuda.get_device_capability(0)!=(8,6)):
        raise RuntimeError('Approved eager RTX3050 CUDA required; no fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if memory()['device_free_bytes']<1024**3:
        raise RuntimeError('Less than 1 GiB free GPU memory')
    report,reference=authenticated_phase5g()
    dataset=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
    assert_binary_dataset(dataset)
    base=reference['configuration']['baseline_phase5e_configuration']
    actual={'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),
        'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
        'manifest_sha256':dataset.source.split['manifest']['sha256'],'split_sha256':dataset.source.split_sha256}
    if any(base[k]!=v for k,v in actual.items()):
        raise ReplayMismatch(MISMATCH+': environment/data differs')
    if reference['configuration']['criteria_declared_before_training']!=asdict(BinaryCriteria()):
        raise ReplayMismatch(MISMATCH+': gate differs')
    output=new_directory(version)
    config={'phase':'5H','version':version,'protocol':PROTOCOL,'phase5g_report_sha256':REPORT_G_SHA,
        'phase5g_configuration':reference['configuration'],'only_training_changes':[],
        'diagnostic_only':True,'production_candidate':False,'registered':False,'phase6_started':False,
        'state_retention':'Seven CPU state_dict copies kept in process RAM ONLY until fidelity+diagnostics. No checkpoint file, including epoch86.',
        'epoch86':'Retrospective descriptive point from already frozen trace, never a selected candidate/tuning target',
        'source_sha256':{p:sha(ROOT/p) for p in ('backend/app/ai/mock_foreign_failure_diagnostics.py','scripts/run_mock_foreign_failure_diagnostics.py')}}
    json_new(output/'run_config.json',config)
    print(json.dumps({'event':'PREDECLARED','protocol':PROTOCOL}),flush=True)
    with torch.no_grad():
        a=torch.ones((16,16),device='cuda');b=a@a
    del a,b
    torch.cuda.empty_cache();warm=memory()
    model=build_identity_baseline().to('cuda');optimizer=build_identity_optimizer(model);loss=DiceHeavyLoss()
    bn={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    history,states,replay_rows,bitwise=[],{},[],True
    streak=0
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    try:
        with (output/'epochs.jsonl').open('x',encoding='utf-8') as stream:
            for epoch in range(101):
                train=train_identity_epoch(model,dataset,loss,optimizer,device='cuda',epoch=epoch) if epoch else None
                final,maps=evaluate_identity_tiny(model,dataset,device='cuda',epoch=epoch,capture_maps=epoch in DESCRIPTIVE_EPOCHS)
                checks=binary_checks(final,gradients_finite=train is not None and train['finite_gradient_parameter_tensors']==92)
                streak,succeeded=advance_binary_gate(streak,checks,epoch=epoch)
                row=epoch_row(epoch,final,train,checks,streak);row['sample_order']=train['sample_order'] if train else None
                compare_tree(row,reference['history'][epoch],atol=ATOL,rtol=RTOL)
                bitwise=bitwise and row==reference['history'][epoch]
                history.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                if epoch in DESCRIPTIVE_EPOCHS:
                    write_probability_maps(output,epoch,maps,final['per_image'])
                    observed,exact=compare_snapshot(output,epoch,model,dataset,final,reference)
                    replay_rows+=observed;bitwise=bitwise and exact
                    states[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                del maps
                print(json.dumps({'event':'REPLAY','epoch':epoch,'matched':True}),flush=True)
                if succeeded:
                    raise ReplayMismatch(MISMATCH+': original gate unexpectedly passed')
        compare_tree(final,reference['final'],atol=ATOL,rtol=RTOL)
        if any(not torch.equal(v.detach().cpu(),bn[k]) for k,v in model.state_dict().items() if k in bn):
            raise ReplayMismatch(MISMATCH+': frozen BN changed')
        fidelity={'status':'PASS','epochs_verified':101,'all_epoch_summaries':True,'sampler_order':True,
            'epoch0':True,'six_snapshots':True,'final_confusion_and_per_image':True,'raw_logits_and_statistics':True,
            'all_compared_values_bitwise_equal':bitwise,'atol':ATOL,'rtol':RTOL,
            'raw_logits_atol':RAW_ATOL,'raw_logits_rtol':RAW_RTOL,
            'raw_arrays_verified':24,'epoch86_history_verified':True}
        require_fidelity(fidelity)
        json_new(output/'replay_fidelity.json',fidelity)
        replay_resources=memory();replay_duration=time.perf_counter()-start
        del optimizer,loss
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        diagnostic_start=time.perf_counter()
        diagnostics=[]
        for epoch in DESCRIPTIVE_EPOCHS:
            model.load_state_dict(states.pop(epoch),strict=True)
            model.eval()
            for raw in DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0):
                if bool(raw['is_good'][0]):continue
                row,arrays=inspect_spatial(model,raw,split_sha256=dataset.source.split_sha256,
                    device='cuda',epoch=epoch,fidelity=fidelity)
                # The observational forward also must reproduce the already-verified logits.
                reference_logits=np.load(output/f'epoch_{epoch:03d}'/row['sample_id']/'raw_logits.npy',allow_pickle=False)[0]
                if not np.array_equal(arrays['raw_logits'],reference_logits):
                    raise ReplayMismatch(MISMATCH+': diagnostic forward differs from replay')
                path=output/f'epoch_{epoch:03d}'/row['sample_id']/'spatial_observation.npz'
                with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
                json_new(path.with_suffix('.json'),row)
                diagnostics.append(row)
                print(json.dumps({'event':'SPATIAL','epoch':epoch,'sample_id':row['sample_id'],'non_mutating':True}),flush=True)
        result={'phase':'5H','version':version,'configuration':config,'replay_fidelity':fidelity,
            'history':history,'final':final,'snapshot_replay':replay_rows,'spatial_diagnostics':diagnostics,
            'epochs_used':100,'optimizer_steps':400,'overfit_succeeded':False,'epochs_to_success':None,
            'diagnostic_optimizer_updates':0,'diagnostic_backward_calls':0,'frozen_batchnorm_unchanged':True,
            'replay_duration_seconds':replay_duration,'diagnostic_duration_seconds':time.perf_counter()-diagnostic_start,
            'vram_warm_baseline':warm,'vram_replay':replay_resources,'vram_diagnostics':memory(),
            'checkpoints_saved':False,'registered':False,'production_candidate':False,'phase6_started':False,
            'validation_test_real_scored':False,'fp16_enabled':False}
        write_curve(output,history)
    except Exception as exc:
        json_new(output/'failure.json',{'status':MISMATCH if isinstance(exc,ReplayMismatch) else 'DIAGNOSTIC INCOMPLETE',
            'reason':str(exc),'interpretation_permitted':False,'phase6_started':False})
        raise
    del model,states
    gc.collect();torch.cuda.empty_cache()
    result['vram_after_cleanup']=memory()
    result['cleanup_to_warm_baseline']=result['vram_after_cleanup']['allocated_bytes']==warm['allocated_bytes']
    if not result['cleanup_to_warm_baseline']:raise RuntimeError('GPU cleanup failed')
    json_new(output/'result.json',result)
    print(json.dumps({'event':'COMPLETE','fidelity':fidelity,'phase6_started':False}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    run(parser.parse_args().version)

