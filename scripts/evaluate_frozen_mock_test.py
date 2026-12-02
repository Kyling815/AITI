"""ONE canonical40-image frozen Mock TEST pass. No retraining or test-time tuning."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import torchvision
from backend.app.ai.mock_frozen_test import (
    CHECKPOINT_REL,CHECKPOINT_SHA,ARCHITECTURE,MANIFEST_SHA,SPLIT_SHA,CLASSES,PREPROCESSING,
    FrozenMockTestSource,load_frozen_best,evaluate_test_loader,make_test_loader,verify_checkpoint,VERDICTS,
)
from backend.app.services.mock_dataset_audit import is_link,sha_file
from scripts.mock_mvp_artifacts import json_new
from scripts.mock_frozen_test_artifacts import VISUAL_RULE,write_visuals,write_confusion,write_class_csv,compare_validation_test

DEV_ROOT=ROOT/'docs/training/development/mock_phase_7'
CONSUMPTION=DEV_ROOT/'test_consumption_v1.json'


def claim_once(path,payload):
    """Never remove/reset this ledger. Failed/partial evaluation also consumes TEST."""
    path=Path(path)
    if any(p.exists() and is_link(p) for p in (path,*path.parents)):raise ValueError('Linked consumption ledger forbidden')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(payload,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def manifest(output):
    files=[{'path':p.relative_to(output).as_posix(),'bytes':p.stat().st_size,'sha256':sha_file(p)}
           for p in sorted(output.rglob('*')) if p.is_file()]
    json_new(output/'artifact_manifest_sha256.json',{'files':files,'self_excluded':True,
        'mock_only':True,'production_eligible':False,'frozen_checkpoint_path':CHECKPOINT_REL,'frozen_checkpoint_sha256':CHECKPOINT_SHA})


def run(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):raise ValueError('Safe NEW version required')
    if CONSUMPTION.exists():raise FileExistsError('Mock TEST already consumed/claimed; no second evaluation')
    if any(p.exists() and is_link(p) for p in (DEV_ROOT,*DEV_ROOT.parents)):raise ValueError('Physical research output required')
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0):raise RuntimeError('Approved eager CUDA required; no fallback')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checkpoint=ROOT/CHECKPOINT_REL
    verify_checkpoint(checkpoint)  # BEFORE any torch.load.
    model,metadata=load_frozen_best(checkpoint)
    source=FrozenMockTestSource(ROOT/'Data/Mock_Data');dataset=source.dataset()
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    if any(registry['fabrics'][k]['status']!='INACTIVE' or registry['fabrics'][k]['active_reference'] is not None for k in ('fabric_001','fabric_002')):
        raise ValueError('Both fabrics must remain INACTIVE')
    output=DEV_ROOT/version;output.mkdir(parents=True,exist_ok=False)
    config={'phase':'MOCK MVP PHASE7','version':version,'purpose':'FROZEN HELD-OUT MOCK TEST ONLY; no production/Wanek/generalization/SLA claim',
        'checkpoint_path':CHECKPOINT_REL,'checkpoint_sha256':CHECKPOINT_SHA,'checkpoint_epoch':74,
        'architecture_version':ARCHITECTURE,'final_activation':'Identity','taxonomy':list(CLASSES),
        'manifest_sha256':MANIFEST_SHA,'split_sha256':SPLIT_SHA,'test_images':40,
        'preprocessing':PREPROCESSING.model_dump(),'normalization':'RGBfloat32[0,1]; ImageNet mean/std once inside model',
        'decision_rule':'raw9-class argmax ONLY','augmentation':False,'morphology':False,'minimum_area_filter':False,
        'thresholds':None,'optimizer':None,'scheduler':None,'training':False,'test_time_adaptation':False,
        'batch_size':1,'precision':'FP32','amp':False,'fp16':False,'tf32':False,
        'visual_selection':VISUAL_RULE,'verdict_labels':list(VERDICTS),'mock_only':True,'production_eligible':False,
        'test_consumption_policy':'Exactlyone canonical pass. Permanent exclusive ledger; no automatic repeat after failure. Future development is exposed-to-TEST unless new untouched holdout.',
        'source_sha256':{p:sha_file(ROOT/p) for p in ('backend/app/ai/mock_frozen_test.py','scripts/evaluate_frozen_mock_test.py','scripts/mock_frozen_test_artifacts.py')},
        'checkpoint_metadata':metadata}
    environment={'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),
        'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),
        'cpu_threads':torch.get_num_threads(),'eval_only':True,'no_grad':True,'tf32':False,'amp':False}
    json_new(output/'run_config.json',config);json_new(output/'environment.json',environment)
    claim_once(CONSUMPTION,{'schema':'FROZEN_MOCK_TEST_CONSUMED_V1','run_version':version,
        'claimed_utc':datetime.now(timezone.utc).isoformat(),'checkpoint_sha256':CHECKPOINT_SHA,
        'manifest_sha256':MANIFEST_SHA,'split_sha256':SPLIT_SHA,'test_sample_ids':sorted(source.allowed),
        'status':'CONSUMED_AT_START; do not delete/reset or reuse as untouched holdout','expected_images':40})
    print(json.dumps({'event':'TEST_CONSUMED','version':version,'checkpoint_sha256':CHECKPOINT_SHA}),flush=True)
    items=[];started=time.perf_counter();model=model.to('cuda')
    try:
        result=evaluate_test_loader(model,make_test_loader(dataset),device='cuda',capture=items.append)
        verify_checkpoint(checkpoint);source.check_metadata()
        for sid in source.allowed:source.check_sample(sid)
        result['duration_seconds']=time.perf_counter()-started
        result['checkpoint_sha256']=CHECKPOINT_SHA;result['checkpoint_epoch']=74
        result['test_consumed']=True;result['retraining_performed']=False;result['test_time_tuning_performed']=False
        result['consumption_ledger_sha256']=sha_file(CONSUMPTION)
        json_new(output/'test_metrics.json',result)
        write_class_csv(output/'per_class_test_metrics.csv',result)
        write_confusion(output/'confusion_matrix_test.png',result)
        comparison=compare_validation_test(metadata['validation_metrics'],result)
        json_new(output/'validation_vs_test.json',comparison)
        visuals=write_visuals(output,items)
        json_new(output/'result.json',{'configuration':config,'environment':environment,'test':result,
            'comparison':comparison,'visualizations':visuals,'verdict':'See final Phase7 report after evidence review; no automated production threshold',
            'no_new_checkpoint_saved':True,'production_eligible':False})
        manifest(output)
    except Exception as exc:
        json_new(output/'failure.json',{'error':str(exc),'test_is_consumed':True,'automatic_retry':False})
        raise
    del model,items;gc.collect();torch.cuda.empty_cache()
    print(json.dumps({'event':'TEST_COMPLETE','images':40,'macro_dice':result['metrics']['macro_foreground_dice'],
        'macro_iou':result['metrics']['macro_foreground_iou'],'macro_recall':result['metrics']['macro_foreground_recall'],
        'macro_f1':result['metrics']['macro_foreground_f1'],'checkpoint_sha256':CHECKPOINT_SHA}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True)
    run(parser.parse_args().version)
