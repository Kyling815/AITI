"""Read-only closure audit of BOTH fresh replications. No model inference or TEST decoding."""
import argparse
import csv
import gc
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
import torch
from backend.app.ai.mock_multiseed512 import SEEDS,FLAGS
from backend.app.ai.mock_mvp_training import is_better
from scripts.run_mock_multiseed512 import BASELINE,DEV,frozen_contract
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new


def verify(version,output):
    split=json.loads((ROOT/'Data/Mock_Data/metadata/mock_split_v1.json').read_text(encoding='utf-8'))
    baseline=json.loads((BASELINE/'result.json').read_text(encoding='utf-8'));expected_gt=[sum(r) for r in baseline['best']['metrics']['confusion_matrix']]
    results={}
    for seed in SEEDS:
        directory=DEV/version/f'seed{seed}';result=json.loads((directory/'result.json').read_text(encoding='utf-8'))
        manifest=json.loads((directory/'artifact_manifest_sha256.json').read_text(encoding='utf-8'))
        listed={r['path'] for r in manifest['files']}
        actual={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file() and p.name!='artifact_manifest_sha256.json'}
        if listed!=actual:raise ValueError('Artifact inventory mismatch')
        for row in manifest['files']:
            path=directory/row['path']
            if sha(path)!=row['sha256'] or path.stat().st_size!=row['bytes'] or not row['post_test_development']:raise ValueError('Artifact hash/size/status mismatch')
            if path.suffix=='.json':
                if json.loads(path.read_text(encoding='utf-8')).get('post_test_development') is not True:raise ValueError('JSON scope missing')
            elif path.suffix=='.png':
                with Image.open(path) as image:
                    if image.info.get('post_test_development')!='true':raise ValueError('PNG scope missing')
                    image.verify()
            elif path.suffix=='.npz':
                with np.load(path,allow_pickle=False) as data:
                    if not bool(data['post_test_development']) or data['probabilities'].shape!=(9,512,512):raise ValueError('Probability provenance invalid')
                    if not np.isfinite(data['probabilities']).all() or np.any(data['probabilities'][:,~data['valid_pixels']]!=0):raise ValueError('Invalid maps/padding')
            elif path.suffix=='.pt':
                payload=torch.load(path,map_location='cpu',weights_only=True);meta=payload.get('metadata',payload)
                if any(meta.get(k)!=v for k,v in FLAGS.items()) or meta['seed']!=seed:raise ValueError('Checkpoint provenance invalid')
                if any(not torch.isfinite(v).all() for v in payload['model_state'].values()):raise ValueError('Nonfinite checkpoint')
                del payload;gc.collect()
            elif path.suffix=='.csv':
                with path.open(encoding='utf-8',newline='') as stream:
                    for value in csv.DictReader(stream):
                        if value['post_test_development']!='true' or value['input_size']!='512':raise ValueError('CSV scope invalid')
                        if int(value['tp'])+int(value['fn'])!=int(value['support']) or int(value['tp'])+int(value['fp'])!=int(value['predicted_pixels']):raise ValueError('Confusion inconsistent')
        history=[json.loads(line) for line in (directory/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
        if [r['epoch'] for r in history]!=list(range(101)):raise ValueError('Missing/duplicate epochs')
        best=None;best_epoch=None
        for row in history:
            if row['seed']!=seed or not row['post_test_development']:raise ValueError('Wrong epoch scope')
            for partition in ('train','validation'):
                value=row[partition]
                if value is None:
                    if partition!='train' or row['epoch']!=0:raise ValueError('Missing partition')
                    continue
                ids=set(split['partitions'][partition]['sample_ids'])
                if set(value['sample_order'])!=ids or len(value['sample_order'])!=len(ids):raise ValueError('Wrong/duplicate/TEST membership')
                if value['optimizer_steps']!=(172 if partition=='train' else 0) or value['software_smoke_only']:raise ValueError('Wrong update/evidence')
                if value['input_shape']!=[1,3,512,512] or value['logits_shape']!=[1,9,512,512]:raise ValueError('Resolution changed')
                if partition=='validation' and [sum(r) for r in value['metrics']['confusion_matrix']]!=expected_gt:raise ValueError('Canonical VAL raster changed')
            if row['epoch'] and is_better(row['validation'],best):best,best_epoch=row['validation'],row['epoch']
        if best!=result['best'] or best_epoch!=result['best_epoch'] or history[-1]['validation']!=result['final']:raise ValueError('Checkpoint selection differs from frozen rule')
        if result['configuration']['frozen_training_contract']!=frozen_contract(seed):raise ValueError('Contract drift')
        if result['optimizer_steps']!=17200 or result['epochs_completed']!=100 or not result['cleanup_to_warm_baseline']:raise ValueError('Incomplete run/cleanup')
        results[str(seed)]=dict(files=len(listed),manifest_sha256=sha(directory/'artifact_manifest_sha256.json'),
            best_epoch=best_epoch,epochs=100,optimizer_steps=17200,native_validation_gt_matches_seed42=True)
    first=json.loads((DEV/version/'seed1337/run_config.json').read_text(encoding='utf-8'))['initialization_control']
    second=json.loads((DEV/version/'seed2026/run_config.json').read_text(encoding='utf-8'))['initialization_control']
    if first['encoder_initial_sha256']!=second['encoder_initial_sha256'] or first['decoder_head_initial_sha256']==second['decoder_head_initial_sha256']:
        raise ValueError('Seed initialization independence failed')
    payload=dict(passed=True,seeds=results,seed42_rerun=False,best_seed_selected=False,phase10_test_prediction_count=0,
        phase10_test_quality_metrics=None,all_artifacts_post_test_development=True,no_checkpoint_inference_in_audit=True,**FLAGS)
    json_new(output,payload);print(json.dumps(payload))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();verify(args.version,args.output)
