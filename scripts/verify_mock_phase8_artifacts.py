"""Read-only Phase8 artifact/partition audit; post_test_development=true. NO inference."""
import argparse
import csv
import gc
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
import torch
from backend.app.ai.mock_balanced_ce import FLAGS
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new


def verify(version, output):
    directory=ROOT/'docs/training/development/mock_phase_8'/version
    manifest=json.loads((directory/'artifact_manifest_sha256.json').read_text(encoding='utf-8'))
    listed={row['path'] for row in manifest['files']}
    actual={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file() and p.name!='artifact_manifest_sha256.json'}
    if listed!=actual:raise ValueError('Artifact file set differs from manifest')
    counts={kind:0 for kind in ('json','jsonl_rows','png','npz','csv_rows','pt')}
    for row in manifest['files']:
        path=directory/row['path']
        if row.get('post_test_development') is not True or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Artifact SHA/size/flag mismatch')
        if path.suffix=='.json':
            if json.loads(path.read_text(encoding='utf-8')).get('post_test_development') is not True:raise ValueError('Missing JSON flag')
            counts['json']+=1
        elif path.suffix=='.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines():
                if json.loads(line).get('post_test_development') is not True:raise ValueError('Missing epoch flag')
                counts['jsonl_rows']+=1
        elif path.suffix=='.png':
            with Image.open(path) as image:
                if image.info.get('post_test_development')!='true':raise ValueError('Missing PNG flag')
                image.verify()
            counts['png']+=1
        elif path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as data:
                if not bool(data['post_test_development']):raise ValueError('Missing probability-map flag')
                valid=data['valid_pixels'];probabilities=data['probabilities']
                if probabilities.shape!=(9,256,256) or not np.isfinite(probabilities).all() or np.any(probabilities[:,~valid]!=0):
                    raise ValueError('Invalid probability maps')
            counts['npz']+=1
        elif path.suffix=='.csv':
            with path.open(encoding='utf-8',newline='') as stream:
                for record in csv.DictReader(stream):
                    if record['post_test_development']!='true':raise ValueError('Missing CSV flag')
                    counts['csv_rows']+=1
        elif path.suffix=='.pt':
            payload=torch.load(path,map_location='cpu',weights_only=True)
            flags=payload.get('metadata',payload)
            if any(flags.get(key)!=value for key,value in FLAGS.items()):raise ValueError('Checkpoint governance flags invalid')
            if any(not torch.isfinite(value).all() for value in payload['model_state'].values()):raise ValueError('Invalid model state')
            del payload;gc.collect();counts['pt']+=1
    history=[json.loads(line) for line in (directory/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    split=json.loads((ROOT/'Data/Mock_Data/metadata/mock_split_v1.json').read_text(encoding='utf-8'))
    if [row['epoch'] for row in history]!=list(range(101)):raise ValueError('Incomplete epoch history')
    for row in history:
        for partition in ('train','validation'):
            if row[partition] is None:
                if partition!='train' or row['epoch']!=0:raise ValueError('Missing epoch partition')
                continue
            summary=row[partition]
            expected=set(split['partitions'][partition]['sample_ids'])
            if set(summary['sample_order'])!=expected or len(summary['sample_order'])!=len(expected):raise ValueError('Wrong/duplicate/TEST sample ID')
            if summary['partition']!=partition or summary['software_smoke_only']:raise ValueError('Wrong partition/smoke evidence')
            expected_steps=172 if partition=='train' else 0
            if summary['optimizer_steps']!=expected_steps:raise ValueError('Wrong update count')
    selected=json.loads((directory/'visualizations/representative_examples.json').read_text(encoding='utf-8'))
    if not set(selected['selected_sample_ids'])<=set(split['partitions']['validation']['sample_ids']):raise ValueError('Visuals not VAL-only')
    result=dict(passed=True,files=len(listed),manifest_self_excluded=True,manifest_sha256=sha(directory/'artifact_manifest_sha256.json'),
        counts=counts,epochs=100,optimizer_steps=17200,all_epoch_membership_train_validation_only=True,
        phase8_test_prediction_count=0,phase8_test_quality_metrics=None,
        visual_examples=len(selected['selected_sample_ids']),all_artifacts_post_test_development_flag_verified=True,
        checkpoint_metadata_and_finite_state_verified_no_inference=True,**FLAGS)
    json_new(output,result);print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();verify(args.version,args.output)
