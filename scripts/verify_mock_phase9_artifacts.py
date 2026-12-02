"""Phase9 read-only artifact and partition audit; post_test_development=true; no inference."""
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
from backend.app.ai.mock_resolution512 import FLAGS
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new


def verify(version,output):
    directory=ROOT/'docs/training/development/mock_phase_9'/version
    manifest=json.loads((directory/'artifact_manifest_sha256.json').read_text(encoding='utf-8'))
    listed={r['path'] for r in manifest['files']}
    actual={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file() and p.name!='artifact_manifest_sha256.json'}
    if listed!=actual:raise ValueError('Artifact file set mismatch')
    counts=dict(json=0,jsonl_rows=0,png=0,probability_npz=0,representation_npz=0,csv_rows=0,pt=0)
    for row in manifest['files']:
        path=directory/row['path']
        if not row['post_test_development'] or sha(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:raise ValueError('Artifact hash/size/flag mismatch')
        if path.suffix=='.json':
            if json.loads(path.read_text(encoding='utf-8')).get('post_test_development') is not True:raise ValueError('Missing JSON status')
            counts['json']+=1
        elif path.suffix=='.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines():
                if not json.loads(line)['post_test_development']:raise ValueError('Missing epoch status')
                counts['jsonl_rows']+=1
        elif path.suffix=='.png':
            with Image.open(path) as image:
                if image.info.get('post_test_development')!='true':raise ValueError('Missing PNG status')
                image.verify()
            counts['png']+=1
        elif path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as data:
                if not bool(data['post_test_development']):raise ValueError('Missing NPZ status')
                if 'probabilities' in data:
                    p,v=data['probabilities'],data['valid_pixels']
                    if p.shape!=(9,512,512) or not np.isfinite(p).all() or np.any(p[:,~v]!=0):raise ValueError('Probability maps invalid')
                    counts['probability_npz']+=1
                elif 'prehead' in data:
                    if data['prehead'].shape!=(16,512,512) or data['logits'].shape!=(9,512,512):raise ValueError('Representation shape invalid')
                    if not np.isfinite(data['prehead']).all() or not np.isfinite(data['logits']).all():raise ValueError('Nonfinite representation')
                    counts['representation_npz']+=1
                else:raise ValueError('Unknown NPZ artifact')
        elif path.suffix=='.csv':
            with path.open(encoding='utf-8',newline='') as stream:
                for value in csv.DictReader(stream):
                    if value['post_test_development']!='true' or value['input_size']!='512':raise ValueError('CSV provenance invalid')
                    if int(value['tp'])+int(value['fn'])!=int(value['support']) or int(value['tp'])+int(value['fp'])!=int(value['predicted_pixels']):
                        raise ValueError('CSV confusion counts invalid')
                    counts['csv_rows']+=1
        elif path.suffix=='.pt':
            payload=torch.load(path,map_location='cpu',weights_only=True);metadata=payload.get('metadata',payload)
            if any(metadata.get(k)!=v for k,v in FLAGS.items()):raise ValueError('Checkpoint status invalid')
            if 'metadata' in payload and metadata.get('input_size')!=512:raise ValueError('Checkpoint resolution invalid')
            if any(not torch.isfinite(t).all() for t in payload['model_state'].values()):raise ValueError('Nonfinite checkpoint')
            del payload;gc.collect();counts['pt']+=1
    split=json.loads((ROOT/'Data/Mock_Data/metadata/mock_split_v1.json').read_text(encoding='utf-8'))
    history=[json.loads(line) for line in (directory/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    if [r['epoch'] for r in history]!=list(range(101)):raise ValueError('Incomplete100-epoch history')
    audit=json.loads((directory/'resolution_audit.json').read_text(encoding='utf-8'))
    expected_val_counts=[0]*9
    for row in audit['per_image']:
        if row['partition']=='validation':expected_val_counts[row['class_id']]+=row['sizes']['512']['foreground_pixels']
    expected_val_counts[0]=38*196608-sum(expected_val_counts)
    for row in history:
        for partition in ('train','validation'):
            value=row[partition]
            if value is None:
                if partition!='train' or row['epoch']!=0:raise ValueError('Missing partition')
                continue
            expected=set(split['partitions'][partition]['sample_ids'])
            if set(value['sample_order'])!=expected or len(value['sample_order'])!=len(expected):raise ValueError('Wrong/duplicate/TEST membership')
            if value['input_shape']!=[1,3,512,512] or value['logits_shape']!=[1,9,512,512] or value['software_smoke_only']:raise ValueError('Wrong resolution/evidence')
            if value['optimizer_steps']!=(172 if partition=='train' else 0):raise ValueError('Wrong update count')
            if partition=='validation' and [sum(r) for r in value['metrics']['confusion_matrix']]!=expected_val_counts:raise ValueError('VAL target counts differ from audit')
    captures=json.loads((directory/'representation_capture.json').read_text(encoding='utf-8'))
    if len(captures['samples'])!=2 or any(r['sample_id'] not in split['partitions']['validation']['sample_ids'] for r in captures['samples']):
        raise ValueError('Representation exceeds bounded VAL protocol')
    result=dict(passed=True,files=len(listed),counts=counts,epochs=100,optimizer_steps=17200,
        all_epoch_membership_train_validation_only=True,all_native512_validation_gt_counts_match_resolution_audit=True,
        phase9_test_prediction_count=0,phase9_test_quality_metrics=None,representation_images=2,
        all_artifacts_post_test_development_flag_verified=True,checkpoint_finite_state_verified_no_inference=True,
        manifest_sha256=sha(directory/'artifact_manifest_sha256.json'),manifest_self_excluded=True,**FLAGS)
    json_new(output,result);print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();verify(args.version,args.output)
