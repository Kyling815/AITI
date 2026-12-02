"""Separate frozen Phase6 VALIDATION-only representation observer, NEVER Phase9 initialization.

post_test_development=true. Two canonical unique images, two independent native
models, no probe/refit/backward/optimizer or TEST. Run extraction AFTER training
and full regression so two CUDA models are never retained concurrently.
"""
import argparse
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.mock_balanced_artifacts import json_new,artifact_manifest
from scripts.audit_mock_phase8 import sha

PHASE6=ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3'
PHASE6_SHA='d3c72c8f7219642cdb8265c33eb5bb92a652ecaeb40fa587fbd48ecc22fdbfc8'


def plan(directory):
    from backend.app.ai.mock_mvp_training import Phase6MockSource,CLASSES
    source=Phase6MockSource(ROOT/'Data/Mock_Data');directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    selected=[dict(sample_id=next(s.sample_id for s,_ in source.records if s.split=='validation' and s.binary_class_name==CLASSES[c]),
        class_id=c,class_name=CLASSES[c]) for c in (1,3)]
    json_new(directory/'plan.json',dict(declared_utc=datetime.now(timezone.utc).isoformat(),samples=selected,
        scope='Supplemental read-only comparison, declared during Phase9 training before final BEST selected; SAME2 unique canonical VALIDATION images, no performance ranking',
        baseline='Separate frozen Phase6 BEST74 at native256; NEVER used to initialize/update/select Phase9',
        baseline_checkpoint_sha256=PHASE6_SHA,phase9='Existing fixed BEST512 raw pre-head captures only; no additional Phase9 forward',
        near_boundary_radius=dict(phase6_256=2,phase9_512=4),groups='GT class vs valid target0 near boundary vs valid target0 general background',
        pixel_cap_per_group=4096,pixel_selection='All or evenly spaced sorted raster indices; deterministic',
        no_probe=True,no_backward=True,no_optimizer=True,test_forbidden=True,
        caution='Native masks/feature spaces/logit scales differ; raw distances/variance/margins are descriptive, not calibrated acceptance or linear-separability proof'))


def extract(directory):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from torch.utils.data import DataLoader
    from backend.app.ai.mock_mvp_training import Phase6MockSource,build_mvp,forward_mvp,load_checkpoint,state_digest
    directory=Path(directory);protocol=json.loads((directory/'plan.json').read_text(encoding='utf-8'))
    if sha(PHASE6/'best_checkpoint.pt')!=PHASE6_SHA:raise ValueError('Frozen Phase6 BEST changed')
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0):raise RuntimeError('Approved GPU required; no observer fallback')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=build_mvp();meta=load_checkpoint(PHASE6/'best_checkpoint.pt',model,kind='best')
    if meta['epoch']!=74:raise ValueError('Wrong frozen baseline')
    model=model.to('cuda').eval();before=state_digest(model)
    source=Phase6MockSource(ROOT/'Data/Mock_Data');dataset=source.dataset('validation');features=[];rows=[]
    hook=model.decoder[4].register_forward_hook(lambda m,a,out:features.__setitem__(slice(None),[out.detach()]))
    try:
        with torch.no_grad():
            for item in protocol['samples']:
                index=next(i for i,(s,_) in enumerate(dataset.records) if s.sample_id==item['sample_id'])
                raw=next(iter(DataLoader(dataset,batch_size=1,sampler=[index],num_workers=0)))
                logits,batch=forward_mvp(model,raw,dataset,'cuda')
                if features[0].shape!=(1,16,256,256) or logits.shape!=(1,9,256,256):raise ValueError('Actual native256 baseline observer required')
                path=directory/(item['sample_id']+'_phase6.npz')
                with path.open('xb') as stream:
                    np.savez_compressed(stream,prehead=features[0][0].cpu().numpy(),logits=logits[0].cpu().numpy(),
                        target=batch.mask[0].cpu().numpy(),valid_pixels=batch.valid_pixels[0].cpu().numpy(),post_test_development=np.array(True))
                rows.append(dict(**item,path=path.name,sha256=sha(path)))
        if state_digest(model)!=before or any(p.grad is not None for p in model.parameters()):raise ValueError('Baseline observer changed weights/gradients')
    finally:hook.remove();features.clear()
    del logits,batch,model;gc.collect();torch.cuda.empty_cache()
    if sha(PHASE6/'best_checkpoint.pt')!=PHASE6_SHA:raise ValueError('Baseline checkpoint mutated')
    json_new(directory/'phase6_capture.json',dict(samples=rows,epoch=74,checkpoint_sha256=PHASE6_SHA,
        model_state_unchanged=True,optimizer_updates=0,backward_calls=0,test_inference_count=0,
        phase9_trained_weights_loaded=False,extraction_source_sha256=sha(Path(__file__)),allocated_after_cleanup=torch.cuda.memory_allocated()))


def compute_native(features,logits,target,valid,c):
    from scipy import ndimage as ndi
    from scripts.analyze_mock_resolution512 import stats,bounded_indices
    size=target.shape[0]
    if size not in (256,512) or features.shape!=(16,size,size) or logits.shape!=(9,size,size):raise ValueError('Native fixed dimensions invalid')
    gt=valid&(target==c);distance=ndi.distance_transform_edt(~gt);radius=2 if size==256 else 4
    masks=dict(gt_foreground=gt,near_boundary_background=valid&(target==0)&(distance<=radius),general_background=valid&(target==0)&(distance>radius))
    z=logits.astype(np.float64);f=features.reshape(16,-1).astype(np.float64);groups={};centroids={}
    margins=dict(correct_class_competitive_margin=z[c]-np.max(np.delete(z,c,axis=0),axis=0),
        background_competitive_margin=z[0]-np.max(z[1:],axis=0),correct_vs_background_raw_margin=z[c]-z[0])
    for name,mask in masks.items():
        ids=bounded_indices(mask);x=f[:,ids];mean=x.mean(1) if len(ids) else None;centroids[name]=mean
        variance=x.var(1) if len(ids) else None
        groups[name]=dict(available_pixels=int(mask.sum()),sampled_pixels=len(ids),centroid=mean.tolist() if mean is not None else None,
            channel_population_variance=variance.tolist() if variance is not None else None,
            mean_channel_population_variance=float(variance.mean()) if variance is not None else None,
            total_population_variance=float(variance.sum()) if variance is not None else None,
            **{key:stats(value.ravel()[ids]) for key,value in margins.items()})
    pairs={}
    for a,b in (('gt_foreground','near_boundary_background'),('gt_foreground','general_background'),('near_boundary_background','general_background')):
        left,right=centroids[a],centroids[b]
        if left is None or right is None:pairs[a+'_vs_'+b]=None;continue
        denominator=np.linalg.norm(left)*np.linalg.norm(right)
        pairs[a+'_vs_'+b]=dict(centroid_distance=float(np.linalg.norm(left-right)),centroid_cosine_similarity=float(left@right/denominator) if denominator else None)
    return dict(groups=groups,comparisons=pairs)


def analyze(directory,phase9):
    directory=Path(directory);phase9=Path(phase9)
    protocol=json.loads((directory/'plan.json').read_text(encoding='utf-8'))
    baseline=json.loads((directory/'phase6_capture.json').read_text(encoding='utf-8'))
    captures=json.loads((phase9/'representation_capture.json').read_text(encoding='utf-8'))
    observed=json.loads((phase9/'representation_analysis.json').read_text(encoding='utf-8'))
    if {r['sample_id'] for r in protocol['samples']}!={r['sample_id'] for r in captures['samples']}:raise ValueError('Observer uses different samples')
    rows=[]
    for item in protocol['samples']:
        before=next(r for r in baseline['samples'] if r['sample_id']==item['sample_id'])
        after=next(r for r in captures['samples'] if r['sample_id']==item['sample_id'])
        with np.load(directory/before['path'],allow_pickle=False) as data:
            if sha(directory/before['path'])!=before['sha256']:raise ValueError('Baseline capture SHA mismatch')
            first=compute_native(data['prehead'],data['logits'],data['target'],data['valid_pixels'],item['class_id'])
        with np.load(phase9/after['path'],allow_pickle=False) as data:
            if sha(phase9/after['path'])!=after['sha256']:raise ValueError('Phase9 capture SHA mismatch')
            second=compute_native(data['prehead'],data['logits'],data['target'],data['valid_pixels'],item['class_id'])
        frozen=next(r['statistics'] for r in observed['samples'] if r['sample_id']==item['sample_id'])
        if first is None or second['groups']!=frozen['groups'] or second['comparisons']!=frozen['comparisons']:
            raise ValueError('Supplemental definitions differ from frozen Phase9 diagnostic')
        delta={}
        for group,value in first['comparisons'].items():
            other=second['comparisons'][group]
            delta[group]={key:other[key]-value[key] if other is not None and value is not None and value[key] is not None and other[key] is not None else None
                for key in ('centroid_distance','centroid_cosine_similarity')}
        rows.append(dict(**item,phase6_native256=first,phase9_native512=second,descriptive_pair_deltas=delta))
    json_new(directory/'comparison.json',dict(passed=True,protocol=protocol,samples=rows,
        phase6_checkpoint_sha256=PHASE6_SHA,phase9_checkpoint_sha256=captures['best_checkpoint_sha256'],
        phase9_definition_reproduction_exact=True,phase6_frozen_no_updates=True,
        no_probe_classifier_fitted=True,no_test_inference=True,phase9_initialization_unchanged=True,
        note='Original Phase9 artifact correctly said no SAVED matched Phase6 groups existed. This separate posttraining observer now supplies them without modifying that artifact or any checkpoint; different learned feature scales still limit interpretation.',
        analysis_source_sha256=sha(Path(__file__))))
    artifact_manifest(directory)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan');parser.add_argument('--extract');parser.add_argument('--analyze');parser.add_argument('--phase9')
    args=parser.parse_args()
    if args.plan:plan(args.plan)
    elif args.extract:extract(args.extract)
    elif args.analyze:analyze(args.analyze,args.phase9)
    else:parser.error('plan, extract or analyze required')
