"""Post-run read-only artifact verification; no fitting, inference, or TEST decoding."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from scripts.run_mock_phase11 import A,B,C,protocol
from scripts.mock_balanced_artifacts import json_new
from scripts.audit_mock_phase8 import sha

torch.set_num_threads(2)
p=protocol();expected={r['sample_id']:r for r in p['sources'] if r['partition']=='validation'}
good_ids={r['sample_id'] for r in p['sources'] if r['partition']=='train' and r['is_good']}
train_ids={r['sample_id'] for r in p['sources'] if r['partition']=='train'}
outputs=[];initials=[];patch_digests=[]
a=json.loads((A/'result.json').read_text(encoding='utf-8'))
assert set(a['reference_sample_ids'])==good_ids and len(good_ids)==95
cal=json.loads((A/'calibration.json').read_text(encoding='utf-8'))
assert {r['sample_id'] for r in cal['train_good_samples']}==good_ids and not cal['validation_used']
for fabric,threshold in cal['thresholds'].items():
    assert threshold==max(r['maximum_score'] for r in cal['train_good_samples'] if r['fabric_id']==fabric)
    with np.load(A/(fabric+'_reference.npz'),allow_pickle=False) as z:
        k=int(z['kernel']);f=z['features'];assert np.isfinite(f).all() and f.shape[1]==k*k
        assert len(f)==a['reference_details'][fabric]['filter_count']

def metric_counts(gt,pred):
    cm=np.bincount(gt.astype(int).ravel()*2+pred.astype(int).ravel(),minlength=4)
    return dict(zip(('tn','fp','fn','tp'),map(int,cm)))

def check_metrics(counts,reported):
    assert all(reported[k]==v for k,v in counts.items())
    tp,fp,fn=(counts[k] for k in ('tp','fp','fn'))
    for key,num,den in [('dice',2*tp,2*tp+fp+fn),('f1',2*tp,2*tp+fp+fn),('iou',tp,tp+fp+fn),('precision',tp,tp+fp),('recall',tp,tp+fn)]:
        assert reported[key] is None if den==0 else math.isclose(reported[key],num/den,rel_tol=1e-12,abs_tol=1e-12)

for directory in [A,*[B/f'seed{s}' for s in (42,1337,2026)]]:
    r=json.loads((directory/'result.json').read_text(encoding='utf-8'));items=r['metrics']['per_image']
    with np.load(directory/'validation_maps.npz',allow_pickle=False) as z:
        ids=z['sample_ids'].tolist();scores=z['scores'];masks=z['binary_masks'];gt=z['valid_ground_truth']
        assert set(ids)==set(expected) and len(ids)==38 and bool(z['post_test_development'])
        assert scores.shape==masks.shape==gt.shape==(38,384,512) and np.isfinite(scores).all()
        total=dict.fromkeys(('tn','fp','fn','tp'),0);image_gt=[];image_pred=[]
        for i,(sid,row) in enumerate(zip(ids,items)):
            assert row['sample_id']==sid and row['is_good']==expected[sid]['is_good']
            assert np.array_equal(scores[i]>row['threshold'],masks[i])
            counts=metric_counts(gt[i]>0,masks[i]);check_metrics(counts,row['pixel_binary'])
            for k in total:total[k]+=counts[k]
            assert row['predicted_defect']==bool(masks[i].any()) and row['true_defect']==bool((gt[i]>0).any())
            image_gt.append(row['true_defect']);image_pred.append(row['predicted_defect'])
        check_metrics(total,r['metrics']['pixel_binary']);check_metrics(metric_counts(np.array(image_gt),np.array(image_pred)),r['metrics']['image_binary'])
    outputs.append(dict(path=directory.relative_to(ROOT).as_posix(),result_sha256=sha(directory/'result.json'),maps_sha256=sha(directory/'validation_maps.npz')))
    if directory!=A:
        seed=r['seed'];training=r['cnn_training'];assert training['epochs']==30 and [v['epoch'] for v in training['history']]==list(range(1,31))
        assert training['optimizer_steps']==480 and all(math.isfinite(v['train_loss']) for v in training['history'])
        assert 0<r['svm_iterations']<10000;initials.append(training['initial_state_sha256'])
        patch=json.loads((directory/'train_patch_provenance.json').read_text(encoding='utf-8'))
        assert set(patch['image_ids'])==train_ids and patch['positive']==patch['negative']==498
        patch_digests.append(sha(directory/'train_patch_provenance.json'))
        checkpoint=torch.load(directory/'cnn_final_research.pt',map_location='cpu',weights_only=True)
        assert checkpoint['metadata']['seed']==seed and checkpoint['metadata']['epoch']==30
        assert all(torch.isfinite(v).all() for v in checkpoint['model_state'].values())
        with np.load(directory/'features.npz',allow_pickle=False) as z,np.load(directory/'linear_svm.npz',allow_pickle=False) as svm:
            assert z['train_features'].shape==(996,3456) and z['validation_features'].shape==(38,192,3456)
            assert np.array_equal(svm['classes'],[0,1])
            assert all(np.isfinite(svm[k]).all() for k in ('coefficients','intercept','feature_mean','feature_scale'))
assert len(set(initials))==3 and len(set(patch_digests))==1
proposed=json.loads((C/'proposed_validation_inference/result.json').read_text(encoding='utf-8'))
for r,evidence in zip(proposed['seeds'],p['proposed']['evidence']):
    assert r['seed']==evidence['seed'] and r['best_epoch']==evidence['best_epoch']
    assert r['checkpoint_sha256']==evidence['checkpoint_sha256'] and r['confusion_parity_exact']
    assert r['one_pass_samples']==38 and r['training_steps']==r['backward_calls']==0 and not r['optimizer_created']
    assert {row['sample_id'] for row in r['per_image']}==set(expected)
    counts=metric_counts(np.array([v['true_defect'] for v in r['per_image']]),np.array([v['predicted_defect'] for v in r['per_image']]))
    check_metrics(counts,r['image_binary'])
    old=json.loads((ROOT/evidence['result_path']).read_text(encoding='utf-8'))
    good={v['sample_id']:v['predicted_foreground_pixels'] for v in old['best']['good_images']['per_image']}
    assert all(v['predicted_foreground_pixels']==good[v['sample_id']] for v in r['per_image'] if v['sample_id'] in good)
json_new(C/'artifact_audit.json',dict(passed=True,baseline_artifacts=outputs,independent_binary_metric_recompute=True,
    all_three_b_seeds_independent_initialization=True,same_train_patch_pool=True,all_three_proposed_fixed_best_parity=True,
    train_only_references_and_calibration=True,no_model_inference_in_audit=True,canonical_test_used=False))
print('PHASE11_ARTIFACT_AUDIT_PASS')
