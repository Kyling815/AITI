"""Isolated Phase11 research. Predeclare -> test -> freeze -> fit TRAIN -> compare VAL.

No optimization of the proposed model; its optional inference is separately approved.
"""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import warnings
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from backend.app.ai import mock_research_benchmark as b
from backend.app.ai.mock_multiseed512 import statistics
from backend.app.ai.mock_mvp_training import MANIFEST_SHA,SPLIT_SHA,INVENTORY_SHA
from backend.app.ai.mock_checkpoint_io import atomic_write
from scripts.audit_mock_phase8 import sha
from scripts.audit_mock_phase11 import capture
from scripts.mock_balanced_artifacts import json_new

DEV=ROOT/'docs/training/development/mock_phase_11'
A=DEV/'baseline_2023_unsupervised';B=DEV/'baseline_2021_dcnn_svm';C=DEV/'comparison'
P10=ROOT/'docs/training/mock_phase_10_multiseed512_report.json'
REQUEST=Path('C:/Users/Admin/.codex/attachments/f5c6b894-740e-4456-969f-ca0964472509/Pasted text.txt')


def now():return datetime.now(timezone.utc).isoformat()


def status(stage,**fields):
    payload=dict(stage=stage,utc=now(),phase12_started=False,**fields,**b.FLAGS)
    encoded=(json.dumps(payload,indent=2)+'\n').encode();atomic_write(C/'status.json',lambda f:f.write(encoded))
    print(json.dumps(payload),flush=True)


def source_rows(source):
    return [dict(sample_id=s.sample_id,partition=s.split,fabric_id=s.fabric_id,is_good=s.label=='normal',
        image_path=s.image_path,image_sha256=s.image_sha256,mask_path=s.mask_path,mask_sha256=s.mask_sha256,
        source_path=p,source_sha256=s.source_sha256) for s,p in source.records]


def frozen_evidence_rows(baseline):
    evidence=[]
    for row in baseline['seeds']:
        path=ROOT/row['path']/'result.json';r=json.loads(path.read_text(encoding='utf-8'));checkpoint=path.parent/'best_checkpoint.pt'
        manifest=json.loads((path.parent/'artifact_manifest_sha256.json').read_text(encoding='utf-8'))
        expected=next(item['sha256'] for item in manifest['files'] if item['path']=='best_checkpoint.pt')
        if sha(path)!=row['source_sha256'] or sha(checkpoint)!=expected:raise ValueError('Frozen evidence altered')
        if 'best_checkpoint_sha256' in r and r['best_checkpoint_sha256']!=expected:raise ValueError('Checkpoint provenance disagreement')
        evidence.append(dict(seed=row['seed'],result_path=path.relative_to(ROOT).as_posix(),result_sha256=sha(path),
            checkpoint_path=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=expected,best_epoch=row['best_epoch']))
    return evidence


def prepare():
    if (C/'protocol.json').exists():raise FileExistsError('Frozen protocol already exists; do not overwrite/reselect')
    for folder in (A,B,C):folder.mkdir(parents=True,exist_ok=True)
    if any(A.iterdir()) or any(B.iterdir()):raise ValueError('Never prepare over baseline artifacts')
    testlog=C/('dedicated_tests_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.log')
    with testlog.open('x',encoding='utf-8') as stream:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-m','pytest','tests/test_mock_research_benchmark.py','-q'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Dedicated tests failed; no final baseline run permitted')
    preflight=C/('preflight_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json');capture(preflight)
    baseline=json.loads(P10.read_text(encoding='utf-8'));source=b.BenchmarkSource(ROOT/'Data/Mock_Data')
    evidence=frozen_evidence_rows(baseline)
    code={p.relative_to(ROOT).as_posix():sha(p) for folder in ('backend','scripts','tests') for p in sorted((ROOT/folder).rglob('*.py'))}
    protocol=dict(phase='MOCK MVP PHASE11',frozen_before_final_fit_utc=now(),request_sha256=sha(REQUEST),
        data=dict(manifest_sha256=MANIFEST_SHA,split_sha256=SPLIT_SHA,inventory_sha256=INVENTORY_SHA,train=172,validation=38,test_used=False,real_wanek_used=False),
        sources=source_rows(source),baseline_a=b.A_CONFIG,baseline_b=b.B_CONFIG,image_level_rule=b.IMAGE_RULE,
        proposed=dict(frozen_phase10_report_sha256=sha(P10),evidence=evidence,retrain=False,select_best_seed=False,
            additional_inference_approval='User chose option2: one inference-only pass per fixed BEST on VALIDATION38, no threshold tuning/checkpoint reselection; development evidence only'),
        paper_sources=[dict(method=b.METHOD_A,url='https://arxiv.org/html/2312.00224v1',status='INSPIRED, NOT EXACT',
            reported='Patterned Fabrics: Box overall pixel F1=.60; Star F1=.77, Tables1–2; different data, NOT local comparison'),
            dict(method=b.METHOD_B,url='https://link.springer.com/article/10.3103/S1060992X21030024',status='INSPIRED, NOT EXACT',
            access='Publisher abstract verified; full text unavailable. Three conv stages6/36/216 + linear SVM from prior supplied review, not independently verified full text.',
            reported='Abstract accuracy: in-house patterned98.33%, non-patterned90.39%; TILDA non-patterned99.06%; NOT pixel Dice')],
        previous_review_sha256=sha(ROOT/'deep-research-report.md'),code_sha256=code,preflight_path=preflight.relative_to(ROOT).as_posix(),preflight_sha256=sha(preflight),
        dedicated_tests=dict(path=testlog.relative_to(ROOT).as_posix(),sha256=sha(testlog),returncode=0),
        threshold_search=False,hyperparameter_search=False,seed_search=False,fp16_enabled=False,**b.FLAGS)
    json_new(C/'protocol.json',protocol);status('PREPARED',protocol_sha256=sha(C/'protocol.json'))


def protocol():
    p=json.loads((C/'protocol.json').read_text(encoding='utf-8'))
    if p['baseline_a']!=b.A_CONFIG or p['baseline_b']!=b.B_CONFIG or p['image_level_rule']!=b.IMAGE_RULE:raise ValueError('Protocol drift')
    if p['proposed']['frozen_phase10_report_sha256']!=sha(P10):raise ValueError('Phase10 report drift')
    for name,digest in p['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen source changed: '+name)
    for row in p['proposed']['evidence']:
        if sha(ROOT/row['result_path'])!=row['result_sha256'] or sha(ROOT/row['checkpoint_path'])!=row['checkpoint_sha256']:raise ValueError('Frozen BEST/result modified')
    return p


def cuda(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no automatic fallback')
    if torch.cuda.get_device_capability()!=(8,6) or '3050' not in torch.cuda.get_device_name():raise RuntimeError('Expected approved RTX3050 cc8.6')
    torch.cuda.manual_seed_all(seed);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.empty(1,device='cuda');torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    return torch.device('cuda')


def memory():
    torch.cuda.synchronize()
    return dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())


def environment():
    import importlib.metadata as m
    return dict(python=sys.version,executable=sys.executable,torch=torch.__version__,torchvision=m.version('torchvision'),
        numpy=np.__version__,cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(),compute_capability=list(torch.cuda.get_device_capability()),
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),fp32=True,amp=False,tf32=False)


def save_maps(path,rows,scores,masks):
    with path.open('xb') as f:np.savez_compressed(f,sample_ids=np.array([r['sample_id'] for r in rows]),scores=np.stack(scores),
        binary_masks=masks,valid_ground_truth=np.stack([r['mask'] for r in rows]),post_test_development=True,test_evaluated=False)


def run_a():
    p=protocol();device=cuda(0);source=b.BenchmarkSource(ROOT/'Data/Mock_Data');start=time.perf_counter()
    rows=b.load_partition(source,'train',good_only=True);fabrics=sorted({r['fabric_id'] for r in rows});models={};details={}
    if len(rows)!=95:raise ValueError('All95 TRAIN Good images required; no NG fitting')
    for fabric in fabrics:
        group=[r for r in rows if r['fabric_id']==fabric];observations=[]
        for row in group:
            x=b.texture_image(row['gray']);observations.append(dict(sample_id=row['sample_id'],period_y=b.period(x.mean(1)),period_x=b.period(x.mean(0))))
        k=b.select_kernel(observations);candidates=[];selected=[]
        for row in group:
            patches,indices=b.texture_candidates(b.texture_image(row['gray']),k);candidates.append(patches)
            selected.append(dict(sample_id=row['sample_id'],lattice_indices=indices,centers_yx=[[(i//128)*4,(i%128)*4] for i in indices]))
        features,discovery=b.discover_features(np.concatenate(candidates));models[fabric]=(features,k)
        details[fabric]=dict(kernel=k,period_observations=observations,candidate_provenance=selected,discovery=discovery,filter_count=len(features),
            trainable_parameters=0,stored_reference_scalar_count=int(features.size))
        with (A/(fabric+'_reference.npz')).open('xb') as f:np.savez_compressed(f,features=features,kernel=k,post_test_development=True)
    fit_seconds=time.perf_counter()-start;start=time.perf_counter();thresholds={}
    calibration=[]
    for i,row in enumerate(rows):
        features,k=models[row['fabric_id']];score=b.texture_score(row['gray'],features,k,device);maximum=float(score.max())
        thresholds[row['fabric_id']]=max(thresholds.get(row['fabric_id'],-math_inf()),maximum)
        calibration.append(dict(sample_id=row['sample_id'],fabric_id=row['fabric_id'],maximum_score=maximum))
        if (i+1)%10==0:print(json.dumps(dict(event='A_TRAIN_GOOD_CALIBRATION',done=i+1)),flush=True)
    calibration_seconds=time.perf_counter()-start
    json_new(A/'calibration.json',dict(thresholds=thresholds,procedure=b.A_CONFIG['threshold'],train_good_samples=calibration,validation_used=False))
    print('A_THRESHOLDS_FROZEN_BEFORE_VALIDATION',flush=True)
    validation=b.load_partition(source,'validation');start=time.perf_counter();scores=[]
    for row in validation:
        f,k=models[row['fabric_id']];scores.append(b.texture_score(row['gray'],f,k,device))
    evaluation_seconds=time.perf_counter()-start;metrics,masks=b.evaluate_maps(validation,scores,thresholds)
    save_maps(A/'validation_maps.npz',validation,scores,masks)
    json_new(A/'result.json',dict(method=b.METHOD_A,exact_reproduction=False,deterministic=True,config=p['baseline_a'],
        protocol_sha256=sha(C/'protocol.json'),reference_sample_ids=[r['sample_id'] for r in rows],reference_details=details,
        thresholds=thresholds,metrics=metrics,fit_seconds=fit_seconds,calibration_seconds=calibration_seconds,
        evaluation_seconds=evaluation_seconds,timing_scope='Fit includes TRAIN Good loading/hash checks; calibration/evaluation are scoring-only excluding loading/serialization. Not directly comparable to proposed inference with loader.',
        memory=memory(),environment=environment(),parameter_count=0,resource_kind='Non-backprop reference filters; stored scalar counts reported separately'))


def math_inf():return float('inf')


def embeddings(model,x,device):
    model.eval();output=[]
    with torch.inference_mode():
        for i in range(0,len(x),64):output.append(model.embed(torch.from_numpy(x[i:i+64]).to(device)).cpu().numpy().copy())
    return np.concatenate(output)


def run_b_features(seed):
    if seed not in b.SEEDS:raise ValueError('Three predeclared seeds only')
    p=protocol();device=cuda(seed);directory=B/f'seed{seed}';directory.mkdir(exist_ok=False)
    source=b.BenchmarkSource(ROOT/'Data/Mock_Data');train=b.load_partition(source,'train');validation=b.load_partition(source,'validation')
    x,y,patches=b.training_patches(train);json_new(directory/'train_patch_provenance.json',dict(patches=patches,positive=int(y.sum()),negative=int((y==0).sum()),image_ids=sorted({r['sample_id'] for r in patches})))
    model=b.ShallowDCNN().to(device);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);history=[];generator=torch.Generator().manual_seed(seed)
    start=time.perf_counter();steps=0
    for epoch in range(1,31):
        model.train();losses=[]
        for indices in torch.randperm(len(x),generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True);logits=model(torch.from_numpy(x[indices.numpy()]).to(device))
            loss=torch.nn.functional.cross_entropy(logits,torch.from_numpy(y[indices.numpy()]).to(device))
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():raise ValueError('Nonfinite CNN loss/logits; stop')
            loss.backward()
            if any(v.grad is None or not torch.isfinite(v.grad).all() for v in model.parameters()):raise ValueError('Nonfinite/missing gradient; stop')
            optimizer.step();steps+=1;losses.append(float(loss.detach()))
        torch.cuda.synchronize();history.append(dict(epoch=epoch,train_loss=float(np.mean(losses))))
        print(json.dumps(dict(event='B_TRAIN_EPOCH',seed=seed,epoch=epoch,train_loss=history[-1]['train_loss'])),flush=True)
    train_seconds=time.perf_counter()-start
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite trained CNN')
    start=time.perf_counter();train_features=embeddings(model,x,device);validation_features=[]
    for row in validation:validation_features.append(embeddings(model,b.patchify(row['gray'])[0],device))
    feature_seconds=time.perf_counter()-start
    with (directory/'features.npz').open('xb') as f:np.savez_compressed(f,train_features=train_features,train_labels=y,
        validation_features=np.stack(validation_features),validation_gt=np.stack([r['mask'] for r in validation]),post_test_development=True)
    json_new(directory/'validation_metadata.json',dict(rows=[{k:v for k,v in r.items() if k not in ('gray','mask')} for r in validation]))
    with (directory/'cnn_final_research.pt').open('xb') as f:torch.save(dict(metadata=dict(method=b.METHOD_B,seed=seed,epoch=30,**b.FLAGS),model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}),f)
    digest=hashlib.sha256()
    for key,value in initial.items():digest.update(key.encode());digest.update(value.numpy().tobytes())
    json_new(directory/'cnn_training.json',dict(seed=seed,history=history,optimizer_steps=steps,epochs=30,train_seconds=train_seconds,
        feature_seconds=feature_seconds,initial_state_sha256=digest.hexdigest(),parameter_count=sum(v.numel() for v in model.parameters()),
        inference_feature_parameters=sum(v.numel() for v in model.features.parameters()),memory=memory(),environment=environment(),
        normalization='grayscale[0,1], independent from proposed/anomaly; no pretrained weights',protocol_sha256=sha(C/'protocol.json')))


def run_svm(seed):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.exceptions import ConvergenceWarning
    import sklearn
    protocol();directory=B/f'seed{seed}';start=time.perf_counter()
    with np.load(directory/'features.npz',allow_pickle=False) as data:
        x=data['train_features'];y=data['train_labels'];v=data['validation_features'];gt=data['validation_gt']
    scaler=StandardScaler();normalized=scaler.fit_transform(x);svm=LinearSVC(**b.B_CONFIG['svm'],random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning);svm.fit(normalized,y)
    fit_seconds=time.perf_counter()-start
    with (directory/'linear_svm.npz').open('xb') as f:np.savez_compressed(f,coefficients=svm.coef_,intercept=svm.intercept_,classes=svm.classes_,
        feature_mean=scaler.mean_,feature_scale=scaler.scale_,post_test_development=True)
    json_new(directory/'calibration.json',dict(threshold=0.,procedure='Default signed linear SVM decision boundary, fixed in protocol; no calibration/search',validation_used=False))
    rows=json.loads((directory/'validation_metadata.json').read_text(encoding='utf-8'))['rows']
    for row,mask in zip(rows,gt):row['mask']=mask
    start=time.perf_counter();scores=[]
    for features in v:
        scaled=scaler.transform(features);margin=svm.decision_function(scaled)
        if not np.allclose(margin,scaled@svm.coef_[0]+svm.intercept_[0],rtol=1e-6,atol=1e-6):raise ValueError('Saved linear model score mismatch')
        scores.append(b.rasterize_patch_scores(margin))
    metrics,masks=b.evaluate_maps(rows,scores,0.);evaluation_seconds=time.perf_counter()-start
    save_maps(directory/'validation_maps.npz',rows,scores,masks)
    training=json.loads((directory/'cnn_training.json').read_text(encoding='utf-8'))
    json_new(directory/'result.json',dict(method=b.METHOD_B,seed=seed,exact_reproduction=False,config=b.B_CONFIG,metrics=metrics,
        cnn_training=training,svm_fit_seconds=fit_seconds,svm_evaluation_seconds=evaluation_seconds,svm_iterations=int(svm.n_iter_),
        svm_parameter_count=int(svm.coef_.size+svm.intercept_.size),svm_environment=dict(sklearn=sklearn.__version__,python=sys.version,device='CPU'),
        timing_limit='CNN GPU feature times and SVM CPU times are separate, NOT exact cross-method latency/SLA'))


def proposed_inference():
    from backend.app.ai.mock_mvp_training import build_mvp,state_digest
    from backend.app.ai.mock_resolution512 import Phase9Source,forward_512,load_checkpoint as load9
    from backend.app.ai.mock_multiseed512 import load_checkpoint as load10
    from backend.app.ai.mock_segmentation_dataset import make_mock_dataloader
    p=protocol();device=cuda(0);dataset=Phase9Source(ROOT/'Data/Mock_Data').dataset('validation');results=[]
    directory=C/'proposed_validation_inference';directory.mkdir(exist_ok=False)
    for evidence in p['proposed']['evidence']:
        seed=evidence['seed'];model=build_mvp();path=ROOT/evidence['checkpoint_path']
        meta=load9(path,model,kind='best') if seed==42 else load10(path,model,seed=seed,kind='best')
        if meta['epoch']!=evidence['best_epoch']:raise ValueError('Fixed BEST changed')
        model=model.to(device).eval();model.requires_grad_(False);before=state_digest(model);matrix=np.zeros((9,9),dtype=np.int64);images=[]
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.inference_mode():
            for raw in make_mock_dataloader(dataset,batch_size=1,num_workers=0):
                logits,batch=forward_512(model,raw,dataset,device)
                if not torch.isfinite(logits).all() or logits.requires_grad:raise ValueError('Finite inference-only logits required')
                target=batch.mask[batch.valid_pixels];pred=logits.argmax(1)[batch.valid_pixels]
                matrix+=torch.bincount(target*9+pred,minlength=81).reshape(9,9).cpu().numpy()
                images.append(dict(sample_id=raw['sample_id'][0],true_defect=not bool(raw['is_good'][0]),
                    predicted_defect=bool((pred>0).any()),valid_pixels=int(pred.numel()),predicted_foreground_pixels=int((pred>0).sum())))
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        old=json.loads((ROOT/evidence['result_path']).read_text(encoding='utf-8'))
        if matrix.tolist()!=old['best']['metrics']['confusion_matrix'] or state_digest(model)!=before or any(v.grad is not None for v in model.parameters()):
            raise ValueError('Frozen BEST parity/state/no-grad verification failed')
        image_counts=b.binary_counts(np.array([r['true_defect'] for r in images]),np.array([r['predicted_defect'] for r in images]))
        result=dict(seed=seed,best_epoch=meta['epoch'],checkpoint_sha256=sha(path),per_image=images,image_binary=b.binary_metrics(image_counts),
            pixel_binary=b.collapsed_confusion(matrix),confusion_parity_exact=True,one_pass_samples=len(images),
            normalization_count=1,rule=b.IMAGE_RULE,inference_seconds_including_loader_hashing=seconds,memory=memory(),environment=environment(),
            training_steps=0,backward_calls=0,optimizer_created=False,threshold_tuned=False,checkpoint_reselected=False,**b.FLAGS)
        json_new(directory/f'seed{seed}.json',result);results.append(result)
        del model,logits,batch,pred,target;gc.collect();torch.cuda.empty_cache()
    json_new(directory/'result.json',dict(seeds=results,image_binary_summary={k:statistics([r['image_binary'][k] for r in results]) for k in ('precision','recall','f1','tn','fp','fn','tp')},
        all_three_seeds=True,select_best_seed=False,canonical_test_used=False))


def run():
    protocol()
    if any(A.iterdir()) or any(B.iterdir()):raise FileExistsError('No overwriting/resuming final baselines')
    for mode,seed in [('a',None),('b',42),('b',1337),('b',2026),('proposed',None)]:
        status('RUNNING',method=mode,seed=seed)
        filename=(f'{mode}_seed{seed}' if seed else mode)+'.log'
        with (C/filename).open('x',encoding='utf-8') as stream:
            cmd=[str(ROOT/'.venv-gpu/Scripts/python.exe'),'-u',str(Path(__file__).resolve()),'--mode',mode]
            if seed is not None:cmd+=['--seed',str(seed)]
            result=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{mode}/{seed} failed {result.returncode}; no automatic retry/fallback')
        if mode=='b':run_svm(seed)
    status('LOCAL_BASELINES_COMPLETE_AWAITING_REGRESSION')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',required=True,choices=('prepare','run','a','b','proposed'));parser.add_argument('--seed',type=int);args=parser.parse_args()
    try:
        {'prepare':prepare,'run':run,'a':run_a,'b':lambda:run_b_features(args.seed),'proposed':proposed_inference}[args.mode]()
    except Exception as exc:
        if C.exists():status('FAILED',mode=args.mode,reason=str(exc))
        raise
