"""Phase10 replication ONLY. Frozen Phase9 learning code with seed-aware guards.

The epoch body is verbatim Phase9 except its explicit loader-seed check.
An AST equivalence test enforces this. No Phase6-9 source is edited.
"""
from itertools import islice
from pathlib import Path
import numpy as np
import torch
from backend.app.ai.mock_mvp_training import (MockMvpResearchUNet,Phase6MockSource,COUNTS,CLASSES,assert_mvp,
    state_digest,augment_metrics,good_statistics,checkpoint_metadata as old_metadata)
from backend.app.ai.mock_resolution512 import (FLAGS,ResolutionDataset,forward_512,bn_snapshot,assert_bn,check_optimizer)
from backend.app.ai.mock_segmentation_dataset import MockSegmentationDataset,make_mock_dataloader
from backend.app.ai.mock_training_loop import MockMaskedLoss,MockMaskedMetrics,check_finite_gradients
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.ai.mock_checkpoint_io import atomic_write
from backend.app.services.mock_dataset_audit import is_link

SEEDS=(1337,2026)
CLASSIFICATIONS=('A. 512 BASELINE IS STABLE ACROSS SEEDS',
    'B. 512 BASELINE IS GENERALLY EFFECTIVE BUT SEED-SENSITIVE',
    'C. 512 BASELINE IMPROVEMENT IS DRIVEN BY SEED42','D. 512 BASELINE IS UNSTABLE')


def check_seed(seed):
    if type(seed) is not int or seed not in SEEDS:raise ValueError('Only NEW seeds1337/2026; seed42 is frozen evidence, never rerun')


def build_seeded(seed):
    # 42 is permitted ONLY for no-forward software initialization parity tests.
    if type(seed) is not int or seed not in (42,*SEEDS):raise ValueError('Approved seeds only')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=MockMvpResearchUNet()
    assert_mvp(model);return model.eval()


class ReplicationSource(Phase6MockSource):
    def __init__(self,root,seed):
        check_seed(seed);self.seed=seed;super().__init__(root)

    def dataset(self,partition,config=None):
        if partition not in COUNTS:raise ValueError('Phase10 TEST forbidden')
        return ReplicationDataset(self,partition=partition,config=config)


class ReplicationDataset(ResolutionDataset):
    def __init__(self,source,*,partition,config=None):
        if type(source) is not ReplicationSource or partition not in COUNTS:raise ValueError('Actual TRAIN/VAL replication source required')
        check_seed(source.seed)
        expected=MockPreprocessingConfig(image_size=512,train_augmentation=partition=='train',seed=source.seed)
        if config is not None and config!=expected:raise ValueError('Only seed may differ from frozen Phase9 preprocessing')
        MockSegmentationDataset.__init__(self,source,partition=partition,config=expected)
        if len(self)!=COUNTS[partition]:raise ValueError('Immutable full partition required')
    # __getitem__ is inherited VERBATIM: original preprocessing and raw tensor seals.


def make_loader(dataset,*,epoch):
    if type(dataset) is not ReplicationDataset or type(epoch) is not int or not 0<=epoch<=100:raise ValueError('Bounded actual replication dataset required')
    dataset.set_epoch(epoch if dataset.partition=='train' else 0)
    return make_mock_dataloader(dataset,batch_size=1,num_workers=0)


def check_loader(loader,partition):
    if (partition not in COUNTS or type(loader.dataset) is not ReplicationDataset or loader.dataset.partition!=partition
        or len(loader.dataset)!=COUNTS[partition] or loader.batch_size!=1 or loader.num_workers!=0 or loader.drop_last
        or loader.dataset.config!=MockPreprocessingConfig(image_size=512,train_augmentation=partition=='train',seed=loader.dataset.source.seed)):
        raise ValueError('Frozen Phase9 loader; only approved seed differs; no TEST')
    check_seed(loader.dataset.config.seed)


def epoch_replication(model,loader,*,device,epoch,optimizer=None,criterion=None,max_batches=None,progress=None,capture=None,frozen_bn=None):
    training=optimizer is not None;partition='train' if training else 'validation'
    check_loader(loader,partition);assert_mvp(model)
    if type(epoch) is not int or not 0<=epoch<=100 or training and epoch==0:raise ValueError('Bounded epoch required')
    if training and capture is not None:raise ValueError('Capture VALIDATION only')
    criterion=MockMaskedLoss() if criterion is None else criterion
    if type(criterion) is not MockMaskedLoss or criterion.class_weights is not None:raise ValueError('Exact Phase6 loss; balanced/weighted CE forbidden')
    if max_batches is not None and (type(max_batches) is not int or max_batches<1):raise ValueError('Positive SOFTWARE limit required')
    if loader.generator is None or loader.generator.initial_seed()!=loader.dataset.config.seed+(epoch if training else 0):raise ValueError('Loader epoch seed mismatch')
    if training:check_optimizer(model,optimizer)
    loader.dataset.set_epoch(epoch if training else 0)
    previous=model.training;before=state_digest(model) if not training else None
    before_grad=state_digest(model,gradients=True) if not training else None
    frozen_bn=bn_snapshot(model) if frozen_bn is None else frozen_bn
    model.train(training);losses=[];order=[];good=[];metrics=MockMaskedMetrics();steps=gradients=0
    sums={c:[0.,0.,0] for c in (1,3)}
    try:
        assert_bn(model,frozen_bn)
        batches=iter(loader) if max_batches is None else islice(loader,max_batches)
        with torch.enable_grad() if training else torch.no_grad():
            for index,raw in enumerate(batches):
                if training:optimizer.zero_grad(set_to_none=True)
                logits,batch=forward_512(model,raw,loader.dataset,device);assert_bn(model,frozen_bn)
                parts=criterion.components(logits,batch.mask,batch.valid_pixels);loss=parts['total']
                if loss.ndim!=0 or not torch.isfinite(loss) or not torch.equal(loss,.5*parts['cross_entropy']+.5*parts['foreground_dice_loss']):
                    raise ValueError('Nonfinite/changed Phase6 objective; update forbidden')
                if training:
                    loss.backward();gradients=check_finite_gradients(model)
                    loader.dataset.source.check_sample(raw['sample_id'][0],partition)
                    assert_bn(model,frozen_bn);check_optimizer(model,optimizer);optimizer.step();check_optimizer(model,optimizer);steps+=1
                elif torch.is_grad_enabled() or logits.requires_grad:raise ValueError('VALIDATION no_grad required')
                metrics.update(logits,batch.mask,batch.valid_pixels)
                losses.append({k:float(parts[k].detach()) for k in ('total','cross_entropy','foreground_dice_loss')})
                order.append(raw['sample_id'][0])
                if not training:
                    p=logits.detach().softmax(1)
                    for c in sums:
                        selected=batch.valid_pixels&(batch.mask==c);n=int(selected.sum())
                        if n:
                            sums[c][0]+=float(p[:,c][selected].double().sum());sums[c][1]+=float(p[:,0][selected].double().sum());sums[c][2]+=n
                if capture is not None:capture(raw,batch,logits)
                if bool(raw['is_good'][0]):
                    pred=logits.detach().argmax(1)[batch.valid_pixels];histogram=torch.bincount(pred,minlength=9).cpu().tolist()
                    n=len(pred);fg=n-histogram[0];dominant=1+int(np.argmax(histogram[1:])) if fg else None
                    good.append(dict(sample_id=order[-1],valid_pixels=n,predicted_foreground_pixels=fg,
                        predicted_foreground_fraction=fg/n,dominant_false_foreground_class_id=dominant,
                        dominant_false_foreground_class=CLASSES[dominant] if dominant else None,predicted_class_histogram=histogram))
                if progress is not None and (index+1)%32==0:progress(index+1)
        expected={s.sample_id for s,_ in loader.dataset.records}
        if not order or len(order)!=len(set(order)) or max_batches is None and set(order)!=expected:raise ValueError('Incomplete/duplicate/wrong epoch membership')
        assert_bn(model,frozen_bn)
        if not training and (state_digest(model)!=before or state_digest(model,gradients=True)!=before_grad):raise ValueError('Validation mutated model/gradients')
        result=augment_metrics(metrics.compute());matrix=np.asarray(result['confusion_matrix'])
        for c,name in enumerate(CLASSES):
            row=result['per_class'][name];tp=int(matrix[c,c]);row.update(tp=tp,fp=row['predicted_pixels']-tp,fn=row['support']-tp)
        rare={}
        for c,(correct,bg,n) in sums.items():
            row=result['per_class'][CLASSES[c]]
            rare[CLASSES[c]]={**row,'mean_gt_probability_correct_class':correct/n if n else None,
                'mean_background_probability_on_gt':bg/n if n else None,'probability_support':n,
                'probability_scope':'VALIDATION GT valid pixels' if not training else 'not collected for online TRAIN'}
        return dict(partition=partition,epoch=epoch,samples=len(order),sample_order=order,
            losses={k:sum(x[k] for x in losses)/len(losses) for k in losses[0]},metrics=result,
            rare_class_diagnostics=rare,good_images=good_statistics(good),optimizer_steps=steps,
            finite_gradient_parameter_tensors=gradients,fp32=True,normalization_count=1,
            input_shape=[1,3,512,512],logits_shape=[1,9,512,512],validation_no_grad_verified=not training,
            frozen_bn_verified_before_each_update=True,software_smoke_only=max_batches is not None,
            metric_state='online augmented pre-update TRAIN' if training else 'fixed-weight unaugmented VALIDATION',**FLAGS)
    finally:
        if training:optimizer.zero_grad(set_to_none=True)
        model.train(previous)


def metadata(seed,epoch,validation,kind,version):
    check_seed(seed);meta=old_metadata(epoch,validation,kind,version)
    meta.update(schema='MOCK_PHASE10_REPLICATION512_V1',seed=seed,input_size=512,
        candidate_type='MOCK_REPLICATION_ONLY_NOT_A_RELEASE',**FLAGS);return meta


def check_metadata(meta,kind,version,seed):
    if meta!=metadata(seed,meta['epoch'],meta['validation_metrics'],kind,version):raise ValueError('Replication provenance mismatch')


def check_path(path,seed,kind):
    check_seed(seed);path=Path(path)
    if (path.parent.name!=f'seed{seed}' or path.parent.parent.parent.name!='mock_phase_10'
        or path.name!=kind+'_checkpoint.pt' or any(p.exists() and is_link(p) for p in (path,*path.parents))):
        raise ValueError('Only own Phase10 new-seed checkpoint; historical/warm-start paths forbidden')
    return path


def save_checkpoint(path,model,meta):
    path=check_path(path,meta['seed'],meta['kind']);check_metadata(meta,meta['kind'],path.parent.parent.name,meta['seed']);assert_mvp(model)
    if path.exists() and meta['kind']!='best':raise FileExistsError(path)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint forbidden')
    atomic_write(path,lambda stream:torch.save(dict(metadata=meta,model_state=state),stream))


def load_checkpoint(path,model,*,seed,kind):
    path=check_path(path,seed,kind);payload=torch.load(path,map_location='cpu',weights_only=True)
    check_metadata(payload['metadata'],kind,path.parent.parent.name,seed)
    model.load_state_dict(payload['model_state'],strict=True);assert_mvp(model);return payload['metadata']


def statistics(values):
    """Descriptive population SD (ddof0), not a CI/significance/acceptance statistic."""
    import math
    finite=[v for v in values if v is not None]
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in finite):raise ValueError('Finite numeric/null observations only')
    return dict(individual=values,n_defined=len(finite),n_null=len(values)-len(finite),
        mean=float(np.mean(finite)) if finite else None,std=float(np.std(finite,ddof=0)) if finite else None,
        minimum=min(finite) if finite else None,maximum=max(finite) if finite else None,std_ddof=0)


AGGREGATES=('macro_foreground_dice','macro_foreground_iou','macro_foreground_precision','macro_foreground_recall',
    'macro_foreground_f1','micro_foreground_dice','micro_foreground_iou')
PER_CLASS=('precision','recall','f1','dice','iou','tp','fp','fn','support','predicted_pixels')


def summarize(rows):
    """ALL three independent seeds, never seed selection; BEST and FINAL separately."""
    if len(rows)!=3 or {r['seed'] for r in rows}!={42,*SEEDS}:raise ValueError('All42/1337/2026 required exactly once; never select best seed')
    rows=sorted(rows,key=lambda r:(42,1337,2026).index(r['seed']))
    result=dict(seed_order=[r['seed'] for r in rows],best_seed_selected=False,std_definition='Population descriptive SD ddof0 across available observations; nulls not replaced by0; no confidence interval/significance')
    for kind in ('best','final'):
        values=[r[kind] for r in rows];coverage=[]
        for value in values:
            classes=value['metrics']['per_class'];supported=[n for n in CLASSES[1:] if classes[n]['support']>0]
            coverage.append(dict(gt_supported=len(supported),recall_gt0=sum(classes[n]['recall']>0 for n in supported),
                dice_gt0=sum(classes[n]['dice']>0 for n in supported),
                rare_collapsed_to_zero=[n for n in (CLASSES[1],CLASSES[3]) if classes[n]['recall']==0 or classes[n]['dice']==0]))
        result[kind]=dict(aggregate={k:statistics([v['metrics'][k] for v in values]) for k in AGGREGATES},
            per_class={n:{k:statistics([v['metrics']['per_class'][n][k] for v in values]) for k in PER_CLASS} for n in CLASSES[1:]},
            good_foreground_fraction={k:statistics([v['good_images'][k] for v in values]) for k in ('mean','median','p95','maximum')},
            coverage_per_seed=coverage,coverage_statistics={k:statistics([v[k] for v in coverage]) for k in ('gt_supported','recall_gt0','dice_gt0')})
    return result
