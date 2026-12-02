"""Phase9 ONLY, post_test_development=true: 512 whole-image, exact Phase6 model/loss.

Approved Phase2 preprocessing is reused verbatim at its existing supported size512.
No production runtime changes, no TEST adapter, no Phase8 objective.
"""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import numpy as np
import torch
from torch import nn
from backend.app.ai.mock_mvp_training import (
    ARCHITECTURE,CLASSES,COUNTS,Phase6MockSource,assert_mvp,augment_metrics,good_statistics,
    state_digest,checkpoint_metadata as phase6_metadata,
)
from backend.app.ai.mock_segmentation_dataset import MockSegmentationDataset,make_mock_dataloader
from backend.app.ai.mock_model_baseline import RAW_RGB,tensor_sha256
from backend.app.ai.mock_training_loop import MockMaskedLoss,MockMaskedMetrics,_masked_scores,_check_optimizer,check_finite_gradients
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.ai.mock_checkpoint_io import atomic_write
from backend.app.services.mock_dataset_audit import is_link

FLAGS=dict(post_test_development=True,mock_only=True,production_eligible=False,registered=False,test_evaluated=False)
CLASSIFICATIONS=(
    'A. HIGHER RESOLUTION CLEARLY IMPROVES MOCK MVP',
    'B. HIGHER RESOLUTION RECOVERS THIN CLASSES WITH ACCEPTABLE TRADE-OFFS',
    'C. HIGHER RESOLUTION IMPROVES SOME CLASSES BUT TRADE-OFFS ARE LARGE',
    'D. HIGHER RESOLUTION DOES NOT MATERIALLY HELP',
    'E. HIGHER RESOLUTION HURTS THE MOCK MVP',
    'F. BLOCKED BY GPU MEMORY',
)
OOM_MESSAGE='PHASE 9 BLOCKED BY GPU MEMORY'


class Phase9Source(Phase6MockSource):
    def dataset(self,partition,config=None):
        if partition not in COUNTS:raise ValueError('Phase9 TEST loader forbidden')
        return ResolutionDataset(self,partition=partition,config=config)


class ResolutionDataset(MockSegmentationDataset):
    def __init__(self,source,*,partition,config=None):
        expected=MockPreprocessingConfig(image_size=512,train_augmentation=partition=='train')
        if type(source) is not Phase9Source or partition not in COUNTS or config is not None and config!=expected:
            raise ValueError('Exact Phase6 preprocessing with ONLY size512; TRAIN/VAL only')
        super().__init__(source,partition=partition,config=expected)
        if len(self)!=COUNTS[partition]:raise ValueError('Full immutable partition required')

    def __getitem__(self,index):
        self.source.check_metadata()
        result=super().__getitem__(index)
        result['phase9_raw_contract']=RAW_RGB
        for key in ('image','mask','valid_pixels'):result['phase9_'+key+'_sha256']=tensor_sha256(result[key])
        return result


def make_loader(dataset,*,epoch):
    if type(dataset) is not ResolutionDataset or type(epoch) is not int or not 0<=epoch<=100:
        raise ValueError('Actual size512 dataset and bounded epoch required')
    dataset.set_epoch(epoch if dataset.partition=='train' else 0)
    return make_mock_dataloader(dataset,batch_size=1,num_workers=0)


def check_loader(loader,partition):
    if (partition not in COUNTS or type(loader.dataset) is not ResolutionDataset or loader.dataset.partition!=partition
        or len(loader.dataset)!=COUNTS[partition] or loader.batch_size!=1 or loader.num_workers!=0 or loader.drop_last
        or loader.dataset.config!=MockPreprocessingConfig(image_size=512,train_augmentation=partition=='train')):
        raise ValueError('Full actual size512 TRAIN/VALIDATION loader only; TEST forbidden')


@dataclass(frozen=True)
class Batch512:
    image:torch.Tensor
    mask:torch.Tensor
    valid_pixels:torch.Tensor
    sample_id:str


def forward_512(model,raw,dataset,device):
    assert_mvp(model);dataset.source.check_sample(raw['sample_id'][0],dataset.partition)
    if raw['phase9_raw_contract']!=[RAW_RGB] or bool(raw['augmentation_applied'][0])!=(dataset.partition=='train'):
        raise ValueError('Raw normalization/augmentation contract broken')
    for key in ('image','mask','valid_pixels'):
        if tensor_sha256(raw[key][0])!=raw['phase9_'+key+'_sha256'][0]:raise ValueError('Trusted raw handoff mutated')
    image,mask,valid=(raw[k].clone().to(device) for k in ('image','mask','valid_pixels'))
    if (image.shape!=(1,3,512,512) or image.dtype!=torch.float32 or not torch.isfinite(image).all()
        or image.min()<0 or image.max()>1 or mask.shape!=(1,512,512) or mask.dtype!=torch.int64
        or mask.min()<0 or mask.max()>8 or valid.shape!=mask.shape or valid.dtype!=torch.bool
        or not valid.any() or torch.any(mask[~valid]!=0)):
        raise ValueError('Preserved B1 RGBfloat32[0,1], GT0..8 and nonempty boolean valid512 required')
    mean=torch.tensor((.485,.456,.406),device=device).view(1,3,1,1)
    std=torch.tensor((.229,.224,.225),device=device).view(1,3,1,1)
    if not torch.equal(model.rgb_mean,mean) or not torch.equal(model.rgb_std,std):raise ValueError('Normalization buffers changed')
    expected=(image-mean)/std;calls=[]
    def check_input(module,args):
        calls.append(True)
        if not torch.equal(args[0],expected):raise ValueError('Exactly-once ImageNet normalization violated')
    hook=model.encoder.conv1.register_forward_pre_hook(check_input)
    try:
        logits=model(image)
        if logits.shape!=(1,9,512,512) or len(calls)!=1:raise ValueError('Size512 raw logit/normalization contract invalid')
        _masked_scores(logits,mask,valid)
        return logits,Batch512(image,mask,valid,raw['sample_id'][0])
    finally:hook.remove()


def bn_snapshot(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}


def assert_bn(model,frozen):
    if any(not torch.equal(model.state_dict()[k],v) for k,v in frozen.items()):raise ValueError('BN running stats changed before update')
    if any(m.training for m in model.encoder.modules() if isinstance(m,nn.BatchNorm2d)):raise ValueError('Encoder BN must be eval')


def check_optimizer(model,optimizer):
    _check_optimizer(model,optimizer)
    if any(g['lr']!=lr or g['weight_decay']!=.01 for g,lr in zip(optimizer.param_groups,(3e-5,3e-4))):
        raise ValueError('Frozen AdamW configuration changed')


def epoch_512(model,loader,*,device,epoch,optimizer=None,criterion=None,max_batches=None,progress=None,capture=None,frozen_bn=None):
    training=optimizer is not None;partition='train' if training else 'validation'
    check_loader(loader,partition);assert_mvp(model)
    if type(epoch) is not int or not 0<=epoch<=100 or training and epoch==0:raise ValueError('Bounded epoch required')
    if training and capture is not None:raise ValueError('Capture VALIDATION only')
    criterion=MockMaskedLoss() if criterion is None else criterion
    if type(criterion) is not MockMaskedLoss or criterion.class_weights is not None:raise ValueError('Exact Phase6 loss; balanced/weighted CE forbidden')
    if max_batches is not None and (type(max_batches) is not int or max_batches<1):raise ValueError('Positive SOFTWARE limit required')
    if loader.generator is None or loader.generator.initial_seed()!=42+(epoch if training else 0):raise ValueError('Loader epoch seed mismatch')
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


def checkpoint_metadata(epoch,validation,kind,version):
    meta=phase6_metadata(epoch,validation,kind,version)
    meta.update(schema='MOCK_PHASE9_RESOLUTION512_V1',input_size=512,candidate_type='POST_TEST_MOCK_RESEARCH_ONLY',
        learning_objective='EXACT Phase6 unweighted valid CE .5 + GT-present foreground Dice .5',**FLAGS)
    return meta


def check_metadata(meta,kind,version):
    if meta!=checkpoint_metadata(meta['epoch'],meta['validation_metrics'],kind,version):raise ValueError('Phase9 scoped provenance mismatch')


def save_checkpoint(path,model,metadata):
    path=Path(path);assert_mvp(model);check_metadata(metadata,metadata['kind'],path.parent.name)
    if path.parent.parent.name!='mock_phase_9' or path.name!=metadata['kind']+'_checkpoint.pt' or any(p.exists() and is_link(p) for p in (path,*path.parents)):
        raise ValueError('Only new scoped Phase9 checkpoint destination allowed')
    if path.exists() and metadata['kind']!='best':raise FileExistsError(path)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite state forbidden')
    atomic_write(path,lambda stream:torch.save(dict(metadata=metadata,model_state=state),stream))


def load_checkpoint(path,model,*,kind):
    path=Path(path)
    if path.parent.parent.name!='mock_phase_9' or path.name!=kind+'_checkpoint.pt':raise ValueError('Only Phase9 BEST/FINAL verification, never warm start')
    payload=torch.load(path,map_location='cpu',weights_only=True);check_metadata(payload['metadata'],kind,path.parent.name)
    model.load_state_dict(payload['model_state'],strict=True);assert_mvp(model);return payload['metadata']


def oom_guard(action,on_blocked):
    """One invocation only. No retries, fallback, smaller input, precision or architecture changes."""
    try:return action()
    except torch.cuda.OutOfMemoryError as exc:
        on_blocked(dict(status=OOM_MESSAGE,classification=CLASSIFICATIONS[5],reason=str(exc),automatic_retries=0,**FLAGS))
        raise
