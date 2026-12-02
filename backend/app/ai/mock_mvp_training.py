"""Phase6 research-only multiclass MVP. Phase5 workstream CLOSED; no binary/loss intervention."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from backend.app.ai.segmentation_model import ResNet18UNet
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource,MockSegmentationDataset,make_mock_dataloader
from backend.app.ai.mock_model_baseline import tensor_sha256,build_mock_baseline,RAW_RGB
from backend.app.ai.mock_training_loop import (
    MockMaskedLoss,MockMaskedMetrics,build_mock_optimizer,_forward,_check_optimizer,
    _masked_scores,check_finite_gradients,
)
from backend.app.core.mock_segmentation_data import MockSegmentationTaxonomy,MockPreprocessingConfig
from backend.app.core.segmentation_data import SegmentationSample
from backend.app.services.mock_dataset_audit import CLASSES,csv_rows,scoped_path,sha_file,is_link
from backend.app.services.mock_dataset_split import validate_rows
from backend.app.ai.mock_checkpoint_io import atomic_write

ARCHITECTURE='research_mock_resnet18_unet9_identity_v1'
MANIFEST='metadata/mock_supervised_manifest_v1.csv'
SPLIT='metadata/mock_split_v1.json'
MANIFEST_SHA='4067248520731158542d0cbb37672feee0dcd2b7be79fd9aacf856507947860b'
SPLIT_SHA='ed08c07c9fd3d38a38cdabab1b668d2f45622ca95cd1210ebaca39fe534a47cb'
INVENTORY_SHA='8f0cefb924b18d05b4e1cf2a419b6f1560d0ed30a0c27ecc03b8443baebb47c7'
COUNTS={'train':172,'validation':38}
SELECTION_RULE='Strict lexicographic VALIDATION macro foreground Dice, macro foreground F1, lower total loss. Exact ties retain first encountered epoch. Eligible epochs1..100; epoch0 is monitoring only. NO TEST/visual/final-epoch preference.'
CLASSIFICATION_LABELS=(
 'A. STRONG MOCK MVP LEARNING EVIDENCE','B. PARTIAL MOCK MVP LEARNING EVIDENCE',
 'C. WEAK MOCK MVP LEARNING EVIDENCE','D. MOCK MVP TRAINING FAILURE',
)


class MockMvpResearchUNet(ResNet18UNet):
    mock_only=True
    production_eligible=False
    architecture_version=ARCHITECTURE
    def __init__(self):
        super().__init__(MockSegmentationTaxonomy(),pretrained=True,
                         decoder_channels=(128,64,32,16,16),freeze_encoder_batchnorm=True)
        self.decoder[4].layers[5]=nn.Identity()


def build_mvp():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model=MockMvpResearchUNet()
    return model.eval()


def assert_mvp(model):
    if (type(model) is not MockMvpResearchUNet or model.taxonomy.classes!=CLASSES
        or model.head.out_channels!=9 or model.head.kernel_size!=(1,1)
        or model.decoder_channels!=(128,64,32,16,16) or not model.freeze_encoder_batchnorm
        or model.encoder_weights_sha256 is None or any(p.dtype!=torch.float32 for p in model.parameters())):
        raise ValueError('Exact nine-class pretrained FP32 RESEARCH-MVP model required')
    for i,block in enumerate(model.decoder):
        expected=(nn.Conv2d,nn.GroupNorm,nn.ReLU,nn.Conv2d,nn.GroupNorm,nn.Identity if i==4 else nn.ReLU)
        if tuple(type(m) for m in block.layers)!=expected:
            raise ValueError('Only final ReLU->Identity correction allowed')
    if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('AMP forbidden')


def initialization_control(model,baseline,anomaly_modules):
    assert_mvp(model)
    state,other=model.state_dict(),baseline.state_dict()
    if state.keys()!=other.keys() or any(not torch.equal(v,other[k]) for k,v in state.items()):
        raise ValueError('Initial approved9-class state changed')
    a,b=dict(model.named_modules()),dict(baseline.named_modules())
    differences=[(n,type(b[n]).__name__,type(a[n]).__name__) for n in b if n and type(a[n]) is not type(b[n])]
    if differences!=[('decoder.4.layers.5','ReLU','Identity')]:
        raise ValueError('Unexpected architecture change')
    own={p.untyped_storage().data_ptr() for p in model.parameters()}
    controls={p.untyped_storage().data_ptr() for m in [baseline,*anomaly_modules] for p in m.parameters()}
    if own&controls:
        raise ValueError('Shared parameter storage with baseline/anomaly')
    counts=[sum(p.numel() for p in m.parameters()) for m in (model,baseline)]
    if counts!=[12461017,12461017]:
        raise ValueError('Original9-class parameter count changed')
    return {'all_initial_state_tensors_bitwise_equal_approved9class':True,
        'only_module_difference':[list(x) for x in differences],'parameter_count':counts[0],
        'independent_baseline_and_anomaly_storage':True,'head_initialization_unchanged':True}


class Phase6MockSource(MockDatasetSource):
    """Frozen metadata adapter: NO Phase0 full-image audit, no resplit, NO TEST pixel decoding.
    Reuses actual Phase2 sample loader/preprocessing verbatim for TRAIN/VALIDATION only.
    """
    def __init__(self,root):
        supplied=Path(root).absolute()
        if not supplied.is_dir() or is_link(supplied):
            raise ValueError('Physical Mock_Data root required')
        self.root=supplied.resolve()
        self.check_metadata()
        self.split=json.loads((self.root/SPLIT).read_text(encoding='utf-8'))
        self.split_sha256=SPLIT_SHA
        if (self.split['manifest']['sha256']!=MANIFEST_SHA or self.split['source_inventory_sha256']!=INVENTORY_SHA
            or {k:len(v['sample_ids']) for k,v in self.split['partitions'].items()}!={'train':172,'validation':38,'test':40}):
            raise ValueError('Frozen split contract differs')
        rows=csv_rows(self.root/MANIFEST)
        for row in rows:
            row['class_id']=int(row['class_id'])
            for name in ('is_good','mock_data','production_approved'):
                if row[name] not in ('true','false'):raise ValueError('Explicit canonical booleans required')
                row[name]=row[name]=='true'
        validate_rows(rows)
        self.taxonomy=MockSegmentationTaxonomy()
        self.records=tuple((SegmentationSample(
            sample_id=r['sample_id'],fabric_id=r['fabric_id'],image_path=r['image_path'],image_sha256=r['image_sha256'],
            mask_path=r['mask_path'] or None,mask_sha256=r['mask_sha256'] or None,
            label='normal' if r['is_good'] else 'defect',defect_classes=() if r['is_good'] else (r['class_name'],),
            mask_encoding='class_ids' if r['is_good'] else 'binary_255',
            binary_class_name=None if r['is_good'] else r['class_name'],mask_coordinates='raw_image',
            origin='synthetic',annotation_source='synthetic_fixture',source_id=r['source_group'],
            source_sha256=r['source_sha256'],split=self.split['assignments'][r['sample_id']]),r['source_image_path'])
            for r in sorted(rows,key=lambda r:r['sample_id'])
            if self.split['assignments'][r['sample_id']] in COUNTS)
        self.allowed={s.sample_id:(s,p) for s,p in self.records}
        if len(self.records)!=210:raise ValueError('All172 TRAIN +38 VALIDATION required, no subset')

    def check_metadata(self):
        if (sha_file(scoped_path(self.root,self.root,MANIFEST))!=MANIFEST_SHA
            or sha_file(scoped_path(self.root,self.root,SPLIT))!=SPLIT_SHA):
            raise ValueError('Immutable manifest/split hash mismatch')

    def check_sample(self,sample_id,partition):
        self.check_metadata()
        if partition not in COUNTS or self.split['assignments'].get(sample_id)!=partition or sample_id not in self.allowed:
            raise ValueError('Wrong partition/TEST sample forbidden before update')
        sample,original=self.allowed[sample_id]
        for path,digest in ((sample.image_path,sample.image_sha256),(sample.mask_path,sample.mask_sha256),(original,sample.source_sha256)):
            if path and sha_file(scoped_path(self.root,self.root,path))!=digest:
                raise ValueError('Source image/mask modified; optimizer update forbidden')

    def dataset(self,partition,config=None):
        if partition not in COUNTS:raise ValueError('Phase6 TEST loader forbidden')
        return ResearchMvpDataset(self,partition=partition,config=config)


class ResearchMvpDataset(MockSegmentationDataset):
    def __init__(self,source,*,partition,config=None):
        if type(source) is not Phase6MockSource or partition not in COUNTS:
            raise ValueError('Phase6 actual TRAIN/VALIDATION only; TEST forbidden')
        expected=MockPreprocessingConfig(train_augmentation=partition=='train')
        if config is not None and config!=expected:
            raise ValueError('Exact approved Phase2 augmentation required')
        super().__init__(source,partition=partition,config=expected)
        if len(self)!=COUNTS[partition]:raise ValueError('Full approved partition required')

    def __getitem__(self,index):
        self.source.check_metadata()
        result=super().__getitem__(index)  # Unmodified Phase2 checksum/pair/letterbox/augmentation pipeline.
        result['phase6_raw_contract']=RAW_RGB
        for key in ('image','mask','valid_pixels'):
            result['phase6_'+key+'_sha256']=tensor_sha256(result[key])
        return result


def check_loader(loader,partition):
    if (partition not in COUNTS or type(loader.dataset) is not ResearchMvpDataset
        or loader.dataset.partition!=partition or loader.batch_size!=1 or loader.drop_last or loader.num_workers!=0
        or loader.dataset.config!=MockPreprocessingConfig(train_augmentation=partition=='train')
        or len(loader.dataset)!=COUNTS[partition]):
        raise ValueError('Full approved TRAIN/VALIDATION Phase6 loader required; TEST forbidden')


def make_mvp_loader(dataset,*,epoch):
    if type(dataset) is not ResearchMvpDataset or type(epoch) is not int or not 0<=epoch<=100:
        raise ValueError('Actual Phase6 dataset/bounded epoch required')
    dataset.set_epoch(epoch if dataset.partition=='train' else 0)
    return make_mock_dataloader(dataset,batch_size=1,num_workers=0)


def forward_mvp(model,raw,dataset,device):
    assert_mvp(model)
    sid=raw['sample_id'][0]
    dataset.source.check_sample(sid,dataset.partition)
    if raw['phase6_raw_contract']!=[RAW_RGB] or bool(raw['augmentation_applied'][0])!=(dataset.partition=='train'):
        raise ValueError('Raw normalization/augmentation contract broken')
    for key in ('image','mask','valid_pixels'):
        if tensor_sha256(raw[key][0])!=raw['phase6_'+key+'_sha256'][0]:
            raise ValueError('Loader image/mask/valid_pixels changed after trusted handoff')
    return _forward(model,raw,dataset.source.split_sha256,device)


def augment_metrics(result):
    m=np.asarray(result['confusion_matrix'],dtype=np.int64)
    tp=int(np.trace(m[1:,1:]));target=int(m[1:,:].sum());predicted=int(m[:,1:].sum())
    result.update(macro_foreground_precision=result['macro_precision'],macro_foreground_recall=result['macro_recall'],
        macro_foreground_f1=result['macro_f1'],macro_foreground_dice=result['mean_dice'],macro_foreground_iou=result['mean_iou'],
        micro_foreground_dice=2*tp/(target+predicted) if target+predicted else None,
        micro_foreground_iou=tp/(target+predicted-tp) if target+predicted-tp else None,
        micro_policy='Multiclass micro TP=sum diagonal1..8; class confusions contribute both FP and FN, NOT binary any-defect IoU.')
    histogram=m.sum(0).tolist()
    support=m.sum(1)
    gt=[i for i in range(1,9) if support[i]>0]
    recovered=[i for i in gt if m[i,i]>0]
    predicted_classes=[i for i in range(1,9) if histogram[i]>0]
    flags=[]
    if not predicted_classes:flags=['ALL_BACKGROUND_COLLAPSE']
    elif len(predicted_classes)==1:flags=['SINGLE_CLASS_COLLAPSE']
    elif len(recovered)<len(gt) or len(predicted_classes)<len(gt):flags=['PARTIAL_CLASS_COLLAPSE']
    for i,name in enumerate(CLASSES):
        result['per_class'][name].update(class_id=i,support=int(support[i]))
    result['collapse']={'predicted_class_histogram':histogram,'foreground_classes_predicted':len(predicted_classes),
        'predicted_foreground_class_ids':predicted_classes,'gt_present_foreground_class_ids':gt,
        'gt_present_classes_recall_gt0':len(recovered),'gt_present_classes_dice_gt0':len(recovered),'flags':flags,
        'policy':'Coverage flags only: zero predictedFG, exactly1 predictedFG, or any GT class not recovered. No invented fraction/production threshold; full histogram and per-class metrics retained.'}
    result['macro_defined_class_counts']={metric:sum(result['per_class'][name][metric] is not None for name in CLASSES[1:])
        for metric in ('precision','recall','f1','dice','iou')}
    return result


def good_statistics(rows):
    values=np.array([x['predicted_foreground_fraction'] for x in rows],dtype=np.float64)
    return {'images':len(rows),'per_image':rows,'mean':float(values.mean()) if len(values) else None,
        'median':float(np.median(values)) if len(values) else None,'p95':float(np.quantile(values,.95)) if len(values) else None,
        'maximum':float(values.max()) if len(values) else None,'production_false_alarm_threshold':None}


def state_digest(model,*,gradients=False):
    h=hashlib.sha256()
    for name,value in (model.named_parameters() if gradients else model.state_dict().items()):
        h.update(name.encode())
        value=value.grad if gradients else value
        h.update(b'NONE' if value is None else value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def epoch_mvp(model,loader,*,device,epoch,optimizer=None,criterion=None,max_batches=None,progress=None,capture=None):
    training=optimizer is not None;partition='train' if training else 'validation'
    if training and capture is not None:raise ValueError('Visual capture is validation-only')
    check_loader(loader,partition);assert_mvp(model)
    if type(epoch) is not int or not 0<=epoch<=100 or (training and epoch==0):raise ValueError('Bounded epoch required')
    criterion=criterion if criterion is not None else MockMaskedLoss()
    if type(criterion) is not MockMaskedLoss or criterion.class_weights is not None:
        raise ValueError('Exact Phase4 unweighted CE +foreground Dice required; balanced CE forbidden')
    if max_batches is not None and (type(max_batches) is not int or max_batches<1):
        raise ValueError('Positive SOFTWARE-SMOKE batch limit only')
    if training:
        _check_optimizer(model,optimizer)
        for g,lr in zip(optimizer.param_groups,(3e-5,3e-4)):
            if g['lr']!=lr or g['weight_decay']!=.01:raise ValueError('Frozen AdamW configuration changed')
    expected_seed=42+(epoch if training else 0)
    if loader.generator is None or loader.generator.initial_seed()!=expected_seed:
        raise ValueError('Deterministic loader must be created AFTER set_epoch')
    loader.dataset.set_epoch(epoch if training else 0)
    previous=model.training
    before=state_digest(model) if not training else None
    before_grad=state_digest(model,gradients=True) if not training else None
    model.train(training)
    losses=[];order=[];good=[];metrics=MockMaskedMetrics();steps=0;gradient_count=0
    try:
        with torch.enable_grad() if training else torch.no_grad():
            for index,raw in enumerate(loader):
                if max_batches is not None and index>=max_batches:break
                if training:optimizer.zero_grad(set_to_none=True)
                logits,batch=forward_mvp(model,raw,loader.dataset,device)
                parts=criterion.components(logits,batch.mask,batch.valid_pixels)
                loss=parts['total']
                if loss.ndim!=0 or not torch.isfinite(loss) or not torch.equal(loss,.5*parts['cross_entropy']+.5*parts['foreground_dice_loss']):
                    raise ValueError('Invalid/nonfinite or changed Phase4 loss; optimizer step forbidden')
                if training:
                    loss.backward();gradient_count=check_finite_gradients(model)
                    loader.dataset.source.check_sample(raw['sample_id'][0],partition)  # Recheck BEFORE update.
                    _check_optimizer(model,optimizer)
                    optimizer.step();_check_optimizer(model,optimizer);steps+=1
                elif torch.is_grad_enabled() or logits.requires_grad:
                    raise ValueError('Validation must be eval/no_grad with no optimizer')
                metrics.update(logits,batch.mask,batch.valid_pixels)
                losses.append({k:float(parts[k].detach()) for k in ('total','cross_entropy','foreground_dice_loss')})
                order.append(raw['sample_id'][0])
                if capture is not None:capture(raw,batch,logits)
                if bool(raw['is_good'][0]):
                    predicted=logits.detach().argmax(1)[batch.valid_pixels]
                    histogram=torch.bincount(predicted,minlength=9).cpu().tolist()
                    n=len(predicted);foreground=n-histogram[0]
                    dominant=1+int(np.argmax(histogram[1:])) if foreground else None
                    good.append({'sample_id':order[-1],'valid_pixels':n,'predicted_foreground_pixels':foreground,
                        'predicted_foreground_fraction':foreground/n,'dominant_false_foreground_class_id':dominant,
                        'dominant_false_foreground_class':CLASSES[dominant] if dominant is not None else None,
                        'predicted_class_histogram':histogram})
                if progress is not None and (index+1)%32==0:progress(index+1)
        expected={s.sample_id for s,_ in loader.dataset.records}
        if not order or len(order)!=len(set(order)) or (max_batches is None and set(order)!=expected):
            raise ValueError('Incomplete/duplicate/wrong partition epoch')
        if not training and (state_digest(model)!=before or state_digest(model,gradients=True)!=before_grad):
            raise ValueError('Validation mutated weights/buffers/gradients')
        return {'partition':partition,'epoch':epoch,'samples':len(order),'sample_order':order,
            'losses':{k:sum(x[k] for x in losses)/len(losses) for k in losses[0]},
            'metrics':augment_metrics(metrics.compute()),'good_images':good_statistics(good),
            'optimizer_steps':steps,'finite_gradient_parameter_tensors':gradient_count,
            'fp32':True,'normalization_count':1,'validation_no_grad_verified':not training,
            'metric_state':'online pre-update TRAIN predictions across deterministic augmentations' if training else 'fixed-weight full unaugmented VALIDATION',
            'software_smoke_only':max_batches is not None}
    finally:
        if training:optimizer.zero_grad(set_to_none=True)
        model.train(previous)


def checkpoint_rank(validation):
    if validation.get('partition')!='validation' or validation.get('optimizer_steps')!=0:
        raise ValueError('Checkpoint selection requires VALIDATION only')
    values=(validation['metrics']['macro_foreground_dice'],validation['metrics']['macro_foreground_f1'],
            validation['losses']['total'])
    if any(type(x) not in (float,int) or not math.isfinite(x) for x in values):
        raise ValueError('Finite validation selection values required')
    return values[0],values[1],-values[2]


def is_better(validation,best):
    rank=checkpoint_rank(validation)
    return best is None or rank>checkpoint_rank(best)


def checkpoint_metadata(epoch,validation,kind,run_version):
    checkpoint_rank(validation)
    if (kind not in ('best','final') or type(epoch) is not int or not 1<=epoch<=100
        or validation.get('epoch')!=epoch or validation.get('samples')!=38
        or validation.get('software_smoke_only') is not False):
        raise ValueError('Bounded research checkpoint required')
    return {'schema':'MOCK_MVP_RESEARCH_CHECKPOINT_V1','architecture_version':ARCHITECTURE,
        'final_activation':'Identity','taxonomy':list(CLASSES),'seed':42,
        'input_size':256,'precision':'FP32','normalization':'RGB[0,1]; ImageNet mean/std once inside model',
        'manifest_sha256':MANIFEST_SHA,'split_sha256':SPLIT_SHA,'epoch':epoch,'validation_metrics':validation,
        'mock_only':True,'production_eligible':False,'registered':False,'wanek_validated':False,
        'kind':kind,'run_version':run_version,
        'candidate_type':'MOCK_MVP_RESEARCH_CANDIDATE' if kind=='best' else 'MOCK_MVP_FINAL_DIAGNOSTIC',
        'selection_rule':SELECTION_RULE,'resumable_training_checkpoint':False,'test_evaluated':False}


def save_checkpoint(path,model,metadata):
    assert_mvp(model)
    path=Path(path)
    if (metadata.get('schema')!='MOCK_MVP_RESEARCH_CHECKPOINT_V1' or metadata.get('mock_only') is not True
        or metadata.get('production_eligible') is not False or metadata.get('registered') is not False
        or metadata.get('wanek_validated') is not False or metadata.get('test_evaluated') is not False
        or metadata.get('architecture_version')!=ARCHITECTURE or metadata.get('final_activation')!='Identity'
        or metadata.get('taxonomy')!=list(CLASSES) or metadata.get('seed')!=42
        or metadata.get('manifest_sha256')!=MANIFEST_SHA or metadata.get('split_sha256')!=SPLIT_SHA
        or metadata.get('kind') not in ('best','final')
        or path.name!=metadata['kind']+'_checkpoint.pt'):
        raise ValueError('Explicit MOCK-only unregistered checkpoint provenance required')
    if (path.name not in ('best_checkpoint.pt','final_checkpoint.pt')
        or path.parent.parent.name!='mock_phase_6' or path.parent.name!=metadata['run_version']
        or any(p.exists() and is_link(p) for p in (path,*path.parents))):
        raise ValueError('Scoped research checkpoint name required')
    if path.exists() and is_link(path):raise ValueError('No linked checkpoint')
    # Caller owns a NEW exclusive run directory. Only its rolling BEST may be replaced.
    if path.exists() and metadata['kind']!='best':raise FileExistsError(path)
    payload={'metadata':metadata,'model_state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}
    if any(not torch.isfinite(v).all() for v in payload['model_state'].values()):raise ValueError('Nonfinite checkpoint forbidden')
    atomic_write(path,lambda stream:torch.save(payload,stream))


def load_checkpoint(path,model,*,kind):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    meta=payload.get('metadata',{})
    if (meta.get('schema')!='MOCK_MVP_RESEARCH_CHECKPOINT_V1' or meta.get('architecture_version')!=ARCHITECTURE
        or meta.get('final_activation')!='Identity' or meta.get('taxonomy')!=list(CLASSES)
        or meta.get('manifest_sha256')!=MANIFEST_SHA or meta.get('split_sha256')!=SPLIT_SHA
        or meta.get('kind')!=kind or meta.get('mock_only') is not True or meta.get('production_eligible') is not False
        or meta.get('registered') is not False or meta.get('wanek_validated') is not False
        or meta.get('test_evaluated') is not False):
        raise ValueError('Unregistered MOCK-only research checkpoint required')
    if meta.get('seed')!=42 or meta.get('input_size')!=256 or meta.get('precision')!='FP32' or meta.get('selection_rule')!=SELECTION_RULE:
        raise ValueError('Frozen research checkpoint provenance differs')
    model.load_state_dict(payload['model_state'],strict=True);assert_mvp(model)
    return meta

