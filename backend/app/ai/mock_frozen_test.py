"""Phase7: one frozen, read-only Mock TEST pass. Never fit/select/tune anything."""
import json
from pathlib import Path
import numpy as np
import torch

from backend.app.ai.mock_mvp_training import (
    ARCHITECTURE,MANIFEST,SPLIT,MANIFEST_SHA,SPLIT_SHA,INVENTORY_SHA,CLASSES,
    build_mvp,assert_mvp,augment_metrics,good_statistics,state_digest,
)
from backend.app.ai.mock_model_baseline import RAW_RGB,tensor_sha256
from backend.app.ai.mock_training_loop import MockMaskedMetrics,_forward
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource,MockSegmentationDataset,make_mock_dataloader
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig,MockSegmentationTaxonomy
from backend.app.core.segmentation_data import SegmentationSample
from backend.app.services.mock_dataset_audit import csv_rows,scoped_path,sha_file,is_link
from backend.app.services.mock_dataset_split import validate_rows

CHECKPOINT_REL='docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/best_checkpoint.pt'
CHECKPOINT_SHA='d3c72c8f7219642cdb8265c33eb5bb92a652ecaeb40fa587fbd48ecc22fdbfc8'
PREPROCESSING=MockPreprocessingConfig(train_augmentation=False)
VERDICTS=('A. MOCK MVP RUNS WELL ON HELD-OUT MOCK DATA',
          'B. MOCK MVP RUNS PARTIALLY WELL ON HELD-OUT MOCK DATA',
          'C. MOCK MVP RUNS BUT QUALITY IS WEAK',
          'D. MOCK MVP MODEL QUALITY FAILURE')


def verify_checkpoint(path):
    path=Path(path)
    if any(p.exists() and is_link(p) for p in (path,*path.parents)) or sha_file(path)!=CHECKPOINT_SHA:
        raise ValueError('Exact frozen Phase6 BEST SHA256 required BEFORE loading')


def verify_metadata(meta):
    expected={'schema':'MOCK_MVP_RESEARCH_CHECKPOINT_V1','architecture_version':ARCHITECTURE,
        'final_activation':'Identity','taxonomy':list(CLASSES),'epoch':74,'kind':'best',
        'mock_only':True,'production_eligible':False,'registered':False,'wanek_validated':False,
        'manifest_sha256':MANIFEST_SHA,'split_sha256':SPLIT_SHA,'seed':42,'input_size':256,
        'precision':'FP32','candidate_type':'MOCK_MVP_RESEARCH_CANDIDATE',
        'run_version':'20261020_full_9class_mvp_recovery_v3'}
    if any(meta.get(k)!=v for k,v in expected.items()):
        raise ValueError('Frozen BEST epoch74 identity/metadata differs')


def load_frozen_best(path):
    verify_checkpoint(path)
    payload=torch.load(path,map_location='cpu',weights_only=True)
    verify_metadata(payload.get('metadata',{}))
    model=build_mvp()
    model.load_state_dict(payload['model_state'],strict=True)
    model.eval();model.requires_grad_(False)
    assert_eval_model(model)
    return model,payload['metadata']


def assert_eval_model(model):
    assert_mvp(model)
    if (model.training or any(m.training for m in model.modules())
            or any(p.requires_grad or p.grad is not None for p in model.parameters())):
        raise ValueError('Strict eval/no-grad model required; no training/gradient state')
    for module in model.modules():
        if any(isinstance(v,(torch.optim.Optimizer,torch.optim.lr_scheduler.LRScheduler))
               for v in vars(module).values()):
            raise ValueError('Optimizer/scheduler forbidden in evaluation path')


class FrozenMockTestSource(MockDatasetSource):
    """Metadata-only canonical adapter constructs ONLY40 TEST records.

    Does not call the legacy constructor/full pixel audit. All pixel reads go
    through the unchanged approved Phase2 pair loader, with per-item SHA checks.
    """
    def __init__(self,root):
        root=Path(root).absolute()
        if not root.is_dir() or any(p.exists() and is_link(p) for p in (root,*root.parents)):
            raise ValueError('Physical canonical Mock_Data required')
        self.root=root.resolve();self.check_metadata()
        self.split=json.loads((root/SPLIT).read_text(encoding='utf-8'));self.split_sha256=SPLIT_SHA
        if (self.split['manifest']['sha256']!=MANIFEST_SHA
                or self.split['source_inventory_sha256']!=INVENTORY_SHA
                or {k:len(v['sample_ids']) for k,v in self.split['partitions'].items()}
                    !={'train':172,'validation':38,'test':40}):
            raise ValueError('Frozen split counts/provenance mismatch')
        rows=csv_rows(root/MANIFEST)
        for row in rows:
            row['class_id']=int(row['class_id'])
            for key in ('is_good','mock_data','production_approved'):
                if row[key] not in ('true','false'):raise ValueError('Explicit audited booleans required')
                row[key]=row[key]=='true'
        validate_rows(rows)
        if set(self.split['assignments'])!={r['sample_id'] for r in rows}:
            raise ValueError('Canonical sample membership changed')
        self.taxonomy=MockSegmentationTaxonomy()
        self.records=tuple((SegmentationSample(
            sample_id=r['sample_id'],fabric_id=r['fabric_id'],image_path=r['image_path'],image_sha256=r['image_sha256'],
            mask_path=r['mask_path'] or None,mask_sha256=r['mask_sha256'] or None,
            label='normal' if r['is_good'] else 'defect',defect_classes=() if r['is_good'] else (r['class_name'],),
            mask_encoding='class_ids' if r['is_good'] else 'binary_255',
            binary_class_name=None if r['is_good'] else r['class_name'],mask_coordinates='raw_image',
            origin='synthetic',annotation_source='synthetic_fixture',source_id=r['source_group'],
            source_sha256=r['source_sha256'],split='test'),r['source_image_path'])
            for r in sorted(rows,key=lambda x:x['sample_id']) if self.split['assignments'][r['sample_id']]=='test')
        self.allowed={s.sample_id:(s,p) for s,p in self.records}
        if len(self.records)!=40:raise ValueError('Exactly40 canonical TEST images required')

    def check_metadata(self):
        if (sha_file(scoped_path(self.root,self.root,MANIFEST))!=MANIFEST_SHA
                or sha_file(scoped_path(self.root,self.root,SPLIT))!=SPLIT_SHA):
            raise ValueError('Immutable manifest/split SHA mismatch')

    def check_sample(self,sample_id):
        self.check_metadata()
        if sample_id not in self.allowed or self.split['assignments'].get(sample_id)!='test':
            raise ValueError('Canonical TEST only; TRAIN/VALIDATION forbidden')
        sample,original=self.allowed[sample_id]
        for path,digest in ((sample.image_path,sample.image_sha256),(sample.mask_path,sample.mask_sha256),(original,sample.source_sha256)):
            if path and sha_file(scoped_path(self.root,self.root,path))!=digest:
                raise ValueError('Source image/mask modified')

    def dataset(self,partition='test',config=None):
        if partition!='test':raise ValueError('TEST only, no TRAIN/VALIDATION loader')
        return FrozenMockTestDataset(self,config=config)


class FrozenMockTestDataset(MockSegmentationDataset):
    def __init__(self,source,*,config=None):
        if type(source) is not FrozenMockTestSource or (config is not None and config!=PREPROCESSING):
            raise ValueError('Frozen TEST source and exact Phase6 validation preprocessing required')
        super().__init__(source,partition='test',config=PREPROCESSING)
        if len(self)!=40:raise ValueError('TEST count !=40')

    def __getitem__(self,index):
        self.source.check_metadata()
        raw=super().__getitem__(index)
        raw['phase7_raw_contract']=RAW_RGB
        for key in ('image','mask','valid_pixels'):raw['phase7_'+key+'_sha256']=tensor_sha256(raw[key])
        return raw


def make_test_loader(dataset):
    if type(dataset) is not FrozenMockTestDataset:raise ValueError('Frozen TEST dataset required')
    return make_mock_dataloader(dataset,batch_size=1,num_workers=0)


def checked_forward(model,raw,dataset,device):
    assert_eval_model(model)
    if torch.is_grad_enabled():raise ValueError('torch.no_grad required')
    dataset.source.check_sample(raw['sample_id'][0])
    if (raw['phase7_raw_contract']!=[RAW_RGB] or bool(raw['augmentation_applied'][0])
            or any(tensor_sha256(raw[k][0])!=raw['phase7_'+k+'_sha256'][0] for k in ('image','mask','valid_pixels'))):
        raise ValueError('Raw exactly-once normalization/valid handoff violated')
    logits,batch=_forward(model,raw,SPLIT_SHA,device)
    assert_eval_model(model)
    if logits.dtype!=torch.float32 or logits.requires_grad or torch.is_grad_enabled():
        raise ValueError('Eager FP32/no-grad required')
    dataset.source.check_sample(raw['sample_id'][0])
    return logits,batch


def compute_metrics(accumulator):
    result=augment_metrics(accumulator.compute())  # EXACT Phase6 policies/functions.
    matrix=np.asarray(result['confusion_matrix'],dtype=np.int64)
    for i,name in enumerate(CLASSES):
        row=result['per_class'][name]
        tp=int(matrix[i,i]);row.update(tp=tp,fp=row['predicted_pixels']-tp,fn=row['support']-tp)
    result['collapse'].update(
        foreground_class_ids_recall_gt0=[i for i in range(1,9) if matrix[i,i]>0],
        foreground_class_ids_dice_gt0=[i for i in range(1,9) if matrix[i,i]>0])
    return result


def evaluate_test_loader(model,loader,*,device,capture=None):
    """No optimizer/loss/scheduler argument. Tests use40 temporary synthetic fixtures.

    Real canonical use is protected by the runner's exclusive consumption ledger.
    This function never claims a second canonical evaluation for software tests.
    """
    dataset=loader.dataset
    if (type(dataset) is not FrozenMockTestDataset or dataset.partition!='test' or len(dataset)!=40
            or dataset.config!=PREPROCESSING or loader.batch_size!=1 or loader.drop_last or loader.num_workers!=0
            or loader.generator is None or loader.generator.initial_seed()!=42):
        raise ValueError('Full frozen40 TEST loader/preprocessing required')
    assert_eval_model(model)
    before,grad_before=state_digest(model),state_digest(model,gradients=True)
    metrics=MockMaskedMetrics();order=[];good=[]
    with torch.no_grad():
        for raw in loader:
            if raw['sample_id'][0] in order:raise ValueError('Duplicate TEST sample')
            logits,batch=checked_forward(model,raw,dataset,device)
            metrics.update(logits,batch.mask,batch.valid_pixels)
            prediction=logits.argmax(1)
            if bool(raw['is_good'][0]):
                pixels=prediction[batch.valid_pixels];hist=torch.bincount(pixels,minlength=9).cpu().tolist()
                foreground=len(pixels)-hist[0];dominant=1+int(np.argmax(hist[1:])) if foreground else None
                good.append({'sample_id':raw['sample_id'][0],'valid_pixels':len(pixels),
                    'predicted_foreground_pixels':foreground,'predicted_foreground_fraction':foreground/len(pixels),
                    'dominant_false_foreground_class_id':dominant,
                    'dominant_false_foreground_class':CLASSES[dominant] if dominant is not None else None,
                    'predicted_class_histogram':hist})
            if capture is not None:
                capture({'sample_id':raw['sample_id'][0],'is_good':bool(raw['is_good'][0]),
                    'image':batch.image[0].cpu().permute(1,2,0).numpy().copy(),
                    'target':batch.mask[0].cpu().numpy().copy(),'valid':batch.valid_pixels[0].cpu().numpy().copy(),
                    'prediction':prediction[0].cpu().numpy().copy(),
                    'probabilities':logits.softmax(1)[0].cpu().numpy().copy()})
            order.append(raw['sample_id'][0])
    expected=sorted(dataset.source.allowed)
    if order!=expected or len(order)!=40:raise ValueError('Incomplete/wrong canonical TEST order')
    if state_digest(model)!=before or state_digest(model,gradients=True)!=grad_before:
        raise ValueError('Evaluation mutated model weights/buffers/gradients')
    assert_eval_model(model)
    return {'partition':'test','samples':40,'sample_order':order,'metrics':compute_metrics(metrics),
        'good_images':good_statistics(good),'optimizer_steps':0,'model_state_before_sha256':before,
        'model_state_after_sha256':state_digest(model),'no_grad':True,'eval_mode':True,'normalization_count':1,
        'decision_rule':'raw9-class argmax; no thresholds/morphology/filtering/adaptation',
        'precision':'FP32','mock_only':True,'production_eligible':False}
