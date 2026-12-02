"""Phase11 ONLY: isolated paper-inspired comparators; never production wiring.

Binary raster metrics are NOT eight-class macro metrics. No TEST adapter.
All method choices live in the predeclared protocol, not validation search.
"""
import hashlib
import math
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from backend.app.ai.mock_mvp_training import Phase6MockSource
from backend.app.ai.mock_segmentation_dataset import MockSegmentationDataset
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig

FLAGS=dict(post_test_development=True,mock_only=True,production_eligible=False,registered=False,test_evaluated=False)
SEEDS=(42,1337,2026)
IMAGE_RULE='DEFECT iff at least one valid pixel has predicted foreground; raw argmax1..8 for proposed, score>TRAIN-frozen threshold for baselines; no minimum area or morphology.'
METHOD_A='2023_PAPER_INSPIRED_BASELINE'
METHOD_B='2021_PAPER_INSPIRED_DCNN_SVM_BASELINE'
A_CONFIG=dict(stride=4,candidates_per_good_image=32,max_filters_per_fabric=256,cosine_similarity_threshold=.7,
    cosine_mapping='(cosine+1)/2',minimum_patch_variance=0.,period_search_max=64,minimum_kernel=5,maximum_kernel=31,
    fallback_kernel=15,period_kernel_procedure='positive ACF peaks; median peak spacing per image/axis; max of per-axis TRAIN medians; odd and clip5..31',
    feature_order='canonical sample_id, evenly spaced raster candidates; deterministic',
    feature_update='supporter-count running mean; at capacity merge into nearest cosine feature and record cap hits',
    scoring='nearest reference mean L1 on standardized equalized grayscale patches; score, NOT probability',
    rasterization='stride4 center lattice -> bilinear full valid raster, reflect context padding',
    threshold='per-fabric MAX dense score on all TRAIN Good images after fitting; strict >; self-reference optimism disclosed',
    preprocessing='same512 RGB letterbox; remove invalid padding; grayscale PIL L + histogram equalization + per-image z-score',
    seed=None,training_randomness=False,gaussian_weighting=False,max_entropy=False)
B_CONFIG=dict(patch_size=32,patch_stride=32,channels=[6,36,216],kernel=3,padding=1,pooling=2,
    feature_dimension=3456,epochs=30,batch_size=64,optimizer='Adam',learning_rate=.001,weight_decay=0.,
    normalization='grayscale luminance [0,1], no ImageNet normalization; TRAIN-only StandardScaler on learned features',
    patch_positive='any TRAIN GT foreground pixel; no fake masks',
    selection='all positive TRAIN patches plus max(n_positive,n_train_images) negatives; one negative per image then SHA256 order; same pool for all seeds',
    seeds=list(SEEDS),augmentation=False,scheduler=None,amp=False,fp16=False,tf32=False,
    cnn_objective='unweighted binary CE on fixed approximately balanced TRAIN patch pool',
    checkpoint='FINAL epoch30 ONLY; no validation selection',svm=dict(C=1.,dual=False,tol=.0001,max_iter=10000,class_weight=None),
    decision_threshold=0.,rasterization='nonoverlap 32x32 SVM patch decisions repeated to pixels; coarse localization, NOT pixel-trained segmentation')


class BenchmarkSource(Phase6MockSource):
    def dataset(self,partition,config=None):
        if partition not in ('train','validation'):raise ValueError('Phase11 canonical TEST forbidden')
        expected=MockPreprocessingConfig(image_size=512,train_augmentation=False)
        if config is not None and config!=expected:raise ValueError('Fixed unaugmented512 benchmark adapter only')
        return MockSegmentationDataset(self,partition=partition,config=expected)


def load_partition(source,partition,*,good_only=False,progress=None):
    dataset=source.dataset(partition);rows=[]
    for i,(sample,_) in enumerate(dataset.records):
        if good_only and sample.label!='normal':continue
        source.check_sample(sample.sample_id,partition);raw=dataset[i]
        valid=raw['valid_pixels'].numpy();ys,xs=np.where(valid);top,left=int(ys.min()),int(xs.min())
        h,w=int(ys.max()-top+1),int(xs.max()-left+1)
        if (h,w)!=(384,512) or not valid[top:top+h,left:left+w].all() or valid.sum()!=h*w:
            raise ValueError('Expected canonical full rectangular valid raster, never padding')
        rgb=np.round(raw['image'].numpy().transpose(1,2,0)*255).astype(np.uint8)[top:top+h,left:left+w]
        gray=np.asarray(Image.fromarray(rgb).convert('L')).copy()
        mask=raw['mask'].numpy()[top:top+h,left:left+w].astype(np.uint8)
        rows.append(dict(sample_id=sample.sample_id,fabric_id=sample.fabric_id,is_good=sample.label=='normal',
            gray=gray,mask=mask,partition=partition,padding_ltrb=[left,top,512-left-w,512-top-h]))
        if progress:progress(len(rows))
    if not rows:raise ValueError('Empty benchmark data')
    return rows


def binary_counts(target,prediction):
    target=np.asarray(target);prediction=np.asarray(prediction)
    if target.shape!=prediction.shape or target.dtype!=bool or prediction.dtype!=bool:raise ValueError('Aligned boolean binary raster required')
    return dict(tn=int((~target&~prediction).sum()),fp=int((~target&prediction).sum()),
                fn=int((target&~prediction).sum()),tp=int((target&prediction).sum()))


def binary_metrics(counts):
    if set(counts)!=set(('tn','fp','fn','tp')) or any(type(v) is not int or v<0 for v in counts.values()):raise ValueError('Nonnegative confusion counts required')
    tn,fp,fn,tp=(counts[k] for k in ('tn','fp','fn','tp'))
    def ratio(a,b):return a/b if b else None
    return {**counts,'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),
            'dice':ratio(2*tp,2*tp+fp+fn),'iou':ratio(tp,tp+fp+fn)}


def collapsed_confusion(matrix):
    cm=np.asarray(matrix)
    if cm.shape!=(9,9) or cm.dtype.kind not in 'iu' or (cm<0).any():raise ValueError('Native9-class confusion required')
    # Cross-foreground taxonomy mistakes count as binary TP, unlike multiclass micro.
    return binary_metrics(dict(tn=int(cm[0,0]),fp=int(cm[0,1:].sum()),fn=int(cm[1:,0].sum()),tp=int(cm[1:,1:].sum())))


def evaluate_maps(rows,scores,thresholds):
    if len(rows)!=len(scores) or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Complete unique rows/maps required')
    total=dict.fromkeys(('tn','fp','fn','tp'),0);per_image=[];masks=[]
    for row,score in zip(rows,scores):
        if row['partition']!='validation':raise ValueError('Quality comparison VALIDATION only')
        threshold=thresholds[row['fabric_id']] if isinstance(thresholds,dict) else thresholds
        if score.shape!=row['mask'].shape or not np.isfinite(score).all() or not math.isfinite(threshold):raise ValueError('Finite aligned score/threshold required')
        pred=score>threshold;masks.append(pred);counts=binary_counts(row['mask']>0,pred)
        for key in total:total[key]+=counts[key]
        per_image.append(dict(sample_id=row['sample_id'],fabric_id=row['fabric_id'],is_good=row['is_good'],
            true_defect=not row['is_good'],predicted_defect=bool(pred.any()),foreground_fraction=float(pred.mean()),
            score_maximum=float(score.max()),threshold=float(threshold),pixel_binary=binary_metrics(counts)))
    image_counts=binary_counts(np.array([r['true_defect'] for r in per_image]),np.array([r['predicted_defect'] for r in per_image]))
    good=[r['foreground_fraction'] for r in per_image if r['is_good']]
    return dict(pixel_binary=binary_metrics(total),image_binary=binary_metrics(image_counts),per_image=per_image,
        good_foreground_fraction=(dict(mean=float(np.mean(good)),median=float(np.median(good)),p95=float(np.percentile(good,95)),maximum=max(good))
                                  if good else dict.fromkeys(('mean','median','p95','maximum'))),
        macro_8class=None,per_class_8class=None,unsupported_reason='Binary method has no eight-class taxonomy',**FLAGS),np.stack(masks)


def texture_image(gray):
    gray=np.asarray(gray)
    if gray.dtype!=np.uint8 or gray.ndim!=2:raise ValueError('uint8 gray required')
    x=np.asarray(ImageOps.equalize(Image.fromarray(gray))).astype(np.float32)/255
    return (x-x.mean())/max(float(x.std()),1e-6)


def period(profile):
    x=np.asarray(profile,dtype=np.float64);x=x-x.mean()
    if not np.isfinite(x).all() or np.dot(x,x)<1e-12:return None
    ac=np.correlate(x,x,'full')[len(x)-1:];ac=ac/ac[0]
    peaks=[i for i in range(2,min(A_CONFIG['period_search_max']+1,len(ac)-1)) if ac[i]>0 and ac[i]>=ac[i-1] and ac[i]>ac[i+1]]
    return float(np.median(np.diff(peaks))) if len(peaks)>1 else None


def select_kernel(observations):
    medians=[float(np.median(values)) for axis in ('period_y','period_x')
             if (values:=[obs[axis] for obs in observations if obs[axis] is not None])]
    k=int(round(max(medians))) if medians else A_CONFIG['fallback_kernel']
    if k%2==0:k+=1
    return min(A_CONFIG['maximum_kernel'],max(A_CONFIG['minimum_kernel'],k))


def discover_features(candidates):
    x=np.asarray(candidates,dtype=np.float32)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError('Finite candidate patches required')
    features=[];support=[];cap_hits=discarded=0
    for patch in x:
        if float(patch.var())<=A_CONFIG['minimum_patch_variance']:discarded+=1;continue
        if not features:features.append(patch.copy());support.append(1);continue
        f=np.stack(features);den=np.linalg.norm(f,axis=1)*np.linalg.norm(patch)
        sim=(np.divide(f@patch,den,out=np.zeros_like(den),where=den>1e-12)+1)/2;j=int(sim.argmax())
        if sim[j]<A_CONFIG['cosine_similarity_threshold'] and len(features)<A_CONFIG['max_filters_per_fabric']:
            features.append(patch.copy());support.append(1)
        else:
            if sim[j]<A_CONFIG['cosine_similarity_threshold']:cap_hits+=1
            features[j]+=(patch-features[j])/(support[j]+1);support[j]+=1
    if not features:raise ValueError('No nonconstant normal texture features')
    return np.stack(features),dict(supporters=support,cap_hits=cap_hits,discarded_constant=discarded,candidates=len(x))


def texture_candidates(x,k):
    r=k//2;padded=np.pad(x,r,mode='reflect')
    patches=np.lib.stride_tricks.sliding_window_view(padded,(k,k))[::A_CONFIG['stride'],::A_CONFIG['stride']].reshape(-1,k*k)
    indices=np.linspace(0,len(patches)-1,min(A_CONFIG['candidates_per_good_image'],len(patches)),dtype=int)
    return patches[indices].copy(),indices.tolist()


def texture_score(gray,features,k,device):
    x=torch.from_numpy(texture_image(gray)).to(device)[None,None]
    f=torch.from_numpy(features).to(device);r=k//2;stride=A_CONFIG['stride']
    with torch.inference_mode():
        q=F.unfold(F.pad(x,(r,r,r,r),mode='reflect'),k,stride=stride)[0].T.contiguous()
        values=[torch.cdist(q[i:i+512],f,p=1).min(1).values/(k*k) for i in range(0,len(q),512)]
        lattice=torch.cat(values).view(1,1,math.ceil(gray.shape[0]/stride),math.ceil(gray.shape[1]/stride))
        result=F.interpolate(lattice,size=gray.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy().copy()
    if not np.isfinite(result).all():raise ValueError('Nonfinite anomaly score')
    return result


def patchify(gray,mask=None):
    if gray.shape!=(384,512):raise ValueError('Canonical valid raster required')
    p=B_CONFIG['patch_size'];patches=gray.reshape(12,p,16,p).transpose(0,2,1,3).reshape(-1,1,p,p)
    labels=None if mask is None else (mask.reshape(12,p,16,p).transpose(0,2,1,3).reshape(-1,p*p)>0).any(1).astype(np.int64)
    return patches.astype(np.float32)/255,labels


def training_patches(rows):
    entries=[];positives=[];negatives=[];mandatory=[]
    for row in rows:
        if row['partition']!='train':raise ValueError('SVM/CNN fitting TRAIN only')
        patches,labels=patchify(row['gray'],row['mask']);neg=[]
        for i,(patch,label) in enumerate(zip(patches,labels)):
            entry=dict(sample_id=row['sample_id'],patch_index=i,y=(i//16)*32,x=(i%16)*32,label=int(label))
            key=hashlib.sha256(f"phase11_train_patch_v1|{row['sample_id']}|{i}".encode()).hexdigest()
            index=len(entries);entries.append((patch,entry,key))
            (positives if label else negatives).append(index)
            if not label:neg.append(index)
        if neg:mandatory.append(min(neg,key=lambda i:entries[i][2]))
    if not positives or not negatives:raise ValueError('Both supervised TRAIN patch classes required')
    selected=set(mandatory);target=max(len(positives),len(selected))
    for i in sorted(negatives,key=lambda i:entries[i][2]):
        if len(selected)>=target:break
        selected.add(i)
    indices=sorted([*positives,*selected]);meta=[entries[i][1] for i in indices]
    if {r['sample_id'] for r in rows}!={r['sample_id'] for r in meta}:raise ValueError('Every TRAIN image must contribute')
    return np.stack([entries[i][0] for i in indices]),np.array([r['label'] for r in meta],dtype=np.int64),meta


class ShallowDCNN(nn.Module):
    def __init__(self):
        super().__init__();layers=[];previous=1
        for width in B_CONFIG['channels']:
            layers.extend((nn.Conv2d(previous,width,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)));previous=width
        self.features=nn.Sequential(*layers);self.training_head=nn.Linear(3456,2)

    def embed(self,x):
        if x.ndim!=4 or x.shape[1:]!=(1,32,32) or x.dtype!=torch.float32 or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
            raise ValueError('FP32 grayscale32 patches in [0,1] required')
        return self.features(x).flatten(1)

    def forward(self,x):return self.training_head(self.embed(x))


def rasterize_patch_scores(values):
    values=np.asarray(values)
    if values.shape!=(192,) or not np.isfinite(values).all():raise ValueError('192 finite linear-SVM margins required')
    return np.repeat(np.repeat(values.reshape(12,16),32,axis=0),32,axis=1)
