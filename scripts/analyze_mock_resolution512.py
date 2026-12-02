"""Phase9 CPU-only geometry/representation statistics; post_test_development=true.

No fitted probe, no optimizer, no TEST images, no additional model inference.
SciPy is used ONLY in the existing CPU environment, never installed into GPU env.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from backend.app.ai.mock_resolution512 import Phase9Source,CLASSES,FLAGS
from backend.app.ai.segmentation_dataset import load_segmentation_sample
from backend.app.ai.mock_segmentation_dataset import preprocess_mock_pair
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from scripts.mock_balanced_artifacts import json_new
from scripts.audit_mock_phase8 import sha

REPRESENTATION_PROTOCOL=dict(selection='First canonical VALIDATION sample_id for each of GT classes1 and3; at most2 images; never performance ranked',
    pixel_cap_per_group=4096,pixel_selection='All if <=4096; else evenly spaced sorted raster indices using integer linspace; no random/performance sampling',
    groups='GT=valid target==class; near_BG=valid target0 with Euclidean distance to GT<=4 pixels; general_BG=valid target0 with distance>4',
    boundary_distance_pixels=4,boundary_radius_at_phase6_256_equivalent=2,
    feature='Actual final decoder16-D pre-head, no transformation/refit; channel population variance ddof0',
    margins='correct-class competitive margin=z_c-max(z_other8); background competitive margin=z_0-max(z_1..8); pairwise margin=z_c-z_0 also recorded',
    empty='count0 and null statistics; cosine null when zero centroid norm',
    comparison='Within-model descriptive separation only. Phase5H binary tiny TRAIN and Phase6 256 whole-VAL do NOT have matched saved 16-D feature groups; no fabricated delta or separability proof.')


def stats(values):
    a=np.asarray(values,dtype=np.float64).ravel()
    if not len(a):return dict(count=0,mean=None,std=None,minimum=None,p05=None,median=None,p95=None,maximum=None)
    if not np.isfinite(a).all():raise ValueError('Nonfinite diagnostic values')
    return dict(count=len(a),mean=float(a.mean()),std=float(a.std()),minimum=float(a.min()),
        p05=float(np.quantile(a,.05)),median=float(np.median(a)),p95=float(np.quantile(a,.95)),maximum=float(a.max()))


def mask_geometry(mask):
    binary=np.asarray(mask,dtype=bool);labels,n=ndi.label(binary,structure=np.ones((3,3),int))
    distance=ndi.distance_transform_edt(binary);components=[]
    for index,slices in enumerate(ndi.find_objects(labels),1):
        if slices is None:continue
        y,x=slices;region=labels==index;edt=distance[region]
        components.append(dict(component=index,area=int(region.sum()),bbox_xywh=[x.start,y.start,x.stop-x.start,y.stop-y.start],
            inside_edt=stats(edt),local_thickness_2edt=stats(2*edt),raster_width_proxy=stats(np.maximum(1,2*edt-1))))
    yy,xx=np.where(binary)
    return dict(foreground_pixels=int(binary.sum()),connected_components=n,components=components,
        bbox_xywh=[int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)] if len(xx) else None,
        inside_edt=stats(distance[binary]),local_thickness_2edt=stats(2*distance[binary]),
        raster_width_proxy=stats(np.maximum(1,2*distance[binary]-1)))


def resolution_audit(output):
    source=Phase9Source(ROOT/'Data/Mock_Data');rows=[];good=0
    for sample,_ in source.records:
        source.check_sample(sample.sample_id,sample.split)
        if sample.label=='normal':good+=1;continue
        pair=load_segmentation_sample(sample,source.taxonomy,base_dir=source.root,allow_synthetic=True)
        sizes={}
        c=CLASSES.index(sample.binary_class_name)
        for size in (256,512):
            result=preprocess_mock_pair(pair,MockPreprocessingConfig(image_size=size,train_augmentation=False),partition=sample.split)
            mask=(result['mask'].numpy()==c)&result['valid_pixels'].numpy()
            fg=int(mask.sum())
            sizes[str(size)]=dict(foreground_pixels=fg,valid_pixels=int(result['valid_pixels'].sum()),
                geometry=result['geometry'],spatial=mask_geometry(mask) if c in (1,3) else None)
            if tuple(pair.mask.shape)==(960,1280):
                if result['geometry']['resized_hw']!=(size*3//4,size) or int(result['valid_pixels'].sum())!=size*size*3//4:
                    raise ValueError('Canonical whole-image letterbox geometry mismatch')
        a,b=sizes['256']['foreground_pixels'],sizes['512']['foreground_pixels']
        if not a or not b:raise ValueError('Defect vanished in resolution audit')
        rows.append(dict(sample_id=sample.sample_id,partition=sample.split,class_id=c,class_name=CLASSES[c],
            image_sha256=sample.image_sha256,source_mask_sha256=sample.mask_sha256,sizes=sizes,area_ratio_512_over_256=b/a,
            normalized_fg_fraction_ratio=(b/sizes['512']['valid_pixels'])/(a/sizes['256']['valid_pixels']),**FLAGS))
    classes={}
    for c in range(1,9):
        subset=[r for r in rows if r['class_id']==c]
        classes[CLASSES[c]]=dict(class_id=c,images=len(subset),area_ratio=stats([r['area_ratio_512_over_256'] for r in subset]),
            foreground_pixels_256=sum(r['sizes']['256']['foreground_pixels'] for r in subset),
            foreground_pixels_512=sum(r['sizes']['512']['foreground_pixels'] for r in subset),
            by_partition={partition:dict(images=sum(r['partition']==partition for r in subset),
                area_ratio=stats([r['area_ratio_512_over_256'] for r in subset if r['partition']==partition])) for partition in ('train','validation')})
    payload=dict(scope='ALL100 TRAIN/VAL defect masks, before augmentation; 110 Good samples excluded from defect area ratios; no TEST decoding',
        images_train=172,images_validation=38,defect_images=len(rows),good_images=good,
        method='Existing letterbox_pair via preprocess_mock_pair; original RGB unchanged, bilinear image and nearest class mask; valid padding excluded. 8-neighbor components; 2*inside Euclidean EDT and max(1,2*EDT-1) width proxy, pixel-center convention. Native pixel areas are NOT quality metrics.',
        physical_scale_note='Doubling spatial size ideally quadruples pixel area and doubles raster thickness; nearest sampling/rounding/aliasing can differ. Audit does not create or edit labels.',
        all_class_area_ratio=stats([r['area_ratio_512_over_256'] for r in rows]),per_class=classes,per_image=rows,
        representation_protocol=REPRESENTATION_PROTOCOL,**FLAGS)
    json_new(output,payload);return payload


def bounded_indices(mask):
    ids=np.flatnonzero(mask.ravel());cap=REPRESENTATION_PROTOCOL['pixel_cap_per_group']
    return ids if len(ids)<=cap else ids[np.linspace(0,len(ids)-1,cap,dtype=np.int64)]


def representation_stats(features,logits,target,valid,c):
    if features.shape!=(16,512,512) or logits.shape!=(9,512,512) or not np.isfinite(features).all() or not np.isfinite(logits).all():
        raise ValueError('Actual finite512 16-D features and9 logits required')
    gt=valid&(target==c);distance=ndi.distance_transform_edt(~gt)
    masks=dict(gt_foreground=gt,near_boundary_background=valid&(target==0)&(distance<=4),
        general_background=valid&(target==0)&(distance>4))
    groups={};means={};z=logits.astype(np.float64)
    correct=z[c]-np.max(np.delete(z,c,axis=0),axis=0);background=z[0]-np.max(z[1:],axis=0);pairwise=z[c]-z[0]
    f=features.reshape(16,-1).astype(np.float64)
    for name,mask in masks.items():
        ids=bounded_indices(mask);x=f[:,ids]
        centroid=x.mean(1) if len(ids) else None;means[name]=centroid
        var=x.var(1) if len(ids) else None
        groups[name]=dict(available_pixels=int(mask.sum()),sampled_pixels=len(ids),
            centroid=centroid.tolist() if centroid is not None else None,
            channel_population_variance=var.tolist() if var is not None else None,
            mean_channel_population_variance=float(var.mean()) if var is not None else None,
            total_population_variance=float(var.sum()) if var is not None else None,
            correct_class_competitive_margin=stats(correct.ravel()[ids]),background_competitive_margin=stats(background.ravel()[ids]),
            correct_vs_background_raw_margin=stats(pairwise.ravel()[ids]))
    comparisons={}
    for a,b in (('gt_foreground','near_boundary_background'),('gt_foreground','general_background'),('near_boundary_background','general_background')):
        left,right=means[a],means[b]
        if left is None or right is None:comparisons[a+'_vs_'+b]=None;continue
        denominator=np.linalg.norm(left)*np.linalg.norm(right)
        comparisons[a+'_vs_'+b]=dict(centroid_distance=float(np.linalg.norm(left-right)),
            centroid_cosine_similarity=float(left@right/denominator) if denominator else None)
    return dict(groups=groups,comparisons=comparisons,**FLAGS)


def analyze_representation(directory):
    directory=Path(directory);rows=[]
    manifest=json.loads((directory/'representation_capture.json').read_text(encoding='utf-8'))
    source=Phase9Source(ROOT/'Data/Mock_Data')
    for row in manifest['samples']:
        source.check_sample(row['sample_id'],'validation')
        with np.load(directory/row['path'],allow_pickle=False) as data:
            if not bool(data['post_test_development']):raise ValueError('Missing diagnostic status')
            f,z,y,v=(data[k] for k in ('prehead','logits','target','valid_pixels'))
            reconstruction=np.einsum('kc,chw->khw',data['head_weight'].astype(np.float64),f.astype(np.float64))+data['head_bias'][:,None,None]
            error=float(np.abs(reconstruction-z).max())
            if not np.allclose(reconstruction,z,atol=2e-5,rtol=1e-5):raise ValueError('Actual head algebra mismatch')
            value=representation_stats(f,z,y,v,row['class_id'])
        old=ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/visualizations'/row['sample_id']
        cached=None
        if (old/'probabilities.npy').is_file():
            probabilities=np.load(old/'probabilities.npy',allow_pickle=False)
            gt=np.asarray(Image.open(old/'gt_mask.png'))==row['class_id'];valid=np.asarray(Image.open(old/'valid_pixels.png'))>0
            selected=gt&valid
            cached=dict(source='Existing Phase6 BEST256 cached VALIDATION probabilities only; no new forward',
                gt_pixels=int(selected.sum()),mean_correct_class_probability_on_gt=float(probabilities[row['class_id']][selected].mean()) if selected.any() else None,
                mean_background_probability_on_gt=float(probabilities[0][selected].mean()) if selected.any() else None,
                phase6_prehead_feature_statistics=None,
                caveat='Native256 vs512 GT rasters differ; descriptive probabilities only, not matched-pixel 16-D separation delta')
        rows.append(dict(sample_id=row['sample_id'],class_id=row['class_id'],class_name=CLASSES[row['class_id']],
            head_algebra_max_abs_error=error,statistics=value,phase6_available_probability_context=cached,**FLAGS))
    payload=dict(protocol=REPRESENTATION_PROTOCOL,samples=rows,new_classifier_or_probe_fitted=False,diagnostic_optimizer_updates=0,
        phase5h_context=dict(path='docs/training/mock_phase_5h_foreign_failure_diagnostics.md',
            sha256=sha(ROOT/'docs/training/mock_phase_5h_foreign_failure_diagnostics.md'),
            available='Foreign binary tiny TRAIN epoch100: FN/TN centroid distance0.237367; TP/FN8.395322; mean FN raw defect-vs-BG margin -8.149727.',
            compatible_definitions='16-D mean and population channel variance, Euclidean centroid distance, pairwise z_defect-z_BG; EDT pixel-center thickness convention in geometry audit',
            comparison_limit='Different TRAIN IDs, binary2-head vs9-head, loss0.25CE+0.75Dice, no augmentation and different learned feature basis; regions FN/TN vs GT/nearBG/generalBG differ. No direct numeric delta, causal improvement or linear-separability conclusion.'),
        phase6_feature_comparison=dict(available=False,delta=None,reason='No matched saved Phase6 16-D pre-head groups; do not fabricate statistics or refit a probe'),**FLAGS)
    json_new(directory/'representation_analysis.json',payload);return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--audit');parser.add_argument('--representation')
    args=parser.parse_args()
    if args.audit:result=resolution_audit(args.audit)
    elif args.representation:result=analyze_representation(args.representation)
    else:parser.error('audit or representation required')
    print(json.dumps(dict(event='DIAGNOSTIC_COMPLETE',audit_defect_images=result.get('defect_images'),representation_images=len(result.get('samples',[])),**FLAGS)))
