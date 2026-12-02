"""Phase 5H: read-only spatial failure attribution. No model/loss changes."""
import math
import numpy as np
import torch
from torch.nn import functional as F

from backend.app.ai.mock_final_relu_ablation import assert_identity_model, forward_identity
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss
from backend.app.ai.mock_decoder_head_diagnostics import (
    ActivationCapture, state_digest, distribution, vector_stats, compare_tree, ReplayMismatch,
)

STANDARD_EPOCHS = (0, 10, 25, 50, 75, 100)
DESCRIPTIVE_EPOCHS = (*STANDARD_EPOCHS[:-1], 86, 100)
MISMATCH = 'REPLAY MISMATCH — DIAGNOSTIC INVALID'
ATOL, RTOL = 1e-6, 1e-5
RAW_ATOL, RAW_RTOL = 1e-6, 1e-5
STAGES = ('encoder.stem', 'encoder.layer1', 'encoder.layer2', 'encoder.layer3',
          'encoder.layer4', 'decoder.0', 'decoder.1', 'decoder.2', 'decoder.3', 'decoder.4')
PROTOCOL = {
    'replay_float_atol': ATOL, 'replay_float_rtol': RTOL,
    'raw_logits_atol': RAW_ATOL, 'raw_logits_rtol': RAW_RTOL,
    'counts_ids_nulls_bools_sampler': 'EXACT',
    'all_epoch_rows': 101, 'standard_epochs': list(STANDARD_EPOCHS),
    'retrospective_epoch': 86, 'primary_epoch': 100,
    'connectivity': '8-neighbor for GT/prediction components',
    'boundary': 'Inner GT boundary: GT minus 4-neighbor erosion; pixel-center distance; boundary distance=0',
    'skeleton': 'Deterministic two-subiteration Zhang-Suen raster thinning; 8-neighbor graph edge length approximation',
    'thickness': '2*inside Euclidean EDT (pixel-center convention); also report max(1,2*EDT-1) raster width proxy',
    'thin_region': 'Inside EDT <= 1.5 pixels, predeclared descriptive bin, not an acceptance threshold',
    'endpoint_region': 'Distance <=2 training pixels from skeleton degree<=1 endpoints',
    'fp_distance_bins': [0, 1, 2, 3, 5, 10, 1000000],
    'multiscale': 'Fractional area coverage>0 conservatively intersects GT/TP/FN. Weighted centroids by area coverage. Pure non-GT excludes every GT-intersecting cell. TP/FN may overlap; report mixed cells. Not a receptive-field attribution.',
    'gradient': 'Exact first-order original loss dL/dlogits detached, output-region chain rule partition; no new training loss, backward or optimizer updates.',
    'gradient_targets': ['prehead_identity', 'decoder.4', 'decoder.3', 'encoder.layer4.1', 'head.weight', 'head.bias'],
    'empty_policy': 'Empty region: count 0 and null statistics/gradient. No perfect metric or invented separation.',
    'interpolation': 'Observe unchanged bilinear align_corners=False; geometric GT coverage proxy is NOT prediction/post-processing or causal proof.',
    'no_second_intervention': True, 'phase6_started': False,
}


def require_fidelity(fidelity):
    required = ('all_epoch_summaries', 'sampler_order', 'epoch0', 'six_snapshots',
                'final_confusion_and_per_image', 'raw_logits_and_statistics')
    if (not isinstance(fidelity, dict) or fidelity.get('status') != 'PASS'
            or fidelity.get('epochs_verified') != 101
            or any(fidelity.get(k) is not True for k in required)):
        raise ReplayMismatch(MISMATCH)


def partitions(target, prediction, valid):
    if (target.dtype != torch.bool or prediction.dtype != torch.bool or valid.dtype != torch.bool
            or target.shape != valid.shape or prediction.shape != valid.shape):
        raise ValueError('Aligned boolean spatial masks required')
    return {'TP': valid & target & prediction, 'FN': valid & target & ~prediction,
            'FP': valid & ~target & prediction, 'TN': valid & ~target & ~prediction}


def feature_summary(feature, mask, *, weights=None):
    """Detached per-channel population statistics; all feature norm conventions explicit."""
    x = feature.detach().double().cpu()[:, mask.cpu()]
    n = x.shape[1]
    if not n:
        return {'pixel_count': 0, 'channel_mean': None, 'channel_std': None,
                'channel_variance': None, 'feature_l2': None, 'per_pixel_l2': None,
                'mean_spatial_variance': None}
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite feature')
    if weights is None:
        mean, var = x.mean(1), x.var(1, unbiased=False)
    else:
        w = weights.detach().double().cpu()[mask.cpu()]
        mean = (x*w).sum(1)/w.sum()
        var = ((x-mean[:,None]).square()*w).sum(1)/w.sum()
    return {'pixel_count': n, 'channel_mean': mean.tolist(), 'channel_std': var.sqrt().tolist(),
            'channel_variance': var.tolist(), 'feature_l2': float(x.norm()),
            'per_pixel_l2': distribution(x.norm(dim=0)),
            'mean_spatial_variance': float(var.mean())}


def region_observations(logits, feature, target, valid, head):
    z = logits.detach()[0].double().cpu()
    h = feature.detach()[0].double().cpu()
    y, v = target.cpu(), valid.cpu()
    masks = partitions(y, z.argmax(0).bool(), v)
    p = logits.detach().softmax(1)[0,1].cpu()
    # Accumulate the decomposition in float64 from the actual FP32 parameters.
    wd = head.weight.detach().double().cpu()[1,:,0,0]-head.weight.detach().double().cpu()[0,:,0,0]
    bias = float((head.bias.detach().double().cpu()[1]-head.bias.detach().double().cpu()[0]))
    contribution = wd[:,None,None]*h
    reconstruction = contribution.sum(0)+bias
    margin = z[1]-z[0]
    error = float((reconstruction-margin).abs().max())
    if not torch.allclose(reconstruction, margin, atol=2e-5, rtol=1e-5):
        raise ValueError('Head margin decomposition mismatch')
    groups = {}
    for name, mask in masks.items():
        n = int(mask.sum())
        c = contribution[:,mask]
        means = c.mean(1) if n else None
        groups[name] = {'pixel_count':n,
            'z_background':distribution(z[0,mask]), 'z_defect':distribution(z[1,mask]),
            'raw_margin':distribution(margin[mask]), 'probability':distribution(p[mask]),
            'features':feature_summary(h,mask),
            'head_decomposition': None if not n else {
                'bias_contribution':bias, 'total_feature_contribution':distribution(c.sum(0)),
                'per_channel_signed_contribution_mean':means.tolist(),
                'per_channel_signed_contribution_std':c.std(1,unbiased=False).tolist(),
                'helping_channels_positive_mean':[int(i) for i in torch.where(means>0)[0]],
                'background_pushing_channels_negative_mean':[int(i) for i in torch.where(means<0)[0]],
                'mean_reconstructed_margin':float(means.sum())+bias}}
    comparisons = {}
    for left,right in (('TP','FN'),('FN','TN'),('FP','TP')):
        a,b=groups[left]['features'],groups[right]['features']
        if not a['pixel_count'] or not b['pixel_count']:
            comparisons[left+'_vs_'+right]=None
            continue
        da=torch.tensor(a['channel_mean'],dtype=torch.float64)-torch.tensor(b['channel_mean'],dtype=torch.float64)
        parallel=float(da@wd/wd.norm()) if wd.norm()>0 else None
        comparisons[left+'_vs_'+right]={'centroid_distance':float(da.norm()),
            'distance_parallel_to_head_direction':parallel,
            'distance_orthogonal_to_head':math.sqrt(max(0,float(da.square().sum())-(parallel or 0)**2)),
            'per_channel_centroid_difference':da.tolist(),
            'margin_mean_difference':groups[left]['raw_margin']['mean']-groups[right]['raw_margin']['mean']}
    # Distances to EXISTING observed feature vectors, not a fitted classifier/head.
    neighbors={}
    for left,right in (('FN','TP'),('FN','TN'),('FP','TP')):
        a,b=h[:,masks[left]].T,h[:,masks[right]].T
        if not len(a) or not len(b):
            neighbors[left+'_to_'+right]=None
        else:
            minimum=torch.full((len(a),),float('inf'),dtype=torch.float64)
            exact=torch.zeros(len(a),dtype=torch.bool)
            for chunk in b.split(4096):
                distance=(a.square().sum(1)[:,None]+chunk.square().sum(1)[None,:]-2*a@chunk.T).clamp_min(0).sqrt()
                minimum=torch.minimum(minimum,distance.min(1).values)
                exact |= (a[:,None,:]==chunk[None,:,:]).all(2).any(1)
            neighbors[left+'_to_'+right]=distribution(minimum)
            neighbors[left+'_to_'+right]['exact_matching_vector_query_count']=int(exact.sum())
    return {'groups':groups,'comparisons':comparisons,'nearest_observed_feature_distances':neighbors,
        'head_weight_difference':wd.tolist(),'head_bias_difference':bias,
        'head_algebra_max_abs_error':error,'channel_indices_zero_based':True}


def stage_observation(value, masks):
    x=value.detach()[0].double().cpu()
    size=x.shape[-2:]
    cover={k:F.adaptive_avg_pool2d(m.float()[None,None].cpu(),size)[0,0] for k,m in masks.items()}
    gt=cover['TP']+cover['FN']
    valid=sum(cover.values())
    regions={'TP':cover['TP']>0,'FN':cover['FN']>0,'pure_non_GT':(valid>0)&(gt==0)}
    weights={'TP':cover['TP'],'FN':cover['FN'],'pure_non_GT':valid}
    features={k:feature_summary(x,m,weights=weights[k]) for k,m in regions.items()}
    distances={}
    for a,b in (('TP','FN'),('FN','pure_non_GT'),('TP','pure_non_GT')):
        left,right=features[a],features[b]
        distances[a+'_vs_'+b]=(float(torch.linalg.vector_norm(torch.tensor(left['channel_mean'],dtype=torch.float64)
            -torch.tensor(right['channel_mean'],dtype=torch.float64))) if left['pixel_count'] and right['pixel_count'] else None)
    return {'spatial_hw':list(size),'channels':x.shape[0],
        'cells_intersecting_gt':int((gt>0).sum()),'cells_intersecting_tp':int((cover['TP']>0).sum()),
        'cells_intersecting_fn':int((cover['FN']>0).sum()),
        'mixed_tp_fn_cells':int(((cover['TP']>0)&(cover['FN']>0)).sum()),
        'fn_only_cells':int(((cover['FN']>0)&(cover['TP']==0)).sum()),
        'valid_cells':int((valid>0).sum()),
        'coverage_gt_cell_units':float(gt.sum()),
        'mean_gt_coverage_intersecting_cells':float(gt[gt>0].mean()) if (gt>0).any() else None,
        'weighted_region_features':features,'centroid_distances':distances,
        'support_policy':PROTOCOL['multiscale']}


def gradient_attribution(model, logits, feature, target, valid):
    """Exact first-order output-region partition of UNCHANGED loss gradient."""
    parts=DiceHeavyLoss().components(logits,target[None].long(),valid[None])
    q=torch.autograd.grad(parts['total'],logits,retain_graph=True)[0].detach()
    masks=partitions(target,logits.detach().argmax(1)[0].bool(),valid)
    prefixes={'decoder.4':'decoder.4.','decoder.3':'decoder.3.','encoder.layer4.1':'encoder.layer4.1.',
              'head.weight':'head.weight','head.bias':'head.bias'}
    named=[(n,p) for n,p in model.named_parameters() if any(n.startswith(k) for k in prefixes.values())]
    inputs=[feature]+[p for n,p in named]
    records,vectors={},{}
    def summarize(values,mask):
        out={'prehead_identity':vector_stats(values[0][0,:,mask])}
        vector={'prehead_identity':values[0].detach().double().cpu().flatten()}
        for group,prefix in prefixes.items():
            items=[values[1+i].detach().double().cpu().flatten() for i,(n,p) in enumerate(named) if n.startswith(prefix)]
            if not items:
                raise ValueError('Missing required gradient target '+group)
            vec=torch.cat(items)
            out[group]=vector_stats(vec);vector[group]=vec
        return out,vector
    for name,mask in masks.items():
        if not mask.any():
            records[name]=None
            continue
        surrogate=(logits*q*mask[None,None]).sum()
        values=torch.autograd.grad(surrogate,inputs,retain_graph=True,allow_unused=False)
        if any(not torch.isfinite(g).all() for g in values):
            raise ValueError('Nonfinite regional gradient')
        records[name],vectors[name]=summarize(values,mask)
        records[name]['pixel_count']=int(mask.sum())
        # dL/dmargin, symmetrically perturb z1 +m/2, z0 -m/2. Negative => GD raises defect margin.
        records[name]['signed_dloss_dmargin']=distribution(((q[0,1]-q[0,0])/2)[mask])
        records[name]['negative_margin_derivative_fraction']=float((((q[0,1]-q[0,0])/2)[mask]<0).float().mean())
        del values
    full=torch.autograd.grad(parts['total'],inputs,retain_graph=False,allow_unused=False)
    _,full_vectors=summarize(full,valid)
    errors={}
    dominance={}
    for group,total in full_vectors.items():
        zero=torch.zeros_like(total)
        summed=sum((v[group] for v in vectors.values()),zero.clone())
        error=float((summed-total).abs().max())
        if not torch.allclose(summed,total,atol=1e-6,rtol=1e-5):
            raise ValueError('Regional gradient chain rule sum failed: '+group)
        errors[group]=error
        fn=vectors.get('FN',{}).get(group,zero)
        tp=vectors.get('TP',{}).get(group,zero)
        bg=vectors.get('FP',{}).get(group,zero)+vectors.get('TN',{}).get(group,zero)
        foreground=fn+tp
        denom=float(fn.norm()*bg.norm())
        dominance[group]={'fn_l2':float(fn.norm()),'tp_l2':float(tp.norm()),'background_l2':float(bg.norm()),
            'total_l2':float(total.norm()),'foreground_l2':float(foreground.norm()),
            'fn_vs_background_cosine':float(fn@bg/denom) if denom else None,
            'background_over_fn_l2_ratio':float(bg.norm()/fn.norm()) if fn.norm()>0 else None,
            'background_projection_on_fn_direction':float(bg@fn/fn.norm()) if fn.norm()>0 else None}
    return {'regions':records,'background_comparison':dominance,'partition_sum_max_abs_errors':errors,
        'gradient_partition_verified':True,'method':PROTOCOL['gradient'],'optimizer_updates':0}


def inspect_spatial(model, raw, *, split_sha256, device, epoch, fidelity):
    require_fidelity(fidelity)
    if epoch not in DESCRIPTIVE_EPOCHS or bool(raw['is_good'][0]):
        raise ValueError('Only approved NG diagnostic epochs allowed')
    assert_identity_model(model)
    before,grads=state_digest(model),state_digest(model,gradients=True)
    modes=[m.training for m in model.modules()]
    cpu_rng=torch.random.get_rng_state().clone()
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    model.eval()
    try:
        with torch.enable_grad(),ActivationCapture(model) as capture:
            logits,batch,target_b=forward_identity(model,raw,split_sha256,device)
            target,valid=target_b[0].bool(),batch.valid_pixels[0]
            feature=capture.tensors['decoder.4']
            if feature is not capture.tensors['head.pre_relu']:
                raise ValueError('Final Identity gradient contract violated')
            masks=partitions(target,logits.detach().argmax(1)[0].bool(),valid)
            regions=region_observations(logits,feature,target,valid,model.head)
            stages={name:stage_observation(capture.tensors[name],masks) for name in STAGES}
            interpolation=[]
            for i in range(5):
                incoming=capture.inputs['decoder.'+str(i)][0][0].detach()
                size=capture.tensors['decoder.'+str(i)].shape[-2:]
                up=F.interpolate(incoming,size=size,mode='bilinear',align_corners=False)
                def tv(z):
                    return float(((z[...,1:,:]-z[...,:-1,:]).abs().mean()+(z[...,:,1:]-z[...,:,:-1]).abs().mean()).cpu()/2)
                interpolation.append({'decoder':i,'input_hw':list(incoming.shape[-2:]),'output_hw':list(size),
                    'incoming_mean_absolute_neighbor_difference':tv(incoming),'bilinear_mean_absolute_neighbor_difference':tv(up),
                    'mode':'bilinear','align_corners':False,'scope':'Actual feature interpolation only; downstream convolution/GN still change representation. Not causal attribution.'})
            incoming_hw=capture.inputs['decoder.4'][0][0].shape[-2:]
            coarse_gt=F.adaptive_avg_pool2d((target&valid).float()[None,None],incoming_hw)
            proxy=F.interpolate(coarse_gt,size=(256,256),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
            arrays={'prehead':feature.detach()[0].cpu().numpy().copy(),
                    'raw_logits':logits.detach()[0].cpu().numpy().copy(),
                    'bilinear_gt_coverage_proxy':proxy.copy()}
            gradients=gradient_attribution(model,logits,feature,target,valid)
        if state_digest(model)!=before or state_digest(model,gradients=True)!=grads:
            raise ValueError('Diagnostic mutated weights/buffers/.grad')
        if not torch.equal(cpu_rng,torch.random.get_rng_state()) or any(not torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all() if cuda_rng else [])):
            raise ValueError('Diagnostic mutated RNG')
        return {'epoch':epoch,'sample_id':batch.sample_ids[0],'regions':regions,'multiscale':stages,
                'interpolation':interpolation,'gradient_attribution':gradients,'identity_transmission_verified':True,
                'non_mutating_verified':True,'phase6_started':False},arrays
    finally:
        for module,mode in zip(model.modules(),modes):
            module.training=mode


# Geometry routines are CPU-only. scipy is imported lazily: .venv-gpu stays unchanged.
def thinning(mask):
    z=np.pad(np.asarray(mask,dtype=bool),1)
    while True:
        changed=False
        for step in (0,1):
            p=z[1:-1,1:-1]
            n=[z[:-2,1:-1],z[:-2,2:],z[1:-1,2:],z[2:,2:],z[2:,1:-1],z[2:,:-2],z[1:-1,:-2],z[:-2,:-2]]
            count=sum(x.astype(np.int16) for x in n)
            transitions=sum((~n[i]&n[(i+1)%8]).astype(np.int16) for i in range(8))
            a,b,c,d=n[0],n[2],n[4],n[6]
            condition=(~(a&b&c)&~(b&c&d)) if step==0 else (~(a&b&d)&~(a&c&d))
            remove=p&(count>=2)&(count<=6)&(transitions==1)&condition
            if remove.any():
                p[remove]=False;changed=True
        if not changed:
            return z[1:-1,1:-1].copy()


def nstats(values):
    x=np.asarray(values,dtype=np.float64).ravel()
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite geometry statistic')
    return {'count':int(x.size),**({k:None for k in ('mean','std','min','median','p05','p95','max')} if not x.size else
        {'mean':float(x.mean()),'std':float(x.std()),'min':float(x.min()),'median':float(np.median(x)),
         'p05':float(np.quantile(x,.05)),'p95':float(np.quantile(x,.95)),'max':float(x.max())})}


def components(mask):
    from scipy import ndimage as ndi
    labels,n=ndi.label(mask,structure=np.ones((3,3),dtype=np.uint8))
    rows=[]
    for i,box in enumerate(ndi.find_objects(labels),1):
        if box is None:continue
        yy,xx=box
        rows.append({'id':i,'area':int((labels[box]==i).sum()),'bbox_xyxy_exclusive':[xx.start,yy.start,xx.stop,yy.stop]})
    return labels,rows


def mask_geometry(mask):
    from scipy import ndimage as ndi
    gt=np.asarray(mask,dtype=bool)
    labels,items=components(gt)
    skeleton=thinning(gt)
    radius=ndi.distance_transform_edt(np.pad(gt,1))[1:-1,1:-1]
    degree=ndi.convolve(skeleton.astype(np.int16),np.ones((3,3),dtype=np.int16),mode='constant')-skeleton
    endpoints=skeleton&(degree<=1)
    # Undirected 8-neighbor skeleton graph: each edge counted once. Raster approximation, not physical length.
    edges=(int((skeleton[:,:-1]&skeleton[:,1:]).sum())+int((skeleton[:-1]&skeleton[1:]).sum())
           +math.sqrt(2)*(int((skeleton[:-1,:-1]&skeleton[1:,1:]).sum())+int((skeleton[:-1,1:]&skeleton[1:,:-1]).sum())))
    row={'hw':list(gt.shape),'foreground_area':int(gt.sum()),'connected_components_8':len(items),
         'components':items,'component_size_distribution':nstats([x['area'] for x in items]),
         'skeleton_pixels':int(skeleton.sum()),'approximate_skeleton_graph_length_pixels':edges,
         'skeleton_endpoint_count':int(endpoints.sum()),'inside_edt':nstats(radius[gt]),
         'approximate_thickness_2edt':nstats(2*radius[gt]),
         'raster_width_proxy_2edt_minus1':nstats(np.maximum(1,2*radius[gt]-1)),
         'skeleton_thickness_2edt':nstats(2*radius[skeleton]),'method':PROTOCOL}
    return row,{'labels':labels,'skeleton':skeleton,'radius':radius,'endpoints':endpoints}


def resize_audit(original, trained):
    """Same actual NEAREST letterbox; inverse mapping is only descriptive, never new labels."""
    from PIL import Image
    src,canvas=np.asarray(original,dtype=bool),np.asarray(trained,dtype=bool)
    h,w=src.shape;scale=256/max(h,w);rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
    left,top=(256-rw)//2,(256-rh)//2
    down=np.asarray(Image.fromarray(src.astype(np.uint8)).resize((rw,rh),Image.Resampling.NEAREST))>0
    expected=np.zeros((256,256),dtype=bool);expected[top:top+rh,left:left+rw]=down
    if not np.array_equal(expected,canvas):
        raise ValueError('Training mask differs from original nearest letterbox')
    labels,items=components(src)
    mapped=np.asarray(Image.fromarray(labels.astype(np.int32)).resize((rw,rh),Image.Resampling.NEAREST))
    canvas_labels=np.zeros((256,256),dtype=np.int32);canvas_labels[top:top+rh,left:left+rw]=mapped
    back=np.asarray(Image.fromarray(down.astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST))>0
    rows=[{'original_component':x['id'],'source_area':x['area'],'expected_area_continuous':x['area']*(rw/w)*(rh/h),
           'retained_training_pixels':int((mapped==x['id']).sum()),'fully_lost':not bool((mapped==x['id']).any()),
           'mapped_connected_components_8':len(components(mapped==x['id'])[1]),
           'original_pixels_not_covered_by_roundtrip':int(((labels==x['id'])&~back).sum())} for x in items]
    return {'scale':scale,'resized_hw':[rh,rw],'padding_ltrb':[left,top,256-rw-left,256-rh-top],
         'source_area':int(src.sum()),'training_area':int(canvas.sum()),
         'continuous_scaled_expected_area':float(src.sum()*(rw/w)*(rh/h)),
         'roundtrip_source_fg_missing_pixels':int((src&~back).sum()),
         'roundtrip_added_source_pixels':int((~src&back).sum()),'components':rows,
         'interpretation':'Pixel counts across resolutions are not directly subtractable. Nearest roundtrip differences describe rasterization, not proven lost visual information.'},canvas_labels


def spatial_geometry(gt, prediction, valid):
    from scipy import ndimage as ndi
    gt=np.asarray(gt,dtype=bool)&valid;prediction=np.asarray(prediction,dtype=bool)&valid
    geometry,aux=mask_geometry(gt)
    masks={k:x.numpy() for k,x in partitions(torch.from_numpy(gt),torch.from_numpy(prediction),torch.from_numpy(valid)).items()}
    boundary=gt&~ndi.binary_erosion(gt,structure=ndi.generate_binary_structure(2,1),border_value=0)
    boundary_dist=ndi.distance_transform_edt(~boundary) if boundary.any() else np.full(gt.shape,np.nan)
    skeleton_dist=ndi.distance_transform_edt(~aux['skeleton']) if aux['skeleton'].any() else np.full(gt.shape,np.nan)
    endpoint_dist=ndi.distance_transform_edt(~aux['endpoints']) if aux['endpoints'].any() else None
    distance_gt=ndi.distance_transform_edt(~gt)
    regions={}
    for name,mask in masks.items():
        regions[name]={'pixels':int(mask.sum()),'distance_to_gt_boundary':nstats(boundary_dist[mask]),
            'distance_to_gt_skeleton':nstats(skeleton_dist[mask]),
            'inside_edt':nstats(aux['radius'][mask]) if name in ('TP','FN') else None,
            'endpoint_distance':nstats(endpoint_dist[mask]) if endpoint_dist is not None else None,
            'near_endpoint_fraction':float((endpoint_dist[mask]<=2).mean()) if endpoint_dist is not None and mask.any() else None}
    strata={}
    for name,mask in (('boundary',boundary),('interior',gt&~boundary),('thin_edt_le_1p5',gt&(aux['radius']<=1.5)),
                      ('thicker_edt_gt_1p5',gt&(aux['radius']>1.5)),
                      ('endpoint_within_2px',gt&(endpoint_dist<=2) if endpoint_dist is not None else np.zeros_like(gt))):
        n=int(mask.sum());tp=int((mask&prediction).sum())
        strata[name]={'gt_pixels':n,'tp':tp,'fn':n-tp,'tp_rate':tp/n if n else None,'fn_rate':(n-tp)/n if n else None}
    _,pred_components=components(prediction)
    pred_labels,_=components(prediction)
    for row in pred_components:
        mask=pred_labels==row['id']
        row.update(gt_overlap_pixels=int((mask & gt).sum()),fp_pixels=int((mask & ~gt).sum()),
                   minimum_distance_to_gt=float(distance_gt[mask].min()))
    bins=PROTOCOL['fp_distance_bins']
    hist=[{'distance_gt_gt':bins[i],'distance_gt_le':bins[i+1],
        'pixels':int((masks['FP']&(distance_gt>bins[i])&(distance_gt<=bins[i+1])).sum())} for i in range(len(bins)-1)]
    gt_components=[]
    for row in geometry['components']:
        mask=aux['labels']==row['id'];tp=int((mask&prediction).sum())
        gt_components.append({**row,'tp':tp,'fn':row['area']-tp,'recall':tp/row['area']})
    return {'mask_geometry':geometry,'regions':regions,'strata':strata,
            'prediction_components':pred_components,'gt_component_detection':gt_components,
            'fp_distance_to_gt_histogram':hist,
            'fp_within_1px_fraction':float((distance_gt[masks['FP']]<=1).mean()) if masks['FP'].any() else None,
            'fp_within_2px_fraction':float((distance_gt[masks['FP']]<=2).mean()) if masks['FP'].any() else None,
            'no_prediction_postprocessing':True}

