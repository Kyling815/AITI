"""CPU read-only geometry and visual summaries for the verified Phase5H replay."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_foreign_failure_diagnostics import (
    require_fidelity, DESCRIPTIVE_EPOCHS, mask_geometry, spatial_geometry, resize_audit, nstats,
)
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.run_mock_tiny_diagnostics import ORIGINAL,verify_reference
from scripts.run_mock_tiny_overfit import json_new,save_png_new
from backend.app.services.mock_dataset_audit import is_link


def verified_directory(version):
    from scripts.run_mock_foreign_failure_diagnostics import DEV_ROOT
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',version):
        raise ValueError('Safe existing diagnostic version required')
    directory=DEV_ROOT/version
    if not directory.is_dir() or any(p.exists() and is_link(p) for p in (directory,*directory.parents)):
        raise ValueError('Physical scoped Phase5H directory required')
    return directory


def scientific_sheet(path,raw,arrays):
    image=np.round(raw['image'].permute(1,2,0).numpy()*255).astype(np.uint8)
    gt=raw['mask'].numpy()>0;valid=raw['valid_pixels'].numpy()
    logits=arrays['raw_logits'];pred=logits.argmax(0)>0
    margin=logits[1].astype(np.float64)-logits[0].astype(np.float64)
    probability=1/(1+np.exp(-margin))
    categorical=(image.astype(np.float64)*.35).astype(np.uint8)
    categorical[gt&pred&valid]=(0,255,0);categorical[gt&~pred&valid]=(255,50,50)
    categorical[~gt&pred&valid]=(255,255,0);categorical[~valid]=(100,100,100)
    truth=image.copy();truth[gt&valid]=(0,255,255);truth[~valid]=100
    prob=np.repeat(np.round(probability*255).astype(np.uint8)[...,None],3,2);prob[~valid]=100
    canvas=Image.new('RGB',(1024,640),'white');draw=ImageDraw.Draw(canvas)
    for i,(title,pixels) in enumerate((('Input / GT cyan',truth),('TP green / FN red / FP yellow',categorical),
            ('P(defect), fixed 0..1',prob),('Input',image))):
        draw.text((i*256+4,5),title,fill='black');canvas.paste(Image.fromarray(pixels),(i*256,25))
    from backend.app.ai.mock_foreign_failure_diagnostics import components
    _,rows=components(gt&valid)
    for i,row in enumerate(rows[:4]):
        x0,y0,x1,y1=row['bbox_xyxy_exclusive'];x0=max(0,x0-3);x1=min(256,x1+3);y0=max(0,y0-3);y1=min(256,y1+3)
        for j,pixels in enumerate((truth,categorical)):
            tile=Image.fromarray(pixels[y0:y1,x0:x1]).resize((220,220),Image.Resampling.NEAREST)
            # At most two Foreign components: two panels per component, no resampling predictions for metrics.
            x=(i*2+j)*256
            if x>=1024:continue
            canvas.paste(tile,(x,330));draw.text((x+4,300),f'GT component {row["id"]}, nearest zoom',fill='black')
    draw.text((4,585),'DIAGNOSTIC ONLY. Epoch100 primary; raw-logit argmax unchanged. Zoom is display only.',fill='black')
    draw.text((4,605),'GT/predictions NEVER post-processed. Probability grayscale fixed absolute [0,1].',fill='black')
    save_png_new(path,canvas)


def analyze(version):
    output=verified_directory(version)
    result=json.loads((output/'result.json').read_text(encoding='utf-8'))
    require_fidelity(result['replay_fidelity'])
    dataset=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
    originals,geometries={},{}
    for i,(sample,source) in enumerate(dataset.records):
        if sample.label=='normal':continue
        raw=dataset[i]
        mask=np.asarray(Image.open(dataset.source.root/sample.mask_path))>0
        training=raw['mask'].numpy()>0
        original,_=mask_geometry(mask)
        audit,mapped=resize_audit(mask,training)
        originals[sample.sample_id]=(raw,mapped)
        geometries[sample.sample_id]={'sample_id':sample.sample_id,'original':original,'resize_audit':audit,
            'source_mask_path':sample.mask_path,'source_mask_sha256':sample.mask_sha256}
    rows=[]
    for epoch in DESCRIPTIVE_EPOCHS:
        for sample_id,(raw,mapped) in originals.items():
            path=output/f'epoch_{epoch:03d}'/sample_id/'spatial_observation.npz'
            with np.load(path,allow_pickle=False) as pack:arrays={k:pack[k].copy() for k in pack.files}
            target=raw['mask'].numpy()>0;valid=raw['valid_pixels'].numpy()
            pred=arrays['raw_logits'].argmax(0)>0
            geometry=spatial_geometry(target,pred,valid)
            geometry['source_component_training_detection']=[
                {'source_component':component['original_component'],
                 'pixels':int((mapped==component['original_component']).sum()),
                 'tp':int(((mapped==component['original_component'])&pred&valid).sum()),
                 'fn':int(((mapped==component['original_component'])&~pred&valid).sum())}
                for component in geometries[sample_id]['resize_audit']['components']]
            masks={'TP':target&pred&valid,'FN':target&~pred&valid,
                   'FP':~target&pred&valid,'TN':~target&~pred&valid}
            proxy=arrays['bilinear_gt_coverage_proxy']
            geometry['last_interpolation_geometric_support_proxy']={k:nstats(proxy[m]) for k,m in masks.items()}
            geometry['tp_fn_fp_coordinates_yx']={k:np.argwhere(masks[k]).tolist() for k in ('TP','FN','FP')}
            rows.append({'epoch':epoch,'sample_id':sample_id,**geometry})
            json_new(path.with_name('spatial_geometry.json'),rows[-1])
            if epoch==100 and '537910' in sample_id:
                scientific_sheet(output/'foreign_epoch100_spatial_sheet.png',raw,arrays)
    analysis={'phase':'5H','replay_fidelity':result['replay_fidelity'],'source_geometry':geometries,
              'temporal_spatial_geometry':rows,'primary_epoch':100,
              'epoch86_role':'Retrospective descriptive only, no checkpoint/candidate/selection',
              'predictions_postprocessed':False,'phase6_started':False}
    json_new(output/'geometry_analysis.json',analysis)
    print(json.dumps({'event':'GEOMETRY_COMPLETE','sample_snapshots':len(rows),'phase6_started':False}),flush=True)
    return analysis


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    analyze(parser.parse_args().version)

