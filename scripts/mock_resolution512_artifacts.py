"""Native512 Phase9 artifacts, post_test_development=true. No training/input changes."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from backend.app.ai.mock_resolution512 import CLASSES,FLAGS
from scripts.mock_mvp_artifacts import PALETTE,VISUAL_SELECTION,choose_examples,write_curves as phase6_curves
from scripts.mock_balanced_artifacts import json_new,png_new,annotated_existing,write_confusion,artifact_manifest,WARNING


def comparison(baseline,experiment):
    def pair(a,b):return dict(phase6=a,phase9=b,delta=b-a if a is not None and b is not None else None)
    aggregate={k:pair(baseline['metrics'][k],experiment['metrics'][k]) for k in (
        'macro_foreground_dice','macro_foreground_iou','macro_foreground_recall','macro_foreground_precision',
        'macro_foreground_f1','micro_foreground_dice','micro_foreground_iou')}
    classes={};na=baseline['metrics']['valid_pixels'];nb=experiment['metrics']['valid_pixels']
    for name in CLASSES[1:]:
        a,b=baseline['metrics']['per_class'][name],experiment['metrics']['per_class'][name]
        classes[name]={k:pair(a[k],b[k]) for k in ('dice','iou','recall','precision','f1','predicted_pixels','support')}
        classes[name]['predicted_valid_pixel_fraction']=pair(a['predicted_pixels']/na,b['predicted_pixels']/nb)
        classes[name]['gt_valid_pixel_fraction']=pair(a['support']/na,b['support']/nb)
    return dict(scope='Phase6 BEST256 vs Phase9 BEST512 native VALIDATION; same source IDs; no TEST',
        phase6_epoch=baseline['epoch'],phase9_epoch=experiment['epoch'],aggregate=aggregate,per_class=classes,
        valid_pixels=dict(phase6=na,phase9=nb),
        raw_count_caution='512 raster has4x valid pixel area. Raw predicted/support count deltas are NOT error-rate deltas. Normalized fractions included; nearest GT aliasing also changes targets.',
        good_false_foreground={k:pair(baseline['good_images'][k],experiment['good_images'][k]) for k in ('mean','median','p95','maximum')},
        coverage=dict(phase6=baseline['metrics']['collapse'],phase9=experiment['metrics']['collapse']),**FLAGS)


def write_class_csv(path,best,final):
    fields=('post_test_development','checkpoint','epoch','input_size','partition','class_id','name','support','predicted_pixels',
        'tp','fp','fn','precision','recall','f1','dice','iou')
    with Path(path).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for label,summary in (('best',best),('final',final)):
            for c,name in enumerate(CLASSES):
                row=summary['metrics']['per_class'][name]
                writer.writerow(dict(post_test_development='true',checkpoint=label,epoch=summary['epoch'],input_size=512,
                    partition='validation',class_id=c,name=name,**{k:row[k] for k in fields if k in row and k!='class_id'}))


def write_curves(path,history):
    phase6_curves(path,history);annotated_existing(path)


def write_visualizations(output,items):
    directory=Path(output)/'visualizations';directory.mkdir(exist_ok=False)
    chosen=choose_examples(items);rows=[]
    sheet=Image.new('RGB',(1280,len(chosen)*290+140),'white');draw=ImageDraw.Draw(sheet)
    draw.text((4,4),WARNING+' | native512; contact thumbnails256 ONLY',fill='black')
    for j,(item,roles) in enumerate(chosen):
        sample=directory/item['sample_id'];sample.mkdir(exist_ok=False)
        valid=item['valid'];target=np.where(valid,item['target'],0).astype(np.uint8)
        pred=np.where(valid,item['prediction'],0).astype(np.uint8)
        if target.shape!=(512,512):raise ValueError('Native512 artifact required')
        pixels=np.round(item['image']*255).astype(np.uint8)
        gt,pc=PALETTE[target].copy(),PALETTE[pred].copy();gt[~valid]=100;pc[~valid]=100
        overlay=pixels.copy();fg=valid&(pred>0)
        overlay[fg]=np.round(.5*pixels[fg]+.5*pc[fg]).astype(np.uint8)
        truth=valid&(target>0);inside=truth.copy()
        inside[1:]&=truth[:-1];inside[:-1]&=truth[1:];inside[:,1:]&=truth[:,:-1];inside[:,:-1]&=truth[:,1:]
        overlay[truth&~inside]=255
        error=np.zeros_like(pixels);error[valid&(target!=pred)]=(255,0,0)
        products={'input.png':pixels,'gt_mask.png':target,'predicted_mask.png':pred,'valid_pixels.png':valid.astype(np.uint8)*255,
            'gt_color.png':gt,'predicted_color.png':pc,'overlay.png':overlay,'error_map.png':error}
        probabilities=item['probabilities'].copy();probabilities[:,~valid]=0
        classes=[0] if item['is_good'] else sorted(int(c) for c in np.unique(target[valid]) if c>0)
        for c in classes:
            gray=np.round(probabilities[c]*255).astype(np.uint8);gray[~valid]=100
            products['class_probability_'+str(c)+'.png']=gray
        gray=np.round(probabilities[1:].sum(0)*255).clip(0,255).astype(np.uint8);gray[~valid]=100
        products['foreground_probability_sum.png']=gray
        for name,array in products.items():png_new(sample/name,Image.fromarray(array))
        with (sample/'probabilities.npz').open('xb') as stream:
            np.savez_compressed(stream,probabilities=probabilities,valid_pixels=valid,post_test_development=np.array(True))
        row=dict(sample_id=item['sample_id'],roles=roles,partition='validation',is_good=item['is_good'],input_size=512,
            valid_pixels=int(valid.sum()),predicted_foreground_pixels=int(fg.sum()),mismatched_pixels=int((valid&(target!=pred)).sum()),
            class_probability_maps=classes,directory=sample.relative_to(output).as_posix(),**FLAGS)
        json_new(sample/'example.json',row);rows.append(row)
        y=30+j*290;draw.text((4,y),item['sample_id']+' | '+','.join(roles),fill='black')
        for c,(label,array) in enumerate(zip(('Input','GT','Raw argmax','Overlay / GT edge white','P(any defect) fixed0..1'),(pixels,gt,pc,overlay,np.repeat(gray[...,None],3,2)))):
            draw.text((c*256+4,y+14),label,fill='black')
            resample=Image.Resampling.NEAREST if c in (1,2) else Image.Resampling.BILINEAR
            sheet.paste(Image.fromarray(array).resize((256,256),resample),(c*256,y+29))
    for c,name in enumerate(CLASSES):
        x=(c%3)*425;y=35+len(chosen)*290+(c//3)*23
        draw.rectangle((x+4,y,x+16,y+12),fill=tuple(PALETTE[c]));draw.text((x+24,y),str(c)+' '+name,fill='black')
    png_new(directory/'contact_sheet.png',sheet)
    result=dict(selection_rule=VISUAL_SELECTION,examples=rows,selected_sample_ids=[r['sample_id'] for r in rows],
        native_saved_resolution=512,contact_sheet_thumbnail_only=256,
        probability_scale='Absolute0..1; invalid padding PNGgray100/NPZ0; no threshold or morphology',**FLAGS)
    json_new(directory/'representative_examples.json',result);return result
