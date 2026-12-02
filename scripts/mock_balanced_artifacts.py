"""Phase8 scientific artifacts; post_test_development=true on every output."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin
from backend.app.ai.mock_balanced_ce import FLAGS
from backend.app.ai.mock_mvp_training import CLASSES
from scripts.mock_mvp_artifacts import (
    PALETTE, VISUAL_SELECTION, choose_examples, write_curves as old_curves,
    write_confusion as old_confusion,
)

WARNING = 'POST-TEST DEVELOPMENT | post_test_development=true | TRAIN/VAL only | NO production claims'


def json_new(path, payload):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump({**payload, **FLAGS}, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def png_new(path, image):
    info = PngImagePlugin.PngInfo()
    info.add_text('post_test_development', 'true'); info.add_text('scientific_status', WARNING)
    with Path(path).open('xb') as stream: image.save(stream, format='PNG', pnginfo=info)


def annotated_existing(path):
    # Generated scientific figure only; preserve all plotted pixels, add scope header.
    with Image.open(path) as original:
        canvas = Image.new('RGB', (original.width, original.height+28), 'white')
        canvas.paste(original, (0, 28))
    ImageDraw.Draw(canvas).text((8, 6), WARNING, fill='black')
    info = PngImagePlugin.PngInfo(); info.add_text('post_test_development', 'true')
    info.add_text('scientific_status', WARNING)
    canvas.save(path, pnginfo=info)


def write_curves(path, history):
    old_curves(path, history); annotated_existing(path)
    # Extra panels make the changed CE components and rare-class probabilities auditable.
    image = Image.new('RGB', (1450, 1500), 'white'); draw = ImageDraw.Draw(image)
    draw.text((12, 8), WARNING, fill='black')
    def panel(y, title, traces, high=None):
        x0,x1,y0,y1 = 90,1400,y,y+245
        draw.text((x0, y-22), title, fill='black')
        vals = [v for _,_,values in traces for e,v in values if v is not None]
        high = high or max(max(vals, default=1)*1.05, .01)
        draw.rectangle((x0,y0,x1,y1), outline='black')
        for i in range(6):
            yy=y1-(y1-y0)*i/5
            draw.line((x0,yy,x1,yy),fill=(225,225,225))
            draw.text((5,yy-4),f'{high*i/5:.3f}',fill='black')
        for e in (0,20,40,60,80,100):draw.text((x0+(x1-x0)*e/100,y1+3),str(e),fill='black')
        for j,(label,color,values) in enumerate(traces):
            pts=[(x0+(x1-x0)*e/100,y1-(y1-y0)*v/high) for e,v in values if v is not None]
            if len(pts)>1:draw.line(pts, fill=color, width=2)
            draw.text((x0+(j%3)*435,y1+22+(j//3)*17),label,fill=color)
    colors=[(210,45,45),(30,80,210),(20,140,40)]
    for n,partition in enumerate(('train','validation')):
        panel(65+n*350, partition.upper()+' CE components (FG mean over NG only, BG over all)',[
            (key,colors[i],[(x['epoch'],x[partition]['losses'][key]) for x in history if x[partition] is not None])
            for i,key in enumerate(('ce_balanced','ce_foreground','ce_background'))])
    traces=[]
    for c,color in zip((1,3),((0,150,180),(200,150,0))):
        for key,shade in (('mean_gt_probability_correct_class',color),('mean_background_probability_on_gt',tuple(v//2 for v in color))):
            traces.append((str(c)+' '+('P(correct|GT)' if 'correct' in key else 'P(bg|GT)'),shade,
                [(x['epoch'],x['validation']['rare_class_diagnostics'][CLASSES[c]][key]) for x in history]))
    panel(765,'VALIDATION Yarn / Foreign GT-region probability diagnostics',traces,1)
    panel(1120,'VALIDATION Good false foreground fraction (raw argmax; no cleanup)',[
        (key,colors[i],[(x['epoch'],x['validation']['good_images'][key]) for x in history])
        for i,key in enumerate(('mean','p95','maximum'))])
    png_new(Path(path).with_name('ce_rare_good_curves.png'),image)


def write_confusion(path, summary):
    old_confusion(path, summary); annotated_existing(path)


def write_class_csv(path, best, final):
    fields=('post_test_development','checkpoint','epoch','partition','class_id','name','support','predicted_pixels','precision','recall','f1','dice','iou')
    with Path(path).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for label,summary in (('best',best),('final',final)):
            for c,name in enumerate(CLASSES):
                row=summary['metrics']['per_class'][name]
                writer.writerow(dict(post_test_development='true',checkpoint=label,epoch=summary['epoch'],
                    partition='validation',class_id=c,name=name,**{k:row[k] for k in fields if k in row and k!='class_id'}))


def comparison(baseline, experiment):
    def pair(a,b): return dict(phase6=a,phase8=b,delta=b-a if a is not None and b is not None else None)
    aggregates={key:pair(baseline['metrics'][key],experiment['metrics'][key]) for key in (
        'macro_foreground_dice','macro_foreground_iou','macro_foreground_recall','macro_foreground_precision',
        'macro_foreground_f1','micro_foreground_dice','micro_foreground_iou')}
    classes={}
    for name in CLASSES[1:]:
        a,b=baseline['metrics']['per_class'][name],experiment['metrics']['per_class'][name]
        classes[name]={key:pair(a[key],b[key]) for key in ('dice','iou','recall','precision','predicted_pixels','support')}
    good={key:pair(baseline['good_images'][key],experiment['good_images'][key]) for key in ('mean','median','p95','maximum')}
    return dict(scope='BEST VALIDATION vs BEST VALIDATION; POST-TEST DEVELOPMENT, not independent TEST',
        phase6_epoch=baseline['epoch'],phase8_epoch=experiment['epoch'],aggregate=aggregates,per_class=classes,
        good_false_foreground=good,coverage=dict(phase6=baseline['metrics']['collapse'],phase8=experiment['metrics']['collapse']),**FLAGS)


def write_visualizations(output, items):
    directory=Path(output)/'visualizations';directory.mkdir(exist_ok=False)
    chosen=choose_examples(items);rows=[]
    sheet=Image.new('RGB',(1280,len(chosen)*290+135),'white');draw=ImageDraw.Draw(sheet)
    draw.text((4,4),WARNING,fill='black')
    for j,(item,roles) in enumerate(chosen):
        sample=directory/item['sample_id'];sample.mkdir(exist_ok=False)
        valid=item['valid'];target=np.where(valid,item['target'],0).astype(np.uint8)
        pred=np.where(valid,item['prediction'],0).astype(np.uint8)
        pixels=np.round(item['image']*255).astype(np.uint8)
        gt,pc=PALETTE[target].copy(),PALETTE[pred].copy();gt[~valid]=100;pc[~valid]=100
        overlay=pixels.copy();fg=valid&(pred>0)
        overlay[fg]=np.round(.5*pixels[fg]+.5*pc[fg]).astype(np.uint8)
        truth=valid&(target>0);interior=truth.copy()
        interior[1:]&=truth[:-1];interior[:-1]&=truth[1:];interior[:,1:]&=truth[:,:-1];interior[:,:-1]&=truth[:,1:]
        overlay[truth&~interior]=255
        error=np.zeros_like(pixels);error[valid&(pred!=target)]=(255,0,0)
        products={'input.png':pixels,'gt_mask.png':target,'predicted_mask.png':pred,'valid_pixels.png':valid.astype(np.uint8)*255,
            'gt_color.png':gt,'predicted_color.png':pc,'overlay.png':overlay,'error_map.png':error}
        probabilities=item['probabilities'].copy();probabilities[:,~valid]=0
        gt_classes=sorted(int(c) for c in np.unique(target[valid]))
        if item['is_good']:gt_classes=[0]
        else:gt_classes=[c for c in gt_classes if c>0]
        for c in gt_classes:
            gray=np.round(probabilities[c]*255).astype(np.uint8);gray[~valid]=100
            products['class_probability_'+str(c)+'.png']=gray
        any_probability=probabilities[1:].sum(0)
        gray=np.round(any_probability*255).clip(0,255).astype(np.uint8);gray[~valid]=100
        products['foreground_probability_sum.png']=gray
        for name,arr in products.items():png_new(sample/name,Image.fromarray(arr))
        with (sample/'probabilities.npz').open('xb') as stream:
            np.savez_compressed(stream,probabilities=probabilities,valid_pixels=valid,
                                post_test_development=np.array(True),scientific_status=np.array(WARNING))
        row=dict(sample_id=item['sample_id'],roles=roles,partition='validation',is_good=item['is_good'],
            valid_pixels=int(valid.sum()),mismatched_pixels=int((valid&(pred!=target)).sum()),
            predicted_foreground_pixels=int(fg.sum()),class_probability_maps=gt_classes,
            directory=sample.relative_to(output).as_posix(),**FLAGS)
        json_new(sample/'example.json',row);rows.append(row)
        y=30+j*290;draw.text((4,y),item['sample_id']+' | '+','.join(roles),fill='black')
        for c,(label,arr) in enumerate(zip(('Input','GT','Raw argmax','Overlay / GT edge white','P(any defect) fixed 0..1'),(pixels,gt,pc,overlay,np.repeat(gray[...,None],3,2)))):
            draw.text((c*256+4,y+14),label,fill='black');sheet.paste(Image.fromarray(arr),(c*256,y+29))
    for c,name in enumerate(CLASSES):
        x=(c%3)*425;y=35+len(chosen)*290+(c//3)*23
        draw.rectangle((x+4,y,x+16,y+12),fill=tuple(PALETTE[c]));draw.text((x+24,y),str(c)+' '+name,fill='black')
    png_new(directory/'contact_sheet.png',sheet)
    result=dict(selection_rule=VISUAL_SELECTION,examples=rows,selected_sample_ids=[x['sample_id'] for x in rows],
        probability_scale='fixed absolute0..1; invalid padding gray100/NPZ0; sumP1..8, no thresholds',
        overlay_legend='Predicted class color blend; GT edge white; error red=ANY valid class mismatch',**FLAGS)
    json_new(directory/'representative_examples.json',result);return result


def artifact_manifest(output):
    output=Path(output)
    rows=[]
    for path in sorted(output.rglob('*')):
        if path.is_file() and path.name!='artifact_manifest_sha256.json':
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            rows.append(dict(path=path.relative_to(output).as_posix(),bytes=path.stat().st_size,sha256=digest,
                             post_test_development=True))
    payload=dict(files=rows,self_excluded=True,self_exclusion_reason='Avoid recursive self-checksum; report hashes manifest separately',**FLAGS)
    json_new(output/'artifact_manifest_sha256.json',payload);return payload
