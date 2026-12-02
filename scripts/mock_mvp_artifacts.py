"""Scientific research-MVP artifacts only; fixed-scale maps, no source editing."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from backend.app.services.mock_dataset_audit import CLASSES

PALETTE=np.array([(0,0,0),(0,220,255),(255,150,40),(255,235,30),(255,60,100),
                  (60,220,80),(160,80,255),(255,80,220),(80,140,255)],dtype=np.uint8)
VISUAL_SELECTION='For each GT-supported foreground class: first canonical VALIDATION sample by sample_id. First3 canonical Good. Additionally first3 exact-pixel-mismatch VALIDATION samples by sample_id (no worst/best ranking). Deduplicate; NEVER checkpoint selection.'


def json_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


def png_new(path,image):
    with Path(path).open('xb') as stream:image.save(stream,format='PNG')


def choose_examples(items):
    ordered=sorted(items,key=lambda x:x['sample_id']);roles={}
    def add(item,role):roles.setdefault(item['sample_id'],[]).append(role)
    for c in range(1,9):
        found=next((x for x in ordered if np.any(x['target'][x['valid']]==c)),None)
        if found is not None:add(found,'first_class_'+str(c))
    for item in [x for x in ordered if x['is_good']][:3]:add(item,'canonical_good')
    for item in [x for x in ordered if np.any(x['prediction'][x['valid']]!=x['target'][x['valid']])][:3]:
        add(item,'canonical_failure')
    return [(x,roles[x['sample_id']]) for x in ordered if x['sample_id'] in roles]


def write_visualizations(output,items):
    directory=Path(output)/'visualizations';directory.mkdir(exist_ok=False)
    chosen=choose_examples(items);rows=[]
    sheet=Image.new('RGB',(1280,len(chosen)*285+130),'white');draw=ImageDraw.Draw(sheet)
    for j,(item,roles) in enumerate(chosen):
        sample=directory/item['sample_id'];sample.mkdir(exist_ok=False)
        valid=item['valid'];target=np.where(valid,item['target'],0).astype(np.uint8)
        pred=np.where(valid,item['prediction'],0).astype(np.uint8)
        image=np.round(item['image']*255).astype(np.uint8)
        gt,pred_color=PALETTE[target].copy(),PALETTE[pred].copy()
        gt[~valid]=100;pred_color[~valid]=100
        overlay=image.copy()
        foreground=valid&(pred>0)
        overlay[foreground]=np.round(.5*image[foreground]+.5*pred_color[foreground]).astype(np.uint8)
        truth=valid&(target>0)
        interior=truth.copy();interior[1:]&=truth[:-1];interior[:-1]&=truth[1:]
        interior[:,1:]&=truth[:,:-1];interior[:,:-1]&=truth[:,1:]
        overlay[truth&~interior]=(255,255,255)
        error=np.repeat((valid&(target!=pred))[...,None],3,2).astype(np.uint8)*np.array([255,0,0],dtype=np.uint8)
        products={'input.png':image,'gt_mask.png':target,'predicted_mask.png':pred,
            'valid_pixels.png':valid.astype(np.uint8)*255,'gt_color.png':gt,'predicted_color.png':pred_color,
            'overlay.png':overlay,'error_map.png':error}
        for name,pixels in products.items():png_new(sample/name,Image.fromarray(pixels))
        probabilities=item['probabilities'].copy();probabilities[:,~valid]=0
        with (sample/'probabilities.npy').open('xb') as stream:np.save(stream,probabilities,allow_pickle=False)
        classes=[int(role.rsplit('_',1)[1]) for role in roles if role.startswith('first_class_')]
        for c in classes:
            gray=np.round(probabilities[c]*255).astype(np.uint8);gray[~valid]=100
            png_new(sample/('class_probability_'+str(c)+'.png'),Image.fromarray(gray))
            with (sample/('class_probability_'+str(c)+'.npy')).open('xb') as stream:np.save(stream,probabilities[c],allow_pickle=False)
        any_probability=probabilities[1:].sum(0)
        gray=np.round(any_probability*255).clip(0,255).astype(np.uint8);gray[~valid]=100
        png_new(sample/'foreground_probability_sum.png',Image.fromarray(gray))
        row={'sample_id':item['sample_id'],'roles':roles,'partition':'validation','is_good':item['is_good'],
            'valid_pixels':int(valid.sum()),'mismatched_pixels':int(((target!=pred)&valid).sum()),
            'predicted_foreground_pixels':int(((pred>0)&valid).sum()),'class_probability_maps':classes,
            'probability_scale':'Absolute0..1, padding gray/NPY0; any-FG map=sumP1..8, NOT an inference threshold',
            'overlay_legend':'Class-colored predicted foreground blend; GT foreground boundary white; error map red for ANY class mismatch',
            'directory':sample.relative_to(output).as_posix()}
        rows.append(row);json_new(sample/'example.json',row)
        panels=[image,gt,pred_color,overlay,np.repeat(gray[...,None],3,2)]
        y=j*285;draw.text((4,y+2),item['sample_id']+' | '+','.join(roles),fill='black')
        for c,(label,pixels) in enumerate(zip(('Input','GT (class colors)','Raw argmax prediction','Prediction blend / GT edge white','P(any defect), fixed0..1'),panels)):
            draw.text((c*256+4,y+15),label,fill='black');sheet.paste(Image.fromarray(pixels),(c*256,y+29))
    bottom=len(chosen)*285
    draw.text((4,bottom+3),'MOCK_MVP_RESEARCH_CANDIDATE ONLY. Deterministic examples, including failures. No TEST. No production readiness.',fill='black')
    for c,name in enumerate(CLASSES):
        x=(c%3)*425;y=bottom+25+(c//3)*25
        draw.rectangle((x+4,y,x+16,y+12),fill=tuple(PALETTE[c]));draw.text((x+24,y),str(c)+' '+name,fill='black')
    png_new(directory/'contact_sheet.png',sheet)
    result={'selection_rule':VISUAL_SELECTION,'examples':rows,'selected_sample_ids':[x['sample_id'] for x in rows]}
    json_new(directory/'representative_examples.json',result)
    return result


def write_curves(path,history):
    image=Image.new('RGB',(1450,1200),'white');draw=ImageDraw.Draw(image)
    draw.text((35,10),'ONE FIXED MOCK MVP RUN. Validation only for BEST selection. TEST NOT EVALUATED.',fill='black')
    def panel(rect,title,series,fixed=None):
        x0,y0,x1,y1=rect;draw.text((x0,y0-20),title,fill='black')
        finite=[v for label,color,values in series for e,v in values if v is not None and math.isfinite(v)]
        low,high=fixed if fixed is not None else (0,max(finite)*1.05 if finite and max(finite)>0 else 1)
        draw.rectangle(rect,outline='black')
        for i in range(6):
            val=low+(high-low)*i/5;y=y1-(y1-y0)*i/5
            draw.line((x0,y,x1,y),fill=(220,220,220));draw.text((x0-65,y-5),f'{val:.3f}',fill='black')
        for e in (0,20,40,60,80,100):
            x=x0+(x1-x0)*e/100;draw.text((x-5,y1+5),str(e),fill='black')
        for j,(label,color,values) in enumerate(series):
            points=[(x0+(x1-x0)*e/100,y1-(y1-y0)*(v-low)/(high-low)) for e,v in values if v is not None]
            if len(points)>1:draw.line(points,fill=color,width=2)
            draw.text((x0+(j%3)*420,y1+27+(j//3)*18),label,fill=color)
    panel((100,55,1400,310),'Train/validation total loss (train is online augmented pre-update)',[
        ('TRAIN total',(220,60,60),[(x['epoch'],x['train']['losses']['total']) for x in history if x['train'] is not None]),
        ('VALIDATION total',(30,70,200),[(x['epoch'],x['validation']['losses']['total']) for x in history])])
    panel((100,415,1400,680),'Validation macro foreground metrics; Dice and F1 mathematically identical here',[
        ('Macro Dice',(20,130,40),[(x['epoch'],x['validation']['metrics']['macro_foreground_dice']) for x in history]),
        ('Macro IoU',(190,80,20),[(x['epoch'],x['validation']['metrics']['macro_foreground_iou']) for x in history]),
        ('Macro F1 (overlaps Dice)',(100,50,190),[(x['epoch'],x['validation']['metrics']['macro_foreground_f1']) for x in history])],fixed=(0,1))
    panel((100,790,1400,1060),'Validation per-class Dice; all8 foreground classes, no smoothing',[
        (str(c)+' '+CLASSES[c],tuple(int(v*.65) for v in PALETTE[c]),
         [(x['epoch'],x['validation']['metrics']['per_class'][CLASSES[c]]['dice']) for x in history]) for c in range(1,9)],fixed=(0,1))
    png_new(path,image)


def write_confusion(path,summary):
    matrix=np.asarray(summary['metrics']['confusion_matrix'],dtype=np.int64)
    image=Image.new('RGB',(1200,1130),'white');draw=ImageDraw.Draw(image)
    draw.text((20,10),'BEST VALIDATION confusion: rows=GT, columns=prediction; numbers=valid pixel counts; color=row fraction.',fill='black')
    origin,size=90,85
    for r in range(9):
        draw.text((40,65+r*size+35),str(r),fill='black')
        draw.text((origin+r*size+35,40),str(r),fill='black')
        for c in range(9):
            val=matrix[r,c]/matrix[r].sum() if matrix[r].sum() else 0
            color=(int(255-150*val),int(255-90*val),255)
            box=(origin+c*size,65+r*size,origin+(c+1)*size,65+(r+1)*size)
            draw.rectangle(box,fill=color,outline=(160,160,160));draw.text((box[0]+6,box[1]+35),str(matrix[r,c]),fill='black')
    for c,name in enumerate(CLASSES):draw.text((90,855+25*c),str(c)+' '+name,fill='black')
    png_new(path,image)


def write_class_csv(path,best,final):
    fields=('checkpoint','epoch','partition','class_id','name','support','predicted_pixels','precision','recall','f1','dice','iou')
    with Path(path).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for label,summary in (('best',best),('final',final)):
            for i,name in enumerate(CLASSES):
                value=summary['metrics']['per_class'][name]
                writer.writerow({'checkpoint':label,'epoch':summary['epoch'],'partition':'validation','class_id':i,'name':name,
                    **{key:value[key] for key in fields if key in value}})

