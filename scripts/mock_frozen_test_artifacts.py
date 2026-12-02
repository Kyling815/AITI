"""Phase7-only scientific output. Reuses selection/palette, never Phase6 artifacts."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from backend.app.services.mock_dataset_audit import CLASSES
from scripts.mock_mvp_artifacts import choose_examples,json_new,png_new,PALETTE

VISUAL_RULE='For each GT-supported foreground class, first canonical TEST sample_id; first3 Good TEST; first3 canonical TEST samples with any valid-pixel prediction mismatch; deduplicate. No quality ranking.'


def write_visuals(output,items):
    directory=Path(output)/'visualizations';directory.mkdir(exist_ok=False)
    chosen=choose_examples(items);rows=[]
    sheet=Image.new('RGB',(1280,len(chosen)*285+130),'white');draw=ImageDraw.Draw(sheet)
    for index,(item,roles) in enumerate(chosen):
        sample=directory/item['sample_id'];sample.mkdir()
        valid=item['valid'];target=np.where(valid,item['target'],0).astype(np.uint8)
        pred=np.where(valid,item['prediction'],0).astype(np.uint8)
        pixels=np.round(item['image']*255).astype(np.uint8)
        truth,pred_color=PALETTE[target].copy(),PALETTE[pred].copy()
        truth[~valid]=100;pred_color[~valid]=100
        overlay=pixels.copy();foreground=valid&(pred>0)
        overlay[foreground]=np.round(.5*pixels[foreground]+.5*pred_color[foreground]).astype(np.uint8)
        gt_fg=valid&(target>0);interior=gt_fg.copy()
        interior[1:]&=gt_fg[:-1];interior[:-1]&=gt_fg[1:]
        interior[:,1:]&=gt_fg[:,:-1];interior[:,:-1]&=gt_fg[:,1:]
        overlay[gt_fg&~interior]=255
        error=np.repeat((valid&(target!=pred))[...,None],3,2).astype(np.uint8)*np.array([255,0,0],np.uint8)
        products={'input.png':pixels,'gt_mask.png':target,'predicted_mask.png':pred,
            'valid_pixels.png':valid.astype(np.uint8)*255,'gt_color.png':truth,'predicted_color.png':pred_color,
            'overlay.png':overlay,'error_map.png':error}
        for name,array in products.items():png_new(sample/name,Image.fromarray(array))
        probabilities=item['probabilities'].copy();probabilities[:,~valid]=0
        with (sample/'probabilities.npy').open('xb') as stream:np.save(stream,probabilities,allow_pickle=False)
        gt_classes=[int(c) for c in np.unique(target[valid])]
        for c in gt_classes:
            gray=np.round(probabilities[c]*255).clip(0,255).astype(np.uint8);gray[~valid]=100
            png_new(sample/f'class_probability_{c}.png',Image.fromarray(gray))
            with (sample/f'class_probability_{c}.npy').open('xb') as stream:np.save(stream,probabilities[c],allow_pickle=False)
        gray=np.round(probabilities[1:].sum(0)*255).clip(0,255).astype(np.uint8);gray[~valid]=100
        png_new(sample/'foreground_probability_sum.png',Image.fromarray(gray))
        row={'sample_id':item['sample_id'],'roles':roles,'partition':'test','is_good':item['is_good'],
            'valid_pixels':int(valid.sum()),'mismatched_pixels':int(((target!=pred)&valid).sum()),
            'predicted_foreground_pixels':int(((pred>0)&valid).sum()),'gt_class_probability_maps':gt_classes,
            'probability_scale':'Absolute0..1; padding gray/NPY0; NOT a decision threshold',
            'overlay_legend':'Predicted class blend; GT boundary white; any class mismatch red in error map',
            'directory':sample.relative_to(output).as_posix()}
        rows.append(row);json_new(sample/'example.json',row)
        y=index*285;draw.text((4,y+2),item['sample_id']+' | '+','.join(roles),fill='black')
        for c,(label,array) in enumerate(zip(('Input','GT classes','Frozen raw argmax','Pred blend / GT edge white','P(anyFG), fixed0..1'),
                                            (pixels,truth,pred_color,overlay,np.repeat(gray[...,None],3,2)))):
            draw.text((c*256+4,y+15),label,fill='black');sheet.paste(Image.fromarray(array),(c*256,y+29))
    bottom=len(chosen)*285
    draw.text((4,bottom+3),'FROZEN MOCK TEST ONLY. One pass; no model changes/tuning/production claim.',fill='black')
    for c,name in enumerate(CLASSES):
        x=(c%3)*425;y=bottom+25+(c//3)*25
        draw.rectangle((x+4,y,x+16,y+12),fill=tuple(PALETTE[c]));draw.text((x+24,y),str(c)+' '+name,fill='black')
    png_new(directory/'contact_sheet.png',sheet)
    payload={'selection_rule':VISUAL_RULE,'examples':rows,'selected_sample_ids':[r['sample_id'] for r in rows]}
    json_new(directory/'representative_examples.json',payload)
    return payload


def write_confusion(path,summary):
    matrix=np.array(summary['metrics']['confusion_matrix'],dtype=np.int64)
    canvas=Image.new('RGB',(1200,1130),'white');draw=ImageDraw.Draw(canvas)
    draw.text((20,10),'FROZEN MOCK TEST: rows=GT, columns=prediction; valid pixel counts, row-normalized color.',fill='black')
    for r in range(9):
        draw.text((40,100+r*85),str(r),fill='black');draw.text((125+r*85,40),str(r),fill='black')
        for c in range(9):
            fraction=matrix[r,c]/matrix[r].sum() if matrix[r].sum() else 0
            box=(90+c*85,65+r*85,90+(c+1)*85,65+(r+1)*85)
            draw.rectangle(box,fill=(int(255-150*fraction),int(255-90*fraction),255),outline=(160,160,160))
            draw.text((box[0]+6,box[1]+35),str(matrix[r,c]),fill='black')
    for c,name in enumerate(CLASSES):draw.text((90,855+25*c),str(c)+' '+name,fill='black')
    png_new(path,canvas)


def write_class_csv(path,summary):
    fields=('class_id','class_name','support','predicted_pixels','tp','fp','fn','precision','recall','f1','dice','iou')
    with Path(path).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for i,name in enumerate(CLASSES):
            row=summary['metrics']['per_class'][name]
            writer.writerow({'class_id':i,'class_name':name,**{k:row[k] for k in fields[2:]}})


def compare_validation_test(validation,test):
    keys=('macro_foreground_dice','macro_foreground_iou','macro_foreground_recall',
          'macro_foreground_precision','macro_foreground_f1','micro_foreground_dice','micro_foreground_iou')
    def compare(left,right):
        return {'validation':left,'test':right,'test_minus_validation':right-left if left is not None and right is not None else None}
    return {'comparison':'DESCRIPTIVE ONLY; no fitting/tuning/significance claim',
        'validation_source':'Frozen Phase6 BEST epoch74 metadata; NO new validation inference',
        'aggregates':{k:compare(validation['metrics'][k],test['metrics'][k]) for k in keys},
        'per_class':{name:{key:compare(validation['metrics']['per_class'][name][key],test['metrics']['per_class'][name][key])
            for key in ('dice','recall','precision','iou','support','predicted_pixels')} for name in CLASSES},
        'good_foreground_fraction':{k:compare(validation['good_images'][k],test['good_images'][k])
            for k in ('mean','median','p95','maximum')}}
