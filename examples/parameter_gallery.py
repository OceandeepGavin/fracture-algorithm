"""Render fixed-seed parameter examples. Requires optional Pillow dependency."""
import argparse
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image,ImageDraw,ImageFont
from fracture_algorithm import simulate_files

PRESETS=[
    ('fixed','Fixed fragments',dict(motion_scale=0,max_translation_voxels=6)),
    ('small','Small automatic shift',dict(motion_scale=.5,max_translation_voxels=2)),
    ('auto','Automatic shift',dict(motion_scale=1,max_translation_voxels=6)),
    ('manual','Move fragment #4',dict(motion_scale=0,max_translation_voxels=3,fragment_shifts_xyz={4:[1,0,0]})),
]


def render_fragment_ids(result,output,case,seed):
    ids=result['fragment'];gray=result['gray']
    target=np.argwhere(ids==4)
    if not len(target):target=np.argwhere(ids>0)
    center=np.median(target,axis=0).astype(int)
    lo,hi=np.percentile(gray,[1,99.5]);hi=max(hi,lo+1)
    colors=np.array([[0,0,0],[85,163,255],[174,223,92],[255,196,73],[230,128,203],[160,133,255],[76,213,191],[238,151,90]],np.uint8)
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22);numbers=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',24)
    except OSError:font=ImageFont.load_default();numbers=font
    canvas=Image.new('RGB',(1500,640),(17,23,32));draw=ImageDraw.Draw(canvas)
    draw.text((20,15),f'{case} | fragment numbers | seed={seed} | choose a number for fragment_shifts_xyz',font=font,fill='white')
    for col,(axis,title) in enumerate([(1,'Coronal CT'),(0,'Sagittal CT'),(2,'Axial CT through fragment #4')]):
        field=np.take(gray,int(center[axis]),axis=axis);labels=np.take(ids,int(center[axis]),axis=axis)
        g=(np.clip((field-lo)/(hi-lo),0,1)*255).astype('uint8');rgb=np.repeat(g[...,None],3,axis=2)
        occupied=labels>0;rgb[occupied]=(rgb[occupied]*.55+colors[labels[occupied]%len(colors)]*.45).astype('uint8')
        image=Image.fromarray(rgb).transpose(Image.Transpose.ROTATE_90)
        scale=min(460/image.width,510/image.height)
        image=image.resize((int(image.width*scale),int(image.height*scale)),Image.Resampling.BILINEAR)
        left=col*500+(500-image.width)//2;top=90+(510-image.height)//2
        draw.text((col*500+20,60),title,font=font,fill='white');canvas.paste(image,(left,top))
        for label in np.unique(labels[labels>0]):
            q=np.argwhere(labels==label);average=q.mean(0);point=q[np.argmin(np.sum((q-average)**2,axis=1))]
            x=left+int(point[0]*scale);y=top+int((labels.shape[1]-1-point[1])*scale)
            draw.ellipse((x-15,y-15,x+15,y+15),fill=(15,20,30),outline=tuple(int(v) for v in colors[int(label)%len(colors)]),width=2)
            draw.text((x-7,y-14),str(int(label)),font=numbers,fill='white')
    canvas.save(Path(output)/(case.lower().replace(' ','_')+'_fragment_ids.png'))


def render(ct_path,mask_path,output,*,case='Bone',seed=20261029,bind_zero_origin_mask=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    original=nib.load(ct_path,mmap=False).get_fdata(dtype=np.float32)
    source_mask=nib.load(mask_path,mmap=False).get_fdata()>0
    results=[];summary=[]
    for key,title,controls in PRESETS:
        parameters=dict(seed=seed,recipe=6,opening_ratio=.35,**controls)
        result=simulate_files(ct_path,mask_path,bind_zero_origin_mask=bind_zero_origin_mask,**parameters)
        motion=result['trace'].get('anatomical_motion',{})
        shifts=motion.get('actual_shifts_xyz',{})
        maximum=max((float(np.linalg.norm(v)) for v in shifts.values()),default=0.)
        summary.append(dict(preset=key,case=case,parameters=parameters,status=result['metadata']['status'],
            fragment_groups=result['metadata']['actual_fragments'],actual_shifts_xyz=shifts,
            actual_max_translation_voxels=maximum,confidence=result['confidence']))
        results.append(result)
    shape=original.shape
    if any(r['gray'].shape!=shape for r in results):raise ValueError('gallery requires native-grid outputs')
    centers=np.argwhere(source_mask).mean(0)
    local=results[0].get('source_fragment_id_before_crack',results[0]['fragment'])>=3
    q=np.argwhere(local)
    if not len(q):q=np.argwhere(source_mask)
    lower=np.maximum(q.min(0)-5,0);upper=np.minimum(q.max(0)+6,np.asarray(shape))
    y_index=int(np.median(q[:,1]));x_index=int(round(centers[0]))
    lo,hi=np.percentile(original,[1,99.5]);hi=max(hi,lo+1)
    font_file='C:/Windows/Fonts/arial.ttf'
    try:font=ImageFont.truetype(font_file,18);title_font=ImageFont.truetype(font_file,24)
    except OSError:font=ImageFont.load_default();title_font=font
    width=350;canvas=Image.new('RGB',(width*5,1205),(17,23,32));draw=ImageDraw.Draw(canvas)
    draw.text((18,12),case+' | same CT, partition, seed, slices and intensity window',font=title_font,fill='white')
    fields=[original]+[r['gray'] for r in results]
    for col,field in enumerate(fields):
        x=col*width
        if col==0:
            lines=['Original CT','Input reference','']
        else:
            info=summary[col-1];controls=PRESETS[col-1][2]
            lines=[PRESETS[col-1][1],f"scale={controls['motion_scale']:g}, max={controls['max_translation_voxels']:g} vox",
                f"actual max={info['actual_max_translation_voxels']:.2f}; #4={info['actual_shifts_xyz'].get('4')}"]
        for i,text in enumerate(lines):draw.text((x+12,57+25*i),text,font=font,fill=(230,235,242))
        views=[field[:,y_index,:],field[x_index,:,:],field[lower[0]:upper[0],y_index,lower[2]:upper[2]]]
        for row,view in enumerate(views):
            gray=(np.clip((view-lo)/(hi-lo),0,1)*255).astype('uint8')
            picture=Image.fromarray(gray).convert('RGB').transpose(Image.Transpose.ROTATE_90)
            scale=min((width-28)/picture.width,310/picture.height)
            picture=picture.resize((int(picture.width*scale),int(picture.height*scale)),Image.Resampling.BILINEAR)
            top=155+row*345
            caption=['Coronal CT','Sagittal CT','Fracture close-up'][row]
            draw.text((x+12,top-25),caption,font=font,fill=(170,185,205))
            canvas.paste(picture,(x+(width-picture.width)//2,top+(310-picture.height)//2))
    draw.text((18,1180),f'Seed={seed}; recipe=6; opening_ratio=0.35. Shifts are native XYZ voxels; tissue-envelope limits remain active.',font=font,fill='white')
    image=output/(case.lower().replace(' ','_')+'_parameters.png');canvas.save(image)
    metrics=output/(case.lower().replace(' ','_')+'_parameters.json')
    metrics.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    render_fragment_ids(results[0],output,case,seed)
    return image,metrics


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ct',required=True);p.add_argument('--mask',required=True)
    p.add_argument('--output',required=True);p.add_argument('--case',default='Bone')
    p.add_argument('--seed',type=int,default=20261029);p.add_argument('--bind-zero-origin-mask',action='store_true')
    a=p.parse_args()
    print(render(a.ct,a.mask,a.output,case=a.case,seed=a.seed,bind_zero_origin_mask=a.bind_zero_origin_mask))
