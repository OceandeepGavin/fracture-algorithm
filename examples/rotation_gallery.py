"""Fixed-seed rotation examples. Pillow is required only for this renderer."""
import argparse,json
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image,ImageDraw,ImageFont
from fracture_algorithm import simulate_files


def render(ct_path,mask_path,output,*,case='Bone',seed=20261029,fragment_id=4,bind_zero_origin_mask=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    original=nib.load(ct_path,mmap=False).get_fdata(dtype=np.float32)
    settings=[0.,8.,15.,-15.];results=[];summaries=[]
    for angle in settings:
        parameters=dict(seed=seed,recipe=6,motion_scale=0,fragment_rotations_deg={fragment_id:[0,angle,0]},max_rotation_deg=15.)
        result=simulate_files(ct_path,mask_path,bind_zero_origin_mask=bind_zero_origin_mask,**parameters)
        results.append(result)
        rotation=result['trace'].get('fragment_rotation',{})
        actual=rotation.get('actual_deg',{}).get(str(fragment_id),[0,0,0])
        summaries.append(dict(case=case,parameters=parameters,actual_rotation_deg=actual,
            actual_translation_xyz=result['trace']['integer_shifts_xyz'].get(str(fragment_id)),
            fragments=result['metadata']['actual_fragments'],confidence=result['confidence'],
            bone_outside_body_voxels=int((result['bone']&~result['body_mask']).sum()),
            gray_label_shared_inverse_transform=True,
            minimum_tissue_jacobian=result['trace']['ct_reconstruction']['soft_tissue_motion']['minimum_backward_jacobian']))
    reference=results[0]['fragment'];q=np.argwhere(reference==fragment_id)
    if not len(q):raise ValueError('requested fragment ID absent in the reference partition')
    lower=np.maximum(q.min(0)-6,0);upper=np.minimum(q.max(0)+7,np.asarray(original.shape));y_index=int(np.median(q[:,1]))
    lo,hi=np.percentile(original,[1,99.5]);hi=max(hi,lo+1)
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19);heading=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    except OSError:font=ImageFont.load_default();heading=font
    width=390;canvas=Image.new('RGB',(width*4,1130),(17,23,32));draw=ImageDraw.Draw(canvas)
    draw.text((16,12),f'{case} | rotate fragment #{fragment_id} about its own physical centroid | all translations zero',font=heading,fill='white')
    for col,(result,summary,requested) in enumerate(zip(results,summaries,settings)):
        left=col*width
        draw.text((left+12,57),f'Request Y={requested:+g} deg',font=font,fill='white')
        draw.text((left+12,83),f"Actual Y={summary['actual_rotation_deg'][1]:+.2f} deg",font=font,fill='white')
        full=result['gray'][:,y_index,:]
        crop=full[lower[0]:upper[0],lower[2]:upper[2]]
        label=result['fragment'][lower[0]:upper[0],y_index,lower[2]:upper[2]]
        for row,array in enumerate((full,crop,crop)):
            g=(np.clip((array-lo)/(hi-lo),0,1)*255).astype('uint8');rgb=np.repeat(g[...,None],3,axis=2)
            if row==2:
                selected=label==fragment_id;rgb[selected]=(rgb[selected]*.5+np.array([235,124,205])*.5).astype('uint8')
            picture=Image.fromarray(rgb).transpose(Image.Transpose.ROTATE_90)
            scale=min((width-30)/picture.width,295/picture.height)
            picture=picture.resize((int(picture.width*scale),int(picture.height*scale)),Image.Resampling.BILINEAR)
            top=155+row*320
            draw.text((left+12,top-27),['CT | same slice and window','Fracture close-up',f'CT + fragment #{fragment_id} highlight'][row],font=font,fill=(185,200,215))
            canvas.paste(picture,(left+(width-picture.width)//2,top+(295-picture.height)//2))
    draw.text((16,1100),f'Seed={seed}; native-grid physical XYZ axes; rotations are bounded by the observed tissue envelope.',font=font,fill='white')
    stem=case.lower().replace(' ','_')+'_rotations'
    image=output/(stem+'.png');canvas.save(image)
    metrics=output/(stem+'.json');metrics.write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    return image,metrics


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ct',required=True);p.add_argument('--mask',required=True)
    p.add_argument('--output',required=True);p.add_argument('--case',default='Bone');p.add_argument('--seed',type=int,default=20261029)
    p.add_argument('--fragment-id',type=int,default=4);p.add_argument('--bind-zero-origin-mask',action='store_true')
    a=p.parse_args();print(render(a.ct,a.mask,a.output,case=a.case,seed=a.seed,fragment_id=a.fragment_id,bind_zero_origin_mask=a.bind_zero_origin_mask))
