"""Render explicit per-fragment controls using the current morphology API."""
import argparse,json
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image,ImageDraw
from fracture_algorithm import simulate_morphology_files,save_morphology_result
from clinical_gallery import render_case,font


def main():
    p=argparse.ArgumentParser();p.add_argument('--ct',required=True);p.add_argument('--mask',required=True)
    p.add_argument('--output',required=True);p.add_argument('--bind-zero-origin-mask',action='store_true');a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    image=nib.load(a.ct);gray=image.get_fdata(dtype=np.float32);bone=nib.load(a.mask).get_fdata()>0
    variants=[('aligned','原位',{},{}),('translated','仅平移3号块',{3:[-4,-2,0]},{}),
              ('rotated','仅旋转3号块',{}, {3:[0,12,0]}),
              ('combined','平移 + 旋转3号块',{3:[-4,-2,0]},{3:[0,12,0]})]
    summaries=[];images=[];partition=None
    for name,title,shifts,rotations in variants:
        r=simulate_morphology_files(a.ct,a.mask,bind_zero_origin_mask=a.bind_zero_origin_mask,
            pattern='wedge_fragmented',local_fragments=2,seed=20261029,
            opening_ratio=0,motion_scale=0,rotation_scale=0,max_translation_voxels=8,max_rotation_deg=15,
            fragment_shifts_xyz=shifts,fragment_rotations_deg=rotations)
        before=r['source_fragment_id_before_crack']
        if partition is None:partition=before.copy()
        else:np.testing.assert_array_equal(before,partition)
        actual_shifts=r['trace']['integer_shifts_xyz']
        actual_rotations=r['trace'].get('fragment_rotation',{}).get('actual_deg',{})
        for lab in set(actual_shifts)-{'3'}:
            assert not np.any(actual_shifts[lab])
            assert not np.any(actual_rotations.get(lab,[0,0,0]))
        out=save_morphology_result(r,root/name);render_case(r,gray,bone,image.affine,out,render_ct=False)
        images.append(Image.open(out/'bone_labels.png').convert('RGB'))
        summaries.append(dict(name=name,title=title,selected_fragment_id=3,
            requested_shift_xyz=shifts.get(3,[0,0,0]),requested_rotation_deg=rotations.get(3,[0,0,0]),
            actual_shift_xyz=actual_shifts['3'],actual_rotation_deg=actual_rotations.get('3',[0,0,0]),
            other_fragments_stationary=True,same_source_partition=True))
        print(json.dumps(summaries[-1],ensure_ascii=True),flush=True)
    # All panels share one crop and view, preserving relative movement.
    pink=[]
    for im in images:
        rgb=np.array(im).astype(float);pink.append((rgb[:,:,0]>1.3*rgb[:,:,1])&(rgb[:,:,0]>rgb[:,:,2]*1.1))
    yy,xx=np.where(np.logical_or.reduce(pink));box=(max(0,int(xx.min())-48),max(0,int(yy.min())-68),min(400,int(xx.max())+49),min(690,int(yy.max())+69))
    sheet=Image.new('RGB',(1200,850),(248,248,245));d=ImageDraw.Draw(sheet)
    d.text((20,12),'指定骨块的平移与旋转',font=font(29),fill='#173448')
    d.text((20,52),Path(a.ct).parent.name+' | 选中浅粉色3号骨块，其余骨块保持原位',font=font(19),fill='#526978')
    for i,(im,s) in enumerate(zip(images,summaries)):
        x=i*300;d.text((x+18,96),s['title'],font=font(23),fill='#173448')
        d.text((x+18,130),'位移 '+str(s['actual_shift_xyz'])+' 体素',font=font(17),fill='#526978')
        angles=[round(float(v),1) for v in s['actual_rotation_deg']]
        d.text((x+18,157),'旋转 '+str(angles)+'°',font=font(17),fill='#526978')
        full=im.copy();full.thumbnail((280,380));sheet.paste(full,(x+(300-full.width)//2,190))
        zoom=im.crop(box);zoom.thumbnail((280,240));sheet.paste(zoom,(x+(300-zoom.width)//2,596+(240-zoom.height)//2))
        d.text((x+18,574),'断口局部',font=font(17),fill='#526978')
    sheet.save(root/'fragment_controls.png')
    (root/'fragment_controls.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
