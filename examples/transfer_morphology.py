"""Reproduce non-force transfer trials from an explicit folder of paired NIfTI.

Each immediate child is a source case containing data_crop.nii/label_new.nii.
All source folders are used, without visual selection or retrying seeds.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from PIL import Image,ImageDraw
from fracture_algorithm import simulate_morphology_files,simulate_morphology,save_morphology_result
from clinical_gallery import render_case,font

PATTERNS=[
    ('transverse',dict(pattern='transverse',angle_deg=8)),
    ('oblique',dict(pattern='oblique',angle_deg=55)),
    ('spiral',dict(pattern='spiral',angle_deg=55,twist_deg=170)),
    ('wedge_intact',dict(pattern='wedge_intact')),
    ('wedge_fragmented',dict(pattern='wedge_fragmented',local_fragments=2)),
    ('segmental_intact',dict(pattern='segmental_intact',segment_length_diameters=2.)),
    ('segmental_fragmented',dict(pattern='segmental_fragmented',segment_length_diameters=2.2,local_fragments=3)),
]


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def record(r,case,pattern,source,params,category='real_source'):
    return dict(case=case,pattern=pattern,category=category,source=source,parameters=params,
        shape=list(r['gray'].shape),affine=r['affine'].tolist(),
        finite_ct=bool(np.isfinite(r['gray']).all()),
        actual_fragments=r['metadata']['actual_fragments'],confidence=r['confidence'],
        morphology=r['trace']['clinical_morphology'],qc=r['qc'],
        body_outside=int((r['bone']&~r['body_mask']).sum()),mechanics_used=r['metadata']['mechanics_used'],
        actual_shifts=r['trace']['integer_shifts_xyz'],
        actual_rotations=r['trace'].get('fragment_rotation',{}).get('actual_deg',{}),
        motion_parameters=r['trace']['morphology_motion_parameters'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--sources',required=True);p.add_argument('--output',required=True)
    p.add_argument('--bind-zero-origin-mask',action='store_true')
    p.add_argument('--motion-scale',type=float,default=1.)
    p.add_argument('--rotation-scale',type=float,default=1.)
    args=p.parse_args()
    source_root=Path(args.sources);root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    cases=sorted(d for d in source_root.iterdir() if (d/'data_crop.nii').is_file() and (d/'label_new.nii').is_file())
    if not cases:raise ValueError('no paired sources')
    rows=[]
    for case in cases:
        ct=case/'data_crop.nii';mask=case/'label_new.nii';image=nib.load(ct)
        gray=image.get_fdata(dtype=np.float32);bone=nib.load(mask).get_fdata()>0
        source=dict(case=case.name,ct_sha256=digest(ct),mask_sha256=digest(mask),shape=list(gray.shape),
            spacing=list(map(float,image.header.get_zooms())),gray_percentiles=np.percentile(gray[bone],[2,50,98]).tolist(),
            scope='distinct source file; independent donor identity not verified')
        for name,params in PATTERNS:
            print('Generating '+case.name+'/'+name,flush=True)
            r=simulate_morphology_files(ct,mask,bind_zero_origin_mask=args.bind_zero_origin_mask,
                seed=20261029,motion_scale=args.motion_scale,rotation_scale=args.rotation_scale,**params)
            out=save_morphology_result(r,root/case.name/name);render_case(r,gray,bone,image.affine,out)
            rows.append(record(r,case.name,name,source,params))
            (root/'transfer_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    # Separate stress trials on one source, not additional patients or scans.
    first=cases[0];image=nib.load(first/'data_crop.nii');g=image.get_fdata(dtype=np.float32)
    b=nib.load(first/'label_new.nii').get_fdata()>0;a=image.affine
    shape=np.array(g.shape);new_shape=np.array([80,80,160]);factors=new_shape/shape
    resampled=ndi.zoom(g,factors,order=1,prefilter=False)
    mask_resampled=ndi.zoom(b.astype(np.uint8),factors,order=0,prefilter=False)>0
    mapping=np.eye(4);mapping[:3,:3]=np.diag((shape-1)/(new_shape-1))
    perm=np.eye(4);perm[:3,:3]=np.eye(3)[:,[2,1,0]]
    variants=[('resampled_80x80x160',resampled,mask_resampled,a@mapping),
              ('reoriented_ZYX',g.transpose(2,1,0),b.transpose(2,1,0),a@perm)]
    for name,gray,bone,affine in variants:
        for pattern in ('wedge_intact','spiral'):
            params=dict(PATTERNS[[p[0] for p in PATTERNS].index(pattern)][1])
            print('Stress '+name+'/'+pattern,flush=True)
            r=simulate_morphology(gray,bone,affine,seed=20261029,motion_scale=args.motion_scale,rotation_scale=args.rotation_scale,**params)
            out=save_morphology_result(r,root/'stress'/name/pattern);render_case(r,gray,bone,affine,out)
            rows.append(record(r,first.name,pattern,dict(derived_from=first.name,operation=name),params,'resampling_stress'))
    (root/'transfer_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    # Native image pair for every source, with original + fragmented-wedge bone.
    sheet=Image.new('RGB',(1400,460*len(cases)),(248,248,245));draw=ImageDraw.Draw(sheet)
    for row,case in enumerate(cases):
        y=row*460;target=root/case.name/'wedge_fragmented'
        draw.text((20,y+8),case.name+' | 碎裂楔形 / 同一参数',font=font(26),fill='#173448')
        for x,label,name in [(15,'原始骨骼','original.png'),(270,'模拟骨骼','bone_labels.png')]:
            draw.text((x,y+44),label,font=font(19),fill='#334c60')
            im=Image.open(target/name);im.thumbnail((240,375));sheet.paste(im,(x,y+78))
        im=Image.open(target/'ct_pair.png');im.thumbnail((800,380));sheet.paste(im,(580,y+70))
    sheet.save(root/'transfer_overview.png')
    print(json.dumps(dict(real_results=sum(r['category']=='real_source' for r in rows),stress_results=sum(r['category']!='real_source' for r in rows)),ensure_ascii=False))


if __name__=='__main__':main()
