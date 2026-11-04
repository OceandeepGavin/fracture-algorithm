"""Actual CT non-force clinical morphology gallery, original BDRD boundaries.

Requires optional Pillow/scikit-image only for this scientific surface renderer.
"""
import argparse,json
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from fracture_algorithm.morphology import simulate_morphology_files,MORPHOLOGIES
from fracture_algorithm import save_result

PRESETS=[
    ('transverse','横断型',dict(pattern='transverse',angle_deg=8)),
    ('oblique_short','斜形 · 40°',dict(pattern='oblique',angle_deg=40)),
    ('oblique_long','长斜形 · 65°',dict(pattern='oblique',angle_deg=65)),
    ('spiral','螺旋型',dict(pattern='spiral',angle_deg=55,twist_deg=170)),
    ('spiral_long','螺旋变体',dict(pattern='spiral',angle_deg=65,twist_deg=210)),
    ('wedge_intact','完整楔形',dict(pattern='wedge_intact')),
    ('wedge_fragmented','碎裂楔形 · 2块骨楔',dict(pattern='wedge_fragmented',local_fragments=2)),
    ('wedge_fragmented3','碎裂楔形 · 3块骨楔',dict(pattern='wedge_fragmented',local_fragments=3)),
    ('segmental_intact','完整分段型',dict(pattern='segmental_intact',segment_length_diameters=2.)),
    ('segmental_fragmented','碎裂分段型',dict(pattern='segmental_fragmented',segment_length_diameters=2.2,local_fragments=3)),
]


def font(size):
    try:return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
    except OSError:return ImageFont.load_default()


def mesh(mask):
    if not mask.any():return np.empty((0,3)),np.empty((0,3),int)
    field=ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)
    smooth=ndi.gaussian_filter(field,.55)
    if smooth.max()<=0:smooth=field
    v,f,_,_=marching_cubes(np.pad(smooth,1,constant_values=-1),0,allow_degenerate=False)
    return v-1,f


def project(v,yaw):
    x,y,z=v.T;u=x*np.cos(yaw)+y*np.sin(yaw);depth=-x*np.sin(yaw)+y*np.cos(yaw)
    return np.column_stack([u,z*np.cos(.08)-depth*np.sin(.08),depth*np.cos(.08)+z*np.sin(.08)])


def surface_image(meshes,width=400,height=690,yaw=.34,bounds=None):
    allp=np.concatenate([project(v,yaw)[:,:2] for v,_,_ in meshes]);lo,hi=(allp.min(0),allp.max(0)) if bounds is None else bounds
    span=hi-lo;center=(hi+lo)/2;scale=2;factor=min((width-25)/span[0],(height-25)/span[1])*scale
    canvas=Image.new('RGB',(width*scale,height*scale),(248,248,245));d=ImageDraw.Draw(canvas)
    xy=[];colors=[];depths=[]
    for vertices,faces,color in meshes:
        pp=project(vertices,yaw);tri=pp[faces]
        normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1),1e-20)[:,None]
        light=np.array([-.35,.55,1.]);light/=np.linalg.norm(light)
        bright=.48+.42*np.maximum(normals@light,0)+.10*np.abs(normals[:,2])
        rgb=np.clip(np.asarray(color)[None,:]*bright[:,None],0,255).astype(np.uint8)
        uv=tri[:,:,:2].copy();uv[:,:,0]=(uv[:,:,0]-center[0])*factor+width*scale/2;uv[:,:,1]=-(uv[:,:,1]-center[1])*factor+height*scale/2
        xy.extend(uv);colors.extend(rgb);depths.extend(tri[:,:,2].mean(1))
    for k in np.argsort(depths):d.polygon([tuple(p) for p in xy[k]],fill=tuple(map(int,colors[k])))
    return canvas.resize((width,height),Image.Resampling.LANCZOS)


def render_case(result,source_gray,source_bone,a,out,*,render_ct=True):
    before=result['source_fragment_id_before_crack'].copy();before[result['source_crack_mask']]=0
    center=np.argwhere(source_bone).mean(0)@a[:3,:3].T+a[:3,3]
    v,f=mesh(source_bone)
    if np.linalg.det(a[:3,:3])<0:f=f[:,::-1]
    original=[(v@a[:3,:3].T+a[:3,3]-center,f,(238,229,211))]
    palettes=[(71,198,119),(71,198,119),(255,155,193),(237,87,150),(255,186,213),(216,64,130),(246,120,179)]
    after=[];colored=[]
    for lab in np.unique(before[before>0]):
        v,f=mesh(before==lab)
        if np.linalg.det(a[:3,:3])<0:f=f[:,::-1]
        transforms=result['trace'].get('rigid_fragment_transforms',{})
        if str(lab) in transforms:
            M=np.array(transforms[str(lab)]['source_to_target_voxel']);v=v@M[:3,:3].T+M[:3,3]
        else:v=v+np.array(result['trace']['integer_shifts_xyz'][str(lab)])
        world=v@a[:3,:3].T+a[:3,3]-center
        after.append((world,f,palettes[(lab-1)%len(palettes)]));colored.append((world,f,palettes[(lab-1)%len(palettes)]))
    for yaw,name in [(.34,'bone'),(1.48,'bone_side')]:
        points=np.concatenate([project(v,yaw)[:,:2] for v,_,_ in original+after]);bounds=(points.min(0),points.max(0))
        surface_image(after,yaw=yaw,bounds=bounds).save(out/(name+'.png'))
        surface_image(colored,yaw=yaw,bounds=bounds).save(out/(name+'_labels.png'))
        if name=='bone':surface_image(original,yaw=yaw,bounds=bounds).save(out/'original.png')
    if render_ct:render_ct_pair(result,source_gray,source_bone,a,out)


def render_ct_pair(result,source_gray,source_bone,a,out):
    # Reorient only the display to physical RAS; native exports stay unchanged.
    orientation=nib.orientations.io_orientation(a)
    transform=nib.orientations.ornt_transform(orientation,nib.orientations.axcodes2ornt(('R','A','S')))
    orient=lambda data:nib.orientations.apply_orientation(data,transform)
    labels=orient(result['source_fragment_id_before_crack']);small=np.argwhere(labels>=3)
    bone=orient(source_bone)
    y=int(np.median(small[:,1])) if len(small) else int(np.median(np.argwhere(bone)[:,1]))
    ca=a@nib.orientations.inv_ornt_aff(transform,source_gray.shape)
    spacing=np.linalg.norm(ca[:3,:3],axis=0)
    row=Image.new('RGB',(800,690),(17,22,28));d=ImageDraw.Draw(row)
    for col,g in enumerate((orient(source_gray),orient(result['gray']))):
        sl=np.rot90((np.clip((g[:,y,:]-750)/2100,0,1)*255).astype('uint8'))
        pic=Image.fromarray(sl).convert('RGB')
        pic=pic.resize((pic.width,max(1,round(pic.height*spacing[2]/spacing[0]))),Image.Resampling.BILINEAR)
        factor=min(380/pic.width,630/pic.height)
        pic=pic.resize((int(pic.width*factor),int(pic.height*factor)),Image.Resampling.BILINEAR)
        row.paste(pic,(col*400+(400-pic.width)//2,45));d.text((col*400+15,10),['原 CT','模拟 CT'][col],font=font(21),fill='white')
    row.save(out/'ct_pair.png')


def main():
    p=argparse.ArgumentParser();p.add_argument('--ct',required=True);p.add_argument('--mask',required=True);p.add_argument('--output',required=True)
    p.add_argument('--bind-zero-origin-mask',action='store_true');p.add_argument('--motion-scale',type=float,default=1.)
    args=p.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    image=nib.load(args.ct);gray=image.get_fdata(dtype=np.float32);bone=nib.load(args.mask).get_fdata()>0
    summaries=[]
    for key,title,params in PRESETS:
        print('Generating '+key,flush=True)
        r=simulate_morphology_files(args.ct,args.mask,bind_zero_origin_mask=args.bind_zero_origin_mask,
            seed=20261029,motion_scale=args.motion_scale,**params)
        target=root/key;save_result(r,target);render_case(r,gray,bone,image.affine,target)
        trace=r['trace']['clinical_morphology'];summaries.append(dict(key=key,title=title,parameters=params,
            target=MORPHOLOGIES[params['pattern']],trace=trace,confidence=r['confidence'],
            actual_fragments=r['metadata']['actual_fragments'],actual_shifts=r['trace']['integer_shifts_xyz'],
            bone_outside_body=int((r['bone']&~r['body_mask']).sum())))
        print(json.dumps(dict(key=key,fragments=r['metadata']['actual_fragments'],features=trace['features'],components=trace['components'])),flush=True)
    (root/'summary.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False),encoding='utf-8')
    w=360;h=650;sheet=Image.new('RGB',(w*5,h*2),(248,248,245));d=ImageDraw.Draw(sheet)
    for k,s in enumerate(summaries):
        x=(k%5)*w;y=(k//5)*h
        d.text((x+12,y+10),s['title'],font=font(23),fill=(25,30,35))
        d.text((x+12,y+43),s['target']['ao_reference']+f' · {s["actual_fragments"]} 个骨块',font=font(17),fill=(75,80,85))
        pic=Image.open(root/s['key']/'bone_labels.png');pic.thumbnail((w,570));sheet.paste(pic,(x+(w-pic.width)//2,y+75))
    sheet.save(root/'morphology_overview.png')


if __name__=='__main__':main()
