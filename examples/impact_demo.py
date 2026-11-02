"""Reproducible dynamic impact of a synthetic CT bone/tissue phantom.

python examples/impact_demo.py --output demo_results/impact --speeds 2 5 8
Only figure rendering needs Pillow. All mechanics are NumPy/SciPy.
The phantom and supplied material parameters are illustrative, not patient data.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from fracture_algorithm.impact import (Material,DensityMaterial,SphereImpactor,
    ImpactConfig,model_from_ct,simulate_impact,save_impact_result,render_impact_ct)


def phantom():
    shape=(13,13,25); spacing=.0025
    q=np.indices(shape); x=(q[0]-6)*spacing; y=(q[1]-6)*spacing
    z=(q[2]-12)*spacing; r=np.sqrt(x*x+y*y)
    body=(r<=.0126)&(np.abs(z)<=.028)
    bone=(r>=.0035)&(r<=.0076)&(np.abs(z)<=.0255)
    # Explicit known phantom HU: air=-1000, soft tissue~40, cortical bone~1000.
    gray=np.full(shape,-1000.); gray[body]=40+8*np.cos(z[body]*180)
    gray[bone]=1000+180*(x[bone]/.0076)+70*np.sin(z[bone]*150)
    affine=np.diag([spacing,spacing,spacing,1.]); affine[:3,3]=[-.015,-.015,-.03]
    # Supports at both ends constrain all axes; impact is on the lateral skin.
    fixed=body&(np.abs(z)>=.023)
    calibration=DensityMaterial(.001,0.,6e9,2.,1800,.012,poisson=.3)
    soft=Material(young_pa=2e5,poisson=.45,mass_density_kg_m3=1000,
                  critical_stretch=.6,bond_viscosity_pa_s=0.)
    model=model_from_ct(gray,bone,body,affine,header_unit_to_m=1.,
        bone_material=calibration,tissue_material=soft,stride=1,
        horizon_ratio=2.01,fixed_mask=fixed)
    return model,gray,bone


def figure(model,gray,results,speeds,output,mass=.1):
    from PIL import Image,ImageDraw,ImageFont
    width=360; rows=3; canvas=Image.new('RGB',(width*(len(results)+1),950),(17,22,30))
    d=ImageDraw.Draw(canvas)
    try: font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17); title=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',23)
    except OSError: font=title=ImageFont.load_default()
    d.text((16,10),'Dynamic impact | bone + surrounding tissue | synthetic CT phantom',font=title,fill='white')
    d.text((16,43),f'Mass {mass:g} kg | sphere R=6 mm | fixed ends | same material and contact parameters',font=font,fill=(185,200,220))
    palettes=np.array([[235,208,148],[105,199,226],[236,130,162],[176,144,230],[153,211,137],[237,158,92]])
    arrays=[dict(gray=gray,bone=model.ct_info['source_kind']==1,fragment=np.zeros_like(gray,int),damage=np.zeros_like(gray))]
    arrays.extend(render_impact_ct(model,r,air_gray=-1000) for r in results)
    for col,ct in enumerate(arrays):
        left=col*width; label='Original CT' if col==0 else f'v={speeds[col-1]:g} m/s | E={.5*mass*speeds[col-1]**2:g} J'
        d.text((left+10,80),label,font=font,fill='white')
        if col:
            r=results[col-1]; counts=np.bincount(r['fragment_ids']); substantial=int((counts[1:]>=3).sum())
            d.text((left+10,108),f"Broken bonds: {r['broken_bonds']} | fragments*: {substantial}",font=font,fill=(185,200,220))
        for row in range(rows):
            cut=ct['gray'][:,6,:] if row<2 else ct['gray'][:,:,12]
            rgb=np.repeat((np.clip((cut+200)/1600,0,1)*255).astype('uint8')[...,None],3,axis=2)
            if row==1 and col:
                ids=ct['fragment'][:,6,:]; inside=ids>0
                rgb[inside]=(rgb[inside]*.35+palettes[(ids[inside]-1)%len(palettes)]*.65).astype('uint8')
            image=Image.fromarray(rgb).transpose(Image.Transpose.ROTATE_90)
            factor=min((width-24)/image.width,230/image.height)
            image=image.resize((round(image.width*factor),round(image.height*factor)),Image.Resampling.NEAREST)
            top=165+row*255
            d.text((left+10,top-25),['Transported CT | coronal','Bone fragment IDs | coronal','Transported CT | axial'][row],font=font,fill=(185,200,220))
            canvas.paste(image,(left+(width-image.width)//2,top))
    d.text((16,930),'*Components with >=3 bone points; all smaller components remain in saved output. No preset crack count.',font=font,fill=(185,200,220))
    canvas.save(output/'impact_parameters.png')

    chart=Image.new('RGB',(1100,700),'white'); d=ImageDraw.Draw(chart)
    d.text((30,15),'Computed contact force and energy balance',font=title,fill='black')
    colors=[(35,100,200),(220,100,35),(110,150,65),(170,60,150)]
    for panel,key in enumerate(('force','energy')):
        left=75+panel*530; top=95; w=440; h=470
        d.line([(left,top),(left,top+h),(left+w,top+h)],fill='black',width=2)
        values=[]
        for r in results:
            hh=r['history']; values.append(np.linalg.norm(hh['contact_force_n'][:,0,:],axis=1) if key=='force' else hh['total_accounted_j'])
        ymax=max(float(np.max(v)) for v in values)*1.05 or 1.
        xmax=max(r['history']['time_s'][-1] for r in results)*1000
        for i,(r,value) in enumerate(zip(results,values)):
            t=r['history']['time_s']*1000
            points=list(zip(left+t/xmax*w,top+h-value/ymax*h))
            if len(points)>1:d.line(points,fill=colors[i%len(colors)],width=2)
            d.text((left,590+24*i),f'{speeds[i]:g} m/s  | energy residual {r["diagnostics"]["relative_energy_residual"]:.2%}',font=font,fill=colors[i%len(colors)])
        d.text((left,65),'Contact force [N]' if key=='force' else 'K + U + contact + dissipated [J]',font=font,fill='black')
        d.text((left,top+h+7),f'0                    time [ms]                    {xmax:g}',font=font,fill='black')
        d.text((left-65,top),f'{ymax:.2g}',font=font,fill='black')
    chart.save(output/'impact_force_energy.png')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--speeds',type=float,nargs='+',default=[2,5,8])
    parser.add_argument('--duration-ms',type=float,default=1.6);parser.add_argument('--dt-scale',type=float,default=.3)
    parser.add_argument('--contact-stiffness',type=float,default=2e8)
    parser.add_argument('--mass-kg',type=float,default=.1)
    args=parser.parse_args(); root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    model,gray,bone=phantom(); results=[]; metrics=[]
    print(json.dumps(dict(points=len(model.mass),bonds=len(model.i))),flush=True)
    for speed in args.speeds:
        impactor=SphereImpactor(args.mass_kg,.006,[-.020,.0,.0],[speed,0,0],args.contact_stiffness)
        start=time.time()
        r=simulate_impact(model,[impactor],ImpactConfig(duration_s=args.duration_ms*.001,
            dt_scale=args.dt_scale,record_every=100,interface_critical_stretch=.25))
        save_impact_result(model,r,root/f'v{speed:g}',air_gray=-1000)
        result=dict(speed_m_s=speed,elapsed_s=time.time()-start,**r['diagnostics'])
        metrics.append(result);results.append(r);print(json.dumps(result),flush=True)
    (root/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    figure(model,gray,results,args.speeds,root,args.mass_kg)


if __name__=='__main__': main()
