"""Display actual saved CT, binary bone and fragment labels on one native slice."""
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image,ImageDraw
from clinical_gallery import font


def main():
    p=argparse.ArgumentParser();p.add_argument('--result',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    with np.load(a.result) as z:gray=z['gray'];bone=z['bone'];labels=z['fragment'];affine=z['affine']
    np.testing.assert_array_equal(bone,labels>0)
    transform=nib.orientations.ornt_transform(nib.orientations.io_orientation(affine),nib.orientations.axcodes2ornt(('R','A','S')))
    orient=lambda data:nib.orientations.apply_orientation(data,transform)
    small=np.argwhere(orient(labels)>=3);y=int(np.median(small[:,1])) if len(small) else int(np.median(np.argwhere(orient(bone))[:,1]))
    g=np.rot90(orient(gray)[:,y,:]);m=np.rot90(orient(bone)[:,y,:]);ids=np.rot90(orient(labels)[:,y,:])
    image=np.repeat((np.clip((g-750)/2100,0,1)*255).astype(np.uint8)[...,None],3,axis=2)
    palette=np.array([[0,0,0],[71,198,119],[71,198,119],[255,155,193],[237,87,150],[255,186,213],[216,64,130],[246,120,179]],np.uint8)
    colors=palette[np.minimum(ids,len(palette)-1)]
    binary=np.repeat((m.astype(np.uint8)*255)[...,None],3,axis=2)
    overlay=image.copy();overlay[m]=(.45*image[m]+.55*colors[m]).astype(np.uint8)
    a2=affine@nib.orientations.inv_ornt_aff(transform,gray.shape);spacing=np.linalg.norm(a2[:3,:3],axis=0)
    width=round(g.shape[1]*550/(g.shape[0]*spacing[2]/spacing[0]))
    canvas=Image.new('RGB',(1040,720),(248,248,245));d=ImageDraw.Draw(canvas)
    d.text((18,10),'分割输出 | 同一层面',font=font(29),fill='#173448')
    titles=['模拟 CT','骨骼 mask','骨块 ID mask','CT 与骨块叠加']
    for i,(data,title) in enumerate(zip([image,binary,colors,overlay],titles)):
        x=i*260;d.text((x+15,66),title,font=font(22),fill='#173448')
        pic=Image.fromarray(data).resize((width,550),Image.Resampling.BILINEAR if i in (0,3) else Image.Resampling.NEAREST)
        canvas.paste(pic,(x+(260-width)//2,110))
    d.text((18,681),'骨块标签：0 为背景；1、2 为主骨段；3 起为局部骨块。',font=font(19),fill='#526978')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out);print(out)


if __name__=='__main__':main()
