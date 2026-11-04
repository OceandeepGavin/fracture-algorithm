"""Compact scientific gallery from existing rendered CT and bone results."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

CASES=[
    ('F_100_1','oblique','股骨 / 斜形'),
    ('F_101_1','spiral','股骨 / 螺旋'),
    ('F_110_1','wedge_fragmented','股骨 / 碎裂楔形'),
    ('F_T_103_1','wedge_intact','胫骨 / 完整楔形'),
    ('F_T_104_2','segmental_fragmented','胫骨 / 碎裂节段'),
    ('F_T_138_1','segmental_intact','胫骨 / 完整节段'),
]
FONT='C:/Windows/Fonts/msyh.ttc'
def font(n):return ImageFont.truetype(FONT,n)
def fit(canvas,pic,box):
    x,y,w,h=box;im=pic.copy();im.thumbnail((w,h),Image.Resampling.LANCZOS)
    canvas.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def bounds(mask,pad=6):
    y,x=np.where(mask)
    return max(0,int(x.min())-pad),max(0,int(y.min())-pad),min(mask.shape[1],int(x.max())+pad+1),min(mask.shape[0],int(y.max())+pad+1)
def main():
    p=argparse.ArgumentParser();p.add_argument('--results-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.results_root);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    card_w,card_h=608,424;header=76
    sheet=Image.new('RGB',(card_w*2,header+card_h*3),(248,248,245));d=ImageDraw.Draw(sheet)
    d.text((20,8),'骨折模拟结果 | 股骨与胫骨',font=font(31),fill='#173448')
    d.text((20,48),'同一病例依次展示：原骨 / 模拟骨 / 原 CT / 模拟 CT',font=font(20),fill='#526978')
    provenance=[]
    for i,(case,pattern,label) in enumerate(CASES):
        folder=root/case/pattern;info=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        x=(i%2)*card_w;y=header+(i//2)*card_h
        d.rounded_rectangle((x+5,y+3,x+card_w-5,y+card_h-4),radius=8,outline='#d4dfe3',width=2)
        d.text((x+15,y+12),case+'  '+label,font=font(23),fill='#173448')
        source=Image.open(folder/'original.png').convert('RGB');after=Image.open(folder/'bone_labels.png').convert('RGB')
        bg=np.array([248,248,245]);union=(np.max(np.abs(np.array(source).astype(int)-bg),axis=2)>15)|(np.max(np.abs(np.array(after).astype(int)-bg),axis=2)>15)
        box=bounds(union);source=source.crop(box);after=after.crop(box)
        pair=Image.open(folder/'ct_pair.png').convert('RGB');halves=[pair.crop((j*400,45,(j+1)*400,690)) for j in range(2)]
        bg=np.array([17,22,28]);union=np.any(np.array(halves[0])!=bg,axis=2)|np.any(np.array(halves[1])!=bg,axis=2)
        box=bounds(union,2);halves=[im.crop(box) for im in halves]
        for offset,width,title,im in [(12,120,'原骨',source),(140,120,'模拟骨',after),(268,160,'原 CT',halves[0]),(436,160,'模拟 CT',halves[1])]:
            d.text((x+offset+5,y+48),title,font=font(18),fill='#526978');fit(sheet,im,(x+offset,y+78,width,card_h-92))
        provenance.append(dict(case=case,pattern=pattern,actual_fragments=info['metadata']['actual_fragments'],image_reconstruction=info['trace']['ct_reconstruction']['method'],source='existing generated result; identical crop for each paired view'))
    sheet.save(out)
    out.with_suffix('.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print(out)

if __name__=='__main__':main()
