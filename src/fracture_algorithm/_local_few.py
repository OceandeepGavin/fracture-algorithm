"""Original local-few partition and integer opening, exposed independently."""
import numpy as np
from ._engine import original_cells, displace_native, SimulationRejected
from ._local_merge import merge_fragments


def generate_local_few(gray,bone,affine,original,*,seed,opening_ratio):
    fine,legacy=original_cells(gray,bone,affine,original,seed,.1)
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    try:
        labels,merge=merge_fragments(fine.transpose(2,1,0),bone.transpose(2,1,0),spacing)
    except (ValueError,AssertionError) as error:
        raise SimulationRejected(str(error)) from error
    labels=labels.transpose(2,1,0)
    area=bone.sum((0,1));middle=area[int(len(area)*.35):int(len(area)*.65)]
    diameter=2*np.sqrt(float(np.median(middle))*np.prod(spacing[:2])/np.pi)
    ids=sorted(np.unique(labels[labels>=3]).tolist())
    center=np.mean([np.argwhere(labels==k).mean(0) for k in ids],axis=0)
    shifts={1:np.rint([0,0,-2*opening_ratio*diameter/spacing[2]]).astype(int),
            2:np.rint([0,0,2*opening_ratio*diameter/spacing[2]]).astype(int)}
    for rank,label in enumerate(ids):
        c=np.argwhere(labels==label).mean(0)
        radial=np.array([c[0]-center[0],c[1]-center[1],0.])*spacing
        if np.linalg.norm(radial)<.1:
            angle=2*np.pi*rank/len(ids);radial=np.array([np.cos(angle),np.sin(angle),0.])
        radial/=np.linalg.norm(radial)
        along=2*rank/max(1,len(ids)-1)-1
        shifts[int(label)]=np.rint(opening_ratio*diameter*(radial+np.array([0,0,along]))/spacing).astype(int)
    result=displace_native(gray,labels,affine,shifts)
    result['trace'].update(legacy)
    result['trace'].update(recipe=6,seed=int(seed),generator='original_bdrd_local_few',merge=merge,
        opening_ratio=float(opening_ratio),equivalent_shaft_diameter_header_units=diameter)
    return result
