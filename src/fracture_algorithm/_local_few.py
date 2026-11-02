"""Original local-few partition and integer opening, exposed independently."""
import numpy as np
from ._engine import original_cells, displace_native, SimulationRejected
from ._local_merge import merge_fragments


def generate_local_few(gray,bone,affine,original,*,seed,opening_ratio,motion_scale=1.,max_translation_voxels=6.,fragment_shifts_xyz=None,
                       fragment_rotations_deg=None,rotation_centers_xyz=None,max_rotation_deg=15.):
    fine,legacy=original_cells(gray,bone,affine,original,seed,.1)
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    try:
        labels,merge=merge_fragments(fine.transpose(2,1,0),bone.transpose(2,1,0),spacing)
    except (ValueError,AssertionError) as error:
        raise SimulationRejected(str(error)) from error
    labels=labels.transpose(2,1,0)
    # Retain a narrow crack only where original watershed zero-lines meet a
    # retained coarse interface. Internal lines of merged cells are restored.
    boundary=np.zeros(labels.shape,bool)
    for axis in range(3):
        low=[slice(None)]*3;high=low.copy();low[axis]=slice(None,-1);high[axis]=slice(1,None)
        a=labels[tuple(low)];b=labels[tuple(high)];different=(a>0)&(b>0)&(a!=b)
        boundary[tuple(low)]|=different;boundary[tuple(high)]|=different
    crack=(fine==0)&boundary&bone
    before_crack=labels.copy();labels[crack]=0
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
    from ._anatomical_motion import infer_body,constrain_shifts
    body,body_audit=infer_body(gray,bone)
    shifts={k:np.rint(v*motion_scale).astype(int) for k,v in shifts.items()}
    manual={} if fragment_shifts_xyz is None else {int(k):np.asarray(v) for k,v in fragment_shifts_xyz.items()}
    if set(manual)-set(shifts):raise ValueError('manual shift refers to an absent fragment ID')
    shifts.update(manual)
    locked=set(manual) | (set(shifts) if motion_scale==0 else set())
    shifts,motion_audit=constrain_shifts(labels,shifts,body,spacing,max_translation_voxels=max_translation_voxels,locked_ids=locked)
    motion_audit.update(motion_scale=float(motion_scale),manual_override=bool(manual))
    result=displace_native(gray,labels,affine,shifts)
    pad=np.asarray(result['trace']['padding_xyz']);shape=result['gray'].shape
    box=tuple(slice(int(p),int(p+n)) for p,n in zip(pad,gray.shape))
    for key,value in list(result.items()):
        if isinstance(value,np.ndarray) and value.shape==shape:result[key]=value[box].copy()
    result['affine']=np.asarray(affine).copy()
    rotations={} if fragment_rotations_deg is None else {int(k):np.asarray(v,float) for k,v in fragment_rotations_deg.items()}
    pivots={} if rotation_centers_xyz is None else {int(k):np.asarray(v,float) for k,v in rotation_centers_xyz.items()}
    if (set(rotations)|set(pivots))-set(shifts):raise ValueError('rotation refers to an absent fragment ID')
    if any(np.any(v) for v in rotations.values()) and max_rotation_deg>0:
        from ._rigid_motion import rotate_fragments
        result=rotate_fragments(gray,labels,affine,shifts,body,rotations,
            centers_xyz=pivots,max_rotation_deg=max_rotation_deg)
        motion_audit['actual_shifts_xyz']=result['trace']['integer_shifts_xyz']
    elif fragment_rotations_deg is not None:
        result['trace']['fragment_rotation']=dict(requested_deg={str(k):v.tolist() for k,v in rotations.items()},
            actual_deg={str(k):[0.,0.,0.] for k in shifts},max_rotation_deg=float(max_rotation_deg),
            center_rule='fragment centroid unless explicit rotation_centers_xyz provided',
            explicit_centers_xyz={str(k):v.tolist() for k,v in pivots.items()})
    result['body_mask']=body
    result['source_fragment_id_before_crack']=before_crack
    result['source_crack_mask']=crack
    result['trace'].update(padding_xyz=[0,0,0],body_envelope=body_audit,anatomical_motion=motion_audit)
    result['trace'].update(legacy)
    result['trace'].update(recipe=6,seed=int(seed),generator='original_bdrd_local_few',merge=merge,
        opening_ratio=float(opening_ratio),equivalent_shaft_diameter_header_units=diameter,
        source_bone_voxels=int(bone.sum()),cut_interface_voxels=int(crack.sum()),
        crack_rule='original watershed zero-lines on retained fragment interfaces only')
    return result
