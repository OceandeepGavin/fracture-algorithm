"""Bounded rigid fragment motion and skin-anchored surrounding-tissue motion."""
import numpy as np
from scipy import ndimage as ndi


def infer_body(ct,bone):
    lo=float(np.percentile(ct,1));soft=float(np.median(ct[~bone]))
    threshold=lo+.3*max(soft-lo,1e-6)
    body=ct>threshold
    body=np.stack([ndi.binary_fill_holes(body[:,:,z]) for z in range(body.shape[2])],axis=2)
    body|=bone
    return body,dict(method='low_background_threshold_axial_hole_fill',threshold=threshold,
                     semantics='inferred tissue envelope, not reviewed skin segmentation')


def constrain_shifts(labels,desired,body,spacing,*,max_translation_voxels=6.,locked_ids=()):
    shape=np.asarray(labels.shape);labs=sorted(np.unique(labels[labels>0]).tolist())
    points={k:np.argwhere(labels==k) for k in labs}
    spacing=np.asarray(spacing);limit=float(max_translation_voxels)
    locked_ids=set(locked_ids)
    candidates={};current={k:np.zeros(3,int) for k in labs}
    occupancy=(labels>0).astype(np.int16)
    offsets=[np.zeros(3,int)]+[np.eye(3,dtype=int)[axis]*sign for axis in range(3) for sign in (-1,1)]
    for k in labs:
        want=np.array(desired[k],float,copy=True)
        want*=min(1.,limit/max(float(np.linalg.norm(want)),1e-9))
        choices={tuple(np.zeros(3,int))}
        for factor in (1.,.75,.5,.25,0.):
            for offset in offsets:
                v=np.rint(want*factor).astype(int)+offset
                if np.linalg.norm(v)>limit+1e-7:continue
                q=points[k]+v
                if np.any(q<0) or np.any(q>=shape):continue
                if body[tuple(q.T)].all():choices.add(tuple(v))
        candidates[k]=[np.asarray(v,int) for v in sorted(choices)]
        if k in locked_ids:
            candidates[k]=[min(candidates[k],key=lambda v:float(np.sum((v-np.asarray(desired[k]))**2)))]
    occupancy[:]=0
    for k in labs:
        current[k]=min(candidates[k],key=lambda v:float(np.sum((v-np.asarray(desired[k]))**2))).copy()
        q=points[k]+current[k];occupancy[tuple(q.T)]+=1
    rounds=0
    for turn in range(6):
        changed=False;rounds=turn+1
        for k in labs:
            q=points[k]+current[k];occupancy[tuple(q.T)]-=1
            distance=ndi.distance_transform_cdt(occupancy==0,metric='chessboard')
            best=None
            for v in candidates[k]:
                q=points[k]+v;neighbor=distance[tuple(q.T)]
                score=(1000.*np.count_nonzero(neighbor==0)+np.count_nonzero(neighbor==1)
                       +.01*np.sum((v-np.asarray(desired[k]))**2))
                if best is None or score<best[0]:best=(score,v)
            v=best[1];changed|=not np.array_equal(v,current[k]);current[k]=v.copy()
            q=points[k]+v;occupancy[tuple(q.T)]+=1
        if not changed:break
    return current,dict(method='native_fov_and_tissue_envelope_bounded_rigid_motion',
        maximum_translation_voxels=limit,maximum_translation_header_units=limit*float(spacing.max()),coordinate_descent_rounds=rounds,
        manually_controlled_ids=sorted(locked_ids),
        requested_shifts_xyz={str(k):np.asarray(desired[k]).tolist() for k in labs},
        actual_shifts_xyz={str(k):current[k].tolist() for k in labs},bone_outside_body_voxels=0)


def warp_tissue(tissue,ids,shifts,body,spacing,*,rigid_transforms=None):
    numerator=np.zeros(tissue.shape+(3,),np.float32);weight=np.zeros(tissue.shape,np.float32)
    grid=np.moveaxis(np.indices(tissue.shape,dtype=np.float32),0,-1) if rigid_transforms else None
    for label,shift in shifts.items():
        w=ndi.gaussian_filter((ids==int(label)).astype(np.float32),sigma=2.5)
        weight+=w
        if rigid_transforms:
            inverse=np.asarray(rigid_transforms[str(label)]['target_to_source_voxel'],np.float32)
            displacement=grid-(np.einsum('...j,ij->...i',grid,inverse[:3,:3])+inverse[:3,3])
        else:displacement=np.asarray(shift,np.float32)
        numerator+=w[...,None]*displacement
    field=numerator/np.maximum(weight[...,None],1e-8)
    skin=np.maximum(0.,ndi.distance_transform_edt(body,sampling=spacing)-float(np.min(spacing)))
    taper=np.clip(skin/(3*float(np.mean(spacing))),0,1)
    far=ndi.distance_transform_edt(ids==0,sampling=spacing)
    field*=taper[...,None]*np.exp(-far[...,None]/(3*float(np.mean(spacing))))
    field[~body]=0
    minimum=1.
    for _ in range(8):
        jacobian=np.zeros(tissue.shape+(3,3),np.float32)
        for i in range(3):
            for j,gradient in enumerate(np.gradient(field[...,i])):
                jacobian[...,i,j]=(1. if i==j else 0.)-gradient
        minimum=float(np.linalg.det(jacobian)[body].min()) if body.any() else 1.
        if minimum>.2:break
        field*=.5
    coordinates=np.indices(tissue.shape,dtype=np.float32)-np.moveaxis(field,-1,0)
    moved=ndi.map_coordinates(tissue,coordinates,order=1,mode='nearest')
    return moved,field,dict(method='smooth_fragment_weighted_motion_skin_anchored',
        minimum_backward_jacobian=minimum,maximum_displacement_voxels=float(np.linalg.norm(field,axis=-1).max()))
