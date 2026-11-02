"""Per-fragment physical rigid transforms on the native voxel grid."""
import numpy as np
from scipy import ndimage as ndi
from ._engine import _cross_contacts


def rigid_matrix(center_xyz,angles_deg,shift_xyz,spacing):
    """Extrinsic XYZ: Rz @ Ry @ Rx, in physical axes of the input CT grid."""
    if not np.any(angles_deg):
        matrix=np.eye(4);matrix[:3,3]=shift_xyz
        return matrix
    x,y,z=np.deg2rad(angles_deg);cx,sx=np.cos(x),np.sin(x);cy,sy=np.cos(y),np.sin(y);cz,sz=np.cos(z),np.sin(z)
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    spacing=np.asarray(spacing,float);center=np.asarray(center_xyz,float)
    linear=np.diag(1/spacing)@(rz@ry@rx)@np.diag(spacing)
    matrix=np.eye(4);matrix[:3,:3]=linear
    matrix[:3,3]=center+np.asarray(shift_xyz)-linear@center
    return matrix


def rotate_fragments(gray,labels,affine,shifts,body,rotations_deg,*,centers_xyz=None,max_rotation_deg=15.):
    labels=np.asarray(labels,np.int32);gray=np.asarray(gray,np.float32);a=np.asarray(affine,float)
    spacing=np.linalg.norm(a[:3,:3],axis=0);shape=np.asarray(labels.shape)
    rotations={int(k):np.asarray(v,float) for k,v in rotations_deg.items()}
    centers={} if centers_xyz is None else {int(k):np.asarray(v,float) for k,v in centers_xyz.items()}
    labs=sorted(np.unique(labels[labels>0]).tolist())
    if (set(rotations)|set(centers))-set(labs):raise ValueError('rotation refers to an absent fragment ID')
    output=gray.copy();ids=np.zeros(labels.shape,np.int32);collision=np.zeros(labels.shape,bool)
    transforms={};requested={};actual={};counts={};actual_shifts={}
    for label in labs:
        source=np.argwhere(labels==label)
        center=centers.get(label,source.mean(0));request=rotations.get(label,np.zeros(3))
        request=request.astype(float);requested[str(label)]=request.tolist()
        bounded=request*min(1.,float(max_rotation_deg)/max(float(np.max(np.abs(request))),1e-12))
        shift=np.asarray(shifts[label],float)
        source_mask=(labels==label).astype(np.uint8)
        chosen=None
        factors=(1.,.9,.8,.7,.6,.5,.4,.3,.2,.1,.05,.025,0.) if np.any(bounded) else (0.,)
        for factor in factors:
            angles=bounded*factor;forward=rigid_matrix(center,angles,shift,spacing)
            target=source@forward[:3,:3].T+forward[:3,3]
            if np.any(target<-1e-7) or np.any(target>shape-1+1e-7):continue
            inverse=np.linalg.inv(forward)
            mask=ndi.affine_transform(source_mask,inverse[:3,:3],offset=inverse[:3,3],
                output_shape=labels.shape,order=0,mode='constant',cval=0,prefilter=False)>0
            if not mask.any() or np.any(mask&~body):continue
            chosen=(angles,forward,inverse,mask);break
        if chosen is None:
            # Normally unreachable: the preceding translation projection already
            # makes the zero-angle pose feasible. Retain source pose if needed.
            shift=np.zeros(3);forward=rigid_matrix(center,[0,0,0],shift,spacing)
            chosen=(np.zeros(3),forward,np.linalg.inv(forward),source_mask>0)
        angles,forward,inverse,mask=chosen
        sampled=ndi.affine_transform(gray,inverse[:3,:3],offset=inverse[:3,3],
            output_shape=labels.shape,order=1,mode='constant',cval=0,prefilter=False)
        collision|=mask&(ids>0);ids[mask]=label;output[mask]=sampled[mask]
        actual[str(label)]=angles.tolist();actual_shifts[str(label)]=np.rint(shift).astype(int).tolist()
        world=a@forward@np.linalg.inv(a)
        transforms[str(label)]=dict(center_xyz=center.tolist(),center_ras=(a@np.r_[center,1])[:3].tolist(),
            requested_rotation_deg=request.tolist(),actual_rotation_deg=angles.tolist(),
            translation_xyz=shift.tolist(),source_to_target_voxel=forward.tolist(),
            target_to_source_voxel=inverse.tolist(),source_to_target_ras=world.tolist())
        counts[str(label)]=dict(source_voxels=len(source),rasterized_voxels=int(mask.sum()))
    for label in labs:counts[str(label)]['visible_output_voxels']=int(np.count_nonzero(ids==label))
    trace=dict(integer_shifts_xyz=actual_shifts,padding_xyz=[0,0,0],
        source_bone_voxels=int(np.count_nonzero(labels)),output_bone_voxels=int(np.count_nonzero(ids)),
        collision_voxels=int(collision.sum()),clipped_source_voxels=0,
        cross_fragment26contacts=int(_cross_contacts(ids)),fragments=len(labs),
        bone_gray_samples_preserved=False,
        bone_gray_sampling='CT trilinear and labels nearest-neighbor on the same inverse rigid map',
        rigid_fragment_transforms=transforms,rotation_rasterization_counts=counts,
        fragment_rotation=dict(requested_deg=requested,actual_deg=actual,max_rotation_deg=float(max_rotation_deg),
            order='extrinsic XYZ: Rz @ Ry @ Rx about CT grid physical axes; translation after rotation',
            center_rule='fragment centroid unless explicit center_xyz provided',
            body_projection='angles uniformly scaled to fit native FOV and inferred tissue envelope'))
    return dict(gray=output,bone=ids>0,fragment=ids,vacancy=(labels>0)&(ids==0),collision_mask=collision,affine=a.copy(),trace=trace)
