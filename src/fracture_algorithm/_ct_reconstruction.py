"""Local harmonic tissue reconstruction with explicit unknown-FOV regions.

Known tissue outside the source bone envelope is untouched. Only removed bone
is replaced using a physical-grid Laplace solution with surrounding CT boundary
values. No repeated boundary planes or nearest-neighbor intensity stamping.
"""
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import cg


def _harmonic(ct,region,spacing):
    xyz=np.argwhere(region);count=len(xyz)
    if not count:return ct.copy(),{'iterations':0,'relative_residual':0.}
    lookup=np.full(ct.shape,-1,np.int32);lookup[tuple(xyz.T)]=np.arange(count)
    diagonal=np.zeros(count);rhs=np.zeros(count);rows=[];cols=[];values=[]
    for axis in range(3):
        weight=1./float(spacing[axis]**2)
        for direction in (-1,1):
            neighbor=xyz.copy();neighbor[:,axis]+=direction
            inside=(neighbor[:,axis]>=0)&(neighbor[:,axis]<ct.shape[axis])
            origin=np.flatnonzero(inside);q=neighbor[inside];other=lookup[tuple(q.T)]
            diagonal[origin]+=weight
            unknown=other>=0
            rows.extend(origin[unknown]);cols.extend(other[unknown]);values.extend(np.full(unknown.sum(),-weight))
            rhs[origin[~unknown]]+=weight*ct[tuple(q[~unknown].T)]
    rows.extend(np.arange(count));cols.extend(np.arange(count));values.extend(diagonal)
    matrix=sparse.csr_matrix((values,(rows,cols)),shape=(count,count))
    boundary=ndi.binary_dilation(region)&~region
    initial=float(np.median(ct[boundary])) if boundary.any() else float(np.median(ct))
    iterations=[0]
    def tick(_):iterations[0]+=1
    preconditioner=sparse.diags(1./np.maximum(diagonal,1e-12))
    options=dict(x0=np.full(count,initial),M=preconditioner,maxiter=600,atol=1e-5,callback=tick)
    try:solution,info=cg(matrix,rhs,rtol=1e-6,**options)
    except TypeError:solution,info=cg(matrix,rhs,tol=1e-6,**options)
    residual=float(np.linalg.norm(matrix@solution-rhs)/max(np.linalg.norm(rhs),1e-12))
    output=ct.copy();output[tuple(xyz.T)]=solution.astype(np.float32)
    return output,dict(iterations=iterations[0],solver_info=int(info),relative_residual=residual)


def reconstruct_ct(source_gray,source_bone,result,affine):
    ct=np.asarray(source_gray,np.float32);mask=np.asarray(source_bone,bool)
    # Include marrow enclosed by the target's cortex in each native axial plane.
    envelope=np.stack([ndi.binary_fill_holes(mask[:,:,z]) for z in range(mask.shape[2])],axis=2)
    spacing=np.linalg.norm(np.asarray(affine)[:3,:3],axis=0)
    tissue,audit=_harmonic(ct,envelope,spacing)
    warp_mask=np.zeros(ct.shape,bool);field=None;warp_audit=None
    if 'body_mask' in result and tuple(result['gray'].shape)==tuple(ct.shape):
        from ._anatomical_motion import warp_tissue
        tissue,field,warp_audit=warp_tissue(tissue,result['fragment'],result['trace']['integer_shifts_xyz'],result['body_mask'],spacing,
            rigid_transforms=result['trace'].get('rigid_fragment_transforms'))
        warp_mask=np.linalg.norm(field,axis=-1)>1e-3
    pad=np.asarray(result['trace'].get('padding_xyz',[0,0,0]),int)
    shape=result['gray'].shape
    box=tuple(slice(int(p),int(p+n)) for p,n in zip(pad,ct.shape))
    # Outside the observed source field there is no known tissue. Use a constant
    # low boundary intensity and label it unknown, never stretch an edge slice.
    boundary=np.zeros(ct.shape,bool)
    for axis in range(3):
        low=[slice(None)]*3;high=low.copy();low[axis]=0;high[axis]=-1
        boundary[tuple(low)]=True;boundary[tuple(high)]=True
    outside_value=float(np.percentile(ct[boundary],1))
    output=np.full(shape,outside_value,np.float32);output[box]=ct
    occupied=np.asarray(result['bone'],bool)
    repair=np.zeros(shape,bool);repair[box]=envelope;repair&=~occupied
    native=output[box];changed=envelope|warp_mask;native[changed]=tissue[changed]
    # Rigidly transported bone CT samples are never blurred by tissue repair.
    output[occupied]=result['gray'][occupied]
    fov=np.zeros(shape,bool);fov[box]=True
    distance=ndi.distance_transform_edt(envelope,sampling=spacing)
    confidence=np.zeros(shape,np.float32);confidence[fov]=1
    native_confidence=confidence[box]
    native_confidence[warp_mask]=.8
    native_confidence[envelope]=np.exp(-distance[envelope]/max(float(spacing.mean()*3),1e-6))
    confidence[occupied]=1
    warped=np.zeros(shape,bool);warped[box]=warp_mask
    answer=dict(gray=output,inpainted_region_mask=repair,source_fov_mask=fov,soft_tissue_warp_mask=warped,
        image_confidence=confidence,reconstruction=dict(
            method='local_physical_harmonic_inpainting_v1',solver=audit,
            source_envelope_voxels=int(envelope.sum()),inpainted_voxels=int(repair.sum()),
            unknown_padding_voxels=int((~fov&~occupied).sum()),outside_value=outside_value,
            padding_rule='constant unobserved background; image_confidence=0',
            tissue_rule='original CT outside source envelope and local soft-tissue warp unchanged except moved bone occupancy',
            inpainting_rule='physical Laplace interpolation from surrounding CT; estimated tissue',
            confidence_rule='distance-based relative image support, not calibrated probability',soft_tissue_motion=warp_audit))
    if field is not None:answer['soft_tissue_displacement_xyz']=field
    return answer
