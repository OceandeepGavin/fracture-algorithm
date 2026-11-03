"""Local exemplar texture for tissue exposed by non-force bone motion.

Real donor patches come only from observed nearby soft tissue. Harmonic values
provide a low-frequency boundary continuation; overlapping donor residuals add
measured local texture. This is estimated tissue, not recovered anatomy.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from ._ct_reconstruction import _harmonic
from ._anatomical_motion import warp_tissue


def _textured_tissue(ct,envelope,body,spacing):
    unit=float(np.min(spacing));outside_distance=ndi.distance_transform_edt(~envelope,sampling=spacing)
    # Avoid treating original cortical partial volume as soft-tissue boundary.
    unknown=outside_distance<=1.5*unit
    base,audit=_harmonic(ct,unknown,spacing)
    valid=(outside_distance>2.5*unit)&body
    if not valid.any():return base,unknown,dict(solver=audit,donor_patch_count=0,fallback='no observed soft-tissue donor')
    ceiling=float(np.percentile(ct[valid],90));floor=float(np.percentile(ct[valid],2))
    valid&=(ct<=ceiling)&(ct>=floor)
    weight=ndi.gaussian_filter(valid.astype(float),1.2)
    local_mean=ndi.gaussian_filter(np.where(valid,ct,0.),1.2)/np.maximum(weight,1e-8)
    residual=np.where(valid,ct-local_mean,0.)
    radius=2
    donors=ndi.minimum_filter(valid.astype(np.uint8),size=2*radius+1,mode='constant')>0
    if donors.sum()<10:
        radius=1;donors=ndi.minimum_filter(valid.astype(np.uint8),size=3,mode='constant')>0
    points=np.argwhere(donors)
    if not len(points):return base,unknown,dict(solver=audit,donor_patch_count=0,fallback='donor support too thin')
    points=points[::max(1,len(points)//18000)]
    raw=ct[valid];scale=max(float(np.percentile(raw,90)-np.percentile(raw,10)),1.)
    # Spatial coordinates favor donors from the same local anatomical region.
    diameter=max(float(2*np.max(ndi.distance_transform_edt(envelope,sampling=spacing))),5*unit)
    features=np.column_stack([local_mean[tuple(points.T)]/scale,points*spacing/(2*diameter)])
    tree=cKDTree(features)
    step=max(2,radius+1);axes=[np.arange(radius,n-radius,step) for n in ct.shape]
    centers=np.array(np.meshgrid(*axes,indexing='ij')).reshape(3,-1).T
    centers=centers[unknown[tuple(centers.T)]]
    descriptors=np.column_stack([base[tuple(centers.T)]/scale,centers*spacing/(2*diameter)])
    _,which=tree.query(descriptors,k=1)
    synthesized=np.zeros(ct.shape,float);norm=np.zeros(ct.shape,float)
    window=np.hanning(2*radius+3)[1:-1]
    kernel=window[:,None,None]*window[None,:,None]*window[None,None,:]
    for center,donor in zip(centers,points[which]):
        dst=tuple(slice(int(q-radius),int(q+radius+1)) for q in center)
        src=tuple(slice(int(q-radius),int(q+radius+1)) for q in donor)
        synthesized[dst]+=kernel*residual[src];norm[dst]+=kernel
    filled=norm>1e-10;synthesized[filled]/=norm[filled]
    taper=np.minimum(1.,ndi.distance_transform_edt(unknown,sampling=spacing)/(2*unit))
    output=base.copy();output[unknown]+=np.asarray(synthesized[unknown]*taper[unknown],np.float32)
    return output,unknown,dict(solver=audit,donor_patch_count=int(len(centers)),
        eligible_donor_centers=int(len(points)),patch_radius_voxels=radius,
        observed_donor_intensity_range=[floor,ceiling],donor_residual_std=float(np.std(residual[valid])),
        synthesis_rule='overlapping observed local soft-tissue residual patches; harmonic low-frequency boundary')


def reconstruct_morphology_ct(source_gray,source_bone,result,affine):
    ct=np.asarray(source_gray,np.float32);bone=np.asarray(source_bone,bool)
    occupied=np.asarray(result['bone'],bool);body=np.asarray(result['body_mask'],bool)
    spacing=np.linalg.norm(np.asarray(affine)[:3,:3],axis=0)
    envelope=ndi.binary_fill_holes(bone)
    tissue,unknown,audit=_textured_tissue(ct,envelope,body,spacing)
    tissue,field,motion=warp_tissue(tissue,result['fragment'],result['trace']['integer_shifts_xyz'],body,spacing,
        rigid_transforms=result['trace'].get('rigid_fragment_transforms'))
    local_support=ndi.distance_transform_edt(~(envelope|occupied),sampling=spacing)<=8*float(spacing.min())
    field[~local_support]=0
    warp_mask=np.linalg.norm(field,axis=-1)>1e-3
    vacancy=envelope&~occupied
    distance=ndi.distance_transform_edt(~vacancy,sampling=spacing) if vacancy.any() else np.full(ct.shape,np.inf)
    repair=(distance<=1.5*float(spacing.min()))&unknown&~occupied&body
    changed=(repair|warp_mask)&body
    output=ct.copy();output[changed]=tissue[changed]
    # Preserve the actual transported cortical/marrow samples, including rotations.
    output[occupied]=result['gray'][occupied]
    support=np.ones(ct.shape,np.float32);support[warp_mask]=.8
    depth=ndi.distance_transform_edt(unknown,sampling=spacing)
    support[repair]=.65*np.exp(-depth[repair]/max(3*float(spacing.mean()),1e-8))
    support[occupied]=1.
    return dict(gray=output,inpainted_region_mask=repair,tissue_synthesis_mask=repair,
        source_fov_mask=np.ones(ct.shape,bool),soft_tissue_warp_mask=warp_mask,
        soft_tissue_displacement_xyz=field,image_confidence=support,
        reconstruction=dict(method='local_soft_tissue_exemplar_residual_v1',**audit,
            source_envelope_voxels=int(envelope.sum()),inpainted_voxels=int(repair.sum()),
            cortical_exclusion_voxels=1.5,soft_tissue_motion=motion,
            tissue_rule='observed CT outside vacancy halo and local tissue motion retained; transported bone preserved',
            confidence_rule='estimated-tissue support, not calibrated probability'))
