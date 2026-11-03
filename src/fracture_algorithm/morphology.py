"""Clinical morphology templates on original BDRD image-derived boundaries.

This is the image/morphology augmentation API. Seven adult femoral-shaft targets
are referenced to current AO/OTA descriptions; generated cases are not diagnoses.
No force, impact mass, velocity or dynamic solver is used in this module.
"""
import json
from pathlib import Path
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage as ndi
from ._engine import original_cells,displace_native
from ._anatomical_motion import infer_body,constrain_shifts
from ._rigid_motion import rotate_fragments

ROOT=Path(__file__).resolve().parent
AO='https://surgeryreference.aofoundation.org/orthopedic-trauma/adult-trauma/femoral-shaft/'
MORPHOLOGIES={
    'transverse':dict(name_zh='横断型',ao_reference='32A3',family='simple',default_fragments=2,source=AO+'simple-transverse-middle-1-3-fractures/definition'),
    'oblique':dict(name_zh='斜形',ao_reference='32A2',family='simple',default_fragments=2,source=AO+'simple-oblique-middle-1-3-fractures/definition'),
    'spiral':dict(name_zh='螺旋型',ao_reference='32A1',family='simple',default_fragments=2,source=AO+'simple-spiral-middle-1-3-fractures/definition'),
    'wedge_intact':dict(name_zh='完整楔形',ao_reference='32B2',family='wedge',default_fragments=3,source=AO+'wedge-intact-middle-1-3-fractures/definition'),
    'wedge_fragmented':dict(name_zh='碎裂楔形',ao_reference='32B3',family='wedge',default_fragments=4,source=AO+'wedge-fragmentary-middle-1-3-fractures/definition'),
    'segmental_intact':dict(name_zh='完整分段型',ao_reference='32C2',family='segmental',default_fragments=3,source=AO+'segmental-intact-middle-1-3-fractures/definition'),
    'segmental_fragmented':dict(name_zh='碎裂分段型',ao_reference='32C3',family='segmental',default_fragments=5,source=AO+'segmental-fragmentary-middle-1-3-fractures/definition'),
}


def _frame(bone,a,position):
    indices=np.argwhere(bone);points=indices@a[:3,:3].T+a[:3,3];center=points.mean(0)
    _,_,vt=np.linalg.svd(points-center,full_matrices=False);axis=vt[0]
    # Physical RAS frame stays valid when the bone lies along any voxel axis.
    sign_axis=2 if abs(axis[2])>1e-8 else int(np.argmax(np.abs(axis)))
    if axis[sign_axis]<0:axis=-axis
    reference=np.array([1.,0.,0.])
    if abs(reference@axis)>.95:reference=np.array([0.,1.,0.])
    u=reference-axis*np.dot(reference,axis);u/=np.linalg.norm(u);v=np.cross(axis,u)
    local=(points-center)@np.stack([u,v,axis],axis=1);s=local[:,2]
    s0=float(s.min()+position*np.ptp(s));span=float(np.ptp(s))
    # Follow the image's curved centerline without introducing a new mask.
    edges=np.linspace(s.min(),s.max(),41);bins=np.clip(np.digitize(s,edges)-1,0,39)
    mids=(edges[:-1]+edges[1:])/2
    for component in (0,1):
        med=np.array([np.median(local[bins==k,component]) if (bins==k).any() else np.nan for k in range(40)])
        good=np.isfinite(med);med=np.interp(mids,mids[good],med[good]);med=ndi.gaussian_filter1d(med,1.)
        local[:,component]-=np.interp(s,mids,med)
    window=max(.04*span,float(np.linalg.norm(a[:3,:3],axis=0).max()))
    central=np.abs(s-s0)<window
    volume=float(abs(np.linalg.det(a[:3,:3])))*central.sum()
    diameter=float(2*np.sqrt(max(volume/(2*window),1e-12)/np.pi))
    return indices,points,local,dict(center=center,axis=axis,u=u,v=v,s0=s0,span=span,diameter=diameter)


def _guide(local,frame,pattern,angle_deg,twist_deg,azimuth_deg,segment_length_diameters,local_fragments):
    x,y,s=local.T;s=s-frame['s0'];D=frame['diameter']
    phi=np.deg2rad(azimuth_deg);u=x*np.cos(phi)+y*np.sin(phi);v=-x*np.sin(phi)+y*np.cos(phi)
    if pattern in ('transverse','oblique','spiral'):
        if pattern=='spiral':
            # Rotate the rupture orientation over one shaft diameter, rather
            # than reusing an oblique plane under a different pattern name.
            phase=np.deg2rad(twist_deg)*s/D
            transverse=u*np.cos(phase)+v*np.sin(phase)
        else:transverse=u
        field=s+np.tan(np.deg2rad(angle_deg))*transverse
        return np.where(field<0,1,2).astype(np.int32),2
    if pattern.startswith('wedge'):
        central=np.abs(s)<D
        radius=max(float(np.percentile(np.abs(u[central]),95)),D/4)
        width=.7*D*np.clip((u/radius+.2)/1.2,0,1.5)
        axial=s+.15*v;inside=(width>0)&(np.abs(axial)<width)
        guide=np.where(axial<0,1,2).astype(np.int32)
        if pattern=='wedge_intact':guide[inside]=3;return guide,3
        n=2 if local_fragments is None else local_fragments
        score=axial+.25*v;quantiles=np.percentile(score[inside],np.linspace(0,100,n+1)[1:-1])
        guide[inside]=3+np.digitize(score[inside],quantiles)
        return guide,2+n
    half=.5*segment_length_diameters*D
    guide=np.where(s<-half,1,np.where(s>half,2,3)).astype(np.int32)
    if pattern=='segmental_intact':return guide,3
    n=3 if local_fragments is None else local_fragments
    inside=np.abs(s)<=half
    angles=2*np.pi*np.arange(n)/n
    targets=np.column_stack([.3*D*np.cos(angles),.3*D*np.sin(angles),.5*half*np.sin(angles+.7)])
    cloud=np.column_stack([u,v,s]);distance=np.sum((cloud[inside,None,:]-targets[None,:,:])**2,axis=2)
    guide[inside]=3+np.argmin(distance,axis=1)
    return guide,2+n


def _repair_components(labels,bone):
    repaired=0
    for _ in range(3):
        changed=False
        for lab in np.unique(labels[bone]):
            cc,n=ndi.label(labels==lab)
            if n<=1:continue
            counts=np.bincount(cc.ravel());counts[0]=0;keep=int(counts.argmax())
            for k in range(1,n+1):
                if k==keep:continue
                orphan=cc==k;neighbors=labels[ndi.binary_dilation(orphan)&~orphan&bone]
                neighbors=neighbors[(neighbors>0)&(neighbors!=lab)]
                if len(neighbors):
                    labels[orphan]=np.bincount(neighbors).argmax();repaired+=int(orphan.sum());changed=True
        if not changed:break
    return repaired


def clinical_partition(gray,bone_mask,affine,*,pattern='wedge_intact',seed=20261029,
        position=.5,angle_deg=None,twist_deg=170.,azimuth_deg=0.,
        segment_length_diameters=2.,local_fragments=None,roughness_ratio=.12,bdrd_level=.025):
    """Return complete native labels, narrow crack mask and morphology diagnostics.

    Clinical geometry supplies bulk markers. Marker-controlled segmentation on
    the *original BDRD cell basins* supplies native irregular interfaces. No
    source voxels are lost in the complete labels; crack removal is explicit.
    """
    gray=np.asarray(gray);bone=np.asarray(bone_mask);a=np.asarray(affine,float)
    if gray.ndim!=3 or gray.shape!=bone.shape or not np.isfinite(gray).all() or not np.isin(bone,[0,1]).all() or not bone.any() or bone.all():
        raise ValueError('finite aligned XYZ CT and nonempty binary bone required')
    bone=bone.astype(bool)
    if pattern not in MORPHOLOGIES:raise ValueError('unknown clinical morphology')
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-15:
        raise ValueError('nonsingular affine required')
    gram=a[:3,:3].T@a[:3,:3]
    if not np.allclose(gram,np.diag(np.diag(gram)),atol=1e-6,rtol=1e-5):
        raise ValueError('sheared voxel grids are unsupported; resample CT and mask together')
    if not isinstance(seed,(int,np.integer)) or seed<0:raise ValueError('nonnegative seed required')
    if not np.isfinite(position) or not .05<position<.95:raise ValueError('position must be inside (0.05,0.95)')
    if angle_deg is None:angle_deg=8. if pattern=='transverse' else 55.
    for name,value in [('angle_deg',angle_deg),('twist_deg',twist_deg),('azimuth_deg',azimuth_deg),('roughness_ratio',roughness_ratio),('bdrd_level',bdrd_level),('segment_length_diameters',segment_length_diameters)]:
        if not np.isfinite(value):raise ValueError(name+' must be finite')
    if not 0<=angle_deg<80 or not 0<=roughness_ratio<=.4 or bdrd_level<=0 or segment_length_diameters<1.2:
        raise ValueError('angle/roughness/level/segment length outside supported ranges')
    if local_fragments is not None and (not isinstance(local_fragments,(int,np.integer)) or not 2<=local_fragments<=6):
        raise ValueError('local_fragments must be an integer in [2,6]')
    fine,legacy=original_cells(gray,bone,a,ROOT/'legacy/FractureSimulation.original.py',int(seed),float(bdrd_level))
    indices,world,local,frame=_frame(bone,a,float(position))
    guide_values,wanted=_guide(local,frame,pattern,float(angle_deg),float(twist_deg),float(azimuth_deg),float(segment_length_diameters),local_fragments)
    ideal=np.zeros(bone.shape,np.int32);ideal[tuple(indices.T)]=guide_values
    spacing=np.linalg.norm(a[:3,:3],axis=0);band=max(float(roughness_ratio)*frame['diameter'],float(spacing.min())*.55)
    markers=np.zeros(bone.shape,np.uint32);missing=[]
    for lab in range(1,wanted+1):
        inside=ideal==lab
        if not inside.any():missing.append(lab);continue
        other=(ideal>0)&~inside
        distance=ndi.distance_transform_edt(~other,sampling=spacing)
        core=inside&(distance>band)
        if not core.any():
            candidates=np.where(inside,distance,-1);core.flat[int(candidates.argmax())]=True
        markers[core]=lab
    # Original watershed interiors define the wells; their interfaces define
    # the ridges. Geometry is constrained only within an interface neighborhood.
    elevation=-ndi.distance_transform_edt((fine>0)&bone,sampling=spacing)
    values=gray[bone];lo,hi=np.percentile(values,[2,98]);density=np.clip((gray-lo)/max(float(hi-lo),1e-12),0,1)
    elevation+=.15*band*(1-density)
    background=wanted+1;markers[~bone]=background
    elevation[~bone]=float(elevation[bone].max()+100*max(frame['span'],1.))
    raw=sitk.GetArrayFromImage(sitk.MorphologicalWatershedFromMarkers(
        sitk.GetImageFromArray(elevation.transpose(2,1,0).astype(np.float32)),
        sitk.GetImageFromArray(markers.transpose(2,1,0)),markWatershedLine=True,fullyConnected=False)).transpose(2,1,0).astype(np.int32)
    lines=(raw==0)&bone
    labels=np.where(bone&(raw>0)&(raw<=wanted),raw,0).astype(np.int32)
    absent=bone&(labels==0)
    if absent.any():
        nearest=ndi.distance_transform_edt(labels==0,sampling=spacing,return_distances=False,return_indices=True)
        labels[absent]=labels[tuple(nearest[:,absent])]
    repaired=_repair_components(labels,bone)
    boundary=np.zeros(bone.shape,bool)
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        aa=labels[tuple(left)];bb=labels[tuple(right)];different=(aa>0)&(bb>0)&(aa!=bb)
        boundary[tuple(left)]|=different;boundary[tuple(right)]|=different
    crack=lines&boundary&bone
    components={str(int(k)):int(ndi.label(labels==k)[1]) for k in np.unique(labels[bone])}
    contact=int(np.count_nonzero(ndi.binary_dilation(labels==1)&(labels==2)))
    border_world=(np.argwhere(boundary)@a[:3,:3].T+a[:3,3])
    nonplanar=0.;fitted_angle=0.
    if len(border_world)>3:
        centered=border_world-border_world.mean(0);_,_,vt=np.linalg.svd(centered,full_matrices=False)
        normal=vt[-1];nonplanar=float(np.std(centered@normal)/frame['diameter'])
        fitted_angle=float(np.rad2deg(np.arccos(np.clip(abs(normal@frame['axis']),0,1))))
    segment_length=None
    if pattern=='segmental_intact' and (guide_values==3).any():
        actual=labels[tuple(indices.T)]==3
        segment_length=float(np.ptp(local[actual,2])/frame['diameter']) if actual.any() else 0.
    trace=dict(legacy,pattern=pattern,clinical_reference=MORPHOLOGIES[pattern],
        method='clinical bulk markers on original BDRD watershed cell basins',
        original_bdrd_cells=int(len(np.unique(fine[bone][fine[bone]>0]))),
        source_bone_voxels=int(bone.sum()),source_voxels_dropped=0,
        parameters=dict(position=float(position),angle_deg=float(angle_deg),twist_deg=float(twist_deg),azimuth_deg=float(azimuth_deg),
            segment_length_diameters=float(segment_length_diameters),local_fragments=local_fragments,
            roughness_ratio=float(roughness_ratio),bdrd_level=float(bdrd_level)),
        shaft_diameter_header_units=frame['diameter'],anatomical_axis_ras=frame['axis'].tolist(),
        wanted_fragments=wanted,actual_fragments=len(components),missing_guide_regions=missing,
        native_topology_reassigned_voxels=repaired,components=components,source_crack_voxels=int(crack.sum()),
        features=dict(main_fragment_contact_voxels=contact,central_segment_length_over_diameter=segment_length,
            fitted_interface_angle_deg=fitted_angle,interface_nonplanarity_over_diameter=nonplanar,
            guide_agreement=float(np.mean(labels[bone]==ideal[bone]))),
        semantics='AO-inspired morphology targets; generated examples are not independently confirmed clinical classifications')
    return labels,crack,trace


def simulate_morphology(gray,bone_mask,affine,*,pattern='wedge_intact',seed=20261029,
        opening_ratio=.30,motion_scale=1.,max_translation_voxels=8.,fragment_shifts_xyz=None,
        fragment_rotations_deg=None,rotation_scale=1.,max_rotation_deg=12.,**morphology_parameters):
    """Non-force CT augmentation with named clinical morphology and original BDRD."""
    from .api import _finalize_result,_sha
    gray=np.asarray(gray,np.float32);bone=np.asarray(bone_mask);a=np.asarray(affine,float)
    for name,value in [('opening_ratio',opening_ratio),('motion_scale',motion_scale),('rotation_scale',rotation_scale),('max_translation_voxels',max_translation_voxels),('max_rotation_deg',max_rotation_deg)]:
        if not np.isfinite(value) or value<0:raise ValueError(name+' must be nonnegative finite')
    before,crack,partition=clinical_partition(gray,bone,a,pattern=pattern,seed=seed,**morphology_parameters)
    bone=bone.astype(bool)
    labels=before.copy();labels[crack]=0
    body,body_trace=infer_body(gray,bone);spacing=np.linalg.norm(a[:3,:3],axis=0)
    axis=np.asarray(partition['anatomical_axis_ras']);D=partition['shaft_diameter_header_units']
    centers={int(k):np.argwhere(labels==k).mean(0) for k in np.unique(labels[labels>0])}
    source_center=np.mean(list(centers.values()),axis=0)
    shifts={};rotations={}
    for rank,(k,c) in enumerate(centers.items()):
        if k in (1,2):direction=axis*(-1 if k==1 else 1)
        else:
            delta=a[:3,:3]@(c-source_center);radial=delta-axis*np.dot(delta,axis)
            if np.linalg.norm(radial)<1e-8:radial=a[:3,0]/spacing[0]
            direction=radial/np.linalg.norm(radial)+.25*axis*(1 if rank%2 else -1)
        shifts[k]=np.rint(np.linalg.solve(a[:3,:3],direction*D*opening_ratio*motion_scale)).astype(int)
        sign=-1. if rank%2 else 1.
        fraction=np.array([.20,-.30,.10]) if k in (1,2) else np.array([.65,-.85,.35])
        rotations[k]=sign*rotation_scale*max_rotation_deg*fraction
    manual={} if fragment_shifts_xyz is None else {int(k):np.asarray(v) for k,v in fragment_shifts_xyz.items()}
    if set(manual)-set(shifts):raise ValueError('manual fragment ID absent')
    if any(v.shape!=(3,) or not np.isfinite(v).all() or not np.array_equal(v,np.rint(v)) for v in manual.values()):raise ValueError('manual shifts require integer native XYZ vectors')
    shifts.update(manual)
    locked=set(manual)|(set(shifts) if motion_scale==0 else set())
    shifts,motion=constrain_shifts(labels,shifts,body,spacing,max_translation_voxels=max_translation_voxels,locked_ids=locked)
    if fragment_rotations_deg is not None:
        manual_rotations={int(k):np.asarray(v,float) for k,v in fragment_rotations_deg.items()}
        if set(manual_rotations)-set(shifts) or any(v.shape!=(3,) or not np.isfinite(v).all() for v in manual_rotations.values()):raise ValueError('valid present fragment XYZ rotations required')
        rotations.update(manual_rotations)
    if any(np.any(v) for v in rotations.values()):
        result=rotate_fragments(gray,labels,a,shifts,body,rotations,max_rotation_deg=max_rotation_deg)
    else:
        result=displace_native(gray,labels,a,shifts);pad=np.asarray(result['trace']['padding_xyz']);shape=result['gray'].shape
        box=tuple(slice(int(p),int(p+n)) for p,n in zip(pad,gray.shape))
        for k,value in list(result.items()):
            if isinstance(value,np.ndarray) and value.shape==shape:result[k]=value[box].copy()
        result['affine']=a.copy();result['trace']['padding_xyz']=[0,0,0]
    result.update(body_mask=body,source_fragment_id_before_crack=before,source_crack_mask=crack)
    result['trace'].update(clinical_morphology=partition,body_envelope=body_trace,anatomical_motion=motion,
        generator='clinical_BDRD_morphology',seed=int(seed),source_bone_voxels=int(bone.sum()),
        cut_interface_voxels=int(crack.sum()),recipe=7)
    result['trace']['morphology_motion_parameters']=dict(opening_ratio=float(opening_ratio),
        motion_scale=float(motion_scale),rotation_scale=float(rotation_scale),
        max_translation_voxels=float(max_translation_voxels),max_rotation_deg=float(max_rotation_deg))
    provenance=json.loads((ROOT/'provenance.json').read_text())
    for path,digest in provenance['bundled_sha256'].items():
        if _sha(ROOT/path)!=digest:raise ValueError('bundled source SHA mismatch: '+path)
    from ._morphology_tissue import reconstruct_morphology_ct
    result=_finalize_result(gray,bone,a,result,status='candidate',seed=seed,recipe=7,provenance=provenance,
                            reconstruction_fn=reconstruct_morphology_ct)
    from . import __version__
    result['metadata'].update(version=__version__,morphology=pattern,mechanics_used=False,
        morphology_reference=MORPHOLOGIES[pattern],generation_mode='non_force_clinical_BDRD')
    component_sizes={}
    dominant_voxels=0
    for lab in np.unique(result['fragment'][result['fragment']>0]):
        cc,_=ndi.label(result['fragment']==lab)
        sizes=sorted(np.bincount(cc.ravel())[1:].astype(int).tolist(),reverse=True)
        component_sizes[str(int(lab))]=sizes
        dominant_voxels+=max(sizes,default=0)
    diagnostic=dict(partition['features'],output_component_sizes=component_sizes,
        bone_outside_body_voxels=int((result['bone']&~body).sum()),
        collision_voxels=int(result['collision_mask'].sum()))
    result['confidence']['morphology_diagnostics']=diagnostic
    # A one-voxel island should contribute one voxel, rather than halve a score.
    result['confidence']['components']['connectivity']=dominant_voxels/max(int(result['bone'].sum()),1)
    result['confidence']['score']=float(np.prod(list(result['confidence']['components'].values())))
    result['confidence']['method']='morphology_geometry_volume_weighted_v1'
    return result


def save_morphology_result(result,output_dir):
    """Save native arrays/metadata plus directly viewable aligned NIfTI images."""
    from .api import save_result
    output=save_result(result,output_dir)
    exports={
        'simulated_ct.nii.gz':('gray',np.float32),
        'fragment_labels.nii.gz':('fragment',np.int32),
        'bone_mask.nii.gz':('bone',np.uint8),
        'source_crack_mask.nii.gz':('source_crack_mask',np.uint8),
        'image_confidence.nii.gz':('image_confidence',np.float32),
        'tissue_synthesis_mask.nii.gz':('tissue_synthesis_mask',np.uint8),
    }
    for filename,(key,dtype) in exports.items():
        if key in result:
            nib.save(nib.Nifti1Image(np.asarray(result[key],dtype=dtype),result['affine']),output/filename)
    return output


def simulate_morphology_files(ct_path,mask_path,*,bind_zero_origin_mask=False,**kwargs):
    from .api import _sha
    ct=nib.load(str(ct_path));mask=nib.load(str(mask_path))
    if ct.shape!=mask.shape:raise ValueError('aligned native CT and mask shapes required')
    if not np.allclose(ct.affine,mask.affine,atol=1e-5,rtol=1e-5):
        if not (bind_zero_origin_mask and np.allclose(mask.affine[:3,3],0,atol=1e-5) and np.allclose(ct.affine[:3,:3],mask.affine[:3,:3],atol=1e-5,rtol=1e-5)):
            raise ValueError('CT/mask affine mismatch; verified explicit binding required')
    result=simulate_morphology(ct.get_fdata(dtype=np.float32),mask.get_fdata(),ct.affine,**kwargs)
    result['metadata']['inputs']=dict(ct_sha256=_sha(ct_path),mask_sha256=_sha(mask_path),
        explicit_zero_origin_binding=bool(bind_zero_origin_mask),source_header_units=list(ct.header.get_xyzt_units()))
    return result
