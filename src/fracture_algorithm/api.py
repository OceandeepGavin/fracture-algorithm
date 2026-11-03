"""Public array/file API. Coordinates are XYZ indices with a RAS affine."""
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from ._engine import generate_fracture, SimulationRejected
from ._interfaces import cut_geometry

ROOT=Path(__file__).resolve().parent


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def simulate(gray, bone_mask, affine, *, seed=0, recipe=6, opening_ratio=.35, motion_scale=1., max_translation_voxels=6., fragment_shifts_xyz=None, fragment_rotations_deg=None, rotation_centers_xyz=None, max_rotation_deg=15.):
    """Return a candidate and heuristic confidence; quality never gates output.

    Arrays use XYZ order, affine maps voxel indices to RAS header coordinates.
    Input mask must be binary, finite and aligned with gray. No inputs mutate.
    Recipes 0/1/2/3 use existing BDRD-cell agglomeration; 5 uses the existing
    intersecting BDRD wedge. Actual fragment count is recorded, never guaranteed.
    Recipe 6 additionally accepts per-fragment XYZ angles in degrees and optional
    source-voxel rotation centers. Rotate about the source center, then translate.
    CT uses trilinear and labels nearest sampling on the same inverse rigid map.
    """
    gray=np.asarray(gray);mask=np.asarray(bone_mask);a=np.asarray(affine,dtype=float)
    if gray.ndim!=3 or gray.shape!=mask.shape or not np.isfinite(gray).all():
        raise ValueError('aligned finite XYZ gray and mask arrays required')
    if not np.isfinite(mask).all() or not np.isin(mask,[0,1]).all():
        raise ValueError('finite binary bone mask required')
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-12:
        raise ValueError('nonsingular RAS affine required')
    gram=a[:3,:3].T@a[:3,:3]
    if not np.allclose(gram,np.diag(np.diag(gram)),atol=1e-6,rtol=1e-5):
        raise ValueError('sheared voxel grids are unsupported')
    if not isinstance(seed,(int,np.integer)) or seed<0:
        raise ValueError('nonnegative integer seed required')
    if not isinstance(recipe,(int,np.integer)) or recipe not in (0,1,2,3,5,6):
        raise ValueError('recipe must be 0,1,2,3,5 or 6')
    if not np.isfinite(opening_ratio) or opening_ratio<0:raise ValueError('nonnegative opening ratio required')
    for name,value in [('motion_scale',motion_scale),('max_translation_voxels',max_translation_voxels),('max_rotation_deg',max_rotation_deg)]:
        if not np.isscalar(value) or not np.isfinite(value) or value<0:raise ValueError(name+' must be finite and nonnegative')
    if fragment_shifts_xyz is not None:
        if not isinstance(fragment_shifts_xyz,dict):raise ValueError('fragment_shifts_xyz must map IDs to integer XYZ vectors')
        for key,vector in fragment_shifts_xyz.items():
            v=np.asarray(vector)
            if v.shape!=(3,) or not np.isfinite(v).all() or not np.array_equal(v,np.rint(v)):
                raise ValueError('manual shifts require finite integer XYZ voxel vectors')
    for name,values in [('fragment_rotations_deg',fragment_rotations_deg),('rotation_centers_xyz',rotation_centers_xyz)]:
        if values is not None:
            if not isinstance(values,dict):raise ValueError(name+' must map fragment IDs to XYZ vectors')
            for key,value in values.items():
                v=np.asarray(value,dtype=float)
                if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError(name+' requires finite XYZ vectors')
    if rotation_centers_xyz is not None and set(map(int,rotation_centers_xyz))-set(map(int,fragment_rotations_deg or {})):
        raise ValueError('rotation centers require matching fragment rotation requests')
    if recipe!=6 and (motion_scale!=1 or max_translation_voxels!=6 or fragment_shifts_xyz is not None or fragment_rotations_deg is not None or rotation_centers_xyz is not None or max_rotation_deg!=15):
        raise ValueError('motion controls apply to recipe 6')
    gray=np.array(gray,dtype=np.float32,copy=True);mask=mask.astype(bool,copy=True)
    if not np.isfinite(gray).all():raise ValueError('gray exceeds float32 range')
    if not mask.any() or mask.all():raise SimulationRejected('bone and surrounding background required')
    provenance=json.loads((ROOT/'provenance.json').read_text())
    for name,digest in provenance['bundled_sha256'].items():
        if _sha(ROOT/name)!=digest:raise ValueError('bundled algorithm SHA mismatch: '+name)
    status='candidate';messages=[]
    try:
        if recipe==6:
            from ._local_few import generate_local_few
            result=generate_local_few(gray,mask,a,ROOT/'legacy/FractureSimulation.original.py',seed=int(seed),opening_ratio=opening_ratio,motion_scale=motion_scale,max_translation_voxels=max_translation_voxels,fragment_shifts_xyz=fragment_shifts_xyz,fragment_rotations_deg=fragment_rotations_deg,rotation_centers_xyz=rotation_centers_xyz,max_rotation_deg=max_rotation_deg)
        else:
            result=generate_fracture(gray,mask,a,ROOT/'legacy/FractureSimulation.original.py',seed=int(seed),recipe=int(recipe))
    except SimulationRejected as error:
        status='no_fracture_generated';messages.append(str(error))
        labels=ndi.label(mask)[0].astype(np.int32)
        result=dict(gray=gray.copy(),bone=mask.copy(),fragment=labels,vacancy=np.zeros_like(mask),affine=a.copy(),
            trace=dict(source_bone_voxels=int(mask.sum()),output_bone_voxels=int(mask.sum()),
                collision_voxels=0,clipped_source_voxels=0,cross_fragment26contacts=0))
    return _finalize_result(gray,mask,a,result,status=status,seed=seed,recipe=recipe,provenance=provenance,messages=messages)


def _finalize_result(gray,mask,a,result,*,status,seed,recipe,provenance,messages=None,reconstruction_fn=None):
    messages=[] if messages is None else messages
    if status=='candidate':
        from ._ct_reconstruction import reconstruct_ct
        reconstruction=(reconstruction_fn or reconstruct_ct)(gray,mask,result,a)
        result['trace']['ct_reconstruction']=reconstruction.pop('reconstruction')
        result['trace']['background_rule']=('skin-anchored local tissue motion and observed donor-patch texture synthesis'
            if reconstruction_fn is not None else 'skin-anchored local tissue motion and harmonic vacancy reconstruction; no boundary-plane repetition')
        result.update(reconstruction)
    try:
        result['gap'],result['fracture_surface'],cut_trace=cut_geometry(result)
    except (ValueError,KeyError) as error:
        messages.append(str(error))
        result['gap']=np.zeros_like(result['bone']);result['fracture_surface']=np.zeros_like(result['bone'])
        cut_trace={'method':'unavailable','reason':str(error)}
    t=result['trace']
    result['qc']={k:t[k] for k in ('collision_voxels','clipped_source_voxels','cross_fragment26contacts','source_bone_voxels','output_bone_voxels')}
    result['qc'].update(gap_disjoint_bone=not bool((result['gap']&result['bone']).any()),
                        fracture_surface_within_bone=not bool((result['fracture_surface']&~result['bone']).any()))
    counts=[ndi.label(result['fragment']==k)[1] for k in np.unique(result['fragment'][result['bone']])]
    source_n=max(int(mask.sum()),1)
    components=dict(generation=float(status=='candidate'),
        coverage=max(0.,1.-abs(int(result['bone'].sum())-source_n)/source_n),
        nonoverlap=max(0.,1.-t['collision_voxels']/source_n),
        separation=1./(1.+100.*t['cross_fragment26contacts']/source_n),
        connectivity=1./max(counts,default=1),
        opened_interface=float(result['gap'].any() and len(counts)>=2))
    result['confidence']=dict(score=float(np.prod(list(components.values()))),components=components,
        method='geometric_quality_product_v1',range=[0,1],calibrated_probability=False,
        interpretation='heuristic geometry quality, not clinical realism probability',messages=messages)
    from . import __version__
    result['metadata']=dict(schema='fracture_algorithm.result.v2',version=__version__,status=status,
        seed=int(seed),recipe=int(recipe),axis_order='XYZ',affine_convention='RAS',
        intensity_rule='native CT outside reconstruction retained; integer translation samples exact; rotations use trilinear CT and nearest labels on the same inverse map',
        coordinate_units='input header units, unverified',source_shape=list(gray.shape),
        source_affine=a.tolist(),source_bone_voxels=int(mask.sum()),
        actual_fragments=int(len(np.unique(result['fragment'][result['bone']]))),
        gap_provenance=cut_trace,healing_trajectory_labels=False,
        algorithm_provenance=provenance)
    return result


def simulate_files(ct_path, mask_path, *, seed=0, recipe=6, bind_zero_origin_mask=False, opening_ratio=.35, motion_scale=1., max_translation_voxels=6., fragment_shifts_xyz=None, fragment_rotations_deg=None, rotation_centers_xyz=None, max_rotation_deg=15.):
    """Read aligned NIfTI inputs. Explicit index binding permits zero-origin masks."""
    ct=nib.load(ct_path,mmap=False);mask=nib.load(mask_path,mmap=False)
    if not np.allclose(ct.affine,mask.affine,atol=1e-5,rtol=1e-5):
        if not (bind_zero_origin_mask and np.allclose(mask.affine[:3,3],0,atol=1e-5)
                and np.allclose(ct.affine[:3,:3],mask.affine[:3,:3],atol=1e-5,rtol=1e-5)):
            raise ValueError('CT/mask affine mismatch; explicit verified index binding required')
    result=simulate(ct.get_fdata(dtype=np.float32),mask.get_fdata(dtype=np.float32),ct.affine,seed=seed,recipe=recipe,opening_ratio=opening_ratio,motion_scale=motion_scale,max_translation_voxels=max_translation_voxels,fragment_shifts_xyz=fragment_shifts_xyz,fragment_rotations_deg=fragment_rotations_deg,rotation_centers_xyz=rotation_centers_xyz,max_rotation_deg=max_rotation_deg)
    result['metadata']['inputs']={
        'ct_path':str(ct_path),'mask_path':str(mask_path),'ct_sha256':_sha(ct_path),
        'mask_sha256':_sha(mask_path),'source_header_units':list(ct.header.get_xyzt_units()),
        'explicit_zero_origin_binding':bool(bind_zero_origin_mask)}
    return result


def save_result(result, output_dir):
    """Write result.npz and metadata.json into a new directory, never overwrite."""
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    arrays={key:value for key,value in result.items() if isinstance(value,np.ndarray)}
    np.savez_compressed(output/'result.npz',**arrays)
    info=dict(metadata=result['metadata'],trace=result['trace'],qc=result['qc'],confidence=result['confidence'],
              result_npz_sha256=_sha(output/'result.npz'))
    (output/'metadata.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    return output
