"""Relative CT-density material fields and image-guided impact discretization.

All dynamics remain in impact.simulate_impact. This module supplies a reproducible
non-Cartesian sampling and native-image reconstruction of computed components.
Relative grayscale is a within-scan proxy, not quantitative bone mineral density.
"""
from dataclasses import dataclass,asdict
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from .impact import Material,ParticleModel,_positive


@dataclass(frozen=True)
class RelativeDensityMaterial:
    young_min_pa: float = 1e8
    young_max_pa: float = 18e9
    modulus_exponent: float = 2.
    tension_stretch_min: float = .006
    tension_stretch_max: float = .010
    compression_stretch_min: float = .03
    compression_stretch_max: float = .05
    failure_exponent: float = 1.
    poisson: float = .3
    mass_density_kg_m3: float = 1800.

    def __post_init__(self):
        for name in ('young_min_pa','young_max_pa','modulus_exponent',
                     'tension_stretch_min','tension_stretch_max','compression_stretch_min',
                     'compression_stretch_max','failure_exponent','mass_density_kg_m3'):
            _positive(name,getattr(self,name))
        if self.young_max_pa<=self.young_min_pa or self.tension_stretch_max<=self.tension_stretch_min or self.compression_stretch_max<=self.compression_stretch_min:
            raise ValueError('material field maxima must exceed minima')
        Material(self.young_min_pa,self.poisson,self.mass_density_kg_m3,self.tension_stretch_min)

    def evaluate(self,relative_density):
        q=np.asarray(relative_density,float)
        if not np.isfinite(q).all() or (q<0).any() or (q>1).any():
            raise ValueError('relative density must be finite in [0,1]')
        return dict(young_pa=self.young_min_pa+(self.young_max_pa-self.young_min_pa)*q**self.modulus_exponent,
            critical_stretch=self.tension_stretch_min+(self.tension_stretch_max-self.tension_stretch_min)*q**self.failure_exponent,
            compressive_critical_stretch=self.compression_stretch_min+(self.compression_stretch_max-self.compression_stretch_min)*q**self.failure_exponent)


def relative_density_field(gray,bone_mask,*,percentiles=(2.,98.),smoothing_sigma_vox=.7):
    gray=np.asarray(gray,float);bone=np.asarray(bone_mask)
    if gray.ndim!=3 or gray.shape!=bone.shape or not np.isfinite(gray).all() or not np.isin(bone,[0,1]).all() or not bone.any():
        raise ValueError('finite aligned 3D CT and nonempty binary bone mask required')
    if len(percentiles)!=2 or not 0<=percentiles[0]<percentiles[1]<=100:
        raise ValueError('ordered percentiles within [0,100] required')
    _positive('smoothing_sigma_vox',smoothing_sigma_vox,True)
    bone=bone.astype(bool)
    if smoothing_sigma_vox>0:
        weight=ndi.gaussian_filter(bone.astype(float),smoothing_sigma_vox)
        smooth=ndi.gaussian_filter(gray*bone,smoothing_sigma_vox)/np.maximum(weight,1e-30)
    else:smooth=gray.copy()
    lo,hi=np.percentile(smooth[bone],percentiles)
    flat=bool(hi-lo<=max(1.,abs(lo),abs(hi))*1e-12)
    relative=np.zeros(gray.shape,float)
    relative[bone]=.5 if flat else np.clip((smooth[bone]-lo)/(hi-lo),0,1)
    trace=dict(method='within_bone_normalized_gaussian_robust_contrast',
        semantics='relative grayscale proxy; not absolute BMD or HU calibration',
        low_gray=float(lo),high_gray=float(hi),percentiles=list(percentiles),
        smoothing_sigma_vox=float(smoothing_sigma_vox),flat_contrast=flat)
    return relative,trace


def model_from_relative_ct(gray,bone_mask,body_mask,affine,*,header_unit_to_m,
        bone_material,tissue_material,stride=4,jitter=.23,seed=0,horizon_ratio=2.01,
        fixed_mask=None,smoothing_sigma_vox=.7):
    """One stratified material point per occupied coarse cell, jittered in-image.

    Jitter changes quadrature locations, not source intensities or fragment poses.
    Cell volumes and majority-material classification remain explicit. Bone
    stiffness and tensile/compressive failure strains sample the continuous native
    relative-density field. The monotone failure law is configurable and uncalibrated.
    """
    gray=np.asarray(gray,float);bone=np.asarray(bone_mask);body=np.asarray(body_mask)
    relative,contrast=relative_density_field(gray,bone,smoothing_sigma_vox=smoothing_sigma_vox)
    if body.shape!=gray.shape or not np.isin(body,[0,1]).all() or (bone.astype(bool)&~body.astype(bool)).any():
        raise ValueError('aligned binary body mask must include bone')
    if not isinstance(bone_material,RelativeDensityMaterial) or not isinstance(tissue_material,Material):
        raise ValueError('RelativeDensityMaterial and tissue Material required')
    _positive('header_unit_to_m',header_unit_to_m);_positive('horizon_ratio',horizon_ratio)
    if not isinstance(stride,(int,np.integer)) or stride<1:raise ValueError('positive integer stride required')
    if not isinstance(seed,(int,np.integer)) or seed<0:raise ValueError('nonnegative integer seed required')
    if not np.isfinite(jitter) or not 0<=jitter<=.35:raise ValueError('jitter must be in [0,.35]')
    a=np.asarray(affine,float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-15:
        raise ValueError('nonsingular affine required')
    axes=a[:3,:3]*header_unit_to_m;gram=axes.T@axes
    if not np.allclose(gram,np.diag(np.diag(gram)),rtol=1e-5,atol=1e-16):raise ValueError('sheared grids unsupported')
    if fixed_mask is not None:
        fm=np.asarray(fixed_mask)
        if fm.shape!=gray.shape or not np.isin(fm,[0,1]).all():raise ValueError('aligned binary fixed mask required')
    else:fm=np.zeros(gray.shape,bool)
    rng=np.random.default_rng(seed);shape=np.array(gray.shape);source=[];ids=[];volumes=[];fixed=[]
    native_volume=float(abs(np.linalg.det(axes)))
    for block in np.ndindex(*tuple((shape+stride-1)//stride)):
        lo=np.array(block)*stride;hi=np.minimum(lo+stride,shape)
        sl=tuple(slice(int(l),int(h)) for l,h in zip(lo,hi))
        kind=1 if np.mean(bone[sl])>=.5 else 2
        if kind==2 and np.mean(body[sl])<.5:continue
        eligible=(bone[sl]>0) if kind==1 else ((body[sl]>0)&~(bone[sl]>0))
        options=np.argwhere(eligible)+lo
        if not len(options):continue
        center=(lo+hi-1)/2;point=None
        for attempt in range(32):
            candidate=center+rng.uniform(-jitter,jitter,3)*(hi-lo)
            candidate=np.clip(candidate,lo,hi-1)
            near=np.clip(np.rint(candidate).astype(int)-lo,0,hi-lo-1)
            if eligible[tuple(near)]:point=candidate;break
        if point is None:point=options[np.argmin(np.sum((options-center)**2,axis=1))].astype(float)
        source.append(point);ids.append(kind);volumes.append(float(np.prod(hi-lo))*native_volume)
        support=np.clip(np.rint(center).astype(int),0,shape-1)
        fixed.append(bool(fm[tuple(support)]))
    source=np.array(source,float);ids=np.array(ids,int)
    if len(source)<2 or not (ids==1).any():raise ValueError('sampling removed bone; reduce stride')
    q=np.zeros(len(source));take=ids==1
    # Normalize trilinear interpolation at the bone boundary; outside tissue is
    # not treated as a zero-density bone sample.
    numerator=ndi.map_coordinates(relative,source[take].T,order=1,mode='nearest')
    denominator=ndi.map_coordinates(bone.astype(float),source[take].T,order=1,mode='nearest')
    q[take]=np.clip(numerator/np.maximum(denominator,1e-12),0,1)
    fields=bone_material.evaluate(q[take]);E=np.full(len(source),float(tissue_material.young_pa))
    critical=np.full(len(source),float(tissue_material.critical_stretch))
    compression=np.full(len(source),float(tissue_material.compressive_critical_stretch))
    E[take]=fields['young_pa'];critical[take]=fields['critical_stretch'];compression[take]=fields['compressive_critical_stretch']
    base=Material(bone_material.young_min_pa,bone_material.poisson,bone_material.mass_density_kg_m3,
        bone_material.tension_stretch_min,bone_material.compression_stretch_min)
    spacing=np.sqrt(np.diag(gram))*stride
    model=ParticleModel(source@axes.T+a[:3,3]*header_unit_to_m,volumes,ids,{1:base,2:tissue_material},
        horizon_m=float(spacing.max()*horizon_ratio),point_spacing_m=float(spacing.min()),
        fixed=np.array(fixed),young_pa=E,critical_stretch=critical,compressive_critical_stretch=compression)
    model.source_indices=source;model.source_relative_density=q
    model.ct_info=dict(shape=gray.shape,affine=a.copy(),header_unit_to_m=header_unit_to_m,gray=gray.copy(),
        source_gray=ndi.map_coordinates(gray,source.T,order=1,mode='nearest'),
        source_kind=np.where(bone,1,np.where(body,2,0)),relative_density_field=relative,
        relative_density_trace=contrast,bone_material=asdict(bone_material),tissue_material=asdict(tissue_material),
        stride=int(stride),sampling=dict(method='stratified_native_image_jitter',seed=int(seed),jitter=float(jitter),
            integration='coarse stratum physical volume; majority material',
            bone_volume_ratio=float(np.sum(model.volume[take])/(np.count_nonzero(bone)*native_volume))))
    return model


def gray_guided_fragments(relative_density,bone_mask,markers,*,spacing_m,gray_weight=3.):
    """Native bone reconstruction from computed component seeds, without cuts.

    Multi-source physical-distance geodesics favor propagation within denser
    image material. Shared fronts can therefore move into low-density zones.
    All component seeds and all source bone voxels are retained; poses are not
    changed. This refines visualization boundaries, not the solved crack state.
    """
    q=np.asarray(relative_density,float);bone=np.asarray(bone_mask);markers=np.asarray(markers)
    if q.ndim!=3 or q.shape!=bone.shape or q.shape!=markers.shape or not np.isfinite(q).all() or not np.isin(bone,[0,1]).all():
        raise ValueError('aligned finite relative density, binary bone and integer markers required')
    bone=bone.astype(bool)
    if (q[bone]<0).any() or (q[bone]>1).any() or not np.isfinite(markers).all() or not np.array_equal(markers,np.rint(markers)) or (markers<0).any() or (markers[~bone]>0).any():
        raise ValueError('relative density in [0,1] and nonnegative integer markers inside bone required')
    spacing=np.asarray(spacing_m,float)
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or (spacing<=0).any():raise ValueError('positive physical XYZ spacing required')
    _positive('gray_weight',gray_weight,True)
    coords=np.argwhere(bone);n=len(coords)
    if n==0 or not (markers>0).any():raise ValueError('nonempty bone and component seeds required')
    lut=np.full(bone.shape,-1,np.int32);lut[tuple(coords.T)]=np.arange(n,dtype=np.int32)
    rho=q[tuple(coords.T)];seed_label=markers[tuple(coords.T)].astype(np.int32)
    seeds=np.flatnonzero(seed_label>0);rows=[];cols=[];values=[];shape=np.array(bone.shape)
    for offset in np.ndindex(3,3,3):
        delta=np.array(offset)-1
        if tuple(delta)<=(0,0,0):continue
        destination=coords+delta;valid=np.all((destination>=0)&(destination<shape),axis=1)
        source_index=np.flatnonzero(valid);other=lut[tuple(destination[valid].T)]
        valid_edge=other>=0;source_index=source_index[valid_edge];other=other[valid_edge]
        length=np.linalg.norm(delta*spacing)
        weight=length*(1+gray_weight*((1-rho[source_index])**2+(1-rho[other])**2)*.5)
        rows.append(source_index);cols.append(other);values.append(weight)
    graph=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    graph=graph+graph.T
    distance,_,origins=dijkstra(graph,directed=False,indices=seeds,min_only=True,return_predecessors=True)
    unsupported=~np.isfinite(distance)
    if unsupported.any():
        _,near=cKDTree(coords[seeds]*spacing).query(coords[unsupported]*spacing)
        origins[unsupported]=seeds[near]
    labels=np.zeros(bone.shape,np.int32);labels[tuple(coords.T)]=seed_label[origins]
    if not np.array_equal(labels[markers>0],markers[markers>0]):raise RuntimeError('component seed preservation failure')
    trace=dict(method='native_26_neighbor_image_density_geodesic',gray_weight=float(gray_weight),
        seeded_components=int(len(np.unique(seed_label[seeds]))),represented_components=int(len(np.unique(labels[bone]))),
        source_bone_voxels=n,unreachable_bone_voxels=int(unsupported.sum()),
        semantics='native image boundary interpolation only; no fragment merging, deletion, added gap or pose changes')
    return labels,trace


def _idw(reference,values,queries):
    if len(reference)==1:return np.broadcast_to(values[0],(len(queries),values.shape[1])).copy()
    distance,near=cKDTree(reference).query(queries,k=min(8,len(reference)))
    weights=1/np.maximum(distance,1e-10)**2;weights/=weights.sum(1,keepdims=True)
    return np.einsum('nk,nkj->nj',weights,values[near])


def image_guided_source_fields(model,result,*,frame=-1,gray_weight=3.):
    """Interpolate solved motion within each computed bone component.

    Component seeds are mechanically computed IDs. Native labels use relative
    image-density geodesics. Soft tissue uses only soft-tissue points; bone
    motion never averages across distinct components. All IDs are retained.
    """
    if model.ct_info is None or 'relative_density_field' not in model.ct_info:
        raise ValueError('relative-image ParticleModel required')
    info=model.ct_info;kind=info['source_kind'];bone=kind==1;shape=tuple(info['shape'])
    axes=info['affine'][:3,:3]*info['header_unit_to_m']
    origin=info['affine'][:3,3]*info['header_unit_to_m']
    coords=np.argwhere(bone);world=coords@axes.T+origin
    bone_points=np.flatnonzero(model.material_ids==1)
    labels=result['fragment_ids'];markers=np.zeros(shape,np.int32)
    _,near=cKDTree(world).query(model.reference[bone_points],k=min(32,len(coords)))
    if near.ndim==1:near=near[:,None]
    for point,candidates in zip(bone_points,near):
        label=int(labels[point]);placed=False
        for candidate in candidates:
            at=tuple(coords[candidate])
            if markers[at] in (0,label):markers[at]=label;placed=True;break
        if not placed:raise ValueError('insufficient native bone seed support for distinct computed components')
    expected=set(map(int,np.unique(labels[bone_points])))
    if set(map(int,np.unique(markers[markers>0])))!=expected:
        raise ValueError('a computed component has no native seed support')
    native_labels,trace=gray_guided_fragments(info['relative_density_field'],bone,markers,
        spacing_m=np.linalg.norm(axes,axis=0),gray_weight=gray_weight)
    displacement=np.zeros(shape+(3,),float);damage=np.zeros(shape,float)
    motion=result['positions_m'][frame]-model.reference
    point_damage=result['damage_frames'][frame]
    for label in sorted(expected):
        take=labels==label;query=np.argwhere(native_labels==label);query_world=query@axes.T+origin
        values=np.column_stack([motion[take],point_damage[take]])
        sampled=_idw(model.reference[take],values,query_world)
        displacement[tuple(query.T)]=sampled[:,:3];damage[tuple(query.T)]=sampled[:,3]
    tissue=np.argwhere(kind==2);tissue_points=model.material_ids==2
    if len(tissue) and tissue_points.any():
        values=np.column_stack([motion[tissue_points],point_damage[tissue_points]])
        sampled=_idw(model.reference[tissue_points],values,tissue@axes.T+origin)
        displacement[tuple(tissue.T)]=sampled[:,:3];damage[tuple(tissue.T)]=sampled[:,3]
    trace.update(motion_interpolation='IDW8 within computed component; separate tissue field',
        original_component_ids=sorted(expected),all_components_retained=True)
    return dict(displacement_m_xyz=displacement,source_fragment_ids=native_labels,source_damage=damage,
        component_markers=markers,trace=trace)


def render_image_guided_ct(model,result,*,frame=-1,gray_weight=3.,air_gray=0.):
    """Forward CT transport using the native-density component/motion fields."""
    from .impact import _transport_ct_fields
    fields=image_guided_source_fields(model,result,frame=frame,gray_weight=gray_weight)
    rendered=_transport_ct_fields(model.ct_info,fields['displacement_m_xyz'],fields['source_fragment_ids'],
        fields['source_damage'],air_gray)
    rendered['source_fragment']=fields['source_fragment_ids']
    rendered['transport_diagnostics'].update(image_guided=fields['trace'],
        rendering='native gray-geodesic component interpolation, solved IDW8 motion, trilinear forward CT transport')
    return rendered
