import numpy as np
from scipy import ndimage as ndi

def cut_geometry(generated):
    """Transport paired original cut faces using recorded integer transforms.

    Gap is the empty lattice swept between corresponding faces, a procedural
    geometric proxy. It is neither the entire vacancy nor future healing gold.
    """
    ids=np.asarray(generated['fragment']);trace=generated.get('trace',{})
    shifts={int(k):np.asarray(v,int) for k,v in trace['integer_shifts_xyz'].items()}
    rigid=trace.get('rigid_fragment_transforms')
    before=np.zeros_like(ids)
    if 'source_fragment_id_before_crack' in generated:
        before=np.asarray(generated['source_fragment_id_before_crack'])
    else:
        for label,shift in shifts.items():
            xyz=np.argwhere(ids==label)-shift
            if (xyz<0).any() or (xyz>=np.asarray(ids.shape)).any():raise ValueError('inverse fragment transform out of grid')
            if before[tuple(xyz.T)].any():raise ValueError('inverse fragment transform collision')
            before[tuple(xyz.T)]=label
    def forward(points,labels):
        if not rigid:return points+np.stack([shifts[int(k)] for k in labels])
        output=np.empty(points.shape,float)
        for label in np.unique(labels):
            use=labels==label;matrix=np.asarray(rigid[str(label)]['source_to_target_voxel'])
            output[use]=points[use]@matrix[:3,:3].T+matrix[:3,3]
        return output
    def mark(mask,points):
        xyz=np.rint(points).astype(int)
        valid=np.all((xyz>=0)&(xyz<np.asarray(ids.shape)),axis=1)
        mask[tuple(xyz[valid].T)]=True
    gap=np.zeros(ids.shape,bool);surface=np.zeros_like(gap);pairs=0
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        a=before[tuple(left)];b=before[tuple(right)];p=np.argwhere((a>0)&(b>0)&(a!=b))
        if not len(p):continue
        q=p.copy();q[:,axis]+=1
        l=a[tuple(p.T)];r=b[tuple(p.T)]
        u=forward(p,l);v=forward(q,r)
        mark(surface,u);mark(surface,v);pairs+=len(p)
        steps=np.ceil(np.max(np.abs(v-u),axis=1)).astype(int)
        for j in range(int(steps.max())+1):
            active=j<=steps
            xyz=np.rint(u[active]+(v[active]-u[active])*np.minimum(1,j/np.maximum(steps[active],1))[:,None]).astype(int)
            mark(gap,xyz)
    if 'source_crack_mask' in generated:
        source_crack=np.asarray(generated['source_crack_mask'],bool)
        for label,shift in shifts.items():
            p=np.argwhere(source_crack&(before==label))
            xyz=np.rint(forward(p,np.full(len(p),label,int))).astype(int) if len(p) else p
            valid=np.all((xyz>=0)&(xyz<np.asarray(ids.shape)),axis=1)
            gap[tuple(xyz[valid].T)]=True
    gap&=ids==0
    surface&=ids>0
    fallback=False
    if not gap.any() and pairs:
        # A wedge tip can put the paired source faces on opposite sides of a
        # moved third fragment.  Retain only empty voxels close to two moved
        # fragments and to their transported cut faces.
        labels=sorted(shifts)
        radius=max(2.,1.+max(float(np.linalg.norm(shifts[a]-shifts[b]))
                           for a in labels for b in labels if a<b))
        distances=np.stack([ndi.distance_transform_edt(ids!=lab) for lab in labels])
        second=np.partition(distances,1,axis=0)[1]
        near_faces=ndi.distance_transform_edt(~surface)<=radius
        gap=(ids==0)&(second<=radius)&near_faces
        fallback=bool(gap.any())
    if not gap.any() or not surface.any():raise ValueError('no opened paired cut interface')
    return gap,surface,{'method':('transported_original_faces_rigid_line_sweep_v2' if rigid else 'transported_original_adjacent_fragment_faces_integer_line_sweep_v1'),
                       'paired_source_faces':pairs,'paired_fragment_distance_fallback':fallback,
                       'gap_semantics':'procedural geometric cut separation proxy, not future healing gold'}
