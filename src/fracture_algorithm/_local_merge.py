"""Actually merge original fine watershed regions, retaining 4--5 shaft pieces."""
import numpy as np
from scipy import ndimage as ndi

def merge_fragments(fine,mask,spacing_xyz=(1,1,1)):
    q=np.argwhere(mask);lo,hi=q[:,0].min(),q[:,0].max();stats=[]
    for lab in np.unique(fine[fine>0]):
        points=np.argwhere(fine==lab);center=points.mean(0)
        stats.append({'original_id':int(lab),'count':len(points),'center_zyx':center,'relative_z':float((center[0]-lo)/max(1,hi-lo))})
    minimum=max(100,int(mask.sum()*.001))
    local=[s for s in stats if .30<=s['relative_z']<=.74 and minimum<=s['count']<=mask.sum()*.15]
    if len(local)>5:local=sorted(local,key=lambda x:x['count'],reverse=True)[:5]
    local=sorted(local,key=lambda x:x['center_zyx'][0])
    if len(local)<4:raise ValueError(f'original watershed has only {len(local)} viable local cells; no fake fragments added')
    low=max((s for s in stats if s['relative_z']<.30),key=lambda x:x['count'])
    high=max((s for s in stats if s['relative_z']>.74),key=lambda x:x['count'])
    chosen=[low,high]+local;mapping={s['original_id']:i+1 for i,s in enumerate(chosen)}
    for s in stats:
        if s['original_id'] in mapping:continue
        if s['relative_z']<.30:target=1
        elif s['relative_z']>.74:target=2
        else:
            distance=[np.linalg.norm((s['center_zyx']-p['center_zyx'])*np.asarray(spacing_xyz)[::-1]) for p in chosen]
            target=int(np.argmin(distance))+1
        mapping[s['original_id']]=target
    coarse=np.zeros(fine.shape,np.uint16)
    for old,new in mapping.items():coarse[fine==old]=new
    missing=mask&(coarse==0)
    indices=ndi.distance_transform_edt(coarse==0,sampling=np.asarray(spacing_xyz)[::-1],return_distances=False,return_indices=True)
    nearest=coarse[tuple(indices)];coarse[missing]=nearest[missing];coarse[~mask]=0
    assert np.array_equal(coarse>0,mask)
    repaired=0
    for lab in np.unique(coarse[coarse>0]):
        cc,n=ndi.label(coarse==lab)
        if n<2:continue
        sizes=np.bincount(cc.ravel());sizes[0]=0;largest=sizes.argmax()
        for component in range(1,n+1):
            if component==largest:continue
            orphan=cc==component;neighbors=coarse[ndi.binary_dilation(orphan)&~orphan]
            neighbors=neighbors[(neighbors>0)&(neighbors!=lab)]
            if not len(neighbors):raise ValueError('isolated source region without neighboring fragment')
            coarse[orphan]=np.bincount(neighbors).argmax();repaired+=int(orphan.sum())
    components={str(lab):int(ndi.label(coarse==lab)[1]) for lab in np.unique(coarse[coarse>0])}
    actual_mapping={}
    for old in mapping:
        values,counts=np.unique(coarse[fine==old],return_counts=True)
        actual_mapping[old]=int(values[0]) if len(values)==1 else {int(v):int(n) for v,n in zip(values,counts)}
    metadata={'main_fragments':2,'local_small_fragments':len(local),'total_fragments':2+len(local),'original_total_fragments':len(stats),'actual_old_to_new_id_mapping':actual_mapping,'pre_connectivity_id_mapping':mapping,'retained_local_original_ids':[s['original_id'] for s in local],'restored_internal_watershed_line_voxels':int(missing.sum()),'orphan_voxels_reattached_to_adjacent_fragment':repaired,'source_voxels_dropped':0,'coarse_components':components,'selection_rule':{'local_centroid_relative_z':[.30,.74],'minimum_source_cell_voxels':minimum,'maximum_source_cell_fraction':.15,'target_local_cells':[4,5]},'rule_change':'new explicit region agglomeration of original lev0.1 cells and restoration of merged zero-lines; not unchanged original watershed output','visibility_only_filter':False}
    return coarse,metadata
