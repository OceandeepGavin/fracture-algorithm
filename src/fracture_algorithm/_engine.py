"""Replayable native CT fractures from exact original BDRD/watershed cells.

The simulator uses targets offline to deform image and labels together. Its
returned single-channel image retains the surrounding raw-CT background.
"""
import ast,hashlib,heapq,random,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk

SCHEMA='trwm.online_longbone_fracture.v1'
class SimulationRejected(ValueError):pass

def reconcile_rejections(path,epoch,offset):
 path=Path(path)
 if not path.exists():return
 keep=[]
 for line in path.read_text().splitlines():
  try:row=json.loads(line)
  except ValueError:break
  if row['epoch']<epoch or row['epoch']==epoch and row['offset']<offset:keep.append(row)
 tmp=path.with_suffix('.recovery.tmp');tmp.write_text(''.join(json.dumps(x)+'\n' for x in keep));tmp.replace(path)

def task_source(key):return key.split('::')[1] if key.startswith('aug::') else key

def training_tasks(records,train_ids,recipes=4):
 records={r['id']:r for r in records};tasks=[]
 if recipes<1:raise ValueError('positive simulation recipe count required')
 for key in train_ids:
  if key not in records or records[key]['split']!='train':raise ValueError('only frozen longbone TRAIN sources may train')
  tasks.append(key);tasks.extend(f'aug::{key}::{slot}' for slot in range(recipes))
 return tasks

def realization_seed(source,recipe,epoch):
 return int.from_bytes(hashlib.sha256(f'{SCHEMA}|{source}|{recipe}|{epoch}'.encode()).digest()[:4],'little')

@lru_cache(maxsize=2)
def _original_source(path):
 source=Path(path).read_text(encoding='utf-8-sig');names={'ConvertMasktoBinaryMask','DilateorErodeMaskImage','GenerateDistanceMap','NormalizeBoneAreainCTImage','GenerateRandomnessParameter','GenerateBDRDMap','WatershedSegmentation'}
 nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
 if {n.name for n in nodes}!=names:raise ValueError('original BDRD/watershed functions missing')
 return compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),hashlib.sha256(Path(path).read_bytes()).hexdigest()

def original_cells(gray,bone,affine,original,seed,level):
 values=np.asarray(gray)[np.asarray(bone,bool)];values=values[values!=0]
 if not len(values) or not np.isfinite(values).all() or float(np.ptp(values))<=0:raise SimulationRejected('original BDRD requires a finite nonconstant nonzero bone intensity range')
 code,sha=_original_source(str(original));spacing=np.linalg.norm(affine[:3,:3],axis=0)
 im=sitk.GetImageFromArray(gray.transpose(2,1,0));im.SetSpacing(spacing.tolist())
 mask=sitk.GetImageFromArray(bone.transpose(2,1,0).astype(np.uint8));mask.CopyInformation(im)
 class MemoryImages:
  def __getattr__(self,name):return getattr(sitk,name)
  def ReadImage(self,name):return {'native_ct':im,'target_mask':mask}[name]
 ns={'np':np,'sitk':MemoryImages(),'random':random.Random(seed),'SaveNIIGZImage':lambda *_:None};exec(code,ns)
 bdrd=ns['GenerateBDRDMap']('native_ct','target_mask',dilate_msk=False)
 if not np.isfinite(bdrd).all():raise SimulationRejected('original BDRD returned nonfinite values')
 fine=sitk.GetArrayFromImage(ns['WatershedSegmentation'](sitk.GetImageFromArray(bdrd),lev=level)).transpose(2,1,0).astype(np.int32)
 return fine,{'original_sha256':sha,'original_bdrd_ast_unchanged':True,'level':level,'debug_writes_intercepted':True}

def agglomerate_cells(fine,bone,affine,wanted,seed):
 fine=np.where(bone,fine,0).astype(np.int32)
 if not bone.any() or not (fine>0).any():raise SimulationRejected('empty original watershed partition')
 missing=bone&(fine==0)
 if missing.any():
  indices=ndi.distance_transform_edt(fine==0,sampling=np.linalg.norm(affine[:3,:3],axis=0),return_distances=False,return_indices=True)
  fine[missing]=fine[tuple(indices[:,missing])]
 # Split disconnected occurrences explicitly; never pretend disconnected pieces
 # share a single connected identity, and never delete small source components.
 cells=np.zeros(fine.shape,np.int32);number=0
 for old,box in enumerate(ndi.find_objects(fine),1):
  if box is None:continue
  cc,n=ndi.label((fine[box]==old)&bone[box]);view=cells[box]
  for k in range(1,n+1):number+=1;view[cc==k]=number
 if number<2:raise SimulationRejected('original watershed has fewer than two cells; no plane fallback')
 coords=np.nonzero(bone);ids=cells[bone];sizes=np.bincount(ids,minlength=number+1)
 centers=np.stack([np.bincount(ids,weights=q,minlength=number+1)/np.maximum(sizes,1) for q in coords],axis=1)
 physical=centers@np.asarray(affine[:3,:3]).T
 adjacency={k:set() for k in range(1,number+1)}
 for axis in range(3):
  lo=[slice(None)]*3;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None);a,b=cells[tuple(lo)],cells[tuple(hi)];valid=(a>0)&(b>0)&(a!=b)
  pairs=np.unique(np.sort(np.stack([a[valid],b[valid]],axis=1),axis=1),axis=0)
  for a,b in pairs:adjacency[int(a)].add(int(b));adjacency[int(b)].add(int(a))
 components=[];unseen=set(adjacency)
 while unseen:
  todo=[min(unseen)];component=[];unseen.remove(todo[0])
  while todo:
   node=todo.pop();component.append(node)
   for neighbor in adjacency[node]&unseen:unseen.remove(neighbor);todo.append(neighbor)
  components.append(component)
 count=min(number,len(components)+max(1,int(wanted)-1))
 if count>32:raise SimulationRejected('too many disconnected source components for bounded simulator')
 rng=np.random.default_rng(seed);seeds=[max(c,key=lambda k:sizes[k]) for c in components]
 while len(seeds)<count:
  candidates=np.array(sorted(set(adjacency)-set(seeds)));distance=np.min(np.linalg.norm(physical[candidates,None]-physical[np.array(seeds)][None],axis=2),axis=1)
  score=distance*rng.uniform(.65,1.35,len(candidates));seeds.append(int(candidates[np.argmax(score)]))
 distance={k:float('inf') for k in adjacency};territory={};queue=[]
 for label,node in enumerate(seeds,1):distance[node]=0.;territory[node]=label;heapq.heappush(queue,(0.,label,node))
 while queue:
  d,label,node=heapq.heappop(queue)
  if d!=distance[node] or territory[node]!=label:continue
  for neighbor in sorted(adjacency[node]):
   candidate=d+float(np.linalg.norm(physical[node]-physical[neighbor]))+1e-6
   if candidate<distance[neighbor]:distance[neighbor]=candidate;territory[neighbor]=label;heapq.heappush(queue,(candidate,label,neighbor))
 lookup=np.zeros(number+1,np.int32)
 for old,new in territory.items():lookup[old]=new
 output=lookup[cells]
 # Partition coverage/connectivity are reported by the public scoring API.
 return output,{'original_connected_cells':number,'source_components6':len(components),'fragments':count,'restored_original_watershed_line_voxels':int(missing.sum()),'new_plane_surfaces':False,'source_voxels_dropped':0,'agglomeration':'connected original-cell graph territories; no new plane generator'}

def _cross_contacts(ids):
 contacts=0
 for axis in np.ndindex(3,3,3):
  d=np.asarray(axis)-1
  if not np.any(d) or tuple(d)<(0,0,0):continue
  low=tuple(slice(max(0,-int(x)),ids.shape[i]-max(0,int(x))) for i,x in enumerate(d));high=tuple(slice(max(0,int(x)),ids.shape[i]-max(0,-int(x))) for i,x in enumerate(d));a,b=ids[low],ids[high]
  contacts+=int(np.count_nonzero((a>0)&(b>0)&(a!=b)))
 return contacts

def displace_native(gray,labels,affine,shifts):
 gray=np.asarray(gray,np.float32);labels=np.asarray(labels,np.int32);a=np.asarray(affine,float);bone=labels>0
 if gray.shape!=labels.shape or not bone.any() or bone.all():raise SimulationRejected('aligned bone and surrounding CT required')
 unique=np.unique(labels[bone]);vectors={int(k):np.asarray(shifts[int(k)]) for k in unique}
 if any(v.shape!=(3,) or not np.array_equal(v,np.rint(v)) for v in vectors.values()):raise ValueError('integer native-grid translations required')
 pad=np.max(np.abs(np.stack(list(vectors.values()))),axis=0).astype(int)+2;shape=np.asarray(gray.shape)+2*pad
 if np.prod(shape)>16000000:raise SimulationRejected('generated native volume exceeds bounded online memory budget')
 ids=np.zeros(tuple(shape),np.int32);destinations={};collision=np.zeros(tuple(shape),bool)
 for lab in unique:
  source=np.argwhere(labels==lab);dest=source+pad+vectors[int(lab)].astype(int)
  if np.any(dest<0) or np.any(dest>=shape):raise SimulationRejected('source clipping')
  collision[tuple(dest.T)] |= ids[tuple(dest.T)]>0
  ids[tuple(dest.T)]=lab;destinations[int(lab)]=(source,dest)
 contacts=_cross_contacts(ids)
 indices=ndi.distance_transform_edt(bone,return_distances=False,return_indices=True);background=gray[tuple(indices)]
 # Keep every original CT voxel, replace only the bone being moved, and extend
 # FOV by edge background. Gray and identities use identical integer transforms.
 out=np.pad(gray,[(int(p),int(p)) for p in pad],mode='edge');source_box=tuple(slice(int(p),int(p+n)) for p,n in zip(pad,gray.shape));inside=out[source_box];inside[bone]=background[bone]
 for lab,(source,dest) in destinations.items():out[tuple(dest.T)]=gray[tuple(source.T)]
 original=np.zeros(ids.shape,bool);original[source_box]=bone;vacancy=original&(ids==0);new_affine=a.copy();new_affine[:3,3]-=a[:3,:3]@pad
 trailing=[(0,(-int(n))%8) for n in shape];out=np.pad(out,trailing,mode='edge');ids=np.pad(ids,trailing);vacancy=np.pad(vacancy,trailing)
 collision=np.pad(collision,trailing)
 return {'gray':out,'collision_mask':collision,'bone':ids>0,'fragment':ids,'vacancy':vacancy,'affine':new_affine,'trace':{'schema':SCHEMA,'padding_xyz':pad.tolist(),'integer_shifts_xyz':{str(k):v.astype(int).tolist() for k,v in vectors.items()},'source_bone_voxels':int(bone.sum()),'output_bone_voxels':int((ids>0).sum()),'collision_voxels':int(collision.sum()),'clipped_source_voxels':0,'cross_fragment26contacts':int(contacts),'fragments':len(unique),'source_spacing_preserved':True,'background_rule':'all original nonbone CT retained except moved-bone occupancy; vacated bone replaced with nearest original nonbone sample; padding edge extension','bone_gray_samples_preserved':not bool(collision.any()),'overlap_composition':'last fragment wins; overlap explicitly retained in collision_mask','vacancy_semantics':'vacated original support, not pure interfragment-gap truth'}}

def generate_fracture(gray,bone,affine,original,*,seed,recipe):
 if recipe==5:
  return generate_intersecting_fracture(gray,bone,affine,original,seed=seed)
 if not np.asarray(bone).any():raise SimulationRejected('empty source bone')
 if recipe not in range(4):raise ValueError('unknown recipe')
 levels=[.1,.05,.2,.1];wanted=[2,3,4,6][recipe]
 fine,legacy=original_cells(gray,bone,affine,original,seed,levels[recipe]);labels,partition=agglomerate_cells(fine,bone,affine,wanted,seed)
 labs=np.unique(labels[labels>0]);centers=np.array([np.argwhere(labels==k).mean(0) for k in labs]);directions=(centers-centers.mean(0))/np.maximum(centers.std(0),1.)
 rng=np.random.default_rng(seed);base=np.rint(directions*rng.uniform(2.,4.)).astype(int);attempts=[]
 for factor in [1.,1.5,2.,3.,4.,6.]:
  shifts={int(k):np.rint(v*factor).astype(int) for k,v in zip(labs,base)}
  try:result=displace_native(gray,labels,affine,shifts)
  except SimulationRejected as exc:attempts.append(str(exc));continue
  result['trace'].update(legacy);result['trace'].update(partition);result['trace'].update(seed=int(seed),recipe=int(recipe),opening_multiplier=factor,rejected_motion_attempts=attempts)
  return result
 raise SimulationRejected('bounded original-cell opening rejected: '+'; '.join(attempts))


def _junction_patches(labels):
 """Count local 2-D patches where at least three source fragments meet."""
 labels=np.asarray(labels,np.int32)
 total=0
 for ax0,ax1 in ((0,1),(0,2),(1,2)):
  take=[slice(None)]*3; patches=[]
  for d0,d1 in ((0,0),(1,0),(0,1),(1,1)):
   sl=take.copy();sl[ax0]=slice(d0,labels.shape[ax0]-1+d0)
   sl[ax1]=slice(d1,labels.shape[ax1]-1+d1)
   patches.append(labels[tuple(sl)])
  stack=np.sort(np.stack(patches,axis=0),axis=0)
  total+=int(np.sum((stack[0]>0)&((stack[1]!=stack[0]).astype(int)+
                              (stack[2]!=stack[1]).astype(int)+
                              (stack[3]!=stack[2]).astype(int)>=2)))
 return total


def _source_partition_from_motion(output,source_shape):
 ids=output['fragment'];trace=output['trace'];pad=np.asarray(trace['padding_xyz'],int)
 before=np.zeros(source_shape,np.int32)
 for label,shift in trace['integer_shifts_xyz'].items():
  lab=int(label);xyz=np.argwhere(ids==lab)-pad-np.asarray(shift,int)
  if np.any(xyz<0) or np.any(xyz>=np.asarray(source_shape)):
   raise SimulationRejected('inverse fragment motion leaves source bounds')
  before[tuple(xyz.T)]=lab
 return before


def generate_intersecting_fracture(gray,bone,affine,original,*,seed,max_attempts=16):
 """Cut a local three-piece wedge with two meeting BDRD-perturbed surfaces."""
 gray=np.asarray(gray,np.float32);bone=np.asarray(bone,bool);affine=np.asarray(affine,float)
 if gray.shape!=bone.shape or affine.shape!=(4,4):raise ValueError('aligned CT, mask and affine required')
 if not bone.any():raise SimulationRejected('empty source bone')
 source_components,source_count=ndi.label(bone)
 source_sizes=np.bincount(source_components[bone])
 keep=int(np.argmax(source_sizes[1:])+1)
 removed=int(bone.sum()-source_sizes[keep])
 if removed>max(2,int(.001*bone.sum())):
  raise SimulationRejected('source bone has multiple substantial disconnected parts')
 bone=source_components==keep
 xyz=np.argwhere(bone);physical=xyz@affine[:3,:3].T+affine[:3,3]
 center=np.median(physical,axis=0);values,vectors=np.linalg.eigh(np.cov((physical-center).T))
 order=np.argsort(values)[::-1]
 if values[order[0]]<3*values[order[1]]:raise SimulationRejected('no clear long-bone axis')
 axis=vectors[:,order[0]]
 if axis[np.argmax(np.abs(axis))]<0:axis=-axis
 axial=(physical-center)@axis
 # Reuse the unchanged original BDRD/watershed cells for local surface texture.
 fine,legacy=original_cells(gray,bone,affine,original,seed,.1)
 rng=np.random.default_rng(seed);lookup=rng.uniform(-1,1,int(fine.max())+1)
 texture=ndi.gaussian_filter(lookup[fine],sigma=1.2)[tuple(xyz.T)]
 texture=.30*float(np.min(np.linalg.norm(affine[:3,:3],axis=0)))*texture
 grid_axis=int(np.argmax(np.abs(affine[:3,:3].T@axis)))
 direction=int(np.sign(np.dot(affine[:3,grid_axis],axis))) or 1
 attempts=[]
 orientations=(0.,np.pi/4,np.pi/2,3*np.pi/4)
 for direction_index,angle in enumerate(orientations[:max_attempts]):
  transverse=np.cos(angle)*vectors[:,order[1]]+np.sin(angle)*vectors[:,order[2]]
  side=(physical-center)@transverse
  radius=float(np.quantile(np.abs(side),.90))
  if radius<=0:continue
  for width_ratio in (.06,.10,.04):
   half_width=width_ratio*radius;slope=.28
   first=-half_width+slope*side+texture
   second=half_width-slope*side-texture
   midpoint=(first+second)/2
   lower=(axial<first)&((axial<second)|(axial<midpoint))
   upper=(axial>=second)&((axial>=first)|(axial>=midpoint))
   middle=~(lower|upper)
   if np.any(lower&upper):continue
   labels=np.zeros(bone.shape,np.int32);valid=True
   for lab,selected in ((1,lower),(2,middle),(3,upper)):
    member=np.zeros(bone.shape,bool);member[tuple(xyz[selected].T)]=True
    labels[member]=lab
   junctions=_junction_patches(labels)
   for distance in range(3,7):
    shift=np.zeros(3,int);shift[grid_axis]=direction*distance
    try:result=displace_native(gray,labels,affine,{1:-shift,2:np.zeros(3,int),3:shift})
    except SimulationRejected as exc:attempts.append(str(exc));continue
    result['trace'].update(legacy)
    result['trace'].update(generator='original_bdrd_crossing_wedge_v2',recipe=5,seed=int(seed),
     source_surface_junction_patches=junctions,source_fragment_voxels=[int((labels==k).sum()) for k in (1,2,3)],
     removed_isolated_source_voxels=removed,
     crossing_offset_radius_ratio=width_ratio,crossing_slope=slope,
     crossing_orientation_radians=float(angle),
     surface_texture='original BDRD watershed cell texture; 1.2-voxel geometric filtering',
     opening_voxels_each=distance,opening_mm_each=float(distance*np.linalg.norm(affine[:3,grid_axis])),
     rejected_motion_attempts=attempts)
    return result
 raise SimulationRejected('intersecting BDRD wedge rejected: '+'; '.join(attempts[-5:]))
