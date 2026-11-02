import argparse
import json
from pathlib import Path
from fracture_algorithm import simulate_files, save_result

p=argparse.ArgumentParser()
p.add_argument('--ct',required=True)
p.add_argument('--mask',required=True)
p.add_argument('--output',required=True)
p.add_argument('--seed',type=int,default=20261029)
p.add_argument('--opening-ratio',type=float,default=.35)
p.add_argument('--motion-scale',type=float,default=1.)
p.add_argument('--max-translation-voxels',type=float,default=6.)
p.add_argument('--fragment-shifts-file',type=Path)
p.add_argument('--fragment-rotations-file',type=Path)
p.add_argument('--rotation-centers-file',type=Path)
p.add_argument('--max-rotation-deg',type=float,default=15.)
p.add_argument('--bind-zero-origin-mask',action='store_true')
a=p.parse_args()
manual=json.loads(a.fragment_shifts_file.read_text(encoding='utf-8')) if a.fragment_shifts_file else None
rotations=json.loads(a.fragment_rotations_file.read_text(encoding='utf-8')) if a.fragment_rotations_file else None
centers=json.loads(a.rotation_centers_file.read_text(encoding='utf-8')) if a.rotation_centers_file else None
r=simulate_files(a.ct,a.mask,recipe=6,seed=a.seed,opening_ratio=a.opening_ratio,
                 bind_zero_origin_mask=a.bind_zero_origin_mask,motion_scale=a.motion_scale,
                 max_translation_voxels=a.max_translation_voxels,fragment_shifts_xyz=manual,
                 fragment_rotations_deg=rotations,rotation_centers_xyz=centers,max_rotation_deg=a.max_rotation_deg)
save_result(r,a.output)
print(r['metadata']['status'],r['metadata']['actual_fragments'],r['confidence'])
if rotations is not None:print('rotation:',r['trace'].get('fragment_rotation',{}))
