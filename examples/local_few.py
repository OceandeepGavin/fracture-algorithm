import argparse
from fracture_algorithm import simulate_files, save_result

p=argparse.ArgumentParser()
p.add_argument('--ct',required=True)
p.add_argument('--mask',required=True)
p.add_argument('--output',required=True)
p.add_argument('--seed',type=int,default=20261029)
p.add_argument('--opening-ratio',type=float,default=.35)
p.add_argument('--bind-zero-origin-mask',action='store_true')
a=p.parse_args()
r=simulate_files(a.ct,a.mask,recipe=6,seed=a.seed,opening_ratio=a.opening_ratio,
                 bind_zero_origin_mask=a.bind_zero_origin_mask)
save_result(r,a.output)
print(r['metadata']['status'],r['metadata']['actual_fragments'],r['confidence'])
