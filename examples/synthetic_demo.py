"""Fully synthetic, reproducible demo; no external CT dataset required."""
from pathlib import Path
import json
import numpy as np
from fracture_algorithm import simulate, save_result

def phantom():
    x,y,z=np.indices((32,24,56))
    bone=((x-16)**2+(y-12)**2<49)&(z>4)&(z<51)
    gray=(-700+x*11+z*19).astype('float32')
    gray[bone]=500+220*np.cos(z[bone]*.31)**2+40*np.cos(x[bone]*.7)
    return gray,bone,np.diag([.7,.9,1.2,1.])

if __name__=='__main__':
    gray,bone,affine=phantom()
    for recipe in (0,2,5):
        result=simulate(gray,bone,affine,seed=20261030,recipe=recipe)
        save_result(result,Path('demo_output')/f'recipe_{recipe}')
        print(json.dumps(dict(recipe=recipe,score=result['confidence']['score'],
                             fragments=result['metadata']['actual_fragments'])))
