"""Runnable non-force CT phantom demo; no clinical data files required."""
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from fracture_algorithm import simulate_morphology,save_morphology_result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    q=np.indices((40,40,96));r=np.sqrt((q[0]-20)**2+(q[1]-20)**2)
    bone=(r<8)&(q[2]>3)&(q[2]<92);body=r<18
    gray=np.zeros(bone.shape,np.float32);gray[body]=1000
    gray[bone]=1300+1000*(r[bone]/8)**4+70*np.sin(q[2][bone]/4)
    affine=np.diag([.6,.6,.6,1.])
    result=simulate_morphology(gray,bone,affine,pattern='wedge_fragmented',local_fragments=2,seed=20261029)
    out=save_morphology_result(result,args.output)
    nib.save(nib.Nifti1Image(gray,affine),out/'original_phantom_ct.nii.gz')
    print('Synthetic phantom, not clinical CT:',out)


if __name__=='__main__':main()
