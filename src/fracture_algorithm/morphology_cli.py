"""Command line for non-force BDRD morphology and native CT synthesis."""
import argparse
import json
from .morphology import MORPHOLOGIES,simulate_morphology_files,save_morphology_result


def main(argv=None):
    p=argparse.ArgumentParser(description='Non-force BDRD morphology fracture simulation with CT images')
    p.add_argument('--ct',required=True);p.add_argument('--mask',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--pattern',choices=MORPHOLOGIES,default='wedge_intact')
    p.add_argument('--seed',type=int,default=20261029)
    p.add_argument('--position',type=float,default=.5)
    p.add_argument('--angle-deg',type=float)
    p.add_argument('--twist-deg',type=float,default=170.)
    p.add_argument('--azimuth-deg',type=float,default=0.)
    p.add_argument('--segment-length-diameters',type=float,default=2.)
    p.add_argument('--local-fragments',type=int)
    p.add_argument('--roughness-ratio',type=float,default=.12)
    p.add_argument('--bdrd-level',type=float,default=.025)
    p.add_argument('--opening-ratio',type=float,default=.30)
    p.add_argument('--motion-scale',type=float,default=1.)
    p.add_argument('--rotation-scale',type=float,default=1.)
    p.add_argument('--max-translation-voxels',type=float,default=8.)
    p.add_argument('--max-rotation-deg',type=float,default=12.)
    p.add_argument('--fragment-shifts-xyz',type=json.loads,help='JSON object: fragment ID to native XYZ integer translation')
    p.add_argument('--fragment-rotations-deg',type=json.loads,help='JSON object: fragment ID to CT-grid physical XYZ angles')
    p.add_argument('--bind-zero-origin-mask',action='store_true')
    a=vars(p.parse_args(argv));output=a.pop('output');ct=a.pop('ct');mask=a.pop('mask')
    result=simulate_morphology_files(ct,mask,**a)
    path=save_morphology_result(result,output)
    print(json.dumps(dict(output=str(path),mode=result['metadata']['generation_mode'],
        actual_fragments=result['metadata']['actual_fragments'],confidence=result['confidence']['score'])))


if __name__=='__main__':main()
