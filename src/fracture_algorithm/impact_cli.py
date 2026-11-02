"""NIfTI + explicit JSON physical inputs -> force-driven impact results."""
import argparse
import json
from pathlib import Path
from .impact import (Material,DensityMaterial,SphereImpactor,ImpactConfig,
    load_impact_model,simulate_impact,save_impact_result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('ct','bone-mask','body-mask','settings','output'):
        p.add_argument('--'+flag,required=True)
    p.add_argument('--fixed-mask')
    args=p.parse_args(); cfg=json.loads(Path(args.settings).read_text(encoding='utf-8'))
    model=load_impact_model(args.ct,args.bone_mask,args.body_mask,
        header_unit_to_m=cfg['header_unit_to_m'],
        bone_material=DensityMaterial(**cfg['bone_material']),
        tissue_material=Material(**cfg['tissue_material']),
        stride=cfg.get('stride',1),horizon_ratio=cfg.get('horizon_ratio',3.01),
        fixed_mask_path=args.fixed_mask)
    result=simulate_impact(model,[SphereImpactor(**i) for i in cfg['impactors']],
        ImpactConfig(**cfg['integration']))
    save_impact_result(model,result,args.output,air_gray=cfg.get('air_gray',0.))
    print(json.dumps(dict(output=str(Path(args.output).resolve()),
        diagnostics=result['diagnostics'],confidence=result['confidence']),indent=2))


if __name__=='__main__': main()
