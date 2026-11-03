import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
from test_clinical_morphology import source


class MorphologyRelease(unittest.TestCase):
    def test_default_motion_includes_automatic_rotation_and_can_be_disabled(self):
        from fracture_algorithm import simulate_morphology
        g,b,a=source()
        moving=simulate_morphology(g,b,a,pattern='wedge_fragmented',seed=13)
        requested=moving['trace']['fragment_rotation']['requested_deg']
        self.assertTrue(any(np.any(v) for v in requested.values()))
        still=simulate_morphology(g,b,a,pattern='wedge_fragmented',seed=13,
                                  motion_scale=0,rotation_scale=0)
        self.assertTrue(all(not np.any(v) for v in still['trace']['integer_shifts_xyz'].values()))
        self.assertNotIn('rigid_fragment_transforms',still['trace'])

    def test_existing_api_reports_the_installed_package_version(self):
        from fracture_algorithm import simulate,__version__
        g,b,a=source()
        self.assertEqual(simulate(g,b,a,seed=13)['metadata']['version'],__version__)

    def test_public_nonforce_api_and_nonbinary_mask(self):
        from fracture_algorithm import simulate_morphology
        g,b,a=source()
        bad=b.astype(float)*2
        with self.assertRaisesRegex(ValueError,'binary'):
            simulate_morphology(g,bad,a)

    def test_long_axis_parallel_to_world_x_remains_finite_without_dynamics(self):
        from fracture_algorithm import simulate_morphology
        g,b,a=source()
        a[:3,:3]=np.array([[0,0,.6],[0,.6,0],[-.6,0,0]])
        original_import=__import__
        def no_mechanics(name,*args,**kwargs):
            if any(s in name for s in ('impact','peridynamic','particle','cohesive')):
                raise AssertionError('mechanics dependency: '+name)
            return original_import(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=no_mechanics):
            r=simulate_morphology(g,b,a,pattern='wedge_intact',seed=13,motion_scale=0)
        self.assertTrue(np.isfinite(r['gray']).all())
        self.assertEqual(r['metadata']['generation_mode'],'non_force_clinical_BDRD')
        self.assertFalse(r['metadata']['mechanics_used'])

    def test_native_nifti_roundtrip_and_rotation(self):
        from fracture_algorithm import simulate_morphology,save_morphology_result
        g,b,a=source();g0=g.copy();b0=b.copy()
        r=simulate_morphology(g,b,a,pattern='wedge_intact',seed=13,
            fragment_rotations_deg={3:[0,0,4]})
        with tempfile.TemporaryDirectory() as d:
            output=save_morphology_result(r,Path(d)/'case')
            image=nib.load(output/'simulated_ct.nii.gz')
            np.testing.assert_allclose(image.affine,a,atol=1e-6)
            np.testing.assert_allclose(image.get_fdata(),r['gray'])
            self.assertEqual(image.shape,g.shape)
            labels=nib.load(output/'fragment_labels.nii.gz').get_fdata()
            np.testing.assert_array_equal(labels,r['fragment'])
            self.assertTrue((output/'source_crack_mask.nii.gz').is_file())
        np.testing.assert_array_equal(g,g0);np.testing.assert_array_equal(b,b0)
        self.assertIn('rigid_fragment_transforms',r['trace'])
        self.assertIn('output_component_sizes',r['confidence']['morphology_diagnostics'])

    def test_cli_generates_ct_without_force_arguments(self):
        g,b,a=source()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            nib.save(nib.Nifti1Image(g.astype(np.float32),a),d/'ct.nii.gz')
            nib.save(nib.Nifti1Image(b.astype(np.uint8),a),d/'mask.nii.gz')
            p=subprocess.run([sys.executable,'-m','fracture_algorithm.morphology_cli',
                '--ct',str(d/'ct.nii.gz'),'--mask',str(d/'mask.nii.gz'),
                '--output',str(d/'out'),'--pattern','oblique','--angle-deg','40',
                '--motion-scale','0'],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertTrue((d/'out/simulated_ct.nii.gz').is_file())
            meta=json.loads((d/'out/metadata.json').read_text())
            self.assertEqual(meta['metadata']['version'],'0.9.0')
            self.assertEqual(meta['metadata']['morphology'],'oblique')

    def test_sheared_grid_is_rejected_before_distance_geometry(self):
        from fracture_algorithm.morphology import clinical_partition
        g,b,a=source();a[0,1]=.2
        with self.assertRaisesRegex(ValueError,'shear'):
            clinical_partition(g,b,a)


if __name__=='__main__':unittest.main()
