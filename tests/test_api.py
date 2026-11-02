import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import nibabel as nib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fracture_algorithm import simulate, simulate_files, save_result, SimulationRejected
from fracture_algorithm import api, _engine


class AlgorithmTests(unittest.TestCase):
    def test_background_and_moved_ct_samples_are_retained(self):
        gray,bone,a=self.fixture()
        result=simulate(gray,bone,a,seed=20261030,recipe=0)
        pad=np.asarray(result['trace']['padding_xyz'])
        box=tuple(slice(int(p),int(p+n)) for p,n in zip(pad,gray.shape))
        unchanged=(~bone)&(~result['bone'][box])
        self.assertGreater(np.count_nonzero(unchanged),0)
        np.testing.assert_array_equal(result['gray'][box][unchanged],gray[unchanged])
        for label,shift in result['trace']['integer_shifts_xyz'].items():
            target=np.argwhere(result['fragment']==int(label))
            source=target-pad-np.asarray(shift)
            np.testing.assert_array_equal(result['gray'][tuple(target.T)],gray[tuple(source.T)])

    def test_failed_generation_returns_zero_score_and_explicit_status(self):
        gray,bone,a=self.fixture()
        with patch.object(api,'generate_fracture',side_effect=SimulationRejected('one watershed cell')):
            result=simulate(gray,bone,a)
        self.assertEqual(result['confidence']['score'],0)
        self.assertEqual(result['metadata']['status'],'no_fracture_generated')
        np.testing.assert_array_equal(result['gray'],gray)

    def test_overlap_and_contact_return_candidates_and_lower_score(self):
        gray,bone,a=self.fixture();z=np.indices(bone.shape)[2]
        labels=np.where(bone,np.where(z<28,1,2),0)
        for shifts in ({1:[0,0,0],2:[0,0,0]}, {1:[0,0,2],2:[0,0,-2]}):
            candidate=_engine.displace_native(gray,labels,a,shifts)
            with patch.object(api,'generate_fracture',return_value=candidate):
                result=simulate(gray,bone,a)
            self.assertLess(result['confidence']['score'],1)
            self.assertTrue(result['confidence']['components'])
    def fixture(self):
        x,y,z=np.indices((32,24,56))
        bone=((x-16)**2+(y-12)**2<49)&(z>4)&(z<51)
        gray=(-700+x*11+z*19).astype('float32')
        gray[bone]=500+220*np.cos(z[bone]*.31)**2+40*np.cos(x[bone]*.7)
        return gray,bone,np.diag([.7,.9,1.2,1.])

    def test_replay_raw_fidelity_geometry_and_no_input_mutation(self):
        gray,bone,a=self.fixture();before=gray.copy()
        first=simulate(gray,bone,a,seed=20261030,recipe=0)
        again=simulate(gray,bone,a,seed=20261030,recipe=0)
        np.testing.assert_array_equal(first['gray'],again['gray'])
        np.testing.assert_array_equal(gray,before)
        np.testing.assert_array_equal(np.sort(first['gray'][first['bone']]),np.sort(gray[bone]))
        self.assertFalse((first['gap']&first['bone']).any())
        self.assertTrue(first['gap'].any())
        self.assertEqual(first['qc']['cross_fragment26contacts'],0)

    def test_file_interface_and_saved_roundtrip(self):
        gray,bone,a=self.fixture()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);ct=d/'ct.nii.gz';mask=d/'mask.nii.gz'
            nib.save(nib.Nifti1Image(gray,a),ct)
            nib.save(nib.Nifti1Image(bone.astype('uint8'),a),mask)
            result=simulate_files(ct,mask,seed=20261030)
            path=save_result(result,d/'result')
            with np.load(path/'result.npz') as z:
                np.testing.assert_array_equal(z['gray'],result['gray'])
            with self.assertRaises(FileExistsError):save_result(result,d/'result')
            bad=a.copy();bad[0,3]=10
            nib.save(nib.Nifti1Image(bone.astype('uint8'),bad),mask)
            with self.assertRaises(ValueError):simulate_files(ct,mask)

    def test_invalid_inputs_rejected(self):
        gray,bone,a=self.fixture()
        with self.assertRaises(ValueError):simulate(gray,bone[:2],a)
        with self.assertRaises(ValueError):simulate(gray,bone,a,recipe=4)
        with self.assertRaises(ValueError):simulate(gray,bone*2,a)
        with self.assertRaises(ValueError):simulate(gray,bone,np.zeros((4,4)))
        gray[0,0,0]=np.nan
        with self.assertRaises(ValueError):simulate(gray,bone,a)


if __name__=='__main__':unittest.main()
