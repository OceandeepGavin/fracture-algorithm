import unittest
from unittest.mock import patch
import numpy as np
from fracture_algorithm import simulate


class RotationAPITests(unittest.TestCase):
    def fixture(self):
        x,y,z=np.indices((32,24,56))
        bone=((x-16)**2+(y-12)**2<49)&(z>4)&(z<51)
        gray=(100+x+2*y+.5*z).astype('float32');gray[bone]+=500
        fine=np.where(bone,z//4+1,0).astype('int32')
        return gray,bone,np.diag([.7,.9,1.2,1.]),fine

    def test_zero_rotation_keeps_all_existing_arrays_exact(self):
        gray,bone,a,fine=self.fixture()
        with patch('fracture_algorithm._local_few.original_cells',return_value=(fine,{})):
            base=simulate(gray,bone,a,motion_scale=0)
            zero=simulate(gray,bone,a,motion_scale=0,fragment_rotations_deg={4:[0,0,0]})
            disabled=simulate(gray,bone,a,motion_scale=0,fragment_rotations_deg={4:[0,12,0]},max_rotation_deg=0)
        self.assertEqual(base['metadata']['status'],'candidate')
        for key,value in base.items():
            if isinstance(value,np.ndarray):
                np.testing.assert_array_equal(value,zero[key],err_msg=key)
                np.testing.assert_array_equal(value,disabled[key],err_msg=key)

    def test_public_rotation_custom_center_and_gap_transport(self):
        gray,bone,a,fine=self.fixture()
        pivot=[16.,12.,26.]
        with patch('fracture_algorithm._local_few.original_cells',return_value=(fine,{})):
            r=simulate(gray,bone,a,motion_scale=0,fragment_rotations_deg={4:[0,7,0]},rotation_centers_xyz={4:pivot})
        self.assertEqual(r['metadata']['status'],'candidate')
        t=r['trace']['rigid_fragment_transforms']['4']
        self.assertEqual(t['center_xyz'],pivot)
        self.assertGreater(abs(t['actual_rotation_deg'][1]),0)
        self.assertFalse((r['bone']&~r['body_mask']).any())
        self.assertTrue(r['gap'].any())
        self.assertFalse((r['gap']&r['bone']).any())
        self.assertFalse((r['fracture_surface']&~r['bone']).any())
        self.assertGreater(float(np.linalg.norm(r['soft_tissue_displacement_xyz'],axis=-1).max()),0)

    def test_rotation_arguments_validated_before_generation(self):
        gray,bone,a,_=self.fixture()
        for arguments in [dict(fragment_rotations_deg={4:[1,2]}),
                          dict(fragment_rotations_deg={4:[0,np.nan,0]}),
                          dict(max_rotation_deg=-1),
                          dict(rotation_centers_xyz={4:[1,2,3]}),
                          dict(recipe=0,fragment_rotations_deg={4:[0,1,0]})]:
            with self.assertRaises(ValueError):simulate(gray,bone,a,**arguments)


if __name__=='__main__':unittest.main()
