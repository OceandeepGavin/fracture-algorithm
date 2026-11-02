import unittest
import numpy as np
from fracture_algorithm._anatomical_motion import constrain_shifts, warp_tissue


class AnatomicalMotionTests(unittest.TestCase):
    def test_manual_feasible_shift_is_honored_and_zero_limit_stays_still(self):
        labels=np.zeros((20,20,20),np.int32);labels[7:12,7:12,7:12]=1
        body=np.ones_like(labels,bool)
        shifts,audit=constrain_shifts(labels,{1:[2,-1,0]},body,np.ones(3),max_translation_voxels=4,locked_ids={1})
        np.testing.assert_array_equal(shifts[1],[2,-1,0])
        shifts,audit=constrain_shifts(labels,{1:[2,-1,0]},body,np.ones(3),max_translation_voxels=0)
        np.testing.assert_array_equal(shifts[1],[0,0,0])

    def test_manual_large_shift_is_projected_and_reported(self):
        labels=np.zeros((12,12,12),np.int32);labels[4:8,4:8,4:8]=1
        body=np.ones_like(labels,bool)
        shifts,audit=constrain_shifts(labels,{1:[20,0,0]},body,np.ones(3),max_translation_voxels=3,locked_ids={1})
        self.assertLessEqual(np.linalg.norm(shifts[1]),3)
        self.assertEqual(audit['requested_shifts_xyz']['1'],[20,0,0])
        self.assertNotEqual(audit['actual_shifts_xyz']['1'],[20,0,0])

    def test_fragments_stay_inside_tissue_and_native_fov(self):
        shape=(24,24,32);x,y,z=np.indices(shape)
        body=((x-12)**2+(y-12)**2<10**2)
        ids=np.zeros(shape,np.int32)
        ids[((x-12)**2+(y-12)**2<4**2)&(z<16)]=1
        ids[((x-12)**2+(y-12)**2<4**2)&(z>=16)]=2
        shifts,audit=constrain_shifts(ids,{1:[-15,0,-8],2:[15,0,8]},body,np.ones(3))
        for label,shift in shifts.items():
            target=np.argwhere(ids==label)+shift
            self.assertTrue(np.all(target>=0));self.assertTrue(np.all(target<np.asarray(shape)))
            self.assertTrue(body[tuple(target.T)].all())
        self.assertEqual(audit['bone_outside_body_voxels'],0)

    def test_soft_tissue_motion_is_zero_at_skin_and_finite(self):
        x,y,z=np.indices((24,24,32));body=((x-12)**2+(y-12)**2<10**2)
        tissue=(100+x+y+z).astype('float32');ids=np.zeros(body.shape,np.int32)
        ids[((x-12)**2+(y-12)**2<4**2)&(z>5)&(z<26)]=1
        image,field,audit=warp_tissue(tissue,ids,{1:[2,0,0]},body,np.ones(3))
        self.assertTrue(np.isfinite(image).all())
        self.assertEqual(float(np.max(np.abs(field[~body]))),0)
        self.assertGreater(audit['minimum_backward_jacobian'],0)


if __name__=='__main__':unittest.main()
