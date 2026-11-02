import unittest
import numpy as np
from fracture_algorithm._anatomical_motion import constrain_shifts, warp_tissue


class AnatomicalMotionTests(unittest.TestCase):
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
