import unittest
import numpy as np
from fracture_algorithm._ct_reconstruction import reconstruct_ct


class CTReconstructionTests(unittest.TestCase):
    def fixture(self):
        x,y,z=np.indices((18,18,24));ct=(80+2*x+3*y+.5*z).astype('float32')
        bone=(x>=6)&(x<=11)&(y>=6)&(y<=11)&(z>=5)&(z<=18)
        ct[bone]=1500
        pad=np.array([3,3,3]);shape=np.array(ct.shape)+2*pad
        ids=np.zeros(shape,'int32');gray=np.zeros(shape,'float32')
        target=np.argwhere(bone)+pad+[2,0,0];ids[tuple(target.T)]=1;gray[tuple(target.T)]=1500
        return ct,bone,dict(gray=gray,bone=ids>0,fragment=ids,trace={'padding_xyz':pad.tolist()})

    def test_repair_linear_soft_tissue_without_bone_ghosts(self):
        ct,bone,r=self.fixture();out=reconstruct_ct(ct,bone,r,np.eye(4))
        box=tuple(slice(3,3+n) for n in ct.shape)
        x,y,z=np.indices(ct.shape);expected=80+2*x+3*y+.5*z
        repaired=out['inpainted_region_mask'][box]
        self.assertTrue(repaired.any())
        np.testing.assert_allclose(out['gray'][box][repaired],expected[repaired],atol=.1)
        np.testing.assert_array_equal(out['gray'][r['bone']],r['gray'][r['bone']])
        unchanged=(~repaired)&(~r['bone'][box])
        np.testing.assert_array_equal(out['gray'][box][unchanged],ct[unchanged])

    def test_no_edge_repetition_and_unknown_padding_explicit(self):
        ct,bone,r=self.fixture();out=reconstruct_ct(ct,bone,r,np.eye(4))
        unknown=~out['source_fov_mask']&~r['bone']
        self.assertEqual(np.ptp(out['gray'][unknown]),0)
        self.assertTrue(np.all(out['image_confidence'][unknown]==0))
        self.assertTrue(np.all(out['image_confidence'][r['bone']]==1))
        self.assertTrue(np.isfinite(out['gray']).all())


if __name__=='__main__':unittest.main()
