import unittest
import numpy as np
from scipy import ndimage as ndi
from fracture_algorithm._rigid_motion import rigid_matrix, rotate_fragments
from fracture_algorithm._anatomical_motion import warp_tissue


class RotationTests(unittest.TestCase):
    def fixture(self):
        x,y,z=np.indices((32,32,32))
        gray=(80+.5*x+.3*y+.8*z).astype('float32')
        labels=np.zeros(gray.shape,np.int32)
        labels[7:13,8:12,9:17]=1;labels[21:25,21:25,21:25]=2
        return gray,labels,np.diag([2.,1.,1.5,1.]),np.ones_like(labels,bool)

    def test_physical_rotation_center_order_and_inverse(self):
        center=np.array([10.,11.,12.]);shift=np.array([1,2,3]);spacing=np.array([2.,1.,3.])
        matrix=rigid_matrix(center,[0,0,90],shift,spacing)
        np.testing.assert_allclose((matrix@np.r_[center,1])[:3],center+shift,atol=1e-12)
        point=center+[1,0,0]
        np.testing.assert_allclose((matrix@np.r_[point,1])[:3],center+shift+[0,2,0],atol=1e-12)
        np.testing.assert_allclose(np.linalg.inv(matrix)@matrix,np.eye(4),atol=1e-12)
        physical=np.diag(spacing)@matrix[:3,:3]@np.diag(1/spacing)
        np.testing.assert_allclose(physical.T@physical,np.eye(3),atol=1e-12)
        combined=rigid_matrix([0,0,0],[90,90,0],[0,0,0],[1,1,1])
        np.testing.assert_allclose((combined@np.array([1,0,0,1]))[:3],[0,0,-1],atol=1e-12)

    def test_gray_and_label_use_same_inverse_transform(self):
        gray,labels,a,body=self.fixture()
        r=rotate_fragments(gray,labels,a,{1:[1,0,0],2:[0,0,0]},body,{1:[11,-5,7]},max_rotation_deg=20)
        t=r['trace']['rigid_fragment_transforms']['1']
        inverse=np.asarray(t['target_to_source_voxel']);xyz=np.argwhere(r['fragment']==1)
        source=xyz@inverse[:3,:3].T+inverse[:3,3]
        expected=80+.5*source[:,0]+.3*source[:,1]+.8*source[:,2]
        np.testing.assert_allclose(r['gray'][tuple(xyz.T)],expected,atol=2e-5)
        sampled=ndi.map_coordinates((labels==1).astype('uint8'),source.T,order=0,prefilter=False)
        self.assertTrue(sampled.all())
        np.testing.assert_array_equal(r['fragment']==2,labels==2)
        self.assertTrue(np.any(np.asarray(t['actual_rotation_deg'])!=0))
        np.testing.assert_array_equal(a,r['affine'])

    def test_body_constraint_scales_rotation_without_leaving_tissue(self):
        gray,labels,a,_=self.fixture();body=labels>0
        r=rotate_fragments(gray,labels,a,{1:[0,0,0],2:[0,0,0]},body,{1:[0,0,35]},max_rotation_deg=40)
        self.assertFalse((r['bone']&~body).any())
        actual=r['trace']['fragment_rotation']['actual_deg']['1']
        self.assertLess(abs(actual[2]),35)
        self.assertEqual(r['trace']['fragment_rotation']['requested_deg']['1'],[0,0,35])

    def test_rotation_drives_tissue_even_when_translation_is_zero(self):
        gray,labels,a,body=self.fixture()
        r=rotate_fragments(gray,labels,a,{1:[0,0,0],2:[0,0,0]},body,{1:[0,0,12]})
        moved,field,audit=warp_tissue(gray,r['fragment'],{1:[0,0,0],2:[0,0,0]},body,np.diag(a)[:3],
            rigid_transforms=r['trace']['rigid_fragment_transforms'])
        self.assertGreater(float(np.linalg.norm(field,axis=-1).max()),.01)
        self.assertTrue(np.isfinite(moved).all())
        self.assertGreater(audit['minimum_backward_jacobian'],0)


if __name__=='__main__':unittest.main()
