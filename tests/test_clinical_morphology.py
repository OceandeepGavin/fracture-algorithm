import unittest
import numpy as np
from scipy import ndimage as ndi
from fracture_algorithm.morphology import MORPHOLOGIES,clinical_partition,simulate_morphology


def source():
    q=np.indices((28,28,64));r=np.sqrt((q[0]-14)**2+(q[1]-14)**2)
    radius=6+3*np.exp(-((q[2]-5)/5)**2)+3*np.exp(-((q[2]-58)/5)**2)
    bone=(r<radius)&(q[2]>1)&(q[2]<62)
    gray=np.full(bone.shape,1000.);gray[bone]=1400+500*(r[bone]/radius[bone])**2+70*np.sin(q[2][bone]/3)+25*np.cos(q[0][bone])
    gray[:2]=0;gray[-2:]=0;gray[:,:2]=0;gray[:,-2:]=0
    return gray,bone,np.diag([.6,.6,.6,1.])


def contacts(labels,a,b):
    return int(np.count_nonzero(ndi.binary_dilation(labels==a)&(labels==b)))


class ClinicalMorphology(unittest.TestCase):
    def test_catalogue_uses_current_seven_femoral_shaft_targets(self):
        self.assertEqual(set(MORPHOLOGIES),{'transverse','oblique','spiral','wedge_intact','wedge_fragmented','segmental_intact','segmental_fragmented'})
        self.assertEqual(MORPHOLOGIES['wedge_intact']['ao_reference'],'32B2')
        self.assertEqual(MORPHOLOGIES['segmental_intact']['ao_reference'],'32C2')

    def test_all_types_preserve_source_and_use_original_bdrd(self):
        gray,bone,a=source()
        for pattern in MORPHOLOGIES:
            with self.subTest(pattern=pattern):
                labels,crack,trace=clinical_partition(gray,bone,a,pattern=pattern,seed=13)
                np.testing.assert_array_equal(labels>0,bone)
                self.assertTrue(trace['original_bdrd_ast_unchanged'])
                self.assertTrue((~crack|bone).all())
                self.assertGreaterEqual(len(np.unique(labels[bone])),2)
                self.assertLessEqual(len(np.unique(labels[bone])),8)

    def test_wedge_retains_main_fragment_contact_but_segmental_does_not(self):
        g,b,a=source()
        wedge,_,_=clinical_partition(g,b,a,pattern='wedge_intact',seed=13)
        self.assertGreater(contacts(wedge,1,2),0)
        self.assertGreater(np.count_nonzero(wedge==3),0)
        segment,_,trace=clinical_partition(g,b,a,pattern='segmental_intact',seed=13)
        self.assertEqual(contacts(segment,1,2),0)
        self.assertGreater(trace['features']['central_segment_length_over_diameter'],1.)

    def test_spiral_is_not_an_oblique_plane_with_another_name(self):
        g,b,a=source()
        spiral,_,_=clinical_partition(g,b,a,pattern='spiral',seed=13,angle_deg=55)
        oblique,_,_=clinical_partition(g,b,a,pattern='oblique',seed=13,angle_deg=55)
        self.assertGreater(np.count_nonzero((spiral!=oblique)&b)/b.sum(),.02)

    def test_repeatable_and_variants_change_geometry(self):
        g,b,a=source()
        first,_,_=clinical_partition(g,b,a,pattern='oblique',seed=13,angle_deg=35)
        repeat,_,_=clinical_partition(g,b,a,pattern='oblique',seed=13,angle_deg=35)
        long,_,_=clinical_partition(g,b,a,pattern='oblique',seed=13,angle_deg=65)
        np.testing.assert_array_equal(first,repeat)
        self.assertGreater(np.count_nonzero(first!=long),100)

    def test_simulation_returns_native_ct_and_named_pattern(self):
        g,b,a=source()
        r=simulate_morphology(g,b,a,pattern='wedge_intact',seed=13,motion_scale=0)
        self.assertEqual(r['gray'].shape,g.shape)
        self.assertEqual(r['metadata']['morphology'],'wedge_intact')
        self.assertIn('score',r['confidence'])
        self.assertEqual(r['metadata']['actual_fragments'],3)
        self.assertTrue(np.isfinite(r['gray']).all())


if __name__=='__main__':unittest.main()
