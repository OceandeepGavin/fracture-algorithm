import unittest
import numpy as np
from fracture_algorithm.image_impact import (
    RelativeDensityMaterial, relative_density_field, model_from_relative_ct,
    gray_guided_fragments, image_guided_source_fields, render_image_guided_ct,
)
from fracture_algorithm.impact import Material,simulate_impact,ImpactConfig


class ImageImpact(unittest.TestCase):
    def test_relative_density_is_invariant_to_positive_gray_scale_and_offset(self):
        x=np.indices((9,7,5))[0].astype(float)
        bone=np.ones(x.shape,bool)
        a,ta=relative_density_field(x,bone)
        b,tb=relative_density_field(x*3.7+1000,bone)
        np.testing.assert_allclose(a,b,atol=1e-12)
        self.assertGreater(a[-1,3,2],a[0,3,2])

    def test_flat_gray_returns_uncertainty_without_rejecting(self):
        q,trace=relative_density_field(np.ones((5,5,5))*1000,np.ones((5,5,5),bool))
        self.assertTrue(trace['flat_contrast'])
        np.testing.assert_allclose(q,.5)

    def test_local_properties_are_monotone_and_not_absolute_bmd(self):
        material=RelativeDensityMaterial()
        fields=material.evaluate(np.array([0.,.25,.5,.75,1.]))
        for name in ('young_pa','critical_stretch','compressive_critical_stretch'):
            self.assertTrue((np.diff(fields[name])>0).all(),name)
        self.assertNotIn('density_g_cm3',fields)

    def build(self,seed=8,jitter=.23):
        shape=(12,12,16);q=np.indices(shape);gray=1000+100*q[0]+20*q[2]
        body=np.ones(shape,bool);bone=np.zeros(shape,bool);bone[2:10,2:10,2:14]=True
        affine=np.diag([1.,1.,1.,1.])
        model=model_from_relative_ct(gray,bone,body,affine,header_unit_to_m=.001,
            bone_material=RelativeDensityMaterial(),tissue_material=Material(2e5,.45,1000,.6),
            stride=2,jitter=jitter,seed=seed)
        return model,gray,bone

    def test_sampling_reproducible_non_cartesian_and_inside_material(self):
        a,_,bone=self.build();b,_,_=self.build();c,_,_=self.build(seed=9)
        np.testing.assert_array_equal(a.reference,b.reference)
        self.assertGreater(np.max(np.abs(a.reference-c.reference)),1e-6)
        self.assertGreater(np.std(a.source_indices[:,0]%2),.1)
        q=np.rint(a.source_indices).astype(int)
        np.testing.assert_array_equal(bone[tuple(q.T)],a.material_ids==1)
        self.assertGreater(np.ptp(a.critical[a.material_ids==1]),.0005)
        self.assertEqual(a.source_relative_density.shape,a.mass.shape)

    def test_irregular_model_retains_conservative_forces_and_zero_load(self):
        m,_,_=self.build();x=m.reference.copy();x[:,0]*=1.001
        f,U=m.elastic(x,m.alive)
        np.testing.assert_allclose(f.sum(0),0,atol=1e-8)
        r=simulate_impact(m,[],ImpactConfig(1e-7))
        self.assertEqual(r['broken_bonds'],0)
        np.testing.assert_allclose(r['position_m'],m.reference,atol=1e-14)

    def test_gray_geodesic_responds_to_weak_band_preserving_all_components(self):
        bone=np.ones((15,3,3),bool);q=np.ones(bone.shape)
        markers=np.zeros(bone.shape,int);markers[0,1,1]=1;markers[-1,1,1]=2
        plain,trace=gray_guided_fragments(q,bone,markers,spacing_m=[1,1,1],gray_weight=0)
        q[3:6,:,:]=0
        guided,trace=gray_guided_fragments(q,bone,markers,spacing_m=[1,1,1],gray_weight=10)
        plain_cut=np.where(plain[:,1,1]==2)[0].min()
        guided_cut=np.where(guided[:,1,1]==2)[0].min()
        self.assertLess(guided_cut,plain_cut)
        self.assertGreaterEqual(guided_cut,3);self.assertLessEqual(guided_cut,6)
        self.assertEqual(guided[0,1,1],1);self.assertEqual(guided[-1,1,1],2)
        self.assertTrue((guided[bone]>0).all())
        self.assertEqual(set(np.unique(guided)),{1,2})

    def test_gray_reconstruction_keeps_tiny_fragment_seeds(self):
        bone=np.ones((9,9,9),bool);q=np.indices(bone.shape)[0]/8
        markers=np.zeros(bone.shape,int)
        markers[1,1,1]=1;markers[7,7,7]=2;markers[4,4,4]=3
        labels,trace=gray_guided_fragments(q,bone,markers,spacing_m=[.001,.001,.001])
        self.assertEqual(set(np.unique(labels)),{1,2,3})
        self.assertEqual(labels[4,4,4],3)
        self.assertEqual(trace['represented_components'],3)

    def test_image_guided_ct_transport_identity_and_component_coverage(self):
        m,gray,bone=self.build();r=simulate_impact(m,[],ImpactConfig(1e-7))
        fields=image_guided_source_fields(m,r)
        self.assertEqual(fields['source_fragment_ids'].shape,gray.shape)
        self.assertTrue((fields['source_fragment_ids'][bone]>0).all())
        self.assertTrue((fields['source_fragment_ids'][~bone]==0).all())
        out=render_image_guided_ct(m,r)
        np.testing.assert_allclose(out['gray'],gray,atol=1e-6)
        np.testing.assert_array_equal(out['bone'],bone)

    def test_saved_relative_case_uses_gray_guided_ct_and_persists_material_fields(self):
        import tempfile,json
        from pathlib import Path
        from fracture_algorithm.impact import save_impact_result
        m,gray,bone=self.build();r=simulate_impact(m,[],ImpactConfig(1e-7))
        with tempfile.TemporaryDirectory() as t:
            out=save_impact_result(m,r,Path(t)/'relative')
            meta=json.loads((out/'metadata.json').read_text())
            self.assertTrue(meta['ct_transport']['image_guided']['all_components_retained'])
            with np.load(out/'dynamics.npz') as bundle:
                np.testing.assert_array_equal(bundle['critical_stretch'],m.critical)
                np.testing.assert_array_equal(bundle['source_relative_density'],m.source_relative_density)
            with np.load(out/'ct.npz') as ct:
                self.assertIn('source_fragment',ct.files)
                np.testing.assert_allclose(ct['gray'],gray,atol=1e-6)


if __name__=='__main__':unittest.main()
