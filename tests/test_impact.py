import unittest
import numpy as np
from fracture_algorithm.impact import (
    Material, DensityMaterial, SphereImpactor, ImpactConfig,
    ParticleModel, simulate_impact, model_from_ct, render_impact_ct,
)


def block(n=3, spacing=.001, critical=.02):
    x=np.indices((n,n,n)).reshape(3,-1).T*spacing
    mat=Material(young_pa=1e7, poisson=.3, mass_density_kg_m3=1500,
                 critical_stretch=critical)
    return ParticleModel(x, spacing**3, np.ones(len(x),int), {1:mat},
                         horizon_m=spacing*2.1, point_spacing_m=spacing)


class Mechanics(unittest.TestCase):
    def test_force_is_energy_gradient_and_rigid_motion_objective(self):
        m=block(); x=m.reference.copy(); x[:,0]*=1.005
        force, energy=m.elastic(x,m.alive)
        eps=1e-9; xp=x.copy(); xm=x.copy(); xp[5,1]+=eps; xm[5,1]-=eps
        derivative=(m.elastic(xp,m.alive)[1]-m.elastic(xm,m.alive)[1])/(2*eps)
        self.assertAlmostEqual(force[5,1],-derivative,delta=abs(derivative)*1e-5+1e-8)
        np.testing.assert_allclose(force.sum(0),0,atol=1e-10)
        angle=.8; R=np.array([[np.cos(angle),-np.sin(angle),0],
                             [np.sin(angle),np.cos(angle),0],[0,0,1]])
        fr,er=m.elastic(x@R.T+.01,m.alive)
        np.testing.assert_allclose(fr,force@R.T,atol=1e-9)
        self.assertAlmostEqual(er,energy,places=12)

    def test_fracture_irreversible_and_dissipates_energy(self):
        m=block(critical=.001); x=m.reference*1.01
        before=m.elastic(x,m.alive)[1]
        alive,loss,count=m.break_bonds(x,m.alive)
        self.assertGreater(count,0)
        self.assertAlmostEqual(before-m.elastic(x,alive)[1],loss,places=12)
        again,loss2,count2=m.break_bonds(m.reference,alive)
        np.testing.assert_array_equal(again,alive)
        self.assertEqual(count2,0); self.assertEqual(loss2,0)

    def test_fracture_cannot_create_energy_under_mixed_compression(self):
        base=block(); m=ParticleModel(base.reference,base.volume,base.material_ids,
            {1:Material(1e7,.49,1000,.01)},horizon_m=base.horizon,point_spacing_m=base.spacing)
        x=base.reference*.95+np.random.default_rng(0).normal(0,.00003,base.reference.shape)
        alive,loss,count=m.break_bonds(x,m.alive)
        self.assertGreaterEqual(loss,0)
        self.assertAlmostEqual(loss,m.elastic(x,m.alive)[1]-m.elastic(x,alive)[1],places=12)

    def test_ballistic_impactor_and_zero_load_intact(self):
        m=block(); sphere=SphereImpactor(.1,.002,[.1,.1,.1],[1,0,0],1e5)
        r=simulate_impact(m,[sphere],ImpactConfig(duration_s=1e-5,record_every=1))
        np.testing.assert_allclose(r['impactor_positions_m'][-1,0], [.10001,.1,.1],atol=1e-13)
        self.assertEqual(r['broken_bonds'],0)
        self.assertLess(r['diagnostics']['relative_energy_residual'],1e-10)

    def test_contact_transfers_momentum_and_energy_converges(self):
        errors=[]
        for scale in [.4,.2]:
            m=block(critical=1.)
            sphere=SphereImpactor(.001,.001,[.001,.001,.0032],[0,0,-2],1e4)
            r=simulate_impact(m,[sphere],ImpactConfig(duration_s=8e-5,dt_scale=scale,record_every=10))
            self.assertGreater(np.max(r['history']['contact_force_n']),0)
            self.assertLess(r['diagnostics']['relative_momentum_residual'],1e-10)
            self.assertGreater(np.linalg.norm((r['velocity_m_s']*m.mass[:,None]).sum(0)),0)
            errors.append(r['diagnostics']['relative_energy_residual'])
        self.assertLess(errors[-1],.03)
        self.assertLessEqual(errors[-1],errors[0]*1.2+1e-8)

    def test_density_mapping_and_ct_transport_identity(self):
        gray=np.arange(125.).reshape(5,5,5); bone=np.zeros_like(gray,bool); bone[1:4,1:4,1:4]=1
        tissue=np.ones_like(bone);tissue[4,4,4]=False
        affine=np.diag([2.,3.,4.,1.]); affine[:3,3]=[10,20,30]
        mapping=DensityMaterial(hu_to_density_slope=.001,hu_to_density_intercept=.5,
            modulus_coefficient_pa=1e9,modulus_exponent=2.,mass_density_kg_m3=1700,critical_stretch=.01)
        soft=Material(1e5,.4,1000,.3)
        m=model_from_ct(gray,bone,tissue,affine,header_unit_to_m=.001,
                        bone_material=mapping,tissue_material=soft,stride=1)
        idx=np.flatnonzero(m.material_ids==1)[0]
        xyz=m.source_indices[idx]
        np.testing.assert_allclose(m.reference[idx],(affine@np.r_[xyz,1])[:3]*.001)
        self.assertAlmostEqual(m.young[idx],1e9*(gray[tuple(xyz)]*.001+.5)**2)
        r=simulate_impact(m,[],ImpactConfig(duration_s=1e-7))
        rendered=render_impact_ct(m,r)
        np.testing.assert_allclose(rendered['gray'],gray,atol=1e-8)
        np.testing.assert_array_equal(rendered['bone'],bone)

    def test_invalid_units_or_density_are_not_silently_guessed(self):
        with self.assertRaises(ValueError):
            Material(-1,.3,1000,.01)
        with self.assertRaises(ValueError):
            SphereImpactor(0,.001,[0,0,0],[1,0,0],1e4)

    def test_bulk_modulus_and_angular_momentum(self):
        m=block(); strain=.001
        _,energy=m.elastic(m.reference*(1+strain),m.alive)
        expected=np.sum(4.5*m.bulk*strain**2*m.volume)
        self.assertAlmostEqual(energy,expected,places=12)
        velocity=np.cross(np.array([0,0,3.]),m.reference-m.reference.mean(0))
        r=simulate_impact(m,[],ImpactConfig(duration_s=2e-5),initial_velocity_m_s=velocity)
        self.assertLess(r['diagnostics']['angular_momentum_residual_kg_m2_s'],1e-18)
        np.testing.assert_allclose(r['fragment_kinematics']['1']['angular_velocity_rad_s'],[0,0,3],atol=.001)

    def test_new_contact_uses_current_coordinates_not_original_bonds(self):
        from fracture_algorithm.impact import _self_contact
        m=block(n=4); x=m.reference.copy()
        # These nodes start outside their mutual horizon.
        i=0;j=len(x)-1
        self.assertGreater(np.linalg.norm(x[i]-x[j]),m.horizon)
        x[j]=x[i]+[.0005,0,0]
        f,U,penetration=_self_contact(m,x,1e4)
        self.assertGreater(U,0);self.assertGreater(penetration,0)
        np.testing.assert_allclose(f.sum(0),0,atol=1e-12)

    def test_stress_is_tensile_under_homogeneous_expansion(self):
        m=block(); stress=m.reference_stress(m.reference*1.001,m.alive)
        self.assertEqual(stress.shape,(27,3,3))
        self.assertGreater(np.trace(stress,axis1=1,axis2=2).mean(),0)

    def test_irregular_reference_is_not_preloaded_by_self_contact(self):
        from fracture_algorithm.impact import _self_contact
        base=block(); ref=base.reference.copy();ref[0,0]+=.0003
        m=ParticleModel(ref,base.volume,base.material_ids,base.materials,
            horizon_m=base.horizon,point_spacing_m=base.spacing)
        f,U,_=_self_contact(m,ref,1e4)
        self.assertEqual(U,0)
        np.testing.assert_array_equal(f,0)

    def test_saved_bundle_and_optional_accelerator_equivalence(self):
        import tempfile
        from pathlib import Path
        import fracture_algorithm.impact as impact
        m=block(); x=m.reference*1.004
        fast=m.elastic(x,m.alive)
        kernel=impact.elastic_kernel
        try:
            impact.elastic_kernel=None
            slow=m.elastic(x,m.alive)
        finally: impact.elastic_kernel=kernel
        np.testing.assert_allclose(fast[0],slow[0],atol=1e-10)
        self.assertAlmostEqual(fast[1],slow[1],places=12)
        r=simulate_impact(m,[],ImpactConfig(1e-7))
        with tempfile.TemporaryDirectory() as t:
            path=impact.save_impact_result(m,r,Path(t)/'run')
            self.assertTrue((path/'dynamics.npz').is_file())
            self.assertTrue((path/'metadata.json').is_file())

    def test_impact_itself_generates_separated_fragments(self):
        x=np.indices((5,5,9)).reshape(3,-1).T*.001
        m=ParticleModel(x,1e-9,np.ones(len(x),int),
            {1:Material(1e7,.3,1500,.01)},horizon_m=.0021,point_spacing_m=.001,fixed=x[:,2]==0)
        sphere=SphereImpactor(.01,.001,[.006,.002,.004],[-10,0,0],1e6)
        r=simulate_impact(m,[sphere],ImpactConfig(.0006,dt_scale=.8))
        self.assertGreater(r['fragment_ids'].max(),1)
        self.assertGreater(r['diagnostics']['fracture_dissipation_j'],0)
        self.assertLess(r['diagnostics']['relative_energy_residual'],.001)

    def test_nifti_loader_rejects_misaligned_masks(self):
        import tempfile
        from pathlib import Path
        import nibabel as nib
        from fracture_algorithm.impact import load_impact_model
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); gray=np.ones((3,3,3))*1000
            a=np.diag([1.,1.,1.,1.]);bad=a.copy();bad[0,3]=2
            nib.save(nib.Nifti1Image(gray,a),root/'ct.nii')
            nib.save(nib.Nifti1Image(np.ones(gray.shape,np.uint8),bad),root/'bone.nii')
            nib.save(nib.Nifti1Image(np.ones(gray.shape,np.uint8),a),root/'body.nii')
            with self.assertRaisesRegex(ValueError,'align'):
                load_impact_model(root/'ct.nii',root/'bone.nii',root/'body.nii',
                    header_unit_to_m=.001,bone_material=DensityMaterial(.001,0,1e9,2,1800,.01),
                    tissue_material=Material(1e5,.4,1000,.3))

    def test_viscous_loss_is_accounted_and_nonnegative(self):
        base=block(); m=ParticleModel(base.reference,base.volume,base.material_ids,
            {1:Material(1e7,.3,1500,.1,bond_viscosity_pa_s=1000)},
            horizon_m=base.horizon,point_spacing_m=base.spacing)
        velocity=(m.reference-m.reference.mean(0))*10
        r=simulate_impact(m,[],ImpactConfig(2e-5,dt_scale=.2,record_every=1),initial_velocity_m_s=velocity)
        self.assertGreater(r['diagnostics']['viscous_dissipation_j'],0)
        self.assertLess(r['diagnostics']['relative_energy_residual'],.005)

    def test_tissue_transmits_force_to_bone(self):
        base=block(); ids=np.where(base.reference[:,0]==0,1,2)
        m=ParticleModel(base.reference,base.volume,ids,
            {1:Material(1e7,.3,1500,.02),2:Material(1e5,.45,1000,.4)},
            horizon_m=.0021,point_spacing_m=.001)
        v=np.zeros_like(m.reference);v[ids==2,0]=.1
        r=simulate_impact(m,[],ImpactConfig(duration_s=1e-5),initial_velocity_m_s=v)
        self.assertGreater(np.max(np.abs(r['velocity_m_s'][ids==1])),0)
        self.assertLess(r['diagnostics']['relative_momentum_residual'],1e-10)

    def test_support_impulse_closes_momentum_budget(self):
        base=block(); m=ParticleModel(base.reference,base.volume,base.material_ids,
            base.materials,horizon_m=base.horizon,point_spacing_m=base.spacing,
            fixed=base.reference[:,2]==0)
        sphere=SphereImpactor(.001,.001,[.001,.001,.0032],[0,0,-2],1e4)
        r=simulate_impact(m,[sphere],ImpactConfig(duration_s=8e-5))
        self.assertGreater(np.linalg.norm(r['diagnostics']['support_impulse_n_s']),0)
        self.assertLess(r['diagnostics']['relative_momentum_residual'],1e-10)
        np.testing.assert_array_equal(r['position_m'][m.fixed],m.reference[m.fixed])


if __name__=='__main__': unittest.main()
