import unittest
import numpy as np
from scipy import ndimage as ndi


class MorphologyTissue(unittest.TestCase):
    def test_vacated_bone_gets_local_tissue_texture_and_keeps_transported_bone(self):
        from fracture_algorithm._morphology_tissue import reconstruct_morphology_ct
        q=np.indices((40,40,56));radius=np.sqrt((q[0]-20)**2+(q[1]-20)**2)
        body=radius<18;bone=(radius<5)&(q[2]>3)&(q[2]<52)
        rng=np.random.default_rng(4)
        tissue=1000+18*np.sin(q[0]/1.7)+9*np.cos(q[1]/2.3)+rng.normal(0,5,q.shape[1:])
        ct=np.where(body,tissue,0).astype(np.float32);ct[bone]=2200
        labels=np.zeros(bone.shape,np.int32);labels[np.roll(bone,5,axis=0)]=1
        transported=ct.copy();transported[labels>0]=2200
        result=dict(gray=transported,bone=labels>0,fragment=labels,body_mask=body,
                    trace=dict(integer_shifts_xyz={'1':[5,0,0]}))
        answer=reconstruct_morphology_ct(ct,bone,result,np.diag([.7,.7,.7,1]))
        output=answer['gray'];vacancy=bone&~result['bone']
        self.assertTrue(np.isfinite(output).all())
        np.testing.assert_array_equal(output[result['bone']],transported[result['bone']])
        far=(ndi.distance_transform_edt(~bone)>10)&(ndi.distance_transform_edt(labels==0)>10)
        np.testing.assert_array_equal(output[far],ct[far])
        self.assertLess(float(output[vacancy].max()),1300)
        self.assertGreater(answer['reconstruction']['donor_patch_count'],0)
        residual=output-ndi.gaussian_filter(output,1.)
        core=vacancy&(ndi.distance_transform_edt(~result['bone'])>2)
        self.assertGreater(float(np.std(residual[core])),1.)
        self.assertTrue(answer['tissue_synthesis_mask'][vacancy].all())


if __name__=='__main__':unittest.main()
