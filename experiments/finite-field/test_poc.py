import unittest
import numpy as np
from field import checks, patterns, signature, make_index, key, feasible
from registration import registration,warp
from pcb import match


class SyndromeTests(unittest.TestCase):
    def test_forward_equals_column_sum(self):
        for support,a in patterns(7,[-255,8],True):
            e=np.zeros((7,7),dtype=int)
            for p in support:e.flat[p]=a
            for finite in (True,False):
                for layout in ('rows','repeat','both'):
                    np.testing.assert_array_equal(checks(e,layout,finite),signature(7,support,a,layout,finite))
    def test_field_alias(self):
        e=np.array([[128,129],[129,128]])
        self.assertTrue(np.all(checks(e)==0))
        self.assertTrue(np.all(checks(e,finite=False)==257))
    def test_rectangle(self):
        a=np.eye(2,dtype=int)
        np.testing.assert_array_equal(checks(a),checks(a[:,::-1]))
    def test_common_nuisance(self):
        zero=np.zeros(6,int);other=np.ones(6,int)
        index=make_index(3,'both',True,[zero,other],[4],False)
        inconsistent=np.array([0,0,0,1,1,1])
        self.assertNotIn(((),0),index.get(key(inconsistent),[]))
        self.assertIn(((2,),4),index[key(signature(3,(2,),4,'both',True)+other)])
    def test_clip(self):
        self.assertFalse(feasible([((0,),8)],np.array([255])))
    def test_overlap(self):
        self.assertEqual(len(match([(1,4,4),(1,5,5)],[(0,0,8,8,1)])),1)
    def test_registration_sign_and_noop(self):
        rng=np.random.default_rng(5); x=rng.integers(0,256,(400,400),dtype=np.uint8)
        _,m=registration(x,x);self.assertFalse(m['subpixel'][1]['accepted'])
        y=warp(x,1,-2).astype(np.uint8)
        _,m=registration(x,y);q,s=m['integer']
        self.assertEqual((s['dy'],s['dx']),(-1,2))
        np.testing.assert_array_equal(x[5:-5,5:-5],q[5:-5,5:-5])
if __name__=='__main__':unittest.main()
